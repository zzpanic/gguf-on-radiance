#!/bin/bash
# tests/wave_sum_sink.sh: no card. The wave sum and a one-lane store, in the shapes our kernels use, compiled for gfx1201: with
# g4r_wave_sum (g4r_wave.h) no lane exchange may run under a narrowed exec. A sum that sinks into `if (lane == 0)` reads lanes that
# are off and is wrong (aiter #9613). Also a control that must be caught (an exchange written inside the branch), so the check is
# known to see one; and what plain r4d_wave_sum compiles to, for the record. Needs tools/devcc.sh's compiler (clang 20 + HIP headers),
# or DEVCC_CXX=/opt/rocm/llvm/bin/clang++ in the SDK image. Seconds.
set -euo pipefail; cd "$(dirname "$0")/.."
d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
for f in r4d_wave_sum g4r_wave_sum control; do
  sum=$f; [[ $f == control ]] && sum=g4r_wave_sum
  cat > "$d/$f.hip" <<C
#include "g4r_wave.h"
#define SUM $sum
/* gg_gemv_exact_kernel's tail: rows, then token rows, a test that skips, one lane stores. */
extern "C" __global__ void k_tail(float* y, const float* x, int N, int M) {
    const int tid = (int)threadIdx.x, lane = tid & 31, n0 = __builtin_amdgcn_readfirstlane(tid >> 5) * 4;   /* wave-uniform, as the kernels make it */
    float acc[4][2];
    for (int r = 0; r < 4; ++r) for (int m = 0; m < 2; ++m) acc[r][m] = x[tid * 8 + r * 2 + m];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (n0 + r >= N) continue;
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            if (m >= M) continue;
            const float v = SUM(acc[r][m]);
            if (lane == 0) y[m * N + n0 + r] = v;
        }
    }
}
/* One sum, one store under a lane test, as the hc rows and the lean expert kernel. */
extern "C" __global__ void k_one(float* y, const float* x) {
    const int tid = (int)threadIdx.x, lane = tid & 31;
    const float v = SUM(x[tid]);
    if (lane == 0) y[tid >> 5] = v;
}
#if $([[ $f == control ]] && echo 1 || echo 0)
/* The control: an exchange that really is inside the branch. The check must flag it. */
extern "C" __global__ void k_control(float* y, const float* x) {
    const int tid = (int)threadIdx.x, lane = tid & 31;
    float v = x[tid];
    if (lane < 16) v = r4d_dpp_xor_add<0x161>(v);
    y[tid] = v;
}
#endif
C
  tools/devcc.sh "$d/$f.hip" "$d/$f.s" >/dev/null 2>"$d/$f.log" || { cat "$d/$f.log"; exit 1; }
done
echo "plain r4d_wave_sum (for the record; today's compiler may sink its last plain add, not an exchange):"
{ python3 -I tools/profile/isa_rules.py "$d/r4d_wave_sum.s" --rule sunk || true; } | sed 's/^/  /' 
echo "g4r_wave_sum:"
python3 -I tools/profile/isa_rules.py "$d/g4r_wave_sum.s" --rule sunk > "$d/g.txt" || { sed 's/^/  /' "$d/g.txt"; echo "FAILED: an exchange runs under a narrowed exec"; exit 1; }
sed 's/^/  /' "$d/g.txt"
python3 -I tools/profile/isa_rules.py "$d/control.s" --rule sunk --match k_control >/dev/null && { echo "FAILED: the control wasn't caught"; exit 1; }
echo "control caught; wave_sum_sink: passed"
