#!/bin/bash
# tests/shortcut_count.sh [CLANG]: two checks of tests/shortcut_check.cpp's ground, with a compiler that targets gfx1201 and no card.
#   1. v_perm_b32 for all 256 selector bytes, as the compiler folds it for gfx1201, against the CPU emulator.
#   2. Instructions of the iq4_nl lookup, served (cv) and G4R_I8_NLP's (cvp), for 32 values in a loop the compiler can't fold.
# CLANG defaults to clang++ (any clang 18 or newer; the SDK image's /opt/rocm/llvm/bin/clang++ works too). About 2 s.
set -eu
cxx=${1:-clang++}
d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
tgt=(-x c++ --target=amdgcn-amd-amdhsa -mcpu=gfx1201 -O3 -nogpulib -S)

# 1. Folded selectors: one kernel for each selector byte value v, in byte 0 (bytes 1-3 are 12, which gives 00).
{
  echo 'typedef unsigned u32;'
  for v in $(seq 0 255); do printf 'extern "C" __attribute__((amdgpu_kernel)) void k%d(u32* o) { o[0] = __builtin_amdgcn_perm(0xC4B3A291u, 0x88776655u, 0x0C0C0C%02Xu); }\n' $v $v; done
} > "$d/fold.cpp"
"$cxx" "${tgt[@]}" "$d/fold.cpp" -o "$d/fold.s"
python3 -I - "$d/fold.s" <<'P'
import re, sys
s = open(sys.argv[1]).read()
d = (0xC4B3A291 << 32) | 0x88776655
def emu(q):
    if q < 8: return (d >> (8 * q)) & 255
    if q < 12: return 255 if (d >> (16 * (q - 8) + 15)) & 1 else 0
    return 0 if q == 12 else 255
bad = []
for v in range(256):
    body = s.split(f"k{v}:", 1)[1].split("s_endpgm", 1)[0]
    regs = dict(re.findall(r"mov_b32(?:_e32)? (v\d+), (0x[0-9a-f]+|-?\d+)\b", body))
    st = re.search(r"global_store_b32 v\d+, (v\d+)", body)
    got = int(regs.get(st.group(1), "-1"), 0) & 0xffffffff if st else -1
    if got != emu(v): bad.append((v, got, emu(v)))
print(f"part 1: v_perm_b32 folded for gfx1201, all 256 selector bytes against the emulator:", "PASS" if not bad else f"FAIL {bad[:6]}")
sys.exit(1 if bad else 0)
P

# 2. Instruction counts. The table words are constants, as in the kernel.
cat > "$d/count.cpp" <<'C'
typedef unsigned u32;
static constexpr u32 T0L = 0xBFAD9881u, T0H = 0xF6EADDCFu, T1L = 0x26190D01u, T1H = 0x71594535u;
static inline u32 cv(u32 idx4) {
    const u32 sel = idx4 & 0x07070707u;
    const u32 a = __builtin_amdgcn_perm(T0H, T0L, sel), b = __builtin_amdgcn_perm(T1H, T1L, sel);
    const u32 m = ((idx4 >> 3) & 0x01010101u) * 0xFFu;
    return (b & m) | (a & ~m);
}
static inline u32 cvp(u32 idx4) {
    const u32 s0 = idx4 + (idx4 & 0x08080808u);
    return __builtin_amdgcn_perm(T0H, T0L, s0) & __builtin_amdgcn_perm(T1H, T1L, s0 ^ 0x10101010u);
}
#define BODY(F) { const u32 i = __builtin_amdgcn_workitem_id_x(); u32 acc = 0; \
    for (int j = 0; j < 4; ++j) { const u32 w = in[i * 4 + j]; acc ^= F(w & 0x0F0F0F0Fu) + 3u * F((w >> 4) & 0x0F0F0F0Fu); } o[i] = acc; }
extern "C" __attribute__((amdgpu_kernel)) void k_cv(u32* o, const u32* in) BODY(cv)
extern "C" __attribute__((amdgpu_kernel)) void k_cvp(u32* o, const u32* in) BODY(cvp)
static inline u32 none(u32 x) { return x; }
extern "C" __attribute__((amdgpu_kernel)) void k_none(u32* o, const u32* in) BODY(none)
C
"$cxx" "${tgt[@]}" "$d/count.cpp" -o "$d/count.s"
python3 -I - "$d/count.s" <<'P'
import re, sys
s = open(sys.argv[1]).read()
def count(name):
    body = s.split(f"{name}:", 1)[1].split("s_endpgm", 1)[0]
    ins = [l.split()[0] for l in body.splitlines() if re.match(r"\s+v_", l)]
    return len(ins), sum(1 for x in ins if x.startswith("v_mul_lo_u32"))
base = count("k_none")
for name in ("k_cv", "k_cvp"):
    n, slow = count(name)
    print(f"part 2: {name:6s} {n - base[0]:3d} vector instructions for 32 values beyond the test frame, {slow - base[1]} of them v_mul_lo_u32"
          f" (quarter rate): about {n - base[0] + 3 * (slow - base[1])} issue cycles")
P
