#!/bin/sh
# Build the card tests against a finished plugin (tests/so_shim.cpp): seconds, no kernel is compiled.
#   tests/so_tests.sh                     build build/so/{wmma_check,rows_check,moe_bench,gemv_bench,rerank_gpu_check,cr_gpu_check,tol_check}
#   SO=PLUGIN.so tests/so_tests.sh TEST ARGS...    run one; G4R_* are passed through. Nothing else may be using the card.
set -eu
. "$(dirname "$0")/../tools/g4r_env.sh"     # old Q4G_* settings still count
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$here/build/so"
run="podman run --rm --network none --memory 12g -v $here:/p"
if [ $# -eq 0 ]; then
  exec $run localhost/radiance-sdk:2.13.0 sh -ec '
    for t in wmma_check rows_check moe_bench gemv_bench rerank_gpu_check cr_gpu_check tol_check; do
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off -DG4R_I8 -DG4R_I8_MAXM=8 -I /p/plugins/g4r_kernels -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip /p/tests/so_shim.cpp -x hip /p/tests/$t.cpp -o /p/build/so/$t -ldl & done; wait
    ls /p/build/so'
fi
t=$1; shift
if [ "$t" = rerank_gpu_check ]; then   # its case files: paths under the checkout, as seen in the container
  [ $# -gt 0 ] || exit 0
  set -- "/p/$(realpath --relative-to="$here" "$1")" "/p/$(realpath --relative-to="$here" "$2")"
fi
env | grep -E '^(G4R_|Q4G_|EXPERT_|BENCH_|RAD_R4D_TRACE)' | grep -v "^G4R_SO=" > "$here/build/so/env.$$" || true   # 21 Dec: Q4G_* too - the v0.1.4 release .so only reads the old names; EXPERT_* for the moe_bench decoy (step 4); RAD_R4D_TRACE for refused-launch traces (step 4); BENCH_* for bench-only settings (22 Dec)
trap 'rm -f "$here/build/so/env.$$"' EXIT
so=$(realpath "${SO:-$here/build/release/radiance_home/kernels/g4r_kernels.so}")
case $t in wmma_check|cr_gpu_check|tol_check) set -- /llama/libggml-base.so "$@" ;; esac
$run --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host --env-file "$here/build/so/env.$$" \
  -v "$so:/plugin/g4r_kernels.so:ro" -e G4R_SO=/plugin/g4r_kernels.so ${LLAMA_CPP_DIR:+-v "$LLAMA_CPP_DIR:/llama:ro"} \
  localhost/radiance-sdk:2.13.0 sh -c 'LD_LIBRARY_PATH=/opt/radiance/lib:/llama:/opt/rocm/lib exec "$@"' sh /p/build/so/$t "$@"
