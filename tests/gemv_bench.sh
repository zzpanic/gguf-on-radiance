#!/bin/sh
# A checksum and timing for the dense decode rows (gg_gemv_kernel at M = 1, 2), outside the server. Built with
# -DG4R_I8, as the served plugin is. Nothing else may be using the card.
#   tests/gemv_bench.sh [-Dname=v ...] -- ARGS of gemv_bench ... ; with no ARGS: build only
#   tests/gemv_bench.sh q4_K 6144 2560 1
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
defs="-DG4R_I8"; while [ $# -gt 0 ] && [ "${1#-D}" != "$1" ]; do defs="$defs $1"; shift; done
mkdir -p "$here/build"
exec podman run --rm --network none --name g4r-gemvbench --memory 8g \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
  -v "$here:/p" localhost/radiance-sdk:2.12.0 sh -ec '
    k=/p/plugins/g4r_kernels; b=/p/build/gemv_bench'"$(echo $defs | tr -dc 'A-Za-z0-9=' | sed 's/^/_/')"'
    if [ ! -x $b ] || [ -n "$(find $k /p/tests/gemv_bench.cpp /p/tests/wmma_shim.h -newer $b -print -quit)" ]; then
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off '"$defs"' -I $k -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip $k/g4r_wmma.hip -x hip $k/g4r_kernels.hip -x hip /p/tests/gemv_bench.cpp -o $b -ldl
    fi
    [ $# -eq 0 ] && exit 0
    $b "$@"' sh "$@"
