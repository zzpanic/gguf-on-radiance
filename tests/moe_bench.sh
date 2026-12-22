#!/bin/sh
# Time the expert decode kernel on the card, outside the server. Nothing else may be using the card.
#   tests/moe_bench.sh [-DG4R_ABL=n] -- ARGS of moe_bench ... ; with no ARGS: build only
#   tests/moe_bench.sh iq2_s 1280 2560 1 10 table
#   Every G4R_*, Q4G_* and EXPERT_* variable is passed through (an env file, as so_tests.sh does). 21 Dec step 4: a
#   hand-kept list of -e flags left out G4R_MOE_SPLIT, so the bench's "on" arm ran with the switch off and all 13
#   cases came out flat; a whole-prefix pass-through has no list to fall behind.
#   Without G4R_I8=1 an int8 build still times libr4d's exact expert kernels, not the int8 ones.
set -eu
. "$(dirname "$0")/../tools/g4r_env.sh"     # old Q4G_* settings still count
here=$(cd "$(dirname "$0")/.." && pwd)
defs=""; while [ $# -gt 0 ] && [ "${1#-D}" != "$1" ]; do defs="$defs $1"; shift; done
mkdir -p "$here/build"
env | grep -E '^(G4R_|Q4G_|EXPERT_)' > "$here/build/moe_bench.env" || true   # one job on the card at a time: one file
exec podman run --rm --network none --name g4r-moebench --memory 8g --env-file "$here/build/moe_bench.env" \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
  -v "$here:/p" localhost/radiance-sdk:2.12.0 sh -ec '
    k=/p/plugins/g4r_kernels; b=/p/build/moe_bench'"${defs:+_$(echo $defs | tr -dc 'A-Za-z0-9=')}"'
    if [ ! -x $b ] || [ -n "$(find $k /p/tests/moe_bench.cpp /p/tests/wmma_shim.h -newer $b -print -quit)" ]; then
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off '"$defs"' -I $k -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip $k/g4r_wmma.hip -x hip $k/g4r_kernels.hip -x hip /p/tests/moe_bench.cpp -o $b -ldl
    fi
    [ $# -eq 0 ] && exit 0
    $b "$@"' sh "$@"
