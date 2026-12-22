#!/bin/sh
# Does a token's expert output depend on how many tokens share the step? Card-only; nothing else may use the card.
#   tests/rows_check.sh [-D...] -- TYPE N K [TOP_K] [M...]     e.g. tests/rows_check.sh -DG4R_I8 -DG4R_I8_MAXM=16 -- iq2_s 1280 2560 10
#   with no ARGS after --: build only. G4R_I8, G4R_I8_ROWS, G4R_I8_HOLD, G4R_I8_TRI, G4R_I8_WIDE pass through.
# Exit 1 when any step size gives a row other bits than the same token alone (tests/rows_check.cpp).
set -eu
. "$(dirname "$0")/../tools/g4r_env.sh"     # old Q4G_* settings still count
here=$(cd "$(dirname "$0")/.." && pwd)
defs=""; while [ $# -gt 0 ] && [ "${1#-D}" != "$1" ]; do defs="$defs $1"; shift; done
[ "${1:-}" = "--" ] && shift
mkdir -p "$here/build"
exec podman run --rm --network none --name g4r-rowscheck --memory 8g \
  ${G4R_I8:+-e G4R_I8=$G4R_I8} ${G4R_I8_ROWS:+-e G4R_I8_ROWS=$G4R_I8_ROWS} \
  ${G4R_I8_HOLD:+-e G4R_I8_HOLD=$G4R_I8_HOLD} ${G4R_I8_TRI:+-e G4R_I8_TRI=$G4R_I8_TRI} ${G4R_I8_WIDE:+-e G4R_I8_WIDE=$G4R_I8_WIDE} \
  --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
  -v "$here:/p" localhost/radiance-sdk:2.12.0 sh -ec '
    k=/p/plugins/g4r_kernels; b=/p/build/rows_check'"${defs:+_$(echo $defs | tr -dc 'A-Za-z0-9=')}"'
    if [ ! -x $b ] || [ -n "$(find $k /p/tests/rows_check.cpp /p/tests/wmma_shim.h -newer $b -print -quit)" ]; then
      hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off '"$defs"' -I $k -I /opt/radiance/include/radiance \
        -include /p/tests/wmma_shim.h -x hip $k/g4r_wmma.hip -x hip $k/g4r_kernels.hip -x hip /p/tests/rows_check.cpp -o $b -ldl
    fi
    [ $# -eq 0 ] && exit 0
    $b "$@"' sh "$@"
