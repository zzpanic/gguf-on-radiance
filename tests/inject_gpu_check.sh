#!/bin/sh
# G4R_INJ on the card against its CPU reference, every mode, and the dense wrapper (tests/inject_gpu_check.cpp). A minute; the
# card for a second. Nothing else may be using the card: run it through tools/card.sh.
#   tests/inject_gpu_check.sh build    compile only
#   tests/inject_gpu_check.sh          compile if needed, then run: it must end "all N passed"
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$here/build"
img=localhost/radiance-sdk:2.14.0; k=/p/plugins/g4r_kernels; b=$here/build/inject_gpu_check
if [ ! -x "$b" ] || [ "$here/plugins/g4r_kernels/g4r_inject.hip" -nt "$b" ] || [ "$here/plugins/g4r_kernels/g4r_inject.h" -nt "$b" ] ||
   [ "$here/tests/inject_gpu_check.cpp" -nt "$b" ]; then
  podman run --rm --network none --cpus "${CPUS:-2}" -v "$here:/p" $img hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off \
    -I $k -I /opt/radiance/include/radiance -x hip $k/g4r_inject.hip -x hip /p/tests/inject_gpu_check.cpp -o /p/build/inject_gpu_check
fi
[ "${1:-}" = build ] && exit 0
exec podman run --rm --network none --memory 4g --device /dev/kfd --device /dev/dri --group-add keep-groups --ipc=host -v "$here:/p:ro" $img \
  sh -c 'LD_LIBRARY_PATH=/opt/radiance/lib:/opt/rocm/lib /p/build/inject_gpu_check'
