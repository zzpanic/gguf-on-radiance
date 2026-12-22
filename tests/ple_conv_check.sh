#!/bin/sh
# g4r_ple_conv (Radiance's ple_conv with an f16 weight) on the card, against Radiance's own kernel byte for byte and a
# double-precision sum (tests/ple_conv_check.cpp). Nothing else may be using the card.
#   tests/ple_conv_check.sh build    compile only (half a minute)
#   tests/ple_conv_check.sh          compile if needed, then run: it must end "all passed"
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$here/build"
img=localhost/radiance-sdk:2.12.0; k=/p/plugins/g4r_kernels; b=$here/build/ple_conv_check
if [ ! -x "$b" ] || [ "$here/plugins/g4r_kernels/g4r_ple_conv.hip" -nt "$b" ] || [ "$here/tests/ple_conv_check.cpp" -nt "$b" ]; then
  podman run --rm --network none --cpus "${CPUS:-2}" -v "$here:/p" $img hipcc --offload-arch=gfx1201 -O3 -std=c++20 -ffp-contract=off \
    -I $k -I /opt/radiance/include/radiance -x hip $k/g4r_ple_conv.hip -x hip /p/tests/ple_conv_check.cpp -o /p/build/ple_conv_check -ldl
fi
[ "${1:-}" = build ] && exit 0
exec podman run --rm --network none --memory 8g --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 \
  --ipc=host -v "$here:/p:ro" $img sh -c 'LD_LIBRARY_PATH=/opt/radiance/lib:/opt/rocm/lib /p/build/ple_conv_check /opt/radiance/share/radiance/kernels/libgeneric.so'
