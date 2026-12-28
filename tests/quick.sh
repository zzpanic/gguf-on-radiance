#!/bin/bash
# tests/quick.sh TYPE[,TYPE...]: a plugin with the kernels of these weight types only, for a kernel's bench. Minutes, not the full build's 40.
#   tests/quick.sh iq2_s                  build/quick/iq2_s.so
#   SO=build/quick/iq2_s.so tests/so_tests.sh moe_bench iq2_s 1280 2560 2048 256
# It refuses every other type, so it can't serve a model. Keep both forms of a change in it, behind a switch: times from two builds don't
# compare. No card is used.
set -eu
[ $# -eq 1 ] || { sed -n 2,7p "$0"; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
only=""
for t in ${1//,/ }; do
  case $t in
    q4_K|q5_K|q6_K|q3_K|q4_0|q5_0|q2_0|q1_0|iq4_xs|iq4_nl|iq3_s|iq3_xxs|iq2_s|iq2_xs|iq2_xxs|iq1_m) ;;
    *) echo "quick: unknown type $t"; exit 2 ;;
  esac
  only+="${only:+,}GG_${t^^}"
done
mkdir -p build/ccache build/quick
start=$SECONDS
podman run --rm --network none -v "$here:/p" -e CCACHE_DIR=/p/build/ccache localhost/radiance-sdk:2.14.0 sh -c "
  cmake -G Ninja -S /p -B /p/build/cmake-quick -Dradiance_DIR=/opt/radiance/lib/cmake/radiance \
        -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
        '-DCMAKE_CXX_FLAGS=-DG4R_I8' '-DCMAKE_HIP_FLAGS=-DG4R_I8 -DG4R_ONLY=$only' > /p/build/quick.configure.log &&
  cmake --build /p/build/cmake-quick -j${JOBS:-3} --target g4r_kernels" > build/quick/build.log 2>&1 || { grep -E 'error|FAILED' build/quick/build.log | head -20; exit 1; }
cp build/cmake-quick/radiance_home/kernels/g4r_kernels.so "build/quick/${1//,/-}.so"
echo "build/quick/${1//,/-}.so: $((SECONDS - start)) s"
