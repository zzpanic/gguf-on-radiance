#!/bin/bash
# tests/build_variants.sh [VARIANT...]: the builds the test and serve scripts expect, in the SDK image (long: many minutes uncached).
#   exact      build/cmake             Radiance's own expert decode kernels: the pack and the correctness checks
#   i8         build/cmake-i8          -DG4R_I8, the served flags. The int8 kernels are switched on at run time with G4R_I8=1
#   i8next, i8alt  build/cmake-i8next, -i8alt   the same flags in their own directory: a change under test beside a finished i8
#   i8m16      build/cmake-i8m16       int8 experts and the plugin's hc rows for up to 16 token rows (G4R_I8_ROWS, G4R_HC_ROWS cap them)
#   i8x        build/cmake-i8x         KL tests: iq3_xxs int8 at any token count (tests/kld_run.sh)
#   fma        build/cmake-fma         what exact rounding costs. Other bits, not for serving
#   chaintrap  build/cmake-chaintrap   a chained wait stops after 0.5 s instead of hanging the card. Not for serving
#   cr         build/cmake-cr          -DG4R_I8 -DG4R_CR: the served flags and the correctly rounded rows (switched on with G4R_CR=1 or 2)
# Default: exact and i8. Needs the SDK image (podman build -t localhost/radiance-sdk:2.14.0 -f sdk/Containerfile sdk).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
mkdir -p build/ccache
build() {  # build DIR "FLAGS"
  podman run --rm --network none -v "$here:/p" -e CCACHE_DIR=/p/build/ccache localhost/radiance-sdk:2.14.0 sh -c "
    cmake -G Ninja -S /p -B /p/build/$1 -Dradiance_DIR=/opt/radiance/lib/cmake/radiance \\
          -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \\
          '-DCMAKE_CXX_FLAGS=$2' '-DCMAKE_HIP_FLAGS=$2' > /p/build/$1.configure.log &&
    cmake --build /p/build/$1 -j2"
}
for v in ${*:-exact i8}; do
  case $v in
    exact) build cmake "" ;;
    i8|i8next|i8alt) build cmake-$v "-DG4R_I8" ;;
    i8m16) build cmake-i8m16 "-DG4R_I8 -DG4R_I8_MAXM=16 -DG4R_HC_MAXM=16" ;;
    i8x)   build cmake-i8x "-DG4R_I8 -DG4R_I8_XXS_ALLM" ;;
    fma)   build cmake-fma "-DG4R_I8 -DG4R_I8_MAXM=4 -DG4R_FMA" ;;
    chaintrap) build cmake-chaintrap "-DG4R_I8 -DG4R_CHAIN_TRAP_MS=500" ;;
    cr)    build cmake-cr "-DG4R_I8 -DG4R_CR" ;;
    *) echo "unknown variant $v"; exit 1 ;;
  esac
done
