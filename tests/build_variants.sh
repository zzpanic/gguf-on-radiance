#!/bin/bash
# tests/build_variants.sh [VARIANT...]: the builds the test and serve scripts expect, in the SDK image (long: many minutes uncached).
#   exact   build/cmake                 stock decode kernels only (the reference for KLD and the "exact" arm of the overnight pass)
#   i8      build/cmake-i8, copied to build/serve-i8-5   -DG4R_I8: int8 expert decode, token cap 4 (G4R_I8_MAXM default). THE SERVED BUILD.
#                                        Turn the kernels on at run time with G4R_I8=1 (tests/serve_i8_five.sh does).
#   i8next  build/cmake-i8next          -DG4R_I8: i8's flags in its own directory, for a change under test beside a finished i8
#   i8m4    build/cmake-i8m4            -DG4R_I8 -DG4R_I8_MAXM=4: int8 up to 4 token rows (the same cap as i8 now)
#   i8m16   build/cmake-i8m16           -DG4R_I8 -DG4R_I8_MAXM=16 -DG4R_HC_MAXM=16: int8 experts and the plugin's hc rows on
#                                        steps of up to 16 rows (eight requests at MTP depth 1). Run-time caps G4R_I8_ROWS
#                                        (default 16) and G4R_HC_ROWS (default 8); G4R_I8_ROWS=2 gives the earlier cap's bits.
#   chaintrap build/cmake-chaintrap     -DG4R_I8 -DG4R_CHAIN_TRAP_MS=500: debug only, a chained wait traps after 0.5 s
#                                        instead of hanging the queue. Never served
#   chslow8, chslow4  build/cmake-chslow8, -chslow4   -DG4R_I8 -DR4D_CHAIN_SLOW=8 or 4: wide chained grids poll every 8 or 4
#                                        x 64 clocks instead of 16 x 64 (review candidate 5). The same bits; a served A/B only
#   i8x     build/cmake-i8x             -DG4R_I8 -DG4R_I8_XXS_ALLM: iq3_xxs int8 at any token count, for the KLD test (tests/kld_run.sh)
# Default: exact and i8. Needs the SDK image (podman build -t localhost/radiance-sdk:2.12.0 -f sdk/Containerfile sdk).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
mkdir -p build/ccache
build() {  # build DIR "FLAGS"
  podman run --rm --network none -v "$here:/p" -e CCACHE_DIR=/p/build/ccache localhost/radiance-sdk:2.12.0 sh -c "
    cmake -G Ninja -S /p -B /p/build/$1 -Dradiance_DIR=/opt/radiance/lib/cmake/radiance \\
          -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \\
          '-DCMAKE_CXX_FLAGS=$2' '-DCMAKE_HIP_FLAGS=$2' > /p/build/$1.configure.log &&
    cmake --build /p/build/$1 -j2"
}
for v in ${*:-exact i8}; do
  case $v in
    exact) build cmake "" ;;
    i8)    build cmake-i8 "-DG4R_I8"; rm -rf build/serve-i8-5; mkdir -p build/serve-i8-5; cp -a build/cmake-i8/radiance_home build/serve-i8-5/ ;;
    i8next) build cmake-i8next "-DG4R_I8" ;;   # the served flags in a second directory: a change under test, beside a finished i8
    i8alt) build cmake-i8alt "-DG4R_I8" ;;    # a third, for when i8next is being served
    i8m4)  build cmake-i8m4 "-DG4R_I8 -DG4R_I8_MAXM=4" ;;
    i8m16) build cmake-i8m16 "-DG4R_I8 -DG4R_I8_MAXM=16 -DG4R_HC_MAXM=16" ;;
    i8x)   build cmake-i8x "-DG4R_I8 -DG4R_I8_XXS_ALLM" ;;
    chaintrap) build cmake-chaintrap "-DG4R_I8 -DG4R_CHAIN_TRAP_MS=500" ;;   # debug only: bounded chained waits
    chslow8) build cmake-chslow8 "-DG4R_I8 -DR4D_CHAIN_SLOW=8" ;;
    chslow4) build cmake-chslow4 "-DG4R_I8 -DR4D_CHAIN_SLOW=4" ;;
    fma)   build cmake-fma "-DG4R_I8 -DG4R_I8_MAXM=4 -DG4R_FMA" ;;   # sizing only: fused multiply-add, not the same bits
    *) echo "unknown variant $v"; exit 1 ;;
  esac
done
