#!/bin/sh
# tests/ngram_check.sh: the decode gather of n-gram rows (plugins/g4r_kernels/g4r_ngram.h) against the operation's definition, bit for
# bit. CPU only, a few seconds. ABI=DIR compiles it here with g++ against Radiance's abi/ headers; without it, in the SDK image.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$here/build/dec"
flags="-std=c++20 -O1 -Wall -pthread"
if [ -n "${ABI:-}" ]; then
  g++ $flags -I "$ABI" -I "$here/plugins/g4r_kernels" "$here/tests/ngram_check.cpp" -o "$here/build/dec/ngram_check"
  G4R_NGRAM_SCALES=1 G4R_NGRAM_LOG=1 "$here/build/dec/ngram_check" "$here/build/dec/ngram_check.bin" 2> "$here/build/dec/ngram_check.log"
else
  podman run --rm --network none --cpus 1 --memory 1g -v "$here:/p" -e G4R_NGRAM_SCALES=1 -e G4R_NGRAM_LOG=1 localhost/radiance-sdk:2.13.0 sh -ec "
    g++-14 $flags -I /opt/radiance/include/radiance -I /p/plugins/g4r_kernels /p/tests/ngram_check.cpp -o /p/build/dec/ngram_check
    /p/build/dec/ngram_check /p/build/dec/ngram_check.bin 2> /p/build/dec/ngram_check.log"
fi
