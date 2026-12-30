#!/bin/sh
# tests/pack_roundtrip_test.sh: the pack round-trip check's own tests (tests/pack_roundtrip_test.py) on a made-up GGUF and pack.
# Builds tools/pack_roundtrip.cpp and tests/pack_roundtrip_fake.cpp in the SDK image and runs the cases there. CPU only, seconds.
# RADIANCE_SRC: as for tools/pack_roundtrip.sh, where the SDK's headers declare the encoding functions without defining them.
set -e
cd "$(dirname "$0")/.."
mkdir -p build/roundtrip-test
rs=""
if [ -n "${RADIANCE_SRC:-}" ]; then   # tools/manifest.py takes a bare clone, this needs the files
  [ -f "$RADIANCE_SRC/core/format/encoding.cpp" ] || { echo "RADIANCE_SRC has no core/format/encoding.cpp: give a checkout, or leave it unset"; exit 1; }
  rs="-v $(realpath "$RADIANCE_SRC"):/radiance:ro"
fi
# shellcheck disable=SC2086
exec podman run --rm --network none -v "$PWD:/p:ro" -v "$PWD/build/roundtrip-test:/w" $rs localhost/radiance-sdk:2.14.0 sh -ec '
  inc="-I /opt/radiance/include/radiance -I /p/vendor/libquant -I /p/plugins/ggufimport"
  enc=""; [ ! -d /radiance ] || { inc="$inc -I /radiance/core -I /radiance/core/format"; enc="/radiance/core/format/encoding.cpp /radiance/core/util/rowpool.cpp"; }
  lq="/p/vendor/libquant/lq_ggml_planes.cpp /p/vendor/libquant/lq_ggml_tables.cpp"
  g++-14 -std=c++20 -O2 -pthread $inc -o /w/pack_roundtrip /p/tools/pack_roundtrip.cpp $lq $enc
  g++-14 -std=c++20 -O1 $inc -o /w/pack_roundtrip_fake /p/tests/pack_roundtrip_fake.cpp $lq $enc
  python3 -I /p/tests/pack_roundtrip_test.py /w/pack_roundtrip /w/pack_roundtrip_fake'
