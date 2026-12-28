#!/bin/sh
# tests/host_check.sh [--local]: the int8 dots, matrix-core fragments, packers and rescoring formulas on the CPU. See host_check.py.
# --local: with this machine's g++ and clang++ and tests/hostcc's stand-in for the SDK's encoding header, where podman and the SDK
# image aren't at hand (a cloud container). The SDK run stays the check that counts.
set -e
cd "$(dirname "$0")/.."
python3 -I tests/host_check.py
if [ "${1:-}" = --local ]; then
  i="-I tests/hostcc -I vendor/libquant -I plugins/g4r_kernels"
  for f in lq_ggml_planes lq_ggml_tables; do g++ -std=c++20 -O1 $i -c vendor/libquant/$f.cpp -o build/dec/$f.o; done
  clang++ -std=c++20 -O1 -ffp-contract=off -w $i build/dec/host.cpp build/dec/lq_ggml_planes.o build/dec/lq_ggml_tables.o -o build/dec/host
  exec build/dec/host
fi
exec podman run --rm --network none -v "$PWD:/p" localhost/radiance-sdk:2.13.0 sh -ec '
  c=$(command -v clang++ || ls /opt/rocm/llvm/bin/clang++)
  i="-I /p/vendor/libquant -I /p/plugins/g4r_kernels -I /opt/radiance/include/radiance"
  for f in lq_ggml_planes lq_ggml_tables; do   # g++, as the plugin build (clang refuses the out-of-enum Q2_0 type)
    g++-14 -std=c++20 -O1 $i -c /p/vendor/libquant/$f.cpp -o /p/build/dec/$f.o
  done
  $c -std=c++20 -O1 -ffp-contract=off -w $i /p/build/dec/host.cpp /p/build/dec/lq_ggml_planes.o /p/build/dec/lq_ggml_tables.o -o /p/build/dec/host
  /p/build/dec/host'
