#!/bin/bash
# tests/inject_emu.sh: G4R_INJ's card code (g4r_inject.hip) and its card test (inject_gpu_check.cpp) on the CPU, through a stand-in
# for HIP and Radiance's ABI (tests/inject_emu/). Checks the kernel's logic, the wrapper and the rules before the card build;
# tests/inject_gpu_check.sh then checks the same on the card against the real headers. A minute, no card, no SDK.
set -eu; cd "$(dirname "$0")/.."
o=$(mktemp -d); trap 'rm -rf "$o"' EXIT
g++ -O1 -std=c++20 -pthread -D__HIPCC__ -DG4R_INJ_EMU -I tests/inject_emu -I plugins/g4r_kernels -x c++ plugins/g4r_kernels/g4r_inject.hip \
  -x c++ tests/inject_gpu_check.cpp -o "$o/inject_emu"
"$o/inject_emu"
