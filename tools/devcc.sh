#!/bin/bash
# tools/devcc.sh FILE.hip [OUT.s] [-DFLAG ...]: the plugin's device code compiled for gfx1201 with no SDK and no card, for reading its
# instructions (tools/profile/isa_rules.py) and checking that a change compiles. In a cloud container or any Ubuntu 24.04:
#   sudo apt-get install clang-20 libamdhip64-dev rocm-device-libs-17     (clang 20, ROCm 5.7's HIP headers, the device library)
# The device library has no gfx1201 file; tools/devcc.sh makes one (the ISA number only) in DEVCC_LIB, default ~/.cache/devcc.
# Radiance's headers are stand-ins (tests/devcc/): the host side only has to parse, so a host-side mistake can pass here and fail in the
# SDK build. The device code is the real one, but the compiler isn't the SDK's (ROCm's LLVM): registers and scheduling can differ a
# little, so a count here is a first look and the SDK build's tools/profile/kernel_static.py has the last word. g4r_kernels.hip takes
# about 30 minutes on four cores. Flags as tools/build.sh's release build: -DG4R_I8, -ffp-contract=off, plugins/g4r_flags.h.
set -eu
R=$(cd "$(dirname "$0")/.." && pwd)
src=$1; shift
out=${1:-build/devcc/$(basename "${src%.*}").s}
[[ $# -gt 0 && $1 != -* ]] && shift
cxx=${DEVCC_CXX:-clang-20}
lib=${DEVCC_LIB:-$HOME/.cache/devcc}
if [ ! -e "$lib/oclc_isa_version_1201.bc" ]; then
  mkdir -p "$lib"; cp /usr/lib/llvm-17/lib/clang/17/amdgcn/bitcode/*.bc "$lib/"
  printf '%s\n' 'target triple = "amdgcn-amd-amdhsa"' \
    '@__oclc_ISA_version = linkonce_odr protected local_unnamed_addr addrspace(4) constant i32 12001, align 4' > "$lib/isa.ll"
  llvm-as-20 "$lib/isa.ll" -o "$lib/oclc_isa_version_1201.bc"
fi
mkdir -p "$(dirname "$out")"
exec "$cxx" -x hip --offload-arch=gfx1201 --cuda-device-only --rocm-device-lib-path="$lib" --hip-path=/usr -O3 -std=c++17 -ffp-contract=off \
  -include "$R/plugins/g4r_flags.h" -DG4R_I8 -Wno-unused-command-line-argument -I "$R/tests/devcc" -I "$R/plugins/g4r_kernels" \
  -I "$R/vendor/libquant" "$@" -S "$src" -o "$out"
