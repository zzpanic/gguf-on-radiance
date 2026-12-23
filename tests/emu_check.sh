#!/bin/sh
# tests/emu_check.sh: whole decode kernels run on the CPU, a new form against the old one bit for bit. No card. See emu_check.py.
set -e
cd "$(dirname "$0")/.."
python3 -I tests/emu_check.py
exec nice -n 19 podman run --rm --network none --cpus 1 --memory 8g -v "$PWD:/p" localhost/radiance-sdk:2.12.0 sh -ec '
  c=$(command -v clang++ || ls /opt/rocm/llvm/bin/clang++)
  $c -std=c++20 -O1 -ffp-contract=off -w /p/build/dec/emu.cpp -o /p/build/dec/emu
  /p/build/dec/emu'
