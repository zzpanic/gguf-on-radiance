#!/bin/sh
# tests/cr_check.sh [ROWS]: G4R_CR's arithmetic (plugins/g4r_kernels/g4r_cr.h) against an exact integer sum, on the CPU, built with g++ and
# with clang++ (each with -ffp-contract=off, as the kernels). Seconds; no card. The last line of each run is PASSED or FAILED.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$here/build"
rc=0
for cxx in g++ clang++; do
  command -v $cxx > /dev/null || continue
  $cxx -O2 -std=c++17 -ffp-contract=off -Wall -I "$here/plugins/g4r_kernels" -I "$here/tests" "$here/tests/cr_check.cpp" -o "$here/build/cr_check.$cxx"
  echo "== $cxx"
  "$here/build/cr_check.$cxx" "${1:-1500}" || rc=1
done
exit $rc
