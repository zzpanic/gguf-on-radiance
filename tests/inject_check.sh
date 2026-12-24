#!/bin/bash
# tests/inject_check.sh: G4R_INJ's arithmetic on the CPU (tests/inject_check.cpp). No card, no SDK, seconds.
set -eu; cd "$(dirname "$0")/.."
o=$(mktemp -d); trap 'rm -rf "$o"' EXIT
g++ -O2 -std=c++17 -Wall -Wextra -I plugins/g4r_kernels tests/inject_check.cpp -o "$o/inject_check"
"$o/inject_check"
