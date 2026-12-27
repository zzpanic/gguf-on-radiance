#!/bin/sh
# tests/float_types_check.sh: the model plugin's list of float types, loaded and read by three threads at once, as Radiance's startup does (its
# sizing declares run side by side). 40 runs must be right. The same code with one list shared by all threads, the form of v0.1.5, must fail,
# or the check proves nothing. CPU, seconds. The last line is PASS or FAIL.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
src=$here/plugins/qwen4exp_gguf/g4r_float_types.h
sed 's/static thread_local FloatTypes/static FloatTypes/' "$src" > "$out/g4r_float_types.h"
cmp -s "$src" "$out/g4r_float_types.h" && { echo "FAIL: the list is shared by all threads (no thread_local in g4r_float_types.h)"; exit 1; }
cc() { g++ -std=c++20 -O2 -pthread -I "$here/tests/float_types_stub" -I "$1" "$here/tests/float_types_check.cpp" -o "$2"; }
cc "$here/plugins/qwen4exp_gguf" "$out/ours"; cc "$out" "$out/shared"
bad() { n=0; i=0; while [ $i -lt "$2" ]; do timeout 2 "$1" 3 > /dev/null 2>&1 || n=$((n + 1)); i=$((i + 1)); done; echo $n; }
ours=$(bad "$out/ours" 40) shared=$(bad "$out/shared" 5)
echo "one list a thread: $ours of 40 runs failed; one shared list (must fail): $shared of 5"
[ "$ours" = 0 ] && [ "$shared" -gt 0 ] && echo PASS || { echo FAIL; exit 1; }
