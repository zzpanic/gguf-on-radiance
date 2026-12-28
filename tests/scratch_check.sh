#!/bin/bash
# tests/scratch_check.sh PLUGIN.so [--write]: kernels that use scratch memory (tests/scratch_check.py) against tests/scratch.expected.
# --write adds what is new to the list, for a person to give the reason. No GPU; under a minute.
set -eu
here=$(cd "$(dirname "$0")" && pwd); so=$(realpath "$1")
out=$(podman run --rm --network none --cpus 2 -v "$here/scratch_check.py:/c.py:ro" -v "$here/scratch.expected:/e:ro" -v "$so:/p.so:ro" localhost/radiance-sdk:2.14.0 python3 -I /c.py /p.so /e) && r=0 || r=$?
echo "$out"
[ "${2:-}" = --write ] && echo "$out" | sed -nE 's/^NEW: (.*), ([0-9]+) B$/\2 \1/p' >> "$here/scratch.expected"
exit $r
