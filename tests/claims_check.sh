#!/bin/bash
# tests/claims_check.sh PLUGIN.so [--write]: every row the kernel plugin registers with no G4R_* or Q4G_* variable set
# (tests/claims_check.cpp), compared with tests/claims.expected. No GPU needed. A difference fails: what the plugin
# claims by default changed. If the change is meant, run with --write and commit tests/claims.expected with the
# change that caused it, and say in the commit why the default claims moved (a new row claims ops stock served before:
# that is a change to the served config, and needs a served A/B against the build before it).
# Step 0 runs it after chain_check (docs/TESTS.md). The container passes no variable from the host, so no switch is set.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); so=$(realpath "$1"); exp="$here/tests/claims.expected"
mkdir -p "$here/build/claims"
out=$(podman run --rm --network none --cpus 2 -v "$here/tests/claims_check.cpp:/c.cpp:ro" -v "$so:/p.so:ro" \
  localhost/radiance-sdk:2.13.0 sh -ec '
    g++-14 -std=c++20 -O1 -I /opt/radiance/include/radiance /c.cpp -o /tmp/cc -ldl
    LD_LIBRARY_PATH=/opt/radiance/lib:/opt/rocm/lib /tmp/cc /p.so') || { grep 'takes a plain' <<< "$out" >&2; echo "claims_check: FAILED: the check program stopped" >&2; exit 1; }
if [ "${2:-}" = --write ]; then printf '%s\n' "$out" > "$exp"; echo "claims_check: wrote $exp ($(tail -1 "$exp"))"; exit 0; fi
[ -f "$exp" ] || { echo "claims_check: no $exp; write it from a reviewed build with --write" >&2; exit 1; }
if diff -u "$exp" <(printf '%s\n' "$out") > "$here/build/claims/diff.txt"; then
  echo "claims_check: PASS ($(tail -1 "$exp"), identical to tests/claims.expected)"
else
  cat "$here/build/claims/diff.txt"; echo "claims_check: FAILED: the default claims differ from tests/claims.expected" >&2; exit 1
fi
