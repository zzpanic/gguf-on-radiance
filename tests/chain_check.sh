#!/bin/bash
# tests/chain_check.sh PLUGIN.so: tests/chain_check.py in the SDK image, on a built q4g_kernels.so. No GPU needed.
set -eu
here=$(cd "$(dirname "$0")" && pwd); so=$(realpath "$1")
exec podman run --rm --network none --cpus 2 -v "$here/chain_check.py:/c.py:ro" -v "$so:/p.so:ro" localhost/radiance-sdk:2.11.0 python3 -I /c.py /p.so
