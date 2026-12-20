#!/bin/sh
# What changed upstream in the Radiance files we carry copies of: tools/manifest.py upstream, kept under its old name.
#   tools/upstream_diff.sh RADIANCE_CLONE NEW_TAG [FILE]
exec python3 -I "$(dirname "$0")/manifest.py" upstream "$@"
