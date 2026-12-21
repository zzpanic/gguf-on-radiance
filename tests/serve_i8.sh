#!/bin/bash
# tests/serve_i8.sh: serve the four-format int8 decode (iq2_s, iq4_nl, iq3_s, q2_0 experts; iq3_xxs stays exact) with MTP depth 1.
# It is the five-format build (tests/build_variants.sh) with the int8 kernel limited to those types. Back to five: tests/serve_i8_five.sh.
. "$(dirname "$0")/../tools/g4r_env.sh"     # old Q4G_* settings still count
here=$(cd "$(dirname "$0")/.." && pwd)
export G4R_HOME=$here/build/serve-i8-5/radiance_home G4R_ENV="-e G4R_I8=1 -e G4R_I8_TYPES=iq2_s,iq4_nl,iq3_s,q2_0 ${G4R_ENV_EXTRA:-}"
exec "$here/tests/start_server.sh" "${1:-$here/serve/coder-mtp.yaml}"
