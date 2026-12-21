#!/bin/bash
# tests/serve_i8_five.sh: serve the five-format int8 build (iq2_s, iq4_nl, iq3_s, q2_0, iq3_xxs experts; 1-2 token steps) with MTP depth 1.
# build/serve-i8-5 is made by tests/build_variants.sh (a copy of build/cmake-i8: -DG4R_I8, token cap 2). Four formats: tests/serve_i8.sh
. "$(dirname "$0")/../tools/g4r_env.sh"     # old Q4G_* settings still count
here=$(cd "$(dirname "$0")/.." && pwd)
export G4R_HOME=$here/build/serve-i8-5/radiance_home G4R_ENV="-e G4R_I8=1 ${G4R_ENV_EXTRA:-}"
exec "$here/tests/start_server.sh" "${1:-$here/serve/coder-mtp.yaml}"
