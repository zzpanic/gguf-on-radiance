#!/bin/bash
# tests/start_server.sh [CONFIG]: (re)start g4r-serve on $G4R_HOME's build and wait until it answers.
. "$(dirname "$0")/../tools/g4r_env.sh"     # old Q4G_* settings still count
here=$(cd "$(dirname "$0")/.." && pwd)
podman stop -t 10 g4r-serve >/dev/null 2>&1
fuser /dev/kfd >/dev/null 2>&1 && { echo "GPU BUSY"; exit 1; }
setsid -f "$here/tools/serve.sh" "$here/build/model/qwen3.8-flash-next-coder-iq1_m.rad" "${1:-$here/serve/coder.yaml}" > "${SERVE_LOG:-$here/build/serve.log}" 2>&1
for i in $(seq 1 180); do curl -sf -m 2 http://127.0.0.1:5810/health >/dev/null && { echo "ready after $((i*2)) s"; exit 0; }; sleep 2; done
echo NOT READY; exit 1
