#!/bin/bash
# tools/profile/trace.sh TAG [VAR=VALUE ...] -- [--two | --reads=N] DEPTH...: a kernel trace of a served decode, one boot. Waits its turn on the card.
# tools/ab/decode.py asks the requests: DEPTH tokens of context each, 500 tokens of reply; the same depth twice repeats the text, so its
# n-gram rows are in RAM the second time. --two before a depth: two requests at once. --reads=N before a depth: its text is
# read N more times afterwards, for a prompt whose n-gram rows are in RAM (pack_profile.py).
# Needs MODEL and G4R_CORPUS (docs/TESTS.md). Takes G4R_HOME (the build, default build/release/radiance_home), CONFIG, MEM=31g, G4R_IOURING=1.
# VAR=VALUE is added to serve/coder-default.env. Writes build/trace/TAG/: the trace (100 MB a 1K reply), serve.log, decode.txt.
# Tracing costs about 2 %: its times aren't served times. Read it with pack_profile.py, row_cost.py, ngram_wait.py, trace_excl.py, step_spread.py.
set -u
here=$(cd "$(dirname "$0")/../.." && pwd); img=localhost/radiance-sdk:2.14.0
[ $# -ge 3 ] || { sed -n '2,9p' "$0" >&2; exit 2; }
[ -n "${G4R_CARD_HELD:-}" ] || exec "$here/tools/card.sh" -n "trace $1" "$here/tools/profile/trace.sh" "$@"
tag=$1; shift; O=$here/build/trace/$tag
[ ! -e "$O" ] || { echo "trace: $O exists; use another TAG" >&2; exit 1; }
model=$(realpath "${MODEL:?set MODEL to the pack}"); home=$(realpath "${G4R_HOME:-$here/build/release/radiance_home}")
cfg=$(realpath "${CONFIG:-$here/serve/coder-default.yaml}"); [ -d "${G4R_CORPUS:-}" ] || { echo "trace: set G4R_CORPUS" >&2; exit 1; }
"$here/tests/vram_bw.sh" || exit 1
mkdir -p "$O" "$here/build/trace/cache" "$here/build/trace/tune"; cp "$here/serve/coder-default.env" "$O/env"
while [ $# -gt 0 ] && [ "$1" != -- ]; do echo "$1" >> "$O/env"; shift; done; shift
curl -sf -m 2 127.0.0.1:5810/v1/models >/dev/null && { echo "trace: port 5810 already answers" >&2; exit 1; }
trap 'podman stop -t 120 g4r-trace >/dev/null 2>&1' EXIT
io=(); [ -z "${G4R_IOURING:-}" ] || { python3 "$here/tools/iouring_profile.py" "$O/iouring.json"; io=(--security-opt "seccomp=$O/iouring.json"); }
podman run "${io[@]}" --rm --name g4r-trace --memory "${MEM:-31g}" --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 \
  --ipc=host -p 127.0.0.1:5810:5810 -v "$home:/plugins:ro" -v "$(dirname "$model"):/model:ro" -v "$here/build/trace/cache:/cache" \
  -v "$here/build/trace/tune:/opt/radiance/share/radiance/tune" -v "$cfg:/config.yaml:ro" -v "$O:/o" \
  -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance --env-file "$O/env" --entrypoint /opt/rocm/bin/rocprofv3 $img \
  --kernel-trace --output-format csv -d /o -- /opt/radiance/bin/radiance --config /config.yaml > "$O/serve.log" 2>&1 &
sp=$!; t0=$SECONDS
until curl -sf -m 2 127.0.0.1:5810/v1/models >/dev/null; do
  kill -0 $sp 2>/dev/null || { echo "trace: the server exited" >&2; tail -5 "$O/serve.log" >&2; exit 1; }
  [ $((SECONDS - t0)) -gt 900 ] && { echo "trace: no answer after 15 minutes" >&2; exit 1; }; sleep 3
done
two=; rc=0
for d in "$@"; do
  case $d in --two|--reads=*) two=$d; continue ;; esac
  python3 "$here/tools/ab/decode.py" "$tag" $two "$d" | tee -a "$O/decode.txt"; [ "${PIPESTATUS[0]}" = 0 ] || rc=1; two=; sleep 2
done
podman stop -t 120 g4r-trace >/dev/null 2>&1; wait $sp
f=$(find "$O" -name '*kernel_trace.csv' | head -1); [ -n "$f" ] || { echo "trace: no trace was written" >&2; exit 1; }
echo "$f"; exit $rc
