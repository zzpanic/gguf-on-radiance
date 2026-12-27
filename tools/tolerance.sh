#!/bin/bash
# tools/tolerance.sh TAG: each kernel form held against the exact answer at each place in the calculation, on the model's own inputs
# (docs/KL.md, Each place's tolerance). One boot and one reply to record, then a minute a form. Waits its turn on the card.
# Needs MODEL (the pack), G4R_CORPUS (docs/TESTS.md) and LLAMA_CPP_DIR (libggml-base.so, for the weights' own values).
# Takes G4R_HOME (the build, default build/release/radiance_home), CONFIG, MEM=31g, BUDGET=KL, TOL_SAMPLES=3 a place, TOL_EVERY=23 steps.
# The forms are the [[variant]] entries of tools/tolerances.toml. Writes build/tol/TAG/: rec.bin (the inputs), FORM.tsv, report.md.
# A second TAG with REC=build/tol/TAG/rec.bin checks another build on the same inputs, without a boot.
set -u
here=$(cd "$(dirname "$0")/.." && pwd); img=localhost/radiance-sdk:2.13.0
[ $# = 1 ] || { sed -n '2,8p' "$0" >&2; exit 2; }
[ -n "${G4R_CARD_HELD:-}" ] || exec "$here/tools/card.sh" -n "tolerance $1" "$here/tools/tolerance.sh" "$@"
O=$here/build/tol/$1; [ ! -e "$O" ] || { echo "tolerance: $O exists; use another TAG" >&2; exit 1; }
model=$(realpath "${MODEL:?set MODEL to the pack}"); home=$(realpath "${G4R_HOME:-$here/build/release/radiance_home}"); so=$home/kernels/g4r_kernels.so
[ -f "$so" ] || { echo "tolerance: no $so" >&2; exit 1; }; [ -f "${LLAMA_CPP_DIR:-}/libggml-base.so" ] || { echo "tolerance: set LLAMA_CPP_DIR" >&2; exit 1; }
mkdir -p "$O"
"$here/tests/so_tests.sh" > "$O/build.log" 2>&1 && [ -x "$here/build/so/tol_check" ] || { echo "tolerance: the bench didn't build" >&2; tail -5 "$O/build.log" >&2; exit 1; }
podman run --rm --user 0:0 --network none --entrypoint /opt/radiance/bin/rad-info -v "$(dirname "$model"):/m:ro" docker.io/stilldeadcode/radiance:2.13.0 -v "/m/$(basename "$model")" > "$O/pack.list" || exit 1

if [ -n "${REC:-}" ]; then cp "$REC" "$O/rec.bin" || exit 1
else
  [ -d "${G4R_CORPUS:-}" ] || { echo "tolerance: set G4R_CORPUS" >&2; exit 1; }
  # The recorder is a plugin of the same name that needs the real one, which moves to lib/ beside it. The build itself isn't touched.
  mkdir -p "$O/plugin/lib" "$O/cache" "$O/tune"; cp -r "$home/." "$O/plugin/"; mv "$O/plugin/kernels/g4r_kernels.so" "$O/plugin/lib/"
  podman run --rm --network none --memory 3g -v "$here:/p:ro" -v "$O:/o" $img sh -ec 'hipcc -shared -fPIC -x hip --offload-arch=gfx1201 -O2 -std=c++20 -I /p/tests \
    -I /opt/radiance/include/radiance /p/tests/tol_rec.hip -o /o/plugin/kernels/g4r_kernels.so -L/o/plugin/lib -Wl,--no-as-needed -l:g4r_kernels.so -Wl,-rpath,"\$ORIGIN/../lib" -ldl' \
    > "$O/recorder.log" 2>&1 || { echo "tolerance: the recorder didn't build" >&2; tail -5 "$O/recorder.log" >&2; exit 1; }
  serve() { # serve NAME HOME [ENV...]: one boot, one reply of 500 tokens at 1000 tokens of context
    local n=$1 h=$2 t0=$SECONDS; shift 2; cp "$here/serve/coder-default.env" "$O/env-$n"; for kv in "$@"; do echo "$kv" >> "$O/env-$n"; done
    podman run --rm --name g4r-tol --memory "${MEM:-31g}" --user 0:0 --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
      -p 127.0.0.1:5810:5810 -v "$h:/plugins:ro" -v "$(dirname "$model"):/model:ro" -v "$O/cache:/cache" -v "$O/tune:/opt/radiance/share/radiance/tune" \
      -v "$(realpath "${CONFIG:-$here/serve/coder-default.yaml}"):/config.yaml:ro" -v "$O:/o" -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance --env-file "$O/env-$n" \
      docker.io/stilldeadcode/radiance:2.13.0 --config /config.yaml > "$O/serve-$n.log" 2>&1 & local sp=$!
    until curl -sf -m 2 127.0.0.1:5810/v1/models > /dev/null; do
      kill -0 $sp 2>/dev/null || { echo "tolerance: the $n server exited" >&2; tail -5 "$O/serve-$n.log" >&2; return 1; }
      [ $((SECONDS - t0)) -lt 900 ] || { echo "tolerance: no answer after 15 minutes" >&2; podman stop -t 60 g4r-tol > /dev/null 2>&1; return 1; }; sleep 3
    done
    curl -s 127.0.0.1:5810/v1/completions -H 'Content-Type: application/json' -d '{"model":"'"$(curl -s 127.0.0.1:5810/v1/models | python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])')"'","prompt":"Write a long, detailed account of how a steam engine works.","max_tokens":200,"temperature":0}' \
      | python3 -c 'import json, sys; print(json.load(sys.stdin)["choices"][0]["text"])' > "$O/text-$n.txt"
    python3 "$here/tools/ab/decode.py" "$n" 1000 > "$O/decode-$n.txt"; local r=$?
    if [ "$n" = rec ]; then : > "$O/rec.bin.now"; for _ in $(seq 60); do [ -s "$O/rec.bin" ] && break; sleep 0.5; done; fi      # the server is idle: write now
    podman stop -t 120 g4r-tol > /dev/null 2>&1; wait $sp; return $r; }
  curl -sf -m 2 127.0.0.1:5810/v1/models > /dev/null && { echo "tolerance: port 5810 already answers" >&2; exit 1; }
  trap 'podman stop -t 120 g4r-tol > /dev/null 2>&1' EXIT
  rm -f "$O/rec.bin" "$O/rec.bin.now"
  serve rec "$O/plugin" TOL_REC=/o/rec.bin TOL_SAMPLES="${TOL_SAMPLES:-3}" TOL_EVERY="${TOL_EVERY:-23}" && serve plain "$home" || exit 1
  grep -h 'tol_rec:' "$O/serve-rec.log"; [ -s "$O/rec.bin" ] || { echo "tolerance: nothing was recorded" >&2; exit 1; }
  # The recorder must change nothing: the same greedy text with and without it.
  cmp -s "$O/text-rec.txt" "$O/text-plain.txt" && [ -s "$O/text-rec.txt" ] || { echo "tolerance: the recorder changed the text; its inputs don't count" >&2; exit 1; }
fi
python3 "$here/tools/tolerance.py" names "$O/rec.bin" --pack "$model" --list "$O/pack.list" > "$O/names.txt" || { echo "tolerance: a place has no name" >&2; grep None "$O/names.txt" | head >&2; exit 1; }

rel=${O#"$here/"}; rc=0; args=()
form() { # form NAME ENV...: one form of the kernels through the bench
  local n=$1; shift; ( while read -r kv; do case $kv in G4R_*=*) export "${kv?}";; esac; done < "$here/serve/coder-default.env"; for kv in "$@"; do export "${kv?}"; done
    SO=$so "$here/tests/so_tests.sh" tol_check "/p/$rel/rec.bin" "/p/$rel/$n.tsv" ) > "$O/$n.log" 2>&1 ||
    # The planted error differs from row to row, so equal weight rows giving unequal outputs are what it should do: only a refusal counts there.
    { [ "$n" = bad ] && tail -1 "$O/$n.log" | grep -qE '^[0-9]+ faults, 0 refused$'; } || { echo "tolerance: $n: $(tail -1 "$O/$n.log")"; rc=1; }; }
for n in $(python3 -c 'import sys, tomllib; print(*(v["name"] for v in tomllib.load(open(sys.argv[1], "rb"))["variant"]))' "$here/tools/tolerances.toml"); do
  # shellcheck disable=SC2046
  form "$n" $(python3 "$here/tools/tolerance.py" env "$n"); args+=("$n=$O/$n.tsv")
done
# A known error of 3 % on every output: the bench has to read it back.
form bad G4R_I8=0 G4R_GV_I8=0 "G4R_INJ=site=dense.out,mode=rel,dose=0.03;site=logits.out,mode=rel,dose=0.03;site=moe.out,mode=rel,dose=0.03"
python3 "$here/tools/tolerance.py" report "$O/rec.bin" --pack "$model" --list "$O/pack.list" "${args[@]}" --bad "$O/bad.tsv" ${BUDGET:+--budget "$BUDGET"} > "$O/report.md" || rc=1
cat "$O/report.md"; exit $rc
