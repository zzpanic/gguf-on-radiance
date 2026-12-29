#!/bin/bash
# tools/measure.sh NAME speed | kl REFDIR: the standard measurements of one pack, saved as benchmark/results/PACK.json; then
# tools/results.py redraws docs/RESULTS.md. NAME is tools/serve_default.sh's (coder, flash-next, flash-next-q2_0, ...).
# MODEL=PACK.rad and G4R_HOME=BUILD/radiance_home as there. Every pack is measured the same way:
#   speed  the served config with two requests of 128K each (one 256K-token int8 KV pool). BetterBench with
#          benchmark/config.json: 20 passes a category, 1 and 2 requests at once, prefill 2K-64K. A quick pass runs
#          first and is thrown away: it brings the n-gram rows of the prompts into RAM, as a pack on an SSD would have them.
#          SPEED_CONTEXT=57344: two requests of that many tokens instead, for a pack that leaves too little RAM; the tables then say so.
#   kl     Radiance's kld-ref against a bf16 recording (REFDIR: kld.json, tokens.i32, top.bin, rows.f32, gen.u8), with a bf16
#          KV cache, deterministic, no drafts. It reads documents as prompts, so it doesn't see the int8 decode kernels.
# A speed run belongs to a commit: it refuses uncommitted changes and a build made from other plugin sources, and saves the commit, the
# build's commit and the pack's size with the figures. To run it again: check that commit out, tools/build.sh, the same command.
# Nothing else may be using the card. BETTERBENCH names the program.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
name=${1:?usage: tools/measure.sh NAME speed | kl REFDIR}; what=${2:?speed or kl}
read -r model config pack < <(tools/serve_default.sh "$name" --print)
[ -f "$model" ] || { echo "no pack at $model"; exit 1; }
if [ "$what" = speed ]; then
  rel=$(dirname "$(realpath "${G4R_HOME:-$here/build/release/radiance_home}")")
  dirty=$(git status --porcelain --untracked-files=no | grep -v ' benchmark/results/\| docs/RESULTS.md\| README.md' || true)   # what a run writes itself
  [ -z "$dirty" ] || { echo "measure: uncommitted changes, so the figures would belong to no commit:"; echo "$dirty"; exit 1; } >&2
  [ "$(cat "$rel/SOURCES" 2>/dev/null)" = "$(tools/source_id.sh)" ] || { echo "measure: $rel was built from other plugin sources than this commit's" >&2; exit 1; }
  export RUN_COMMIT=$(git rev-parse --short=10 HEAD) BUILD_COMMIT=$(head -c 10 "$rel/COMMIT")
fi
out=$here/build/measure/$pack; mkdir -p "$out" benchmark/results build/cache/kld
python3 -I tools/results.py config "$what" "$config" > "$out/$what.yaml"
export MODEL=$model CONFIG=$out/$what.yaml
if [ "$what" = kl ]; then
  ref=$(realpath "${3:?REFDIR}")
  G4R_ENV="-v $ref:/kldref:ro" tools/serve_default.sh "$name" > "$out/kl.log" 2>&1 || { grep -E "^E" "$out/kl.log"; exit 1; }
  mv build/cache/kld/out.json build/cache/kld/out.json.rows "$out/"
  python3 tools/results.py kl "$pack" "$out" "$ref"
else
  BB=${BETTERBENCH:-betterbench}; model_id=$(awk '/^models:/{getline; sub(/:.*/,""); gsub(/ /,""); print; exit}' "$CONFIG")
  trap 'podman stop -t 10 g4r-serve >/dev/null 2>&1 || true' EXIT
  SERVE_LOG=$out/serve.log tools/serve_default.sh "$name" --bg
  host=(); while IFS= read -r l; do case $l in ''|'#'*) ;; *) host+=(--note "$l") ;; esac; done < "${HOST_NOTES:-benchmark/host-notes.txt}"   # the machine
  # BetterBench skips its 64K prompt (47,000 real tokens) on a server under 64,000, so with SPEED_CONTEXT it is told 131072; the note has the real size
  bb() { BETTERBENCH_NO_UPDATE_CHECK=1 "$BB" run --endpoint http://127.0.0.1:5810/v1 --model "$model_id" --config benchmark/config.json \
    --note engine=radiance --note engine_version=2.14.0 --note quant="${pack##*-}" --note kv=i8 --note spec="$(case $pack in hy4.1-*) echo dfly2.1x2-coupled ;; *) echo mtp1-coupled ;; esac)$(grep -q 'draft-suffix: on' "$CONFIG" && echo ", copied drafts up to 3")" --note tp=1 \
    --note seqs=2 --note maxlen="${SPEED_CONTEXT:-131072}" ${SPEED_CONTEXT:+--max-model-len 131072} --note patch="$(tools/source_id.sh | cut -c1-12)" --note commit="$RUN_COMMIT" --note build_commit="$BUILD_COMMIT" "${host[@]}" "$@"; }
  "$BB" --version > "$out/betterbench.txt"
  bb --quick --name "$pack-warm" --note phase=warm --no-html --out "$out/warm.json" > "$out/warm.log" 2>&1
  python3 -I -c 'import json,sys; r=[x for v in json.load(open(sys.argv[1]))["single_stream"].values() for x in v]; n=sum(not x.get("ok") for x in r); sys.exit(f"measure: {n} of {len(r)} warm-up requests failed; see serve.log" if n else 0)' "$out/warm.json"
  bb --name "$pack" --note phase=full --out "$out/results.json" > "$out/bench.log" 2>&1
  podman exec g4r-serve sh -c 'cat /sys/fs/cgroup/memory.stat; echo peak $(cat /sys/fs/cgroup/memory.peak)' > "$out/memory.txt"
  "$BB" report "$out/results.json" > "$out/report.md" 2>/dev/null || true
  python3 tools/results.py speed "$pack" "$out" "$model"
fi
python3 tools/results.py table
