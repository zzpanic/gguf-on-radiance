#!/bin/bash
# tools/quality/lcb.sh box ARGS... | gates | pass N ARMFILE [ONLY]     LiveCodeBench v6 against a served pack (docs: the plan's runbook)
#   LCB=FOLDER with src/LiveCodeBench, data/test6.jsonl, run/; GGUF1=the pack's first GGUF shard; PACK_OK=a file `gates` writes once both match
#   pass: one arm (ARMFILE: one line as tools/ab/ab.sh reads it), then scored with the card idle
set -eu
here=$(cd "$(dirname "$0")/../.." && pwd); : "${LCB:?}"
box() { podman run --rm --network none --memory 8g --pids-limit 512 --cap-drop ALL --security-opt no-new-privileges --read-only --tmpfs /tmp -w /lcb -v "$LCB/src/LiveCodeBench:/lcb:ro" -v "$LCB/data:/data:ro" \
  -v "$here/tools/quality:/q:ro" -v "$LCB/run:/run/out" -e PYTHONPATH=/lcb -e PYTHONDONTWRITEBYTECODE=1 localhost/lcb-eval:20261225 python3 /q/lcb_box.py "$@"; }
case ${1:-} in
  box) shift; box "$@" ;;
  gates)   # the published file, by the checksum Hugging Face gives today, and our pack's blocks against it
    want=$(curl -fsS -m 30 "https://huggingface.co/api/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/main/IQ1_M" | python3 -I -c 'import json,sys; print(*[f["lfs"]["oid"] for f in json.load(sys.stdin) if "00001-of" in f["path"]])')
    [ "${#want}" = 64 ] || { echo "GATE FAILED: no checksum from Hugging Face"; exit 1; }
    have=$(sha256sum "$GGUF1" | cut -d' ' -f1); [ "$have" = "$want" ] || { echo "GATE FAILED: the first shard is $have, published $want"; exit 1; }
    box export /data/test6.jsonl /run/out/prompts.json; n=$(python3 -I -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$LCB/run/prompts.json"); [ "$n" = 175 ] || { echo "GATE FAILED: $n problems"; exit 1; }
    echo "gates: first shard $have as published; 175 problems" | tee "$LCB/run/gates.txt" ;;
  pass)
    n=$2; arms=$(realpath "$3"); name=$(awk 'NR==1{print $1}' "$arms"); only=${4:-175}; step=lcb-$n-$name; [ "$only" = 175 ] || step=lcb-try-$name
    grep -q '^gates: ' "$LCB/run/gates.txt" || { echo "run the gates first"; exit 1; }
    cd "$here"; LCB_PASS=$n LCB_ONLY=$only KLD_SRC=lcb:$LCB/run/prompts.json CYCLES=0 tools/ab/ab.sh "$step" "$arms"
    cp "build/ab/$step/w-$name.json.jsonl" "$LCB/run/$step.json.jsonl"; box score /data/test6.jsonl "/run/out/$step.json.jsonl" "/run/out/$step.score.json" 2>&1 | tail -1 ;;
  *) sed -n 2,5p "$0"; exit 2 ;;
esac
