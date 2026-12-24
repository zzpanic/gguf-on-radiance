#!/bin/bash
# tools/inject/run.sh STAGE PLUGINS [short|forced]: one stage of the injection runs (docs/INJECTION.md, Run plan), then its checks
# and its report. Waits its turn on the card (tools/ab/ab.sh does). MODEL=PACK.rad.
#   short   the 132 standard texts, 48 tokens each (KLD_PROMPTS=FILE.jsonl, as tools/ab/accuracy.sh short): texts part when they differ
#   forced  one ordinary text forced on every arm, compared to the end (tests/enough.py cipher; KLD_FORCE=FILE, KLD_PARTS=8 for
#           WikiText-2's test split, docs/KL.md): half the spread, nothing drops out. The default
# The plan, with every arm's expected r, is written before the run into build/ab/inj-STAGE-in/. DRY=1 writes it and stops.
# Results: build/ab/inj-STAGE/report.md (analyse.py report) and logs.txt (each rule reached). A stage that ran keeps its folder:
# a second run needs another STAGE name (STEP=NAME).
set -eu
[ $# -ge 2 ] || { sed -n 2,10p "$0"; exit 2; }
here=$(cd "$(dirname "$0")/../.." && pwd)
stage=$1; plug=$(realpath "$2"); kind=${3:-forced}; : "${MODEL:?set MODEL to the pack}"
step=${STEP:-inj-$stage}; o=$here/build/ab/$step-in
python3 -I "$here/tools/inject/plan.py" write "$stage" "$o" "$plug" "${IMAGE:-docker.io/stilldeadcode/radiance:2.13.0}"
# The base config: accuracy.sh's (one request, drafts as served, the KV cache as each arm says).
DRY=1 KLD_PROMPTS=${KLD_PROMPTS:-/dev/null} "$here/tools/ab/accuracy.sh" "$step-base" "$plug" short >/dev/null
base=$here/build/ab/$step-base-in/base.yaml
[ -f "$base" ] || { echo "inject: no base config at $base" >&2; exit 1; }
[ -z "${DRY:-}" ] || { echo "$o"; exit 0; }
case $kind in
  short)  export KLD_PROMPTS=$(realpath "${KLD_PROMPTS:?set KLD_PROMPTS to the standard texts}") KLD_TOKENS=${KLD_TOKENS:-48} KLD_SRC=unused ;;
  forced) export KLD_SRC=cipher KLD_FORCE=$(realpath "${KLD_FORCE:?set KLD_FORCE to the text to force, e.g. wiki.test.raw}") KLD_PARTS=${KLD_PARTS:-8} ;;
  *) echo "inject: short or forced, not $kind" >&2; exit 2 ;;
esac
CYCLES=0 BASEYAML=$base "$here/tools/ab/ab.sh" "$step" "$o/arms.txt" || { tail -3 "$here/build/ab/$step/log.txt"; exit 1; }
d=$here/build/ab/$step
python3 -I "$here/tools/inject/analyse.py" logs "$o/plan.toml" "$d" | tee "$d/logs.txt" || echo "inject: a rule never ran: see $d/logs.txt before reading the report"
python3 -I "$here/tools/inject/analyse.py" report "$o/plan.toml" "$d" | tee "$d/report.md"
