#!/bin/bash
# tests/form_bench.sh SWITCH TYPE...: an expert decode kernel, or a dense one with BENCH=gemv_bench, with SWITCH=0 and =1, in one plugin, on the card.
#   SO=build/quick/iq2_s.so tests/form_bench.sh G4R_I8_BITS iq2_s
# Order 0 1 1 0, at one, two and four token rows, with every other switch as served (serve/coder-default.env) and the card's memory speed
# before and after. Prints both times, the gain, the spread between repeats, and whether the outputs have the same bits.
# Takes ON=4 (the switch's value in place of 1), SHAPE="1280 2560" (N K; the downs are "2560 640"), ROWS="1 2 4". About 25 s a type.
set -u
[ $# -ge 2 ] && [ -n "${SO:-}" ] || { sed -n 2,7p "$0"; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd); SO=$(realpath "$SO"); export SO
[ -n "${G4R_CARD_HELD:-}" ] || exec "$here/tools/card.sh" -n "form $1" "$here/tests/form_bench.sh" "$@"
cd "$here" || exit 1
sw=$1; shift; set -a; . serve/coder-default.env; set +a
export EXPERT_TOPK=10 EXPERT_BATCH=200
out=$(mktemp); trap 'rm -f "$out"' EXIT
tests/vram_bw.sh | tail -1; [ "${PIPESTATUS[0]}" = 0 ] || exit 1
for t in "$@"; do for v in 0 ${ON:-1} ${ON:-1} 0; do for m in ${ROWS:-1 2 4}; do
  if [ "${BENCH:-moe_bench}" = moe_bench ]; then set -- moe_bench "$t" ${SHAPE:-1280 2560} "$m" 256; else set -- "$BENCH" "$t" ${SHAPE:-6144 2560} "$m"; fi
  r=$(env "$sw=$v" tests/so_tests.sh "$@" 2>&1)
  echo "$t $m $((v > 0)) $(grep -oE 'median +[0-9.]+' <<< "$r" | awk '{print $2}') $(grep -oE 'checksum [0-9a-f]+' <<< "$r" | awk '{print $2}')" >> "$out"
done; done; done
python3 -I - "$out" "$sw" <<'P'
import sys
rows, bad = {}, 0
for l in open(sys.argv[1]):
    f = l.split()
    if len(f) != 5: print("no result:", l.strip()); bad = 1; continue
    rows.setdefault((f[0], int(f[1])), {"0": [], "1": []})[f[2]].append((float(f[3]), f[4]))
print(f"type, rows: {sys.argv[2]}=0 -> =1, us")
for (t, m), r in rows.items():
    if not (r["0"] and r["1"]): bad = 1; continue
    a, b = (sum(x[0] for x in r[k]) / len(r[k]) for k in "01")
    s = max((max(x)[0] - min(x)[0]) / min(x)[0] for x in r.values())
    same = len({x[1] for k in r.values() for x in k}) == 1
    print(f"{t:8s} {m}: {a:7.1f} -> {b:7.1f}  {100 * (b / a - 1):+5.1f} %  (repeats within {100 * s:.1f} %)  {'same bits' if same else 'OTHER BITS: score it (docs/KL.md)'}")
sys.exit(bad)
P
rc=$?; tests/vram_bw.sh | tail -1; [ "${PIPESTATUS[0]}" = 0 ] || rc=1; exit $rc
