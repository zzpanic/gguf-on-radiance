#!/bin/bash
# tests/row_sweep.sh: the Coder's dense decode rows at 1 to 8 token rows, in each form, on the card. Finds row counts that cost more than the
# next one up (a missing form: hipfire #1327, #1347) and what a deeper draft's extra rows cost in each form.
#   SO=build/cmake-NAME/radiance_home/kernels/g4r_kernels.so tests/row_sweep.sh [OUT]
# Forms, each on top of serve/coder-default.env: served (G4R_GV_TIGHT=1), tight3 (G4R_GV_TIGHT=2), tight3rpw (=2 and G4R_GV_TIGHT_RPW=1),
# w16 (G4R_GV_W16=2, TIGHT=1). Each launch also checks that every token row gives the bits it gives alone (BENCH_ROWS=1).
# Takes SHAPES="TYPE N K;..." (default the Coder's large dense rows), ROWS="1 2 3 4 5 6 8". About 15 minutes.
# Writes OUT/row-sweep.txt (default build/rows/sweep-DATE); exit 1 if a form changes the bits, or a row differs from itself alone.
set -u
[ -n "${SO:-}" ] || { sed -n 2,8p "$0"; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd); SO=$(realpath "$SO"); export SO
[ -n "${G4R_CARD_HELD:-}" ] || exec "$here/tools/card.sh" -n "row sweep" "$here/tests/row_sweep.sh" "$@"
cd "$here" || exit 1
O=${1:-build/rows/sweep-$(date +%Y%m%d-%H%M)}; mkdir -p "$O"; R=$O/row-sweep.txt; : > "$O/raw.txt"
set -a; . serve/coder-default.env; set +a
export BENCH_ROWS=1
SHAPES=${SHAPES:-"q6_K 2560 6144;q6_K 10240 2560;q5_K 10240 2560;q4_K 10240 2560;q4_K 6144 2560;iq4_xs 10240 2560;q4_K 640 2560;iq4_nl 2560 640"}
tests/vram_bw.sh | tail -1 | tee "$R"; [ "${PIPESTATUS[0]}" = 0 ] || exit 1
IFS=';' read -ra shp <<< "$SHAPES"
for rep in 1 2; do for c in "${shp[@]}"; do for m in ${ROWS:-1 2 3 4 5 6 8}; do
  for f in served:G4R_GV_TIGHT=1 tight3:G4R_GV_TIGHT=2 tight3rpw:G4R_GV_TIGHT=2,G4R_GV_TIGHT_RPW=1 w16:G4R_GV_TIGHT=1,G4R_GV_W16=2; do
    name=${f%%:*}; vars=${f#*:}
    r=$(env ${vars//,/ } tests/so_tests.sh gemv_bench $c "$m" 2>&1)
    echo "$name $c $m $(grep -oE 'median +[0-9.]+' <<< "$r" | awk '{print $2}') $(grep -oE 'checksum [0-9a-f]+' <<< "$r" | awk '{print $2}') $(grep -oE 'rows alone: [0-9]+' <<< "$r" | awk '{print $3} END {if (!NR) print (M == 1 ? 0 : "")}' M="$m" -)" >> "$O/raw.txt"
  done
done; done; done
python3 -I - "$O/raw.txt" <<'P' | tee -a "$R"
import sys, collections
t, ck, bad = collections.defaultdict(list), collections.defaultdict(set), 0
for l in open(sys.argv[1]):
    f = l.split()
    if len(f) != 8: print("no result:", l.strip()); bad = 1; continue
    form, shape, m = f[0], " ".join(f[1:4]), int(f[4])
    t[(shape, form, m)].append(float(f[5])); ck[(shape, m)].add(f[6])
    if f[7] != "0": print(f"{form} {shape} at {m} rows: {f[7]} outputs differ from the row alone"); bad = 1
forms = ["served", "tight3", "tight3rpw", "w16"]
for shape in dict.fromkeys(k[0] for k in t):
    ms = sorted({k[2] for k in t if k[0] == shape})
    print(f"\n{shape}: us a launch, mean of two passes (row alone and bits checked each launch)")
    print("rows " + "".join(f"{x:>11s}" for x in forms) + "   one more row (served, best)")
    for m in ms:
        v = {x: sum(t[(shape, x, m)]) / len(t[(shape, x, m)]) for x in forms if t.get((shape, x, m))}
        nxt = [x for x in ms if x > m]
        step = ""
        if nxt:
            n = nxt[0]; w = {x: sum(t[(shape, x, n)]) / len(t[(shape, x, n)]) for x in forms if t.get((shape, x, n))}
            b, bn = min(v.values()), min(w.values())
            step = f"   {w['served'] - v['served']:+.1f}, {bn - b:+.1f}" + ("   DEARER THAN THE NEXT" if min(v.values()) > bn else "")
        print(f"{m:4d} " + "".join(f"{v.get(x, float('nan')):11.1f}" for x in forms) + step)
        if len(ck[(shape, m)]) != 1: print(f"     the forms' checksums differ at {m} rows: {sorted(ck[(shape, m)])}"); bad = 1
print("\nrow sweep: " + ("FAILED" if bad else "passed"))
sys.exit(bad)
P
rc=${PIPESTATUS[0]}; tests/vram_bw.sh | tail -1 | tee -a "$R"; exit "$rc"
