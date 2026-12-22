#!/bin/sh
# Does a token's expert output depend on how many tokens share the step? On the card, against a finished plugin.
#   SO=PLUGIN.so tests/rows_checks.sh OUT [MAXM]      writes OUT/rows-check.txt; exit 1 on any difference
# Every int8 expert type with the served forms, steps of 1 to MAXM token rows (default 8, the served build's cap; 16 for a
# -DG4R_I8_MAXM=16 build, which also runs hc_bench at 16 rows), each row against the same token alone (tests/rows_check.cpp).
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); O=$1; M=${2:-8}; mkdir -p "$O"
[ -x "$here/build/so/rows_check" ] || "$here/tests/so_tests.sh"
case $M in 16) MS="1 2 4 8 12 16" ;; *) MS=$(seq -s ' ' 1 "$M") ;; esac
export G4R_I8=1 G4R_I8_ROWS=$M G4R_I8_WIDE=1 G4R_I8_TRI=1
for cfg in "iq2_s 1280 2560 3" "iq3_s 1280 2560 3" "iq3_xxs 1280 2560 3" "iq2_xxs 1280 2560 3" "iq2_xs 1280 2560 3" "iq1_m 1280 2560 3" "q2_0 1280 2560 3" \
         "iq4_nl 2560 640 0" "q2_0 2560 640 0"; do
  set -- $cfg
  echo "== $1 $2 $3"
  G4R_I8_HOLD=$4 "$here/tests/so_tests.sh" rows_check $1 $2 $3 10 $MS 2>&1 || echo "FAIL: exit $?"
done | tee "$O/rows-check.txt"
st=0; grep -qE "^FAIL|refused" "$O/rows-check.txt" && st=1
if [ "$M" -gt 8 ]; then
  G4R_HC_ROWS=16 "$here/tests/hc_bench.sh" -DG4R_HC_MAXM=16 -- 2560 4 320 200 2>&1 | tee "$O/hc-bench.txt" || true
  grep -q "all identical" "$O/hc-bench.txt" || st=1
fi
echo "rows checks: $([ $st = 0 ] && echo passed || echo FAILED)" | tee -a "$O/rows-check.txt"
exit $st
