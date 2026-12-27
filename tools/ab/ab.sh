#!/bin/bash
# tools/ab/ab.sh STEP ARMSFILE: a served A/B, the only test that accepts a speed change (docs/OPTIMISING.md, rule 5). Waits its turn
# on the card (tools/card.sh).
#
# ARMSFILE, one arm a line, the control first; blank lines and # comments are skipped:
#   NAME PLUGINS IMAGE [VAR=VALUE ...] [yaml:KEY=VALUE ...] [opt:PODMAN_FLAG ...]
# PLUGINS is a build's radiance_home. The arm serves serve/coder-default.env plus its VARs, and serve/coder-default.yaml with each
# yaml: key set under the model.
#
# Needs  G4R_CORPUS   a folder of text files that doesn't change (prompts are cut from it)
#        MODEL        the .rad (default: tools/pack.sh's Coder)
# Takes  CYCLES=3     timed boots an arm, interleaved, after one warm-up boot each that is thrown away
#        DEPTHS=1000  context lengths; TWO=0 leaves out the two-request run at 1000
#        NEEDLE="ARM ..."  one more boot for each named arm: codes hidden in a 246,000-token document
#        BASEYAML, MEM     another pack's config and container memory; PROFILES a folder mounted at /profiles
#        KLD_SRC      a Radiance checkout: collect tests/kld_decode.py's texts instead of timing
#                     enough, loop, cipher: one long reply an arm, for tests/enough.py
# Stops when a boot fails, a G4R_X=1 or =2 switch of an arm doesn't show in its log, or the card's memory isn't at full speed.
# Logs the card's power and clock beside each timed run. Writes build/ab/STEP/: summary.txt, log.txt, and each boot's config, log and results.
set -u
[ $# -eq 2 ] || { sed -n '2,/^set -u/p' "$0" | grep '^#' >&2; exit 2; }
here=$(cd "$(dirname "$0")/../.." && pwd); AB=$here/tools/ab
STEP=$1; ARMS=$(realpath "$2"); CYCLES=${CYCLES:-3}; DEPTHS=${DEPTHS:-1000}; TWO=${TWO:-1}
MODEL=${MODEL:-$here/build/model/qwen3.8-flash-next-coder-iq1_m.rad}
BASEYAML=${BASEYAML:-$here/serve/coder-default.yaml}; MEM=${MEM:-31g}
[ -f "$MODEL" ] || { echo "ab: no pack at $MODEL (set MODEL)" >&2; exit 1; }
MODEL=$(realpath "$MODEL"); BASEYAML=$(realpath "$BASEYAML"); [ -z "${G4R_CORPUS:-}" ] || G4R_CORPUS=$(realpath "$G4R_CORPUS")
[ -n "${KLD_SRC:-}" ] || [ -d "${G4R_CORPUS:-}" ] || { echo "ab: set G4R_CORPUS to a folder of text files" >&2; exit 1; }
export G4R_CORPUS=${G4R_CORPUS:-} MODEL BASEYAML
[ -n "${G4R_CARD_HELD:-}" ] || exec "$here/tools/card.sh" -n "ab $STEP" "$AB/ab.sh" "$STEP" "$ARMS"
cd "$here" || exit 1
O=$here/build/ab/$STEP; [ ! -e "$O/summary.txt" ] || { echo "ab: $O has a finished run; use another STEP" >&2; exit 1; }
mkdir -p "$O"; L=$O/log.txt; cp "$ARMS" "$O/arms.txt"
names=()
declare -A REL IMG ENVS YAMLS OPTS   # an arm's opt:FLAG goes to podman run
while read -r name rel img rest; do
  [ -z "${name:-}" ] && continue; [ "${name#\#}" != "$name" ] && continue
  names+=("$name"); REL[$name]=$rel; IMG[$name]=$img; ENVS[$name]=""; YAMLS[$name]=""; OPTS[$name]=""
  for kv in $rest; do case $kv in opt:*) OPTS[$name]+="${kv#opt:} ";; yaml:*) YAMLS[$name]+="${kv#yaml:} ";; *) ENVS[$name]+="$kv ";; esac; done
  [ -d "$rel" ] || { echo "MISSING $rel ($name)" | tee -a "$L"; exit 1; }
  podman image exists "$img" || { echo "NO IMAGE $img ($name)" | tee -a "$L"; exit 1; }
  mkdir -p "$O/cache-$name" "$O/tune-$name"
done < "$ARMS"
k=${KLD_SRC:-}; [ ${#names[@]} -ge 2 ] || [ "${k#lcb:}" != "$k" ] || { echo "need two arms or more" | tee -a "$L"; exit 1; }
trap 'kill ${PW:-} 2>/dev/null; podman stop -t 60 g4r-ab >/dev/null 2>&1' EXIT   # an arm that fails its check must not leave its server on the card
off_check() { # off_check LOG NAME=VALUE...: a switch the arm turns off must not show as on in the server's log
  local log=$1 kv; shift
  for kv in "$@"; do case $kv in G4R_*=0) ! grep -q "g4r: ${kv%=0}=[1-9]" "$log" || { echo "SWITCH ON: $(grep -m1 -o "g4r: ${kv%=0}=[1-9]" "$log") in $log, the arm says $kv"; return 1; };; esac; done
}
boot() { # boot TAG ARM
  local tag=$1 a=$2
  echo "== $(date +%H:%M:%S) boot $tag ($a)" >> "$L"
  local cfg=$O/cfg-$tag.yaml envf=$O/env-$tag
  python3 - "$BASEYAML" "$cfg" ${YAMLS[$a]} <<'PY'
import sys,re
src,dst,*kvs=sys.argv[1:]; lines=re.sub(r'(?m)^  qwen3\.8-flash-next:','  qwen3.8-flash-next-coder:',open(src).read()).split('\n')   # one served name for the harness
mi=next(i for i,l in enumerate(lines) if re.match(r'^  qwen3\.8-flash-next-coder:\s*$',l))
for kv in kvs:
    k,v=kv.split('=',1); pat=re.compile(r'^    %s:'%re.escape(k))
    j=next((i for i,l in enumerate(lines) if i>mi and pat.match(l)),None)
    if j is None: lines.insert(mi+1,'    %s: %s'%(k,v))
    else: lines[j]='    %s: %s'%(k,v)
open(dst,'w').write('\n'.join(lines))
PY
  cp "$here/serve/coder-default.env" "$envf";
  for kv in ${ENVS[$a]}; do echo "$kv" >> "$envf"; done
  podman rm -f g4r-ab >/dev/null 2>&1 || true
  for _ in $(seq 90); do curl -sf -m 2 127.0.0.1:5810/v1/models >/dev/null 2>&1 || break; sleep 2; done
  curl -sf -m 2 127.0.0.1:5810/v1/models >/dev/null && { echo "port 5810 still answers -- previous server not down" >> "$L"; exit 1; }
  # FRESH=1: the pack leaves the page cache before every boot, so no arm finds the n-gram pages an earlier arm read (26 Dec: the first arm of a cycle ran 5-10 % slower)
  [ -z "${FRESH:-}" ] || python3 -I -c 'import os,sys; f=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(f,0,0,os.POSIX_FADV_DONTNEED)' "$MODEL" || exit 1
  local t0=$SECONDS
  podman run --rm --replace --name g4r-ab --memory $MEM ${OPTS[$a]} --device /dev/kfd --device /dev/dri \
    --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host -p 127.0.0.1:5810:5810 \
    -v "${REL[$a]}:/plugins:ro" -v "$(dirname "$MODEL"):/model:ro" -v "$O/cache-$a:/cache" \
    -v "$O/tune-$a:/opt/radiance/share/radiance/tune" -v "$cfg:/config.yaml:ro" ${PROFILES:+-v "$PROFILES:/profiles:ro"} \
    -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance --env-file "$envf" \
    "${IMG[$a]}" --config /config.yaml > "$O/serve-$tag.log" 2>&1 &
  SP=$!
  until curl -sf 127.0.0.1:5810/v1/models >/dev/null; do
    kill -0 $SP 2>/dev/null || { echo "SERVER EXITED $tag" >> "$L"; tail -8 "$O/serve-$tag.log" >> "$L"; exit 1; }
    [ $((SECONDS-t0)) -gt 1500 ] && { echo "boot timeout $tag" >> "$L"; exit 1; }
    sleep 3
  done
  echo "$tag ($a) booted in $((SECONDS-t0)) s; level $(cat /sys/class/drm/card*/device/power_dpm_force_performance_level | head -1), fclk levels $(tr '\n' ' ' < $(ls -d /sys/class/drm/card*/device/pp_dpm_fclk | head -1))" >> "$L"
  grep -q 'could not be locked against swap' "$O/serve-$tag.log" && echo "UNLOCKED MEMORY $tag: this shell may lock $(ulimit -Hl) KiB. With little RAM free the card stops at each swap (docs/SERVE.md, If replies freeze)" >> "$L"
  grep -m1 'expert prefetch on' "$O/serve-$tag.log" >> "$L" || echo "NO 'expert prefetch on' LINE $tag" >> "$L"
  grep -m1 'kernel selection' "$O/serve-$tag.log" >> "$L" || true
  off_check "$O/serve-$tag.log" ${ENVS[$a]} >> "$L" || exit 1
  for kv in ${ENVS[$a]}; do case $kv in *_ROWS=*|G4R_INJ*) ;; G4R_*=[12]) grep -q "${kv}" "$O/serve-$tag.log" || { echo "NO BANNER ${kv} IN $tag: the arm ran with it off" >> "$L"; exit 1; };; esac; done
}
run() { # run TAG ARM
  local tag=$1 a=$2
  boot $tag $a
  if [ -n "${KLD_SRC:-}" ]; then   # KLD_SRC=a Radiance checkout: collect tests/kld_decode.py's texts instead of timing
    if [ "${KLD_SRC#ref:}" != "$KLD_SRC" ]; then set -- "$tag" tests/kld_forced.py "${KLD_SRC#ref:}"; elif [ "${KLD_SRC#lcb:}" != "$KLD_SRC" ]; then set -- "$tag" tools/quality/lcb_client.py "${KLD_SRC#lcb:}"; elif [ "$KLD_SRC" = loop ] || [ "$KLD_SRC" = cipher ]; then set -- "$tag" tests/enough.py "" "$KLD_SRC"; elif [ "$KLD_SRC" = enough ]; then set -- "$tag" tests/enough.py; else set -- "$tag" tests/kld_decode.py "$KLD_SRC"; fi
    python3 -I "$here/$2" ${4:-collect} "$O/$tag.json" ${3:+"$3"} >> "$L" 2>&1 || { echo "KLD $tag FAILED" >> "$L"; exit 1; }
    podman stop -t 60 g4r-ab >/dev/null 2>&1; wait $SP 2>/dev/null; froze "$tag"; return
  fi
  python3 -I "$here/tools/profile/power.py" 3600 > "$O/power-$tag.txt" 2>&1 & PW=$!
  [ "$DEPTHS" = none ] || python3 "$AB/decode.py" "$tag" $DEPTHS > "$O/ctx-$tag.txt" 2>&1 || { echo "CTX $tag FAILED" >> "$L"; tail -3 "$O/ctx-$tag.txt" >> "$L"; exit 1; }
  if [ -n "${SUITE:-}" ]; then python3 "$AB/suite.py" "$tag" "$SUITE" > "$O/suite-$tag.txt" 2>&1 || { echo "SUITE $tag FAILED" >> "$L"; tail -3 "$O/suite-$tag.txt" >> "$L"; exit 1; }
    # FRESH=1: the same texts once more in the same boot, their n-gram pages now in RAM
    [ -z "${FRESH:-}" ] || python3 "$AB/suite.py" "$tag" "$SUITE" > "$O/again-$tag.txt" 2>&1 || { echo "SUITE AGAIN $tag FAILED" >> "$L"; exit 1; }; fi
  if [ "$TWO" = 1 ]; then
    python3 "$AB/decode.py" "$tag" --two 1000 > "$O/ctx2-$tag.txt" 2>&1 || { echo "CTX2 $tag FAILED" >> "$L"; tail -3 "$O/ctx2-$tag.txt" >> "$L"; exit 1; }
  fi
  kill $PW 2>/dev/null; wait $PW 2>/dev/null; echo "power $tag: $(tail -1 "$O/power-$tag.txt")" >> "$L"
  [ "$DEPTHS" = none ] || cat "$O/ctx-$tag.txt" >> "$L"; [ "$TWO" = 1 ] && cat "$O/ctx2-$tag.txt" >> "$L"
  podman stop -t 60 g4r-ab >/dev/null 2>&1; wait $SP 2>/dev/null; froze "$tag"
}
froze() { # the card stood still for 5 s or more: scores hold, times don't
  local n; n=$(grep -c 'has seen no queue advance' "$O/serve-$1.log"); [ "$n" = 0 ] || echo "FROZE $n time(s) $1: its times don't count" >> "$L"; }
# Gate (22 Dec): the card's VRAM rate before and after; a capped card times nothing (tests/vram_bw.sh).
"$here/tests/vram_bw.sh" >> "$L" 2>&1 || { echo "VRAM GATE FAILED: not starting" | tee -a "$L"; exit 1; }
echo "== $(date +%H:%M:%S) $STEP start: arms ${names[*]}, cycles $CYCLES, depths $DEPTHS, two-request $TWO; level $(cat /sys/class/drm/card*/device/power_dpm_force_performance_level | head -1)" >> "$L"
for a in "${names[@]}"; do run w-$a $a; done
for i in $(seq $CYCLES); do
  echo "== $(date +%H:%M:%S) cycle $i" >> "$L"
  order=("${names[@]}"); [ $((i % 2)) = 1 ] || order=($(printf '%s\n' "${names[@]}" | tac))   # there and back, so drift hits every arm alike
  for a in "${order[@]}"; do run $a-$i $a; done
done
for a in ${NEEDLE:-}; do
  [ -n "${REL[$a]:-}" ] || { echo "NEEDLE arm $a not in $ARMS" >> "$L"; exit 1; }
  boot n-$a $a
  timeout 2400 python3 "$AB/needle.py" 246000 777 > "$O/needle-$a.txt" 2>&1 || echo "NEEDLE $a rc=$?" >> "$L"
  grep -E 'exact=|doc seed' "$O/needle-$a.txt" >> "$L" || { echo "NO NEEDLE LINE $a" >> "$L"; tail -3 "$O/needle-$a.txt" >> "$L"; }
  podman stop -t 60 g4r-ab >/dev/null 2>&1; wait $SP 2>/dev/null
done
echo "== $(date +%H:%M:%S) $STEP done; level $(cat /sys/class/drm/card*/device/power_dpm_force_performance_level | head -1)" >> "$L"
"$here/tests/vram_bw.sh" >> "$L" 2>&1 || echo "VRAM GATE FAILED AFTER THE RUN: the clocks changed during it; its times are void" | tee -a "$L"
[ -n "${KLD_SRC:-}" ] || python3 -I "$AB/summary.py" "$O" | tee -a "$L" "$O/summary.txt"
