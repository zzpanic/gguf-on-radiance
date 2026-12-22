#!/bin/bash
# tools/card.sh [-n NAME] COMMAND...: run COMMAND when it is its turn on the graphics card. One job at a time, first come first
# served, over every worktree of this repository. Waits until nothing else holds the card either, and never stops what it didn't start.
#   tools/card.sh status        what runs, what waits, and the last jobs with their exit codes
# A command that calls card.sh again (a test inside a longer job) runs at once: its parent holds the turn.
# To drop a waiting job, end its process; its ticket goes with it. Tickets and the log: .git/g4r-card/ (not committed).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
D=$(cd "$here" && cd "$(git rev-parse --git-common-dir)" && pwd)/g4r-card; mkdir -p "$D/queue"
live() { # tickets whose process still exists, oldest first; dead ones are removed
  local t p; for t in "$D"/queue/*; do [ -e "$t" ] || continue; read -r p _ < "$t"
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then echo "$t"; else rm -f "$t"; fi; done; }
busy() { fuser /dev/kfd 2>/dev/null | tr -s ' ' '\n' | grep -q '[0-9]'; }
if [ "${1:-}" = status ]; then
  first=1; while read -r t; do read -r p n < "$t"; [ $first = 1 ] && s=next/running || s=waiting; first=0; echo "$s: $n (process $p)"; done < <(live)
  [ $first = 1 ] && echo "no job queued here"
  busy && echo "the card is in use" || echo "the card is free"
  [ -f "$D/log.tsv" ] && { echo "last jobs (start, minutes, exit code, commit, name):"; tail -5 "$D/log.tsv"; }
  exit 0
fi
name=; [ "${1:-}" = -n ] && { name=$2; shift 2; }
[ $# -gt 0 ] || { sed -n '2,6p' "$0"; exit 2; }
[ -n "${G4R_CARD_HELD:-}" ] && exec "$@"
name=${name:-$(basename "$1")}; name=${name//[$'\n\t']/ }
me=$D/queue/$(date +%s%N)-$$; echo "$$ $name" > "$me.new"; mv "$me.new" "$me"
trap 'rm -f "$me"' EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
said=
while :; do
  if [ "$(live | head -1)" = "$me" ]; then busy || break; why="the card is in use by something else"; else why="another job is before this one"; fi
  [ "$why" = "$said" ] || { echo "card: $name waits: $why" >&2; said=$why; }
  sleep "${G4R_CARD_POLL:-5}"
done
t0=$(date +%s); start=$(date '+%F %T'); echo "card: $name starts $start" >&2
G4R_CARD_HELD=1 "$@"; rc=$?
printf '%s\t%s\t%s\t%s\t%s\n' "$start" "$(( ($(date +%s) - t0 + 30) / 60 ))" "$rc" "$(git -C "$here" rev-parse --short HEAD)" "$name" >> "$D/log.tsv"
exit $rc
