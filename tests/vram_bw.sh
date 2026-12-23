#!/bin/sh
# tests/vram_bw.sh [MIN_GBS]: the card's VRAM read rate (tests/vram_bw.cpp) and its clocks, as a gate before any served
# timing. Exits 1 below MIN_GBS (default 600; the R9700 measures ~639 of 640 GB/s). 22 Dec: writing `manual` back after
# `profile_standard` left the data-fabric clock at its lowest for a day, VRAM reads at 159 GB/s, and every served time
# taken then at a quarter of the card. Restore with `auto` (or let LACT re-apply its settings), never a bare `manual`.
# One job on the card at a time: it uses the card for about ten seconds.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); min=${1:-600}; mkdir -p "$here/build/so"
d=$(ls -d /sys/class/drm/card*/device | while read -r x; do [ -f "$x/pp_dpm_fclk" ] && echo "$x"; done | head -1)
gbs=$(podman run --rm --network none --device /dev/kfd --device /dev/dri --group-add keep-groups -v "$here:/p" \
  localhost/radiance-sdk:2.12.0 sh -ec 'hipcc --offload-arch=gfx1201 -O3 -w /p/tests/vram_bw.cpp -o /p/build/so/vram_bw && /p/build/so/vram_bw')
lvl=$(cat "$d/power_dpm_force_performance_level" 2>/dev/null || echo ?)
prof=$(grep '\*' "$d/pp_power_profile_mode" 2>/dev/null | awk '{print $2}' | tr -d '*:' || echo ?)
od=$(sed -n '/OD_VDDGFX_OFFSET/{n;p}' "$d/pp_od_clk_voltage" 2>/dev/null || echo ?)
if awk -v g="$gbs" -v m="$min" 'BEGIN{exit !(g+0 >= m+0)}'; then
  echo "vram_bw: PASS $gbs GB/s (min $min); level $lvl, profile $prof, voltage offset $od"
else
  echo "vram_bw: FAILED $gbs GB/s, under $min; level $lvl, profile $prof, voltage offset $od. Restore the clocks before timing anything (tests/vram_bw.sh header)" >&2
  exit 1
fi
