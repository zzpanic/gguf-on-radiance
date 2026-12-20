#!/bin/sh
# What changed upstream in the Radiance files we carry copies of? No GPU, no build, seconds.
#   tools/upstream_diff.sh RADIANCE_CLONE NEW_TAG          e.g. tools/upstream_diff.sh ~/source/radiance v2.11.0
#   tools/upstream_diff.sh RADIANCE_CLONE NEW_TAG FILE     the upstream patch for one of ours, to port by hand
# The clone needs the base tags and the new one: git fetch --depth 1 origin tag v2.9.0 tag v2.10.0 tag v2.11.0
# Table: our file, its base tag, lines upstream added/removed since then, and "edited" when ours differs from its base.
# After porting a file, change its base tag in the list below. Keep THIRD_PARTY.md in step.
set -eu
R=${1:?radiance clone}; NEW=${2:?new tag}; only=${3:-}
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
K=plugins/q4g_kernels Q=plugins/qwen4exp_gguf N=plugins/nemochonk_gguf L=vendor/libquant
list() {
  for f in r4d.h r4d_args.h r4d_common.h r4d_emit.h r4d_plugin.h r4d_ds41_elem.h r4d_ds41_ggml.h r4d_ds41_ggml.hip \
           r4d_ds41_ggml_layout.cpp r4d_ds41_sparse.h r4d_ds41_gg_mr_forms.h r4d_ggml_wmma.hip r4d_ds41_ggml_mr.h \
           r4d_ds41_ggml_mr.hip r4d_ds41_walk.h r4d_q8.h r4d_fwht.h; do echo "$K/$f v2.10.0 libr4d/$f"; done
  echo "$K/r4d_chain.h v2.9.0 libr4d/r4d_chain.h"
  echo "$K/q4g_layout.cpp v2.9.0 libr4d/r4d_ds41_ggml_layout.cpp"
  echo "$K/q4g_kernels.hip v2.9.0 libr4d/r4d_ds41_ggml.hip"
  echo "$K/q4g_hc.hip v2.9.0 libr4d/r4d_hc_bf16.hip"
  for f in lq_ggml_planes.h lq_ggml_port.h lq_ggml_tables.cpp; do echo "$L/$f v2.10.0 libquant/$f"; done
  echo "$L/lq_ggml_planes.cpp v2.9.0 libquant/lq_ggml_planes.cpp"
  for f in rad_qsa.h rad_block_ple.h rad_block_mtp_hc.h; do echo "$Q/$f v2.10.0 arch/qwen4exp_fp8/$f"; done
  for f in rad_block_attn_gated_q.h rad_block_gdn_q.h rad_block_moe_q.h; do echo "$Q/arch/$f v2.10.0 arch/common/$f"; done
  [ ! -d "$N" ] || for f in "$N"/rad_block_*.h "$N"/chat.h; do [ ! -f "$f" ] || echo "$f v2.11.0 arch/mistrallarge5/$(basename "$f")"; done
}
bad=0
[ -n "$only" ] || printf '%-52s %-8s %8s %8s  %s\n' "ours" base added removed ours-vs-base
list > "${TMPDIR:-/tmp}/ud.$$"; trap 'rm -f "${TMPDIR:-/tmp}/ud.$$"' EXIT
while read -r ours base up; do
  if [ -n "$only" ]; then [ "$only" != "$ours" ] || git -C "$R" diff "$base" "$NEW" -- "$up"; continue; fi
  if ! git -C "$R" cat-file -e "$base:$up" 2>/dev/null; then echo "$ours: no $up in $base"; bad=1; continue; fi
  if ! git -C "$R" cat-file -e "$NEW:$up" 2>/dev/null; then echo "$ours: $up is GONE or moved in $NEW"; bad=1; continue; fi
  n=$(git -C "$R" diff --numstat "$base" "$NEW" -- "$up" | cut -f1,2); [ -n "$n" ] || n="0	0"
  st=edited; git -C "$R" show "$base:$up" | cmp -s - "$ours" && st=same
  printf '%-52s %-8s %8s %8s  %s\n' "${ours#plugins/}" "$base" $n $st
done < "${TMPDIR:-/tmp}/ud.$$"
exit $bad
