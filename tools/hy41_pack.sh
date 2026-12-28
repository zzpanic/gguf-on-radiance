#!/bin/bash
# tools/hy41_pack.sh GGUF ENGRAM.gguf HFDIR OUT.rad [DFLY.gguf [MMPROJ.gguf]]: the Hy4.1-flash pack, with the draft model and the image tower if their BF16 files are given.
# HFDIR holds the original model's config.json,
# tokenizer.json, tokenizer_config.json, generation_config.json and chat_template.jinja, and with images its processor_config.json. PACK_PLAN=1 stops after the plan, before anything large is written.
# The scratch folder (PACK_WORK, 3.6 GB) and OUT.rad (about 160 GB) want an SSD.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); IMAGE=docker.io/stilldeadcode/radiance:2.14.0
die() { echo "hy41: $*" >&2; exit 1; }
[ $# -ge 4 ] && [ $# -le 6 ] || die "usage: tools/hy41_pack.sh GGUF ENGRAM.gguf HFDIR OUT.rad [DFLY.gguf [MMPROJ.gguf]]"
gguf=$(realpath "$1"); eng=$(realpath "$2"); hf=$(realpath "$3"); mkdir -p "$(dirname "$4")"; out=$(realpath "$4")
[ ! -e "$out" ] || die "$out exists; move it aside first (nothing is overwritten)"
home=${G4R_CONVERT_HOME:-$here/build/cmake/radiance_home}; stub=${G4R_STUB_HOME:-$here/build/stub_home}
[ -d "$home" ] && [ -d "$stub" ] || die "run tools/build.sh first"
work=${PACK_WORK:-$here/build/pack-hy41-$(basename "$gguf" .gguf)}; mkdir -p "$work"   # one a build: the skeleton is kept and reused
if [ ! -f "$work/skel/recipe.txt" ]; then
  rm -rf "$work/skel"
  python3 -I "$here/tools/skeleton_hy41.py" "$gguf" "$hf" "$work/skel" --src-path "/m/$(basename "$gguf")" --engram-path "/e/$(basename "$eng")" ${5:+--draft "$5"} ${6:+--vision "$6"}
fi
spec=0; [ $# = 4 ] || spec=7
run() {
  podman run --rm --user 0:0 --network none --memory "${PACK_MEMORY:-8g}" --name g4r-hy41-pack -v "$home:/h:ro" -v "$stub:/s:ro" -v "$work:/w" -v "$(dirname "$gguf"):/m:ro" \
    -v "$(dirname "$eng"):/e:ro" -v "$(dirname "$out"):/o" -e RADIANCE_HOME=/h:/s:/opt/radiance/share/radiance --entrypoint "/opt/radiance/bin/$1" $IMAGE "${@:2}"
}
convert() { run rad-convert /w/skel --max-spec $spec --recipe /w/skel/recipe.txt --cpu --no-error -o "/o/$(basename "$out")" "$@"; }
echo "== plan (no writes)"
convert --plan-only --sources /w/sources.jsonl > "$work/plan.log" 2>&1 || die "the plan was refused; see $work/plan.log"
grep "would be written" "$work/plan.log" || true
[ -z "${PACK_PLAN:-}" ] || exit 0
echo "== convert (progress in $work/convert.log)"
convert > "$work/convert.log" 2>&1 || die "conversion failed; see $work/convert.log"
run rad-info -v "/o/$(basename "$out")" > "$work/pack.list"
python3 -I "$here/tools/check_pack.py" "$work/pack.list" "$out" || die "don't use $out"
echo "packed $out ($(du -h "$out" | cut -f1))"
