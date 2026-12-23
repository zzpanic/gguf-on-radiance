#!/bin/bash
# tools/nemochonk_pack.sh RELEASE_DIR GGUF OUT.rad: the NemoChonk-Nano pack. The trunk's routed experts are the GGUF's own blocks; the
# rest is Mistral's release through Radiance's int8 recipe (vendor/nemochonk), quantised here on the CPU. RELEASE_DIR is what
# `tools/nemochonk.py fetch` made. PACK_PLAN=1 stops after the plan, which needs no tensor data.
set -eu
. "$(dirname "$0")/../tools/g4r_env.sh"     # old Q4G_* settings still count
here=$(cd "$(dirname "$0")/.." && pwd); IMAGE=docker.io/stilldeadcode/radiance:2.12.0
die() { echo "nemochonk: $*" >&2; exit 1; }
[ $# = 3 ] || die "usage: tools/nemochonk_pack.sh RELEASE_DIR GGUF OUT.rad"
rel=$(realpath "$1"); gguf=$(realpath "$2"); mkdir -p "$(dirname "$3")"; out=$(realpath "$3"); vendor=$here/vendor/nemochonk
[ -f "$rel/params.json" ] && [ -f "$gguf" ] || die "no release in $rel, or no $gguf"
[ ! -e "$out" ] || die "$out exists; move it aside first (nothing is overwritten)"
home=${G4R_CONVERT_HOME:-$here/build/cmake/radiance_home}; stub=${G4R_STUB_HOME:-$here/build/stub_home}
[ -d "$home" ] && [ -d "$stub" ] || die "run tools/build.sh first"
work=${PACK_WORK:-$here/build/pack-nemochonk}; mkdir -p "$work/tok"
python3 -I "$vendor/tekken_to_hf.py" --chat-template "$vendor/mistrallarge5.jinja" "$rel/tekken.json" "$work/tok"
python3 -I "$here/tools/nemochonk.py" recipe "$rel" "$vendor/nemochonk-nano-iq8r-head.recipe" "/g/$(basename "$gguf")" > "$work/recipe.txt"
convert() {
  podman run --rm --network none --memory "${PACK_MEMORY:-8g}" --name g4r-nemo-pack --entrypoint /opt/radiance/bin/rad-convert \
    -v "$home:/h:ro" -v "$stub:/s:ro" -v "$vendor:/v:ro" -v "$work:/w" -v "$rel:/r:ro" -v "$(dirname "$gguf"):/g:ro" -v "$(dirname "$out"):/o" \
    -e RADIANCE_HOME=/h:/s:/opt/radiance/share/radiance $IMAGE /r --recipe /w/recipe.txt --cpu \
    --tokenizer /w/tok/tokenizer.json --chat-template /v/mistrallarge5.jinja \
    --set quantization_config.quant_method=w8a8 --set quantization_config.fmt=fwht128_gguf -o "/o/$(basename "$out")" "$@"
}
echo "== plan (no writes)"
convert --no-error --plan-only > "$work/plan.log" 2>&1 || die "the plan was refused; see $work/plan.log"
grep "would be written" "$work/plan.log"
[ -z "${PACK_PLAN:-}" ] || exit 0
echo "== convert (progress in $work/convert.log)"
convert --no-error > "$work/convert.log" 2>&1 || die "conversion failed; see $work/convert.log"
podman run --rm --network none --entrypoint /opt/radiance/bin/rad-info -v "$home:/h:ro" -v "$stub:/s:ro" -v "$(dirname "$out"):/o:ro" \
  -e RADIANCE_HOME=/h:/s:/opt/radiance/share/radiance $IMAGE -v "/o/$(basename "$out")" > "$work/pack.list"
python3 -I "$here/tools/check_pack.py" "$work/pack.list" "$out" || die "don't use $out"
echo "packed $out ($(du -h "$out" | cut -f1))"
