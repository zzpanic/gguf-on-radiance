#!/bin/bash
# tools/pack_roundtrip.sh: rebuild every tensor of the GGUF and the mmproj from a pack and compare it with the file it came from
# (tools/pack_roundtrip.py says what counts). A pack that changed any weight fails. tools/pack.sh runs it last; it also checks a
# pack made before.
#
#   tools/pack_roundtrip.sh PACK.rad MODELDIR [DONOR.rad]
#
# MODELDIR is the folder tools/pack.sh read (the GGUF's two shards and the mmproj). DONOR.rad is the MTP head's donor, which
# the head's quantised weights are compared with; a pack with a head fails without it. CPU only, no card: the C++ part
# (tools/pack_roundtrip.cpp) is built and run in the SDK image, which must exist (tools/build.sh makes it), and reads both
# files whole, about as long as the disks take to read them.
#
# Needs the plan pass's files for this pack in WORK (default build/pack): sources.jsonl and skel/, which tools/pack.sh leaves
# there. For an older pack, write them without converting: PACK_PLAN=1 tools/pack.sh MODELDIR DONOR.rad /tmp/unused.rad
# MODEL is the pack's name for rewrites.toml (default: PACK.rad less .rad); tools/pack.sh gives the name it packed under.
# Where the SDK's headers declare the encoding functions without defining them, RADIANCE_SRC (a Radiance checkout at the
# version sources.toml names) gives core/format/encoding.cpp, as for tests/run.sh.
# SUMS=FILE (lines of `sha256  tensor`, the published file's) checks the quantised tensors against those checksums instead of the GGUF's
# data, which is then not read: only its header and its unquantised tensors are. tools/wstream.py gives it, so a streamed build downloads
# nothing again to check its pack.
# Writes WORK/roundtrip/: the listings, jobs, results, build.log, report.jsonl (one JSON line a tensor, a summary last) and
# summary.txt, the lines it prints, which `tools/checks.py record roundtrip` takes as the release check's log.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=docker.io/stilldeadcode/radiance:2.14.0
SDK=localhost/radiance-sdk:2.14.0
HOMES=/b/cmake/radiance_home:/b/stub_home:/opt/radiance/share/radiance
die() { echo "pack_roundtrip: $*" >&2; exit 1; }
[ $# -ge 2 ] || die "usage: tools/pack_roundtrip.sh PACK.rad MODELDIR [DONOR.rad]"
pack=$(realpath "$1"); mdir=$(realpath "$2"); donor=""
[ $# -lt 3 ] || [ "$3" = --no-mtp ] || donor=$(realpath "$3")
[ -f "$pack" ] || die "no pack at $1"
gguf=$(ls "$mdir"/*-00001-of-00002.gguf 2>/dev/null || true)
[ -n "$gguf" ] && [ "$(wc -l <<< "$gguf")" = 1 ] || die "not one GGUF (shards 00001-of-00002) in $mdir"
mm=$mdir/mmproj-Qwen3.8-Flash-Next-BF16.gguf
work=${WORK:-$here/build/pack}
[ -f "$work/sources.jsonl" ] && [ -d "$work/skel" ] || die "no sources.jsonl and skel/ in $work: PACK_PLAN=1 tools/pack.sh writes them"
podman image exists "$SDK" || die "no $SDK image: tools/build.sh builds it"
[ -z "${SUMS:-}" ] || [ -s "$SUMS" ] || die "no checksums at $SUMS"
[ -z "${RADIANCE_SRC:-}" ] || [ -f "$RADIANCE_SRC/core/format/encoding.cpp" ] || die "RADIANCE_SRC has no core/format/encoding.cpp: give a checkout, or leave it unset"
rt=$work/roundtrip; rm -rf "$rt"; mkdir -p "$rt"

echo "== building tools/pack_roundtrip.cpp in the SDK image"
src=(); rs=()
[ -z "${RADIANCE_SRC:-}" ] || { src=(/radiance/core/format/encoding.cpp /radiance/core/util/rowpool.cpp); rs=(-v "$(realpath "$RADIANCE_SRC"):/radiance:ro"); }
podman run --rm --network none -v "$here:/p:ro" -v "$rt:/w" "${rs[@]}" "$SDK" sh -c '
  inc="-I /opt/radiance/include/radiance -I /p/vendor/libquant -I /p/plugins/ggufimport"
  [ $# -eq 0 ] || inc="$inc -I /radiance/core -I /radiance/core/format"
  g++-14 -std=c++20 -O2 -pthread $inc -o /w/pack_roundtrip /p/tools/pack_roundtrip.cpp \
      /p/vendor/libquant/lq_ggml_planes.cpp /p/vendor/libquant/lq_ggml_tables.cpp "$@"' sh "${src[@]}" > "$rt/build.log" 2>&1 \
  || die "the build failed (see $rt/build.log; if it lacks rad_enc_* definitions, set RADIANCE_SRC)"
[ -z "${RADIANCE_SRC:-}" ] || echo "RADIANCE_SRC at $(git -C "$RADIANCE_SRC" describe --tags --always 2>/dev/null || echo '?')" | tee -a "$rt/build.log"

radinfo() {  # radinfo FILE ARGS... > out
  local f=$1; shift
  podman run --rm --user 0:0 --network none --entrypoint /opt/radiance/bin/rad-info -v "$here/build:/b:ro" \
      -v "$(dirname "$f"):/r:ro" -e RADIANCE_HOME=$HOMES $IMAGE "$@" "/r/$(basename "$f")"
}
echo "== listing the pack"
radinfo "$pack" -v > "$rt/pack.list"
radinfo "$pack" --planes '*' > "$rt/pack.planes"
opt=(--mmproj "$mm" --skeleton "$work/skel")
if [ -n "$donor" ]; then
  radinfo "$donor" -v > "$rt/donor.list"
  radinfo "$donor" --planes '*' > "$rt/donor.planes"
  opt+=(--donor "$donor" --donor-list "$rt/donor.list" --donor-planes "$rt/donor.planes")
fi
python3 -I "$here/tools/pack_roundtrip.py" plan --pack "$pack" --list "$rt/pack.list" --planes "$rt/pack.planes" --gguf "$gguf" \
    --sources "$work/sources.jsonl" --jobs "$rt/jobs" --state "$rt/state.json" --model "${MODEL:-$(basename "$pack" .rad)}" \
    "${opt[@]}"
sums=(); [ -z "${SUMS:-}" ] || { cp "$SUMS" "$rt/sums"; sums=(/w/sums); }
echo "== rebuilding the GGUF's blocks from the pack${SUMS:+, each tensor against the published sha256}"
podman run --rm --network none -i -v "$rt:/w:ro" -v "$(dirname "$pack"):/r:ro" -v "$mdir:/m:ro" "$SDK" \
    /w/pack_roundtrip "/r/$(basename "$pack")" "/m/$(basename "$gguf")" "${sums[@]}" < "$rt/jobs" > "$rt/results" \
  || die "tools/pack_roundtrip stopped (see $rt/results)"
set -o pipefail
python3 -I "$here/tools/pack_roundtrip.py" report --state "$rt/state.json" --results "$rt/results" --out "$rt/report.jsonl" \
  | tee "$rt/summary.txt"
