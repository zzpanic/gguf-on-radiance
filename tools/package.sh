#!/bin/bash
# tools/package.sh VERSION: the prebuilt release files, from a finished tools/build.sh. Writes to dist/:
#   gguf-on-radiance-VERSION-radiance-R-linux-x86_64-gfx1201.tar.gz, its .sha256, and plugin-manifest.json
# The plugin sources must be committed, and the build made from the same ones (tools/source_id.sh), so the manifest's
# commit holds the source of the binaries. Commits since then that touch only docs, configs or tests need no new build.
# BUILT=DIR packages a build kept outside build/ (the same layout: DIR/release, DIR/cmake, DIR/stub_home).
# It refuses a build on which a required release check (checks.toml) is missing, failed or from another build
# (tools/checks.py gate), and warns on the others, such as a missing KL score. The gate's record goes in as CHECKS.json.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd); cd "$here"
ver=${1:?usage: tools/package.sh vX.Y.Z}
mf() { python3 -I tools/manifest.py get "$1"; }
rad=$(mf radiance.version); radcommit=$(mf radiance.commit); abi=$(mf radiance.abi)   # sources.toml
commit=$(git rev-parse HEAD)
b=${BUILT:-build}
[ -z "$(git status --porcelain)" ] || { echo "package: uncommitted changes" >&2; exit 1; }
[ "$(cat "$b/release/SOURCES")" = "$(tools/source_id.sh)" ] || { echo "package: $b/release was built from other plugin sources; run tools/build.sh" >&2; exit 1; }
[ -f "docs/releases/$ver.md" ] || { echo "package: no docs/releases/$ver.md" >&2; exit 1; }
if grep -n '@@' "docs/releases/$ver.md" CHANGELOG.md README.md docs/RESULTS.md >&2; then echo "package: @@ marks a figure still to fill in" >&2; exit 1; fi
# The release checks (checks.toml): each must have passed on this very build (its fingerprint), or nothing is packaged.
python3 -I tools/checks.py gate "$b" --notes "docs/releases/$ver.md" || exit 1
name=gguf-on-radiance-$ver-radiance-$rad-linux-x86_64-gfx1201
rm -rf dist; t=dist/$name; mkdir -p "$t/convert/build/cmake" "$t/serve"
cp -r "$b/release/radiance_home" "$t/"
cp -r "$b/cmake/radiance_home" "$t/convert/build/cmake/"
find "$t" -name "nemochonk_gguf*" -delete          # unfinished and unsupported: built, not shipped
cp -r "$b/stub_home" "$t/convert/build/"
cp serve/coder-default.yaml serve/flash-next-iq3s.yaml serve/flash-next-q2_0.yaml serve/flash-next-iq2_xs.yaml serve/flash-next-iq3_xxs.yaml serve/hy41-flash-*.yaml serve/coder-default.env "$t/serve/"
cp -r LICENSES "$t/"
cp LICENSE NOTICE "$t/"; cp -r third_party "$t/"
cp "docs/releases/$ver.md" "$t/RELEASE-NOTES.md"
cp "$b/checks/GATE.json" "$t/CHECKS.json"
python3 -I - "$t" "$ver" "$commit" "$rad" "$radcommit" "$abi" <<'PY'
import hashlib, json, os, sys
t, ver, commit, rad, radcommit, abi = sys.argv[1:]
def plugins(home):
    return [dict(file=os.path.relpath(os.path.join(d, f), t), type=os.path.basename(d),
                 sha256=hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest())
            for d, _, fs in sorted(os.walk(os.path.join(t, home))) for f in sorted(fs) if f.endswith(".so")]
m = dict(name="gguf-on-radiance", version=ver, commit=commit, os="linux", arch="x86_64", gpu_targets=["gfx1201"],
         radiance=dict(version=rad, commit=radcommit, plugin_abi=int(abi), image="docker.io/stilldeadcode/radiance:" + rad),
         plugins=plugins("radiance_home"), conversion_only=plugins("convert"))
json.dump(m, open(os.path.join(t, "plugin-manifest.json"), "w"), indent=2)
PY
cp "$t/plugin-manifest.json" dist/
tar -C dist --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$(git log -1 --format=%ct)" -cf - "$name" | gzip -9n > "dist/$name.tar.gz"
(cd dist && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
ls -l dist; cat "dist/$name.tar.gz.sha256"
