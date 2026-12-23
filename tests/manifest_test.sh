#!/bin/bash
# tests/manifest_test.sh: tools/manifest.py on a throwaway copy of this checkout and a two-tag stand-in source, so a change to the
# tool can't quietly stop `check` failing. CPU, git and Python only, a few seconds. Ends `manifest_test: all passed`.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
git -C "$here" ls-files -z | (cd "$here" && xargs -0 tar cf -) | (mkdir "$t/repo" && cd "$t/repo" && tar xf -)
git_q() { git -c user.email=t@t -c user.name=t "$@" >/dev/null; }
unset $(git rev-parse --local-env-vars)     # in a hook these name the real repository
cd "$t/repo" && git init -q && git add -A && git_q commit -qm base
mkdir -p "$t/up/src" && cd "$t/up" && git init -q && echo 'int a;' > src/a.h && git add -A && git_q commit -qm one && git tag r1 &&
  echo 'int b;' >> src/a.h && git_q commit -qam two && git tag r2
cd "$t/repo"
m() { python3 -I tools/manifest.py "$@"; }
fail() { echo "manifest_test: FAILED: $*"; exit 1; }
problems() { m check "$@" 2>&1 | grep -v '^manifest:' || true; }
# the tree as committed: whatever it lists now is the baseline
base=$(problems)
same() { [ "$(problems)" = "$base" ] || { problems; fail "$1"; }; }

m render >/dev/null; [ -z "$(git status --porcelain)" ] || fail "render changes a clean tree (third_party/THIRD_PARTY.md out of date)"
m source ktq "a stand-in" https://example.invalid/ktq Apache-2.0 "Copyright 2026 nobody" LICENSE >/dev/null
m import "$t/up" r1 src/a.h plugins/g4r_kernels/ktq_a.h ktq >/dev/null; git add -A
grep -q '`plugins/g4r_kernels/ktq_a.h` | a stand-in | `src/a.h` | `r1` (' third_party/THIRD_PARTY.md || fail "import wrote no row"
[ "$(problems --clone ktq="$t/up")" = "$base" ] || fail "a fresh import doesn't pass"
echo x >> plugins/g4r_kernels/ktq_a.h
problems --clone ktq="$t/up" | grep -q 'ktq_a.h: marked same, but differs' || fail "an edited same copy passes"
git checkout -q plugins/g4r_kernels/ktq_a.h
m update "$t/up" r2 plugins/g4r_kernels/ktq_a.h >/dev/null; grep -q 'int b' plugins/g4r_kernels/ktq_a.h || fail "update took no bytes"
m modified plugins/g4r_kernels/ktq_a.h >/dev/null 2>&1 && fail "modified with no change note accepted"
m modified plugins/g4r_kernels/ktq_a.h "a test edit" >/dev/null
head -1 plugins/g4r_kernels/ktq_a.h | grep -q '^// MODIFIED from a stand-in r2 src/a.h (Apache-2.0, see LICENSE)' || fail "no MODIFIED line"
grep -q 'a test edit' third_party/THIRD_PARTY.md || fail "the change note isn't on the page"
m credit plugins/g4r_kernels/ktq_a.h nosuch >/dev/null 2>&1 && fail "a credit to an unknown source accepted"
m moved plugins/g4r_kernels/ktq_a.h plugins/g4r_kernels/ktq_b.h >/dev/null 2>&1 && fail "moved before git mv accepted"
git mv plugins/g4r_kernels/ktq_a.h plugins/g4r_kernels/ktq_b.h
m moved plugins/g4r_kernels/ktq_a.h plugins/g4r_kernels/ktq_b.h >/dev/null
grep -q '`plugins/g4r_kernels/ktq_b.h` | a stand-in' third_party/THIRD_PARTY.md || fail "moved wrote no row for the new path"
same "a copy moved"
cp third_party/THIRD_PARTY.md "$t/page"; sed -i 's/a test edit/another edit/' third_party/THIRD_PARTY.md
problems | grep -q "tables don't match" || fail "a hand edit of the page passes"
cp "$t/page" third_party/THIRD_PARTY.md; same "the page restored"
sed -i 's/^name      = "a stand-in"/name = "x"/' sources.toml
problems | grep -q "tables don't match" || fail "a manifest edited by hand, page not rendered, passes"
git checkout -q sources.toml third_party/THIRD_PARTY.md 2>/dev/null || true
echo "manifest_test: all passed"
