#!/bin/bash
# tools/check.sh [--install]: the quick checks, before every commit. CPU only, no downloads, about ten seconds. Exit 1 if any fails.
#   --install   run it by itself at each commit in this clone (git's core.hooksPath = .githooks); undo: git config --unset core.hooksPath
# It doesn't build a kernel or touch the card: those checks are in docs/TESTS.md, and a release needs checks.toml's.
set -u; cd "$(dirname "$0")/.." || exit 1
[ "${1:-}" = --install ] && { git config core.hooksPath .githooks; echo "installed: tools/check.sh runs at each commit"; exit 0; }
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; k=0
t() { local n=$1 i=$((++k)); shift; ( if "$@" > "$T/$i.log" 2>&1; then echo "ok    $n"; else touch "$T/bad"; echo "FAIL  $n"; tail -15 "$T/$i.log" | sed 's/^/      /'; fi > "$T/$i.out" ) & }   # all at once
shells() { local r=0 f; while read -r f; do case $(head -1 "$f") in *bash*) bash -n "$f" || r=1;; *) sh -n "$f" || r=1;; esac; done < <(git ls-files '*.sh' '.githooks/*'); return $r; }
pythons() { git ls-files -z '*.py' | python3 -I -c 'import sys
bad = 0
for f in sys.stdin.read().split("\0")[:-1]:
    try: compile(open(f, encoding="utf-8").read(), f, "exec")
    except SyntaxError as e: print(e); bad = 1
sys.exit(bad)'; }
t "shell scripts parse"                shells
t "python files parse"                 pythons
t "links between pages resolve"        python3 -I tools/doc_check.py links
t "papers are in the references"        python3 -I tools/doc_check.py papers
t "nothing private in tracked files"   python3 -I tools/doc_check.py private
t "one current page a subject"         python3 -I tools/doc_check.py pages
t "the overlay image has the served switches" python3 -I tools/doc_check.py switches
t "attempts index is current"          python3 tools/attempts.py index --check
t "sources.toml matches the files"     python3 -I tools/manifest.py check
t "the list of sources parses"         python3 -I -c 'import tomllib; tomllib.load(open("mined.toml", "rb"))'
t "release gate (its own cases)"       python3 tests/checks_test.py
t "A/B tools and card queue"           python3 tests/ab_test.py
t "trace tools on a made-up trace"     python3 -I tests/profile_test.py
t "injection arithmetic (G4R_INJ)"    tests/inject_check.sh
t "injection analysis on made-up runs" python3 tests/inject_tools_test.py
t "accuracy budget by place"           python3 -I tests/tolerance_test.py
t "stock-kernel folds keep the bits"   python3 -I tests/stock_folds_check.py
t "streamed packs on a made-up repository" python3 -I tests/wstream_test.py
t "no lambda names clang would repeat" python3 -I tests/lambda_scope_check.py
wait; for i in $(seq $k); do cat "$T/$i.out"; done
[ -e "$T/bad" ] && { echo FAILED; exit 1; }; echo "all passed"
