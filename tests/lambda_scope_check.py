#!/usr/bin/env python3
"""lambda_scope_check.py: no file of the plugins has lambdas in variable initializers in two blocks of its anonymous namespace. CPU, no compiler.

clang (18, and the SDK's) numbers such lambdas afresh in each `namespace {` block but mangles every block as the same namespace, so the first
lambda of a reopened block gets the very name of the first lambda of the block before; the module keeps one body and calls it for both. On
25 December 2026 that made G4R_GV_W16's startup code read in place of G4R_CR's, and G4R_CR did nothing (tests/settings_check.py saw it in the
built plugin). Lambdas inside functions are named after their function and are safe; so are named functions. Fix a failure by turning the
later block's lambda into a named function."""
import glob, os, re, sys
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
open_re, close_re = re.compile(r"^namespace\s*\{"), re.compile(r"^\}\s*(//|/\*)\s*namespace")
lam_re = re.compile(r"^[A-Za-z_][\w:<>,\s\*&]*\s[\w]+\s*=\s*\[[^\]]*\]\s*(\([^)]*\))?\s*(->\s*[\w:]+\s*)?\{")
bad = 0
for f in sorted(glob.glob(root + "/plugins/**/*", recursive=True)):
    if not f.endswith((".hip", ".cpp", ".h", ".inc")):
        continue
    block, inside, where = 0, False, {}
    for n, line in enumerate(open(f, encoding="utf-8", errors="replace"), 1):
        if open_re.match(line):
            block, inside = block + 1, True
        elif inside and close_re.match(line):
            inside = False
        elif inside and lam_re.match(line):
            where.setdefault(block, []).append(n)
    if len(where) > 1:
        bad = 1
        print(f"{os.path.relpath(f, root)}: lambda initializers in {len(where)} anonymous-namespace blocks (lines "
              + "; ".join(",".join(map(str, v)) for v in where.values()) + "): clang gives them the same names")
print("lambda_scope_check: " + ("FAILED" if bad else "no lambda initializers in a reopened anonymous namespace"))
sys.exit(bad)
