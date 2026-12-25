#!/usr/bin/env python3
"""settings_check.py PLUGIN.so: every G4R_ setting the kernel sources read is named in the built plugin. No GPU needed.
A name that is missing means the compiler dropped the code that reads it, so the switch does nothing (25 December 2026: two startup
lambdas were merged and G4R_CR never came on). Settings read only under a build flag are skipped with --without NAME."""
import glob, os, re, sys
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); so = open(sys.argv[1], "rb").read(); skip = set(sys.argv[3:]) if sys.argv[2:3] == ["--without"] else set()
names = set()
for f in glob.glob(here + "/plugins/g4r_kernels/*") + glob.glob(here + "/plugins/*.h"):
    if f.endswith((".hip", ".h", ".inc", ".cpp")): names |= set(re.findall(r'"(G4R_[A-Z0-9_]+)"', re.sub(r"/\*.*?\*/|//[^\n]*", "", open(f, encoding="utf-8").read(), flags=re.S)))
gone = sorted(n for n in names - skip if n.encode() + b"\0" not in so)
print(f"settings_check: {len(names)} settings, " + (f"NOT IN THE BUILD: {', '.join(gone)}" if gone else "all in the build")); sys.exit(bool(gone))
