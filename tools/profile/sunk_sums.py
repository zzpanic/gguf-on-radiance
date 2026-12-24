#!/usr/bin/env python3
"""Wave sums sunk into a branch where only some lanes run (aiter #9613): sunk_sums.py DIS... CPU only.

DIS: llvm-objdump disassemblies, as tools/profile/kernel_resources.sh writes them (OUT/BUILD/coN.elf.dis). A wave sum's exchanges
(v_permlanex16_b32, and DPP row_xmask adds) need every lane; ROCm 7.1's compiler for gfx1201 was seen moving the last of them inside the
caller's `if (lane == 0)`, where they read lanes that don't run, and the sum came out wrong. r4d_wave_sum pins its result against it.
This lists every such exchange issued while exec is narrowed: after v_cmpx_* or s_and_saveexec_*, or an s_and*/s_andn2/s_and_not1 on
exec_lo, and before exec_lo is written back whole (s_or_b32 exec_lo / s_mov_b32 exec_lo). A heuristic over straight-line text: a hit is
a place to read, not a proven fault. Exit 1 on any hit."""
import re, sys

NARROW = re.compile(r"^(v_cmpx_\S+|s_and_saveexec_b(32|64)|s_and_b32 exec_lo,|s_andn2_b32 exec_lo,|s_and_not1_b32 exec_lo,)")
RESTORE = re.compile(r"^(s_or_b32 exec_lo,|s_mov_b32 exec_lo,|s_or_saveexec_b32|s_mov_b64 exec,)")
EXCH = re.compile(r"^v_permlanex16_b32|row_xmask")


def scan(path):
    hits, fn, narrowed = [], "?", None
    for n, line in enumerate(open(path, errors="replace"), 1):
        s = line.strip()
        m = re.match(r"^<(.+)>:$", s) or (not line[:1].isspace() and re.match(r"^([\w.$]+):$", s))
        if m:
            fn, narrowed = m.group(1), None
            continue
        if not s or s.startswith(";"):
            continue
        if NARROW.match(s):
            narrowed = (n, s.split()[0])
        elif RESTORE.match(s):
            narrowed = None
        elif s.startswith("s_branch") or s.startswith("s_cbranch"):
            narrowed = None                 # the text after a branch may be another path: don't carry the state over
        elif narrowed and EXCH.search(s):
            hits.append((path, n, fn, s, narrowed))
    return hits


def main(argv):
    if not argv:
        sys.exit(__doc__)
    hits = [h for p in argv for h in scan(p)]
    for p, n, fn, s, (nn, why) in hits:
        print(f"{p}:{n}: {fn}: '{s}' after {why} at line {nn}")
    print(f"{len(hits)} exchange{'s' if len(hits) != 1 else ''} in a narrowed exec, in {len(argv)} file{'s' if len(argv) != 1 else ''}")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main(sys.argv[1:])
