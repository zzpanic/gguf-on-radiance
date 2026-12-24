#!/usr/bin/env python3
"""What a RAM cache of whole n-gram rows would save, from a served run's log, before any cache is built.

    python3 -I tools/profile/ngram_cache_sim.py SERVE_LOG [--mib 64,256,1024] [--row-bytes 90] [--self-test]

The log is a server's with G4R_NGRAM_LOG=2 (plugins/g4r_kernels/g4r_ngram.h): a line a gather with its cold pages and read time, and a
line with its rows, each marked with which of its two reads (codes, scales) were cold. Today a cold row costs a 4 KiB page read for each
cold part; a row cache keeps the row's own bytes (about 90: 80 of codes, 10 of scales), so the same RAM holds about 45 times as many rows.

For each cache size, rows are kept least recently used, in the order the gathers came. A gather's cold reads that the cache would have
answered are taken off, priced at the run's own cost of a cold read (its total read time over its cold reads). That is an upper bound on
the read time saved: the reads of one gather overlap, so the time saved can be less than the reads saved. It is an exact shortcut either
way (the bytes are the table's), so the only question is the speed, and it changes nothing until G4R_NGRAM_CACHE is written.
Standard library only."""
import argparse
import collections
import re
import sys

AT = re.compile(r"g4r: ngram at (\d+) rows (\d+) cold (\d+)\+(\d+) ask_ns (\d+) read_ns (\d+)")
IDS = re.compile(r"g4r: ngram ids((?: -?\d+)*)\s*$")


def parse(lines):
    """[(rows, cold_pages, read_ns, [(row, cold_bits)])], in order."""
    ats, ids = [], []
    for l in lines:
        m = AT.search(l)
        if m:
            ats.append((int(m[2]), int(m[3]) + int(m[4]), int(m[5]) + int(m[6])))
            continue
        m = IDS.search(l)
        if m:
            v = [int(x) for x in m[1].split()]
            ids.append([(x >> 2, x & 3) for x in v if x >= 0])
    if len(ats) != len(ids):
        sys.exit(f"{len(ats)} gather lines and {len(ids)} row lines: was G4R_NGRAM_LOG=2 set, and the log whole?")
    return [(a[0], a[1], a[2], r) for a, r in zip(ats, ids)]


def simulate(gathers, cap_rows):
    """Cold reads the cache answers, of all cold reads."""
    lru = collections.OrderedDict()
    saved = total = 0
    for _, _, _, rows in gathers:
        for r, bits in rows:
            n = (bits & 1) + (bits >> 1)
            total += n
            if r in lru:
                lru.move_to_end(r)
                saved += n
            else:
                lru[r] = None
                if len(lru) > cap_rows:
                    lru.popitem(last=False)
    return saved, total


def report(gathers, mibs, row_bytes):
    cold = sum(g[1] for g in gathers)
    read = sum(g[2] for g in gathers)
    marked = sum((b & 1) + (b >> 1) for g in gathers for _, b in g[3])
    per = read / cold if cold else 0.0
    n = len(gathers)
    print(f"{n} gathers, {sum(g[0] for g in gathers)} rows, {cold} cold pages ({marked} marked on rows), {read / 1e6:.3f} ms reading,"
          f" {per / 1e3:.1f} us a cold read, {read / max(1, n) / 1e3:.1f} us of reading a gather")
    print("cache MiB\trows held\tcold reads answered\tshare\tms a gather saved, at most")
    out = []
    for mib in mibs:
        cap = int(mib * 2 ** 20 // row_bytes)
        s, t = simulate(gathers, cap)
        ms = s * per / max(1, n) / 1e6
        out.append((mib, s, t, ms))
        print(f"{mib}\t{cap}\t{s} of {t}\t{s / max(1, t):.1%}\t{ms:.3f}")
    return out


def self_test():
    # Two gathers that read the same two rows: the second's cold reads are what any cache answers; a cache of one row answers half.
    log = ["g4r: ngram at 1 rows 2 cold 2+2 ask_ns 1000 read_ns 3000",
           "g4r: ngram at 2 rows 2 cold 2+2 ask_ns 1000 read_ns 3000",
           "g4r: ngram ids 3 7",          # row 0 bits 3, row 1 bits 3
           "g4r: ngram ids 3 7"]
    g = parse(log)
    assert [r for *_, r in g] == [[(0, 3), (1, 3)], [(0, 3), (1, 3)]], g
    assert simulate(g, 10) == (4, 8), simulate(g, 10)
    assert simulate(g, 1) == (0, 8), simulate(g, 1)      # LRU of one row: each row evicts the other
    out = report(g, [1], 2 ** 20)                         # one row held
    assert out[0][1] == 0
    print("ngram_cache_sim: self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?")
    ap.add_argument("--mib", default="16,64,256,1024,3072")
    ap.add_argument("--row-bytes", type=int, default=90, help="a row's codes and scales (the Coder's table: 80 + 10)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.log:
        ap.error("a serve log, or --self-test")
    with open(a.log, errors="replace") as f:
        g = parse(f)
    report(g, [float(x) for x in a.mib.split(",")], a.row_bytes)


if __name__ == "__main__":
    main()
