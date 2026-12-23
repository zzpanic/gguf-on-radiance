"""What the n-gram wait of a decode step is made of, from a kernel trace (rocprofv3 --kernel-trace):
   python3 -I ngram_wait.py KERNEL_TRACE.csv [SERVE_LOG]
A step hashes its row ids on the card first (ngram_ids), the CPU gathers the rows of the table, and the card copies them over (copy2d16)
and goes on. In between it runs the layers in front, so only what outlasts them is a wait. Each reply is a line: decode steps with less
than 0.3 s between them are one reply. The same prompt twice in one boot shows the drive's share: the second time its rows are in RAM.
With the log of a server that had G4R_NGRAM_LOG=1 the time from the ids to the copy is split: arrival (ids written to the gather's
start), asking for the pages, reading (page faults and decoding), upload (the gather's end to the copy's start).
Reads the CSV as it goes; no GPU."""
import csv, re, statistics as st, sys


def quant(v, f):
    v = sorted(v)
    return v[int(f * (len(v) - 1))]


def steps(path):
    """(ids end, copy start, end of the last kernel before the copy) a step, ns, in order."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            n = r["Kernel_Name"]
            rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), "i" if "ngram_ids" in n else "c" if "copy2d16" in n else ""))
    rows.sort(key=lambda r: r[1])
    out, ids, last = [], None, 0
    for s, e, k in rows:
        if k == "i":
            ids = e
        elif k == "c" and ids is not None:
            out.append((ids, s, last))
            ids = None
        last = max(last, e)
    return out


def replies(st_):
    """Runs of decode steps: neighbours closer than 0.3 s, ten or more. A prompt's chunks are further apart or few."""
    runs = [[]]
    for x in st_:
        if runs[-1] and x[0] - runs[-1][-1][0] > 300_000_000:
            runs.append([])
        runs[-1].append(x)
    return [r[1:] for r in runs if len(r) >= 10]        # a reply's first step comes with its prompt


def gathers(path):
    pat = re.compile(r"g4r: ngram at (\d+) rows (\d+) cold (\d+)\+(\d+) ask_ns (\d+) read_ns (\d+)")
    with open(path, errors="replace") as f:
        return [tuple(map(int, m.groups())) for m in map(pat.search, f) if m]


def main(argv):
    if not argv:
        sys.exit(__doc__)
    runs = replies(steps(argv[0]))
    if not runs:
        sys.exit("no decode steps with an n-gram gather in this trace")
    log = sorted(gathers(argv[1])) if len(argv) > 1 else []
    if len(argv) > 1 and not log:
        sys.exit("no `g4r: ngram at` line in the log: was G4R_NGRAM_LOG=1 set?")
    print("us a step        steps  ids to copy: median    p10    p90   card waits: mean  median  steps without a wait")
    for k, r in enumerate(runs, 1):
        span = [(c - i) / 1e3 for i, c, _ in r]
        wait = [max(0, c - p) / 1e3 for _, c, p in r]
        print(f"reply {k:<10d} {len(r):5d}  {st.median(span):19.0f} {quant(span, .1):6.0f} {quant(span, .9):6.0f}  "
              f"{st.mean(wait):16.0f} {st.median(wait):7.0f}  {100 * sum(w < 100 for w in wait) / len(wait):4.0f} %")
    if not log:
        return
    print("\nsplit, mean us   arrival    ask   read  upload   pages not in RAM: codes  scales   steps joined")
    for k, r in enumerate(runs, 1):
        got, j = [], 0
        for i, c, _ in r:
            while j < len(log) and log[j][0] < i:
                j += 1
            if j < len(log) and log[j][0] + log[j][4] + log[j][5] <= c:
                t, _, kc, ks, ask, read = log[j]
                got.append(((t - i) / 1e3, ask / 1e3, read / 1e3, (c - t - ask - read) / 1e3, kc, ks))
        if not got:
            print(f"reply {k}: no gather falls between a step's ids and its copy: another boot's log?")
            continue
        a = [st.mean(x) for x in zip(*got)]
        print(f"reply {k:<10d} {a[0]:7.0f} {a[1]:6.0f} {a[2]:6.0f} {a[3]:7.0f}   {a[4]:23.1f} {a[5]:7.1f}   {len(got)} of {len(r)}")


if __name__ == "__main__":
    main(sys.argv[1:])
