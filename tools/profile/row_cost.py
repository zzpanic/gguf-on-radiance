"""What more token rows in a step cost, part by part: row_cost.py [--last N] KERNEL_TRACE.csv...
Every decode step of the traces (rocprofv3 --kernel-trace, chained or not) is sorted by its token rows, and each group's mean step is
printed side by side, in us: a kernel's own time (from the later of its start and the end of the kernel before it, to its end), summed by
part. A trace of two requests has steps of two rows (one request left) and of four; one of depth 0 has steps of one.
The rows a step has are read from the hyper-connection kernels' first template argument, and the step is cut at the output layer, the
longest dense kernel. --last N reads the last N kernels only. Two traces compare only if they are of one build."""
import collections, csv, re, statistics as st, sys


def part(n):
    if n.startswith("gg_i8"): return "experts"
    if n.startswith("aql_copy_link"): return "waiting for copied experts"
    if n.startswith("gg_gemv") and "float" in n: return "output layer"
    if n.startswith("gg_gemv"): return "dense layers"
    if re.search(r"w2a8|mtp_|moe_gemm_q|moe_down_dec|iqr_|rerank|argmax|i8_kpar|quant_act|rowtopk", n): return "draft pass"
    if "hc_" in n: return "hyper-connections"
    if "gdn" in n: return "linear attention"
    if re.search(r"attn|qk_norm|qsa", n): return "attention"
    if "router" in n: return "router"
    return "everything else"


def read(path, last):
    names, rows = {}, collections.deque(maxlen=last)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            k = r["Kernel_Name"]
            if k not in names:
                names[k] = re.sub(r"^(void|static)\s+", "", k.replace("(anonymous namespace)::", "").strip())
            rows.append((int(r["End_Timestamp"]), int(r["Start_Timestamp"]), names[k]))
    return sorted(rows)


def steps(rows):
    """(token rows, span, idle, own time a part) of each step."""
    head = [i for i, (e, s, n) in enumerate(rows) if n.startswith("gg_gemv") and "float" in n and e - s > 400_000]
    for a, b in zip(head, head[1:]):
        prev, idle, own, m = rows[a][0], 0, collections.Counter(), collections.Counter()
        for e, s, n in rows[a + 1:b + 1]:
            idle += max(0, s - prev)
            own[part(n)] += max(0, e - max(prev, s))
            prev = max(prev, e)
            t = re.search(r"hc_up(?:_mix|_w)_kernel<(\d+)", n)
            if t: m[int(t.group(1))] += 1
        if m:
            yield m.most_common(1)[0][0], (rows[b][0] - rows[a][0]) / 1e3, idle / 1e3, own


def main(argv):
    last = None
    if argv[:1] == ["--last"]:
        last, argv = int(argv[1]), argv[2:]
    if not argv:
        sys.exit(__doc__)
    cols = []
    for ti, path in enumerate(argv, 1):
        by = collections.defaultdict(list)
        for m, *x in steps(read(path, last)):
            by[m].append(x)
        for m, v in sorted(by.items()):
            mid = st.median(x[0] for x in v)
            v = [x for x in v if abs(x[0] - mid) < mid / 4]            # a step with a prompt chunk or a long stall isn't a decode step
            if len(v) < 10: continue
            c = collections.Counter({"the card waits": st.mean(x[1] for x in v), "step": st.mean(x[0] for x in v)})
            for _, _, own in v:
                for k, t in own.items(): c[k] += t / 1e3 / len(v)
            cols.append((ti, m, len(v), c))
    if not cols:
        sys.exit("no decode steps found")
    print(f"{'us a step':20s}" + "".join(f"{f'trace {t}':>12s}" for t, *_ in cols))
    print(f"{'token rows (steps)':20s}" + "".join(f"{f'{m} ({n})':>12s}" for _, m, n, _ in cols))
    keys = sorted({k for *_, c in cols for k in c} - {"step", "the card waits"}, key=lambda k: -max(c[k] for *_, c in cols))
    for k in keys + ["the card waits", "step"]:
        print(f"{k:20s}" + "".join(f"{c[k]:12.0f}" for *_, c in cols))


if __name__ == "__main__":
    main(sys.argv[1:])
