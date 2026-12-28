"""Where a pack's time goes, writing and reading a prompt: pack_profile.py [--json OUT] NAME=KERNEL_TRACE.csv...
From traces tools/profile/trace.sh made with `-- 1000 1000 --reads=2 32000`. Each launch counts its own time only: from the later of its start and the end of the launch
before it, to its end; time with no launch running is "the card waits". Launches are sorted by kernel name into parts.
Writing: the mean step of two token rows, for each reply of 100 such steps or more, in ms. Reading: the last whole prompt of eight chunks or more, whose n-gram rows are in
RAM by then, in seconds. **Waiting for copied experts** (writing only): an expert launch whose weights are still on their way from system RAM is already running and waits, so its time grows. On the Coder,
whose experts are on the card, a kernel's launches all take about the same; a launch over 1.8 times its kernel's quick quarter is counted as one that waited, and what it took
beyond the usual one goes on this line. In a prompt the copies stay inside "experts". Tracing adds gaps to prompts, so take their waiting from a served time less the kernels' sum, not from here."""
import collections, csv, json, re, statistics as st, sys

ORDER = ["experts", "expert glue and router", "waiting for copied experts", "dense layers", "output layer", "hyper-connections", "linear attention", "attention", "n-gram layer", "draft pass", "small and other"]


def part(n):
    if n.startswith("gg_i8"): return "experts"
    if n.startswith("gg_wm"): return "experts" if re.match(r"gg_wm\w*<\d+, *\d+, *true", n) else "dense layers"
    if n.startswith("gg_gemv") and "float" in n: return "output layer"
    if re.match(r"gg_(gemv|tiled)", n): return "dense layers"
    if n.startswith("aql_copy_link"): return "waiting for copied experts"
    if re.search(r"w2a8|mtp_|moe_gemm_q|moe_down_dec|iqr_|rerank|argmax|i8_kpar|quant_act|rowtopk|propose|gate(d)?_quant", n): return "draft pass"
    if "hc_" in n: return "hyper-connections"
    if "gdn" in n or "regroup" in n: return "linear attention"
    if re.search(r"attn|qk_norm|qk_rope|qsa|rope|kv_store", n): return "attention"
    if re.search(r"ngram|ple_", n): return "n-gram layer"
    if re.search(r"router|moe_?gather|gather_|scatter_|silu_mul|act_mul", n): return "expert glue and router"
    return "small and other"


def read(path):
    names, rows = {}, []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            k = r["Kernel_Name"]
            if k not in names:
                n = re.sub(r"^(void|static)\s+", "", k.replace("(anonymous namespace)::", "").strip()); m = re.search(r"hc_up(?:_mix|_w)_kernel<(\d+)", n)
                names[k] = (part(n), int(m[1]) if m else 0, n.startswith("gg_gemv") and "float" in n, "gdn_chunk_scan" in n, n.split("(")[0])
            rows.append((int(r["End_Timestamp"]), int(r["Start_Timestamp"]), names[k]))
    rows.sort(key=lambda x: x[:2]); return rows


def own(rows, prev):
    """(own ms a part, own ms and launches a kernel, waiting ms, end, own ms of each expert launch)"""
    p, k, idle, x = collections.Counter(), collections.defaultdict(lambda: [0, 0]), 0, []
    for e, s, n in rows:
        idle += max(0, s - prev); t = max(0, e - max(prev, s)) / 1e6; p[n[0]] += t; k[n[4]][0] += t; k[n[4]][1] += 1; prev = max(prev, e)
        if n[0] == "experts": x.append((n[4], t))
    return p, k, idle / 1e6, prev, x


def profile(path):
    rows = read(path); head = [i for i, (e, s, n) in enumerate(rows) if n[2] and e - s > 400_000]; runs, prompts, cur = [], [], []
    for a, b in zip([-1] + head, head):
        seg = rows[a + 1:b + 1]; scans = sum(n[3] for _, _, n in seg)
        if scans:
            if len(cur) >= 100: runs.append(cur)
            cur = []; first = next(i for i, x in enumerate(seg) if x[2][3]); layers = max(collections.Counter(x[2][4] for x in seg if x[2][3]).values())
            start = max(0, first - 200); p, k, idle, end, _ = own(seg[start:], seg[start][1]); prompts.append((layers / 36, p, k, idle, (end - seg[start][1]) / 1e6)); continue
        m = collections.Counter(n[1] for _, _, n in seg if n[1])
        if a >= 0 and m and m.most_common(1)[0][0] == 2:
            p, k, idle, end, x = own(seg, rows[a][0]); cur.append((p, k, idle, (end - rows[a][0]) / 1e6, x))
    if len(cur) >= 100: runs.append(cur)
    out = {"write": [], "read": None}
    for r in runs:
        mid = st.median(x[3] for x in r); v = [x for x in r if abs(x[3] - mid) < mid / 4]; K = collections.defaultdict(lambda: [0, 0])      # a stall isn't a step
        late = collections.defaultdict(list)
        for x in v:
            for n, t in x[4]: late[n].append(t)
        for n, t in late.items():
            t.sort(); lim = 1.8 * t[len(t) // 4]; usual = st.median(x for x in t if x <= lim); late[n] = sum(x - usual for x in t if x > lim) / len(v)
        for x in v:
            for n, (t, c) in x[1].items(): K[n][0] += t / len(v); K[n][1] += c / len(v)
        parts = {q: sum(x[0][q] for x in v) / len(v) for q in ORDER}; w = sum(late.values()); parts["experts"] -= w; parts["waiting for copied experts"] += w
        out["write"].append({"steps": len(v), "ms": st.mean(x[3] for x in v), "waits": st.mean(x[2] for x in v), "parts": parts, "kernels": K})
    big = [x for x in prompts if x[0] >= 8]
    if big: c, p, k, idle, span = big[-1]; out["read"] = {"chunks": round(c), "s": span / 1e3, "waits": idle / 1e3, "parts": {q: p[q] / 1e3 for q in ORDER}, "kernels": {n: [t / 1e3, c] for n, (t, c) in k.items()}}
    return out


def table(title, cols, unit):
    print(f"\n{title}\n{'':26s}" + "".join(f"{n:>15s}" for n, _ in cols))
    for q in ORDER + ["the card waits", "whole"]:
        v = [c["parts"][q] if q in ORDER else c["waits"] if q == "the card waits" else c[unit] for _, c in cols]
        print(f"{q:26s}" + "".join(f"{x:8.2f} {100 * x / c[unit]:4.0f} %" for x, (_, c) in zip(v, cols)))


if __name__ == "__main__":
    a = sys.argv[1:]; save = None
    if a[:1] == ["--json"]: save, a = a[1], a[2:]
    if not a: sys.exit(__doc__)
    D = {}
    for x in a:
        n, _, p = x.partition("="); D[n] = profile(p)
        if not D[n]["write"] and not D[n]["read"]: sys.exit(f"{n}: no reply of 100 steps and no prompt of 8 chunks in the trace")
    for i in range(max(len(d["write"]) for d in D.values())):
        table(f"Writing, reply {i + 1}, ms a step", [(n, d["write"][i]) for n, d in D.items() if len(d["write"]) > i], "ms")
    r = [(n, d["read"]) for n, d in D.items() if d["read"]]
    if r: table("Reading a prompt, s", r, "s"); print("chunks" + " " * 20 + "".join(f"{c['chunks']:15d}" for _, c in r))
    if save: json.dump(D, open(save, "w"))
