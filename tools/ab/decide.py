"""decide.py speed DIR PAIRS [--floor 2]     paired speed of a run of tools/ab/ab.sh with SUITE set
decide.py origin REF w-exact.json w-*.json      every arm's distance from the original (tests/kld_forced.py), which is zero; the pack run exactly is one of them
decide.py ladder REF NAME=DIR NAME=DIR ...      packs from the best to the lowest, each DIR a run scored as for `origin`: the gap to the next level
                                                down, and what the kernels add as a share of it
decide.py text PACK_KL w-exact.json w-*.json   forced text (tests/enough.py cipher), each arm against the harmless arms

PAIRS: arm:control,arm:control. Every line: the difference, its 95 % range, the smallest difference this run could see (80 % power), and the
chance of such a difference with none there, corrected for every comparison in the report (Holm). Ranges and chances treat prompts, or stretches
of 500 tokens, as the independent things: cycles on one prompt are averaged first.

Verdicts. Speed: `faster` or `slower` when the corrected chance is under 5 %, else `can't tell`; an option that rounds must also save the floor
(docs/KL.md: 2 % of a step). Text: no limit is on record, so none is applied. The report gives the smallest limit an arm would pass, the top of its
range (one-sided 97.5 %), also as a share of PACK_KL, the pack's own distance from its original."""
import collections, glob, json, math, os, random, statistics as st, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))

def look(x, reps=4000):                                          # mean, 95 % range, smallest visible difference, two-sided chance (sign flips)
    r = random.Random(1); n = len(x); m = sum(x) / n; se = st.stdev(x) / math.sqrt(n)
    b = sorted(sum(r.choices(x, k=n)) / n for _ in range(reps))
    p = (1 + sum(abs(sum(v if r.random() < .5 else -v for v in x) / n) >= abs(m) - 1e-15 for _ in range(reps))) / (reps + 1)
    return m, b[int(.025 * reps)], b[int(.975 * reps)], 2.8 * se, p

def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); out = [0] * len(ps); top = 0
    for k, i in enumerate(order): top = max(top, min(1, (len(ps) - k) * ps[i])); out[i] = top
    return out

def speed(d, pairs, floor):
    rows = [json.loads(l) for f in glob.glob(os.path.join(d, "suite-*.txt")) if not os.path.basename(f).startswith("suite-w-") for l in open(f) if l.startswith("{")]
    arm = lambda r: r["tag"].rsplit("-", 1)[0]
    at = {(arm(r), tuple(r["prompt"]), r["cycle"]): r for r in rows}; tests = []
    for a, c in pairs:
        for n in (1, 2):
            for what in ("tok_s", "ms_step"):
                by = collections.defaultdict(list)
                for (x, p, cyc), r in at.items():
                    if x == a and len(p) == n and (c, p, cyc) in at: by[p].append(math.log(r[what] / at[c, p, cyc][what]))
                if len(by) > 2: tests.append((a, c, n, what, look([sum(v) / len(v) for v in by.values()]), len(by), sum(map(len, by.values()))))
    adj = holm([t[4][4] for t in tests]); pc = lambda v: 100 * (math.exp(v) - 1)
    print(f"{len(tests)} comparisons in one family\narm          against     requests  measure   change     95 % range          could see   corrected p   verdict")
    for (a, c, n, what, (m, lo, hi, see, _), prompts, pn), p in zip(tests, adj):
        good = m > 0 if what == "tok_s" else m < 0
        v = "can't tell" if p >= .05 else ("faster" if good else "slower")
        if v == "faster" and abs(pc(m)) < floor: v += f", under {floor} %"
        print(f"{a:12s} {c:12s} {n}        {what:8s} {pc(m):+6.2f} %  {pc(lo):+6.2f} to {pc(hi):+6.2f} %   {pc(see):5.2f} %     {p:.4f}        {v}   ({prompts} prompts, {pn} pairs)")
    print("\ntokens a second, medians, and drafts taken by place (sampled text)")
    for a in dict.fromkeys(x for p in pairs for x in p[::-1]):
        for n in (1, 2):
            rs = [r for r in rows if arm(r) == a and r["requests"] == n]
            if not rs: continue
            line = f"{a:12s} {n} request{'s' * (n > 1)}: {st.median(r['tok_s'] for r in rs):6.1f} tok/s, {sum(r['tokens'] for r in rs) / sum(r['steps'] for r in rs):.2f} tokens a step  "
            for k in ("all", "code", "tools", "agent", "prose"):
                z = collections.Counter()
                for r in rs:
                    if k in ("all", r["kind"]) and (n == 1 or k == "all"): z.update(r["places"])
                got = [f"{z[f'a{i}'] / z[f'r{i}']:.2f}" for i in range(4) if z.get(f"r{i}")]
                if got: line += f"{k} {'/'.join(got)}  "
            print(line)

def text(pack, names):
    from kld_decode import kl
    arms = {os.path.basename(f)[:-5].removeprefix("w-"): json.load(open(f)) for f in names}; ref = arms.pop("exact")
    L = len(ref["tokens"]) // ref["parts"]; tops = [dict(map(tuple, t)) for t in ref["top"]]; k, w = {}, {}
    for a, d in arms.items():
        assert d["tokens"] == ref["tokens"], a
        x = [kl([y for y in t if y[0] in r], r) for t, r in zip(d["top"], tops)]
        for p in range(ref["parts"]): x[p * L] = 0.0             # the prompt kernels' step
        k[a], w[a] = x, [u - v for u, v in zip(ref["lp"], d["lp"])]
    free = [a for a in arms if a.startswith("harmless")]; rest = [a for a in arms if a not in free]
    cut = lambda x: [sum(x[i:i + 500]) / len(x[i:i + 500]) for i in range(0, len(x), 500)]
    base = [sum(v) / len(free) for v in zip(*(k[a] for a in free))]; bw = [sum(v) / len(free) for v in zip(*(w[a] for a in free))]
    tests = [(a, "KL", look(cut([u - v for u, v in zip(k[a], base)]))) for a in rest] + [(a, "perplexity", look(cut([u - v for u, v in zip(w[a], bw)]))) for a in rest]
    adj = holm([t[2][4] for t in tests]); print(f"{len(ref['tokens'])} steps in {ref['parts']} places; against the mean of {', '.join(free)}; {len(tests)} comparisons in one family")
    for (a, what, (m, lo, hi, see, _)), p in zip(tests, adj):
        if what == "KL": print(f"{a:12s} KL {m:+.5f}  ({lo:+.5f} to {hi:+.5f})  could see {see:.5f}  corrected p {p:.4f}  passes any limit from {max(hi, 0):.5f}, {100 * max(hi, 0) / pack:.2f} % of the pack's own {pack}")
        else: print(f"{a:12s} perplexity {100 * m:+.3f} %  ({100 * lo:+.3f} to {100 * hi:+.3f})  could see {100 * see:.3f}  corrected p {p:.4f}  passes any limit from {100 * max(hi, 0):.3f} %")
    print("does it build up? the difference by quarter of a place, and last minus first quarter")
    for a in rest:
        dif = [u - v for u, v in zip(k[a], base)]; q = [[dif[p * L + i * L // 4:p * L + (i + 1) * L // 4] for p in range(ref["parts"])] for i in range(4)]
        g = [v for x, y in zip(q[0], q[3]) for v in (n - o for o, n in zip(cut(x), cut(y)))]; m, lo, hi, see, p = look(g)
        print(f"{a:12s} {' '.join(f'{sum(map(sum, z)) / sum(map(len, z)):+.5f}' for z in q)}   last - first {m:+.5f} ({lo:+.5f} to {hi:+.5f}), could see {see:.5f}")

def origin(ref, names):
    from kld_forced import score
    arms = {os.path.basename(f)[:-5].removeprefix("w-"): json.load(open(f)) for f in names}; zero = arms.pop("exact")
    assert all(d["rows"] == zero["rows"] for d in arms.values()), "the arms scored different steps"
    S = {a: score(ref, d) for a, d in [("exact", zero)] + list(arms.items())}; n = len(zero["rows"]); start = sum(S["exact"][0]) / n
    print(f"Distance from the full-quality original (zero), {n} decode steps\narm           KL       next-token loss   same first choice")
    for a in S: print(f"{a:12s} {sum(S[a][0]) / n:.4f}   {sum(S[a][1]) / n:+.4f}           {100 * sum(S[a][2]) / n:.2f} %")
    cut = lambda x: [sum(x[i:i + 256]) / len(x[i:i + 256]) for i in range(0, n, 256)]
    tests = [(a, j, look(cut([u - v for u, v in zip(S[a][j], S["exact"][j])]))) for j in (0, 1) for a in arms]; adj = holm([t[2][4] for t in tests])
    print(f"What the kernels add: each arm's distance less that of the same pack run exactly. The harmless arms show how far a change that costs nothing moves it. {len(tests)} comparisons in one family")
    for (a, j, (m, lo, hi, see, _)), p in zip(tests, adj):
        print(f"{a:12s} {('KL', 'next-token loss')[j]:16s} {m:+.5f}  ({lo:+.5f} to {hi:+.5f})  could see {see:.5f}  corrected p {p:.4f}" + (f"  {100 * m / start:+.2f} % of the pack's own distance, at most {100 * max(hi, 0) / start:.2f} %" if not j else "") + "")

def ladder(ref, packs):
    from kld_forced import score
    D = {}
    for n, d in (x.split("=", 1) for x in packs):
        arms = {os.path.basename(f)[2:-5]: json.load(open(f)) for f in glob.glob(os.path.join(d, "w-*.json"))}; D[n] = {a: score(ref, v)[0] for a, v in arms.items()}; rows = arms["exact"]["rows"]
        assert all(v["rows"] == rows for v in arms.values()) and rows == globals().setdefault("ROWS", rows), f"{n} scored other steps"
    n = len(ROWS); cut = lambda x: [(sum(x[i:i + 256]), len(x[i:i + 256])) for i in range(0, n, 256)]; r = random.Random(1); B = len(range(0, n, 256))
    draws = [r.choices(range(B), k=B) for _ in range(4000)]; names = list(D); q = lambda v: (sorted(v)[100], sorted(v)[3899])
    def diff(a, b): z = cut([u - v for u, v in zip(a, b)]); return sum(a) / n - sum(b) / n, [sum(z[i][0] for i in x) / sum(z[i][1] for i in x) for x in draws]
    print(f"{n} decode steps against the original. Ranges are 95 %")
    for k, a in enumerate(names):
        print(f"{a}: distance with exact kernels {sum(D[a]['exact']) / n:.4f}")
        if k + 1 < len(names):
            g, gd = diff(D[names[k + 1]]["exact"], D[a]["exact"]); print(f"  gap down to {names[k + 1]}: {g:+.4f} ({q(gd)[0]:+.4f} to {q(gd)[1]:+.4f})")
        for v in sorted(D[a]):
            if v == "exact": continue
            m, md = diff(D[a][v], D[a]["exact"]); line = f"  {v:10s} adds {m:+.5f} ({q(md)[0]:+.5f} to {q(md)[1]:+.5f})"
            if k + 1 < len(names) and q(gd)[0] > 0: line += f"  {100 * m / g:+.1f} % of the gap ({100 * q([x / y for x, y in zip(md, gd)])[0]:+.1f} to {100 * q([x / y for x, y in zip(md, gd)])[1]:+.1f})"
            elif k + 1 < len(names): line += "  no share: the gap itself isn't clear of 0"
            print(line)

def card(ref, names):
    """perplexity, first choices and the worst 1 % of steps, each against the original, and what an arm changes against the exact kernels"""
    import array
    from kld_forced import score
    arms = {os.path.basename(f)[:-5].removeprefix("w-"): json.load(open(f)) for f in names}; rows = arms["exact"]["rows"]; n = len(rows); assert all(d["rows"] == rows for d in arms.values())
    order = ["exact"] + sorted(a for a in arms if a != "exact"); S = {a: score(ref, arms[a]) for a in order}; f = array.array("f"); f.frombytes(open(ref + "/rows.f32", "rb").read())
    base = math.exp(sum(f[3 * r] for r in rows) / n); first = {a: [max(t, key=lambda y: y[1])[0] for t in arms[a]["top"]] for a in order}
    blocks = [range(i, min(i + 256, n)) for i in range(0, n, 256)]; r = random.Random(1); draws = [r.choices(range(len(blocks)), k=len(blocks)) for _ in range(2000)]
    def ci(d): b = [(sum(d[i] for i in x), len(x)) for x in blocks]; v = sorted(sum(b[i][0] for i in x) / sum(b[i][1] for i in x) for x in draws); return sum(d) / n, v[50], v[1949]
    worst = lambda k: sum(sorted(k)[-(len(k) // 100):]) / (len(k) // 100)
    def tail(a):
        v = []
        for x in draws[:300]: ix = [j for i in x for j in blocks[i]]; v.append(worst([S[a][0][j] for j in ix]) - worst([S["exact"][0][j] for j in ix]))
        v.sort(); return worst(S[a][0]) - worst(S["exact"][0]), v[7], v[292]
    print(f"{n} written steps; the original's perplexity {base:.3f}. Ranges are 95 %, paired, over blocks of 256 steps")
    for a in order:
        print(f"{a:10s} perplexity {base * math.exp(sum(S[a][1]) / n):.3f}; same first choice as the original {100 * sum(S[a][2]) / n:.2f} %; worst 1 % of steps, mean KL {worst(S[a][0]):.2f}")
        if a == "exact": continue
        d, lo, hi = ci([u - v for u, v in zip(S[a][1], S["exact"][1])]); e = lambda x: 100 * (math.exp(x) - 1); t = ci([u - v for u, v in zip(S[a][2], S["exact"][2])]); w = tail(a)
        print(f"           less exact: perplexity {e(d):+.2f} % ({e(lo):+.2f} to {e(hi):+.2f}); first choice {100 * t[0]:+.2f} points ({100 * t[1]:+.2f} to {100 * t[2]:+.2f}); worst 1 % {w[0]:+.3f} ({w[1]:+.3f} to {w[2]:+.3f}); picks what exact picks {100 * sum(u == v for u, v in zip(first[a], first['exact'])) / n:.2f} %")

if __name__ == "__main__":
    a = sys.argv[1:]; floor = 2.0
    if "--floor" in a: i = a.index("--floor"); floor = float(a[i + 1]); del a[i:i + 2]
    if a[0] == "speed": speed(a[1], [tuple(x.split(":")) for x in a[2].split(",")], floor)
    elif a[0] == "origin": origin(a[1], a[2:])
    elif a[0] == "ladder": ladder(a[1], a[2:])
    elif a[0] == "card": card(a[1], a[2:])
    else: text(float(a[1]), a[2:])
