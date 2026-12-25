"""lcb_report.py ZERO.score.json[,PASS2...] FINAL.score.json[,...]     every statistic of the two arms; reads FILE.json.jsonl beside each score.
Ranges are 95 %. One pass: Wilson. A mean over passes, a difference or a mean length: 10,000 bootstrap draws of whole problems, so passes on one
problem are never counted as independent. The splits are looked at after the fact and small: read their ranges, not their points."""
import json, math, os, random, statistics as st, sys
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d; return 100 * (c - h), 100 * (c + h)
def boot(x, n=10000):
    if len(set(x)) < 2:                                          # all alike: a bootstrap would claim certainty
        if x[0] in (0, 1): lo, hi = wilson(x[0] * len(x), len(x)); return (lo / 100, hi / 100) if ZERO is False else (-3 / len(x), 3 / len(x))
        return x[0], x[0]
    r = random.Random(1); b = sorted(sum(r.choices(x, k=len(x))) / len(x) for _ in range(n)); return b[int(.025 * n)], b[int(.975 * n)]
ZERO = False                                                     # set while x is a difference: no change seen in n problems allows about 3 / n either way
def diff(x):
    global ZERO; ZERO = True; r = boot(x); ZERO = False; return r
def mcnemar(x, y): n = x + y; return min(1, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
files = [a.split(",") for a in sys.argv[1:3]]; arms = [[json.load(open(f)) for f in a] for a in files]; ids = sorted(arms[0][0]); N = len(ids); P = len(arms[0])
assert all(sorted(s) == ids for a in arms for s in a) and len(arms[1]) == P, "the arms or passes scored different problems"
ans = [[{(r := json.loads(l))["id"]: r for l in open(f.replace(".score.json", ".json.jsonl"))} for f in a] for a in files]; NAME = ("zero-loss", "final build")
lo, hi = wilson(153, 175); print(f"{N} problems, {P} pass(es) an arm\nISTA's card: 87.43 % ({lo:.1f} to {hi:.1f}), 153 of 175\n\nSolved, pass@1")
for a, n in zip(arms, NAME):
    for i, s in enumerate(a, 1): k = sum(v["solved"] for v in s.values()); lo, hi = wilson(k, N); print(f"  {n:11s} pass {i}: {k} of {N}, {100 * k / N:.2f} % ({lo:.1f} to {hi:.1f})")
rate = [[sum(s[i]["solved"] for s in a) / P for i in ids] for a in arms]
if P > 1:
    for a, n, r in zip(arms, NAME, rate):
        k = [100 * sum(v["solved"] for v in s.values()) / N for s in a]; lo, hi = boot(r); some = sum(0 < x < 1 for x in r)
        print(f"  {n:11s} mean {100 * sum(r) / N:.2f} % ({100 * lo:.1f} to {100 * hi:.1f}); passes spread {min(k):.2f} to {max(k):.2f}, standard deviation {st.stdev(k):.2f} points; {some} problems solved in some passes only")
print("\nFinal build less zero-loss, the same problems"); d = [y - x for x, y in zip(*rate)]; lo, hi = diff(d); se = st.stdev(d) / math.sqrt(N)
print(f"  {100 * sum(d) / N:+.2f} points ({100 * lo:+.2f} to {100 * hi:+.2f}); could see {280 * se:.1f} points or more (80 % power)")
for i in range(P):
    x, y = ([q for q in ids if arms[p][i][q]["solved"] and not arms[1 - p][i][q]["solved"]] for p in (0, 1))
    print(f"  pass {i + 1}: the arms disagree on {len(x) + len(y)}: only zero-loss solved {len(x)}, only the final build {len(y)}; McNemar's exact p {mcnemar(len(x), len(y)):.3f}")
    if x or y: print(f"    zero-loss only: {' '.join(x) or 'none'}\n    final only: {' '.join(y) or 'none'}")
if P > 1:
    for a, n in zip(arms, NAME): z = [sum(a[i][q]["solved"] != a[j][q]["solved"] for q in ids) for i in range(P) for j in range(i)]; print(f"  for scale, two passes of {n} alone disagree on {min(z)} to {max(z)}")
for key, order in (("difficulty", ("easy", "medium", "hard")), ("month", sorted({v["month"] for v in arms[0][0].values()}))):
    print(f"\nBy {key} (mean over passes)\n  {'':8s} problems  zero-loss               final build             difference")
    for g in order:
        ix = [j for j, q in enumerate(ids) if arms[0][0][q][key] == g]; line = f"  {g:8s} {len(ix):8d}"
        if not ix: continue
        for r in rate: v = [r[j] for j in ix]; m = sum(v); lo, hi = wilson(m / 1, len(ix)) if P == 1 else tuple(100 * t for t in boot(v)); line += f"  {100 * m / len(ix):5.1f} % ({lo:5.1f} to {hi:5.1f})"
        v = [d[j] for j in ix]; lo, hi = diff(v); print(line + f"  {100 * sum(v) / len(v):+5.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})")
print("\nReplies (tokens, thinking included)"); L = []
for a, s, n in zip(ans, arms, NAME):
    t = [r["tokens"] for p in a for r in p.values()]; m = [sum(p[q]["tokens"] for p in a) / P for q in ids]; L.append(m); lo, hi = boot(m); q = sorted(t)
    print(f"  {n:11s} mean {sum(m) / N:,.0f} ({lo:,.0f} to {hi:,.0f}), median {st.median(t):,.0f}, nine in ten under {q[int(.9 * len(q))]:,}, longest {q[-1]:,}")
    c = lambda f: " ".join(str(sum(f(p, i) for p in [i_ for i_ in ids])) for i in range(P))
    why = {}; [why.__setitem__(v["why"], why.get(v["why"], 0) + 1) for p in s for v in p.values() if not v["solved"]]
    print(f"              by pass: hit the token limit {c(lambda q, i: a[i][q]['finish'] == 'length')}; request timed out {c(lambda q, i: a[i][q]['finish'] == 'timeout')}; no code found {c(lambda q, i: not s[i][q]['code'])}. Not solved because: {', '.join(f'{k} {v}' for k, v in sorted(why.items(), key=lambda z: -z[1])) or 'none'}")
v = [y - x for x, y in zip(*L)]; lo, hi = boot(v); print(f"  final build less zero-loss: {sum(v) / N:+,.0f} tokens a reply ({lo:+,.0f} to {hi:+,.0f})")
