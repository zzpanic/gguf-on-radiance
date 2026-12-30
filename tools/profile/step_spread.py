"""How step times spread over a decode trace, what the slow steps spend and where the card waits: step_spread.py KERNEL_TRACE.csv
(the last 250 steps, cut at the output layer). trace_excl.py shows a median step, which hides slow ones.
The output layer is the float gg_gemv (the only gg_gemv reading float weights); only its long calls
(at least half its 95th percentile) cut, so a shorter dense row on the same template does not."""
import csv, os, sys, re, statistics as st, collections
p = sys.argv[1]
R = []
with open(p, newline="") as f:
    for r in csv.DictReader(f):
        n = re.sub(r"^(void|static)\s+", "", r["Kernel_Name"].replace("(anonymous namespace)::", ""))
        R.append((int(r["End_Timestamp"]), int(r["Start_Timestamp"]), n))
R.sort()
times = collections.defaultdict(list)
for e, s, n in R:
    times[n].append((e - s) / 1e3)
def pick(pool):
    # Most frequent first: the output layer runs once a step, while a float exact variant
    # (draft head) can run a few times with a longer median. Long = at least half the 95th
    # percentile, not the longest: one chained launch can wait tens of ms (IQ3_S's output
    # layer, 28 Dec) and half the longest would then find only that one call.
    cand = []
    for n, v in times.items():
        if n not in pool:
            continue
        lo = sorted(v)[int(0.95 * (len(v) - 1))] / 2
        big = [x for x in v if x >= lo]
        if len(big) >= 10:
            cand.append((len(big), st.median(big), n, lo))
    return max(cand) if cand else None
got = pick({n for n in times if n.startswith("gg_gemv") and "float" in n}) or pick(set(times))
if not got:
    sys.exit("no kernel with long calls to cut steps at; use trace_steps.py CSV list to see the kernels")
_, _, mark, lo = got
C = [i for i, r in enumerate(R) if r[2] == mark and (r[0] - r[1]) / 1e3 >= lo]
if len(C) < 2:
    sys.exit(f"only {len(C)} long '{mark}' calls; the trace has no decode steps to spread")
C = C[-250:]
S = []
for a, b in zip(C, C[1:]):
    prev = R[a][0]; idle = 0; gaps = []; own = collections.Counter(); prevn = R[a][2]
    for e, s, n in R[a + 1:b + 1]:
        g = max(0, s - prev) / 1e3; idle += g
        if g > 100:
            gaps.append((round(g), prevn[:38], n[:38]))
        own[n.split('<')[0][:26]] += max(0, e - max(prev, s)) / 1e3
        if e >= prev:
            prev = e; prevn = n
    S.append(((R[b][0] - R[a][0]) / 1e3, idle, b - a, own, gaps))
sp = [x[0] for x in S]
q = lambda v, f: sorted(v)[int(f * (len(v) - 1))]
print(os.path.basename(p), "steps", len(S),
      "mean %.0f median %.0f p10 %.0f p25 %.0f p75 %.0f p90 %.0f p99 %.0f max %.0f"
      % (st.mean(sp), st.median(sp), *[q(sp, f) for f in (.1, .25, .75, .9, .99, 1)]))
print(" idle mean %.0f median %.0f" % (st.mean(x[1] for x in S), st.median(x[1] for x in S)))
print(" spans in order (ms):", ' '.join('%.0f' % (x / 1e3) for x in sp[:250]))
if len(S) < 10:
    sys.exit("fewer than 10 steps: too few to compare slow against fast")
k = min(60, len(S) // 2)          # disjoint halves, so slow and fast never share a step
o = sorted(S, key=lambda x: x[0]); lo_g, hi_g = o[:k], o[-k:]
A = lambda g, key: sum(x[3][key] for x in g) / len(g)
keys = set(key for x in S for key in x[3])
d = sorted(keys, key=lambda key: A(lo_g, key) - A(hi_g, key))[:9]
print(" slowest %d against fastest %d: idle %.0f vs %.0f; " % (k, k, st.mean(x[1] for x in hi_g), st.mean(x[1] for x in lo_g))
      + '; '.join('%s %.0f vs %.0f' % (key, A(hi_g, key), A(lo_g, key)) for key in d))
G = collections.defaultdict(list)
for x in S:
    for g, a, b in x[4]:
        G[a.split('<')[0], b.split('<')[0]].append(g)
for key, v in sorted(G.items(), key=lambda kv: -sum(kv[1]))[:8]:
    print("  gap %s -> %s: %d gaps, %.0f us a step, median %.0f us" % (*key, len(v), sum(v) / len(S), st.median(v)))