"""lcb_report.py CONTROL.score.json[,PASS2...] FINAL.score.json[,...]      also reads each FILE.answers.jsonl beside a score when it is there"""
import json, math, os, random, sys
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / 2 / n) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d; return 100 * (c - h), 100 * (c + h)
arms = [[json.load(open(f)) for f in a.split(",")] for a in sys.argv[1:3]]; ids = sorted(arms[0][0])
assert all(sorted(s) == ids for a in arms for s in a), "the passes scored different problems"
print(f"ISTA's card: 87.43 % (153 of 175; 95 % range {wilson(153, 175)[0]:.1f} to {wilson(153, 175)[1]:.1f})")
for name, a, files in zip(("published pack, exact kernels", "final build"), arms, sys.argv[1:3]):
    for n, (s, f) in enumerate(zip(a, files.split(",")), 1):
        k = sum(v["solved"] for v in s.values()); lo, hi = wilson(k, len(ids)); line = f"{name}, pass {n}: {k} of {len(ids)}, {100 * k / len(ids):.2f} % ({lo:.1f} to {hi:.1f})"
        j = f.replace(".score.json", ".json.jsonl")
        if os.path.exists(j):
            r = [json.loads(l) for l in open(j)]; line += f"; at the token limit {sum(x['finish'] == 'length' for x in r)}, no code {sum(not v['code'] for v in s.values())}, mean {sum(x['tokens'] for x in r) / len(r):,.0f} tokens an answer"
        print(line)
rate = [{i: sum(s[i]["solved"] for s in a) / len(a) for i in ids} for a in arms]; d = [rate[1][i] - rate[0][i] for i in ids]; r = random.Random(1)
b = sorted(sum(r.choices(d, k=len(d))) / len(d) for _ in range(10000))
print(f"final build less control: {100 * sum(d) / len(d):+.2f} points ({100 * b[250]:+.2f} to {100 * b[9749]:+.2f}), {len(arms[0])} and {len(arms[1])} passes")
x, y = (sum(arms[p][0][i]["solved"] and not arms[1 - p][0][i]["solved"] for i in ids) for p in (0, 1)); n = x + y
print(f"pass 1: only the control solved {x}, only the final build {y}; McNemar's exact p {min(1, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n) if n else 1:.3f}")
