#!/usr/bin/env python3
"""KL divergence of what the server generates, against llama.cpp on the original GGUF.

tests/kld.py scores prompts, which take the prompt kernels. The decode kernels (G4R_GV_*, the int8 experts) run only when
generating, so here each build writes its own greedy text and keeps its likeliest tokens at every step; llama.cpp then reads exactly
those tokens and says what it gives the same alternatives (tests/llama_score.cpp).

    kld_decode.py collect OUT.json SOURCEDIR      from the server on 127.0.0.1:5810; SOURCEDIR: a Radiance checkout, for prompt text
    kld_decode.py merge SEQS.txt ARM.json...      the sequences llama_score reads (one entry for arms that wrote the same text)
    kld_decode.py direct ARM.json...              arms against each other, no llama.cpp: the first is the reference
    kld_decode.py report SCORES.txt SEQS.txt ARM.json...   the first arm is the control

KL is sum p log(p / q) over the arm's listed tokens plus one bucket for the rest, p = llama.cpp, q = the arm: a lower bound on the full
KL, the same for every arm. The first token of each text comes from the prompt kernels and is left out. Arms are compared
on the steps where they had written the same tokens so far; the +- is a bootstrap over whole texts.
KLD_TEXTS (48), KLD_TOKENS (64), KLD_TOP (20) set the size. KLD_PROMPTS=FILE.jsonl takes the texts from a file instead, one
{"prompt": ...} a line, all of them ("cut": N keeps the first N tokens): use HumanEval and WikiText-2 (docs/KL.md) for numbers others can repeat."""
import glob
import json
import math
import os
import random
import sys
import urllib.request

BASE, MODEL = "http://127.0.0.1:5810", os.environ.get("G4R_MODEL_ID", "qwen3.8-flash-next-coder")
TEXTS, TOKENS, TOP = (int(os.environ.get(k, d)) for k, d in (("KLD_TEXTS", 48), ("KLD_TOKENS", 64), ("KLD_TOP", 20)))


def post(path, body):
    req = urllib.request.Request(BASE + path, json.dumps(dict(body, model=MODEL)).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))


def prompts(src):
    if os.environ.get("KLD_PROMPTS"):
        for r in map(json.loads, open(os.environ["KLD_PROMPTS"])):
            yield r["prompt"], r.get("cut")
        return
    def text(pattern):
        return "".join(open(f, errors="ignore").read() for f in sorted(glob.glob(os.path.join(src, pattern))))
    code, prose = text("core/*.cpp"), text("docs/*.md")
    for i in range(TEXTS):                       # half code, half prose, about 300 to 700 tokens; its number first, so no cache hits
        t, step = (code, len(code) // (TEXTS + 1)) if i % 2 == 0 else (prose, len(prose) // (TEXTS + 1))
        yield f"Case {i}.\n" + t[i * step:][:1200 + 25 * i], None


def collect(out, src):
    rows = []
    for p, cut in prompts(src):
        ids = post("/tokenize", {"prompt": p})["tokens"]
        assert not cut or len(ids) >= cut, f"a text of {len(ids)} tokens can't be cut to {cut}"
        ids = ids[:cut]
        c = post("/v1/completions", {"prompt": ids, "max_tokens": TOKENS, "temperature": 0, "logprobs": TOP})["choices"][0]
        steps = c["logprobs"]["content"]
        assert steps and all(s["top_logprobs"] for s in steps), "no alternatives in the reply"
        rows.append({"prompt": ids, "tokens": [s["id"] for s in steps],
                     "top": [[[a["id"], a["logprob"]] for a in s["top_logprobs"]] for s in steps]})
    json.dump(rows, open(out, "w"))
    n = sum(len(r["tokens"]) for r in rows)
    odd = sum(s != max(t, key=lambda a: a[1])[0] for r in rows for s, t in zip(r["tokens"], r["top"]))
    print(f"{out}: {len(rows)} texts, {n} tokens; {odd} of them not the likeliest listed (greedy: expect 0)")


def merge(path, arms):
    seqs = {}
    for a in arms:
        for r in a:
            at = seqs.setdefault((tuple(r["prompt"]), tuple(r["tokens"])), [set() for _ in r["tokens"]])
            for s, t in zip(at, r["top"]):
                s.update(i for i, _ in t)
    with open(path, "w") as f:
        for (p, t), at in seqs.items():
            f.write(f"S {len(p)} {len(t)}\n{' '.join(map(str, p + t))}\n")
            for s in at:
                f.write(f"{len(s)} {' '.join(map(str, sorted(s)))}\n")
    print(f"{path}: {len(seqs)} sequences, {sum(len(p) + len(t) for p, t in seqs)} tokens")


def read_scores(scores, seqs):
    """{(prompt, tokens): [(llama.cpp's likeliest token, {id: logprob})]}"""
    out, s, q = {}, open(scores), open(seqs)
    while head := q.readline():
        _, np, nt = head.split()
        ids = tuple(map(int, q.readline().split()))
        steps = []
        for _ in range(int(nt)):
            want = list(map(int, q.readline().split()))[1:]
            got = s.readline().split()
            assert len(got) == len(want) + 1, "the scores don't match the sequences"
            steps.append((int(got[0]), dict(zip(want, map(float, got[1:])))))
        out[ids[:int(np)], ids[int(np):]] = steps
    assert not s.readline(), "scores left over"
    return out


def kl(top, ref):
    p = [math.exp(ref[i]) for i, _ in top]
    q = [math.exp(l) for _, l in top]
    d = sum(a * (ref[i] - l) for a, (i, l) in zip(p, top))
    rp, rq = max(1.0 - sum(p), 1e-9), max(1.0 - sum(q), 1e-9)
    return d + rp * math.log(rp / rq)


def spread(per_text, pick):
    """Half the 95 % range of the mean over texts drawn again."""
    rng, means = random.Random(1), []
    for _ in range(2000):
        s = [x for t in rng.choices(per_text, k=len(per_text)) for x in map(pick, t)]
        if s:
            means.append(sum(s) / len(s))
    means.sort()
    return (means[int(.975 * len(means))] - means[int(.025 * len(means))]) / 2


def report(scores, seqs, names, arms):
    ref = read_scores(scores, seqs)
    res = []                                      # arm -> text -> [(kl, agrees)], the first token left out
    for name, a in zip(names, arms):
        per = []
        for r in a:
            at = ref[tuple(r["prompt"]), tuple(r["tokens"])]
            per.append([(kl(t, lp), max(t, key=lambda x: x[1])[0] == best) for t, (best, lp) in zip(r["top"], at)][1:])
        res.append(per)
        x = sorted(k for t in per for k, _ in t)
        print(f"{name:12s} {len(x)} steps: KL mean {sum(x) / len(x):.5f} +- {spread(per, lambda v: v[0]):.5f}  median {x[len(x) // 2]:.5f}  "
              f"p99 {x[int(.99 * len(x))]:.4f}  top token agrees {100 * sum(g for t in per for _, g in t) / len(x):.2f} %")
    for name, a, per in list(zip(names, arms, res))[1:]:
        pairs = []
        for r0, r1, k0, k1 in zip(arms[0], a, res[0], per):
            assert r0["prompt"] == r1["prompt"], "the arms read different prompts"
            n = next((i for i, (x, y) in enumerate(zip(r0["tokens"], r1["tokens"])) if x != y), min(len(r0["tokens"]), len(r1["tokens"])))
            pairs.append([(y[0] - x[0], x[0], y[0], x[1], y[1]) for x, y in list(zip(k0, k1))[:n]])      # step n still had the same past
        z = [v for t in pairs for v in t]
        same = sum(r0["tokens"] == r1["tokens"] for r0, r1 in zip(arms[0], a))
        print(f"{name} - {names[0]}, the same past: {len(z)} steps, KL {sum(v[1] for v in z) / len(z):.5f} -> {sum(v[2] for v in z) / len(z):.5f}, "
              f"difference {sum(v[0] for v in z) / len(z):+.5f} +- {spread(pairs, lambda v: v[0]):.5f}; top token agrees "
              f"{sum(v[3] for v in z)} -> {sum(v[4] for v in z)}; {same} of {len(a)} texts identical")


def against(floor, name, per):
    """Is an arm further off than the harmless change? Steps of one text go together, so the texts are what counts."""
    def mean(rows):
        s, n = sum(k for t in rows for k, _ in t), sum(map(len, rows))
        return s / n, math.sqrt(sum((sum(k for k, _ in t) - s / n * len(t)) ** 2 for t in rows)) / n
    (m0, s0), (m1, s1) = mean(floor), mean(per)
    se = math.hypot(s0, s1)
    logs = [sum(math.log((max(b[0], 0) + 1e-7) / (max(a[0], 0) + 1e-7)) for a, b in zip(x, y)) / min(len(x), len(y))
            for x, y in zip(floor, per) if min(len(x), len(y)) >= 4]
    if len(logs) < 8 or not se:
        return
    m = sum(logs) / len(logs)
    e = 1.96 * math.sqrt(sum((v - m) ** 2 for v in logs) / (len(logs) - 1) / len(logs))
    seen = m1 - m0 > 1.96 * se or m - e > 0
    print(f"{name:12s} against harmless: mean {m1 - m0:+.5f} +- {1.96 * se:.5f}, typical step x{math.exp(m):.2f} ({math.exp(m - e):.2f} to {math.exp(m + e):.2f}): "
          f"{'further off than this harmless change' if seen else 'not told apart from it'}. Smallest difference in the mean these {len(per)} texts show 4 times in 5: {2.8 * se:.4f}; "
          f"for 0.001 it takes {math.ceil(len(per) * (2.8 * se / .001) ** 2)} texts")


def direct(names, arms):
    """KL(reference || arm) on the steps where both had written the same tokens; tokens the arm didn't list join the rest."""
    lengths = sorted({len(r["prompt"]) for r in arms[0]})
    if 1 < len(lengths) <= 6:                      # texts cut to a few lengths: a table for each
        for n in lengths:
            print(f"-- {n} tokens of context")
            direct(names, [[r for r in a if len(r["prompt"]) == n] for a in arms])
        return
    done = {}
    for name, a in list(zip(names, arms))[1:]:
        per = done[name] = []
        for r0, r1 in zip(arms[0], a, strict=True):
            assert r0["prompt"] == r1["prompt"], "the arms read different prompts"
            n = next((i for i, (x, y) in enumerate(zip(r0["tokens"], r1["tokens"])) if x != y), min(len(r0["tokens"]), len(r1["tokens"])))
            rows = []
            for t0, t1 in list(zip(r0["top"], r1["top"]))[1:n + 1]:      # step n still had the same past; the first is the prompt's
                p, both = dict(map(tuple, t0)), {i for i, _ in t0} & {i for i, _ in t1}
                rows.append((kl([x for x in t1 if x[0] in both], p), max(t0, key=lambda x: x[1])[0] == max(t1, key=lambda x: x[1])[0]))
            per.append(rows)
        x = sorted(k for t in per for k, _ in t)
        same = sum(r0["tokens"] == r1["tokens"] for r0, r1 in zip(arms[0], a))
        print(f"{name:12s} {len(x)} steps: KL {sum(x) / len(x):.5f} +- {spread(per, lambda v: v[0]):.5f}  median {x[len(x) // 2]:.5f}  "
              f"p99 {x[int(.99 * len(x))]:.4f}  same top token {100 * sum(g for t in per for _, g in t) / len(x):.2f} %  {same} of {len(a)} texts identical")
    floor = next((n for n in done if "harmless" in n), None)
    for name in done:
        if floor and name != floor:
            against(done[floor], name, done[name])


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "collect":
        collect(a[1], a[2])
    elif len(a) > 2 and a[0] == "merge":
        merge(a[1], [json.load(open(x)) for x in a[2:]])
    elif len(a) > 2 and a[0] == "direct":
        direct([os.path.basename(x)[:-5] for x in a[1:]], [json.load(open(x)) for x in a[1:]])
    elif len(a) > 3 and a[0] == "report":
        report(a[1], a[2], [os.path.basename(x)[:-5] for x in a[3:]], [json.load(open(x)) for x in a[3:]])
    else:
        sys.exit(__doc__)
