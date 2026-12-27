#!/usr/bin/env python3
"""Made-up injection runs with a known answer, to check tools/inject/analyse.py before it reads real ones (tests/inject_tools_test.py).

    fake_runs.py DIR [--texts 132] [--steps 48] [--forced]

Writes DIR/plan.toml and DIR/w-*.json. Each step has a reference distribution over 200 tokens; an arm moves its scores by a floor part
(any change at all: the size differs from step to step, as the model's own nerves do) and its own part, whose variance is r times
the floor's, so its typical step is 1 + r times the floor's. Greedy texts part where the likeliest token changes, as served ones do.
Truth: r = 0.25 sigma^1.6 for the rel arms, a real-rounding arm on the same law, a set whose r is the sum of its parts', an arm
identical to the reference, three floors."""
import argparse
import json
import math
import os
import random
import zlib

V, TOP = 200, 20


def logsoftmax(z):
    m = max(z)
    s = math.log(sum(math.exp(x - m) for x in z)) + m
    return [x - s for x in z]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--texts", type=int, default=132)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--forced", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    rng = random.Random(5)
    A, B = 0.25, 1.6
    law = lambda s: A * s ** B
    arms = {"floor1": 0.0, "floor2": 0.0, "floor3": 0.0,
            "rel-0.5": law(0.5), "rel-1.5": law(1.5), "rel-5": law(5.0),
            "real-0.7": law(0.7), "part-a": law(1.5), "part-b": 0.6, "set-ab": law(1.5) + 0.6}
    # Reference texts: scores per step, sharp at some steps and flat at others (the floor's size follows that).
    ref_steps = []
    for t in range(a.texts):
        st = []
        for s in range(a.steps):
            sharp = rng.lognormvariate(1.0, 0.6)
            z = [rng.gauss(0, 1) * sharp for _ in range(V)]
            nerve = rng.lognormvariate(-3.0, 1.0)        # the floor's scale at this step
            st.append((z, nerve))
        ref_steps.append(st)

    def write(name, rr, identical=False, floor_on=True):
        rows = []
        lr = random.Random(zlib.crc32(f"{a.seed}{name}".encode()))      # not hash(): that differs from one run of Python to the next
        for t, st in enumerate(ref_steps):
            toks, tops, apart = [], [], False
            for s, (z, nerve) in enumerate(st):
                if identical:
                    zz = z
                else:
                    c = nerve if floor_on else 0.0
                    d = nerve * math.sqrt(rr)
                    zz = [x + lr.gauss(0, 1) * c + lr.gauss(0, 1) * d for x in z]
                lp = logsoftmax(zz)
                order = sorted(range(V), key=lambda i: -lp[i])[:TOP]
                tops.append([[i, lp[i]] for i in order])
                ref_tok = max(range(V), key=lambda i: z[i])
                tok = order[0]
                if a.forced:
                    tok = ref_tok
                elif apart or tok != ref_tok:
                    apart = True
                    tok = lr.randrange(V) if tok == ref_tok else tok
                toks.append(tok)
            rows.append({"prompt": [t], "tokens": toks, "top": tops})
        if a.forced:
            flat = {"tokens": [x for r in rows for x in r["tokens"]], "top": [x for r in rows for x in r["top"]],
                    "lp": [], "starts": [0], "near": [], "parts": 1}
            json.dump(flat, open(os.path.join(a.dir, f"w-{name}.json"), "w"))
        else:
            json.dump(rows, open(os.path.join(a.dir, f"w-{name}.json"), "w"))

    write("exact", 0.0, identical=True)
    write("again", 0.0, identical=True)
    for n, rr in arms.items():
        write(n, rr)
    with open(os.path.join(a.dir, "plan.toml"), "w") as f:
        f.write('reference = "exact"\nfloors = ["floor1", "floor2", "floor3"]\n[expect.expert_out]\nbeta = 1.6\n\n')
        f.write('[[arm]]\nname = "again"\npredict = 0.0\n\n')
        for n, s in (("rel-0.5", 0.5), ("rel-1.5", 1.5), ("rel-5", 5.0)):
            f.write(f'[[arm]]\nname = "{n}"\nplace = "expert_out"\nmode = "rel"\nsigma = {s}\npredict = {law(s):.6g}\n\n')
        f.write(f'[[arm]]\nname = "real-0.7"\nplace = "expert_out"\nmode = "qgrp"\nsigma = 0.7\nreal_of = "rel"\nfit = false\npredict = {law(0.7):.6g}\n\n')
        f.write(f'[[arm]]\nname = "part-a"\nsigma = 1.5\nfit = false\npredict = {law(1.5):.6g}\n\n[[arm]]\nname = "part-b"\nfit = false\npredict = 0.6\n\n')
        f.write(f'[[arm]]\nname = "set-ab"\nfit = false\nparts = ["part-a", "part-b"]\npredict = {law(1.5) + 0.6:.6g}\n')
    print(f"{a.dir}: {len(arms) + 2} arms, {a.texts} texts of {a.steps} steps{' (forced)' if a.forced else ''}; truth A {A}, beta {B}")


if __name__ == "__main__":
    main()
