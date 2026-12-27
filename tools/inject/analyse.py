#!/usr/bin/env python3
"""What injection runs measured, against what was predicted: tools/inject/plan.py's plan and the arms' answers.

    analyse.py identical A.json B.json     the same bits? Every token and every listed log-probability compared
    analyse.py report PLAN.toml DIR        every arm of the plan: identical or not, mean KL, the typical step against the floor arms,
                                           the smallest effect the run could see; the dose fits; predicted against measured; the sets
    analyse.py logs PLAN.toml DIR          each arm's serve logs name every rule as reached (a rule that never ran is no result)

DIR holds the arms' answers as w-NAME.json: tests/kld_decode.py collect (texts that part when they differ) or tests/enough.py cipher
(one forced text: compared to the end, in blocks of 100 tokens). The plan names the reference, the floor arms and what each arm is.

r: the typical step's excess over the floor, R - 1, where R = exp(mean over texts of the mean over steps of log(KL arm / KL floor)),
KL floor the floors' geometric mean at that step. KL is the reference's against the arm's over the reference's listed tokens and the
rest (tests/kld_decode.py, kl). Uncertainty, of r and of the mean KL: texts drawn again (2,000 times), plus the spread between the floor
arms, times sqrt(1 + 1/n): the floors are samples, and the arm is one more draw from the same spread. Use floors of different kinds. The smallest effect a run can see, four times in five: 2.8 standard errors. Standard library only."""
import json
import math
import os
import random
import sys
import tomllib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
from kld_decode import kl  # noqa: E402

EPS = 1e-7
NBOOT = int(os.environ.get("INJ_NBOOT", 2000))


def texts(path):
    """The arm's answers as [{'prompt', 'tokens', 'top'}], one a text; a forced text cut into blocks of 100 as texts."""
    d = json.load(open(path))
    if isinstance(d, list):
        return d, False
    n, out = len(d["tokens"]), []
    parts = d.get("parts", 1) or 1
    first = {p * (n // parts) for p in range(parts)}          # each part's first step comes from the prompt kernels: left out
    for s in range(0, n, 100):
        out.append({"prompt": [s], "tokens": d["tokens"][s:s + 100], "top": d["top"][s:s + 100],
                    "skip": [i - s for i in first if s <= i < s + 100]})
    return out, True


def same_bits(a, b):
    """(identical, steps compared, steps that differ): tokens and every (id, logprob) listed, the prompt's first step too."""
    diff = steps = 0
    for r0, r1 in zip(a, b):
        if r0["prompt"] != r1["prompt"]:
            return False, steps, -1
        for i, (t0, t1) in enumerate(zip(r0["top"], r1["top"])):
            steps += 1
            if t0 != t1 or (i < len(r0["tokens"]) and i < len(r1["tokens"]) and r0["tokens"][i] != r1["tokens"][i]):
                diff += 1
        diff += abs(len(r0["top"]) - len(r1["top"]))
    return diff == 0 and len(a) == len(b), steps, diff


def step_kls(r0, r1, forced):
    """KL of each step both wrote with the same past (all of them on a forced text); the prompt's first step left out."""
    if forced:
        n, skip = min(len(r0["top"]), len(r1["top"])), set(r0.get("skip", []))
        rng = [i for i in range(n) if i not in skip]
    else:
        n = next((i for i, (x, y) in enumerate(zip(r0["tokens"], r1["tokens"])) if x != y), min(len(r0["tokens"]), len(r1["tokens"])))
        rng = range(1, min(n + 1, len(r0["top"]), len(r1["top"])))
    out = []
    for s in rng:
        t0, t1 = r0["top"][s], r1["top"][s]
        both = {i for i, _ in t0} & {i for i, _ in t1}
        out.append(kl([x for x in t1 if x[0] in both], dict(map(tuple, t0))))
    return out


class Run:
    def __init__(self, plan, d):
        self.plan, self.dir = plan, d
        self.ref = plan["reference"]
        self.floors = plan["floors"]
        self.data, self.forced = {}, False
        for name in [self.ref] + self.floors + [a["name"] for a in plan.get("arm", [])]:
            p = os.path.join(d, f"w-{name}.json")
            if os.path.exists(p):
                self.data[name], f = texts(p)
                self.forced |= f
        self.k = {n: [step_kls(r0, r1, self.forced) for r0, r1 in zip(self.data[self.ref], a)]
                  for n, a in self.data.items() if n != self.ref}

    def have(self, n):
        return n in self.k

    def logratio(self, arm, floors, idx):
        """Per text: mean over the steps all share of log(KL arm / KL of the floors' geometric mean)."""
        out = []
        for t in idx:
            ka, kf = self.k[arm][t], [self.k[f][t] for f in floors]
            n = min([len(ka)] + [len(x) for x in kf])
            if n < 4:
                continue
            s = 0.0
            for j in range(n):
                lf = sum(math.log(max(x[j], 0) + EPS) for x in kf) / len(kf)
                s += math.log(max(ka[j], 0) + EPS) - lf
            out.append(s / n)
        return out

    def mean_kl(self, arm, idx):
        num = sum(sum(self.k[arm][t]) for t in idx)
        den = sum(len(self.k[arm][t]) for t in idx)
        return num / den if den else float("nan")

    def per_text(self, arm, floors):
        """For each text: log ratio (or None), the arm's KL sum and steps, the floors' mean KL sum and steps."""
        T = len(self.data[self.ref])
        lr = [None] * T
        for t in range(T):
            x = self.logratio(arm, floors, [t])
            lr[t] = x[0] if x else None
        ka = [(sum(self.k[arm][t]), len(self.k[arm][t])) for t in range(T)]
        kf = [(sum(sum(self.k[f][t]) for f in floors) / len(floors), sum(len(self.k[f][t]) for f in floors) / len(floors)) for t in range(T)]
        return lr, ka, kf

    def stat(self, arm, rng_seed=1):
        """r, its standard error, mean KL less the floors', its standard error, the texts used."""
        T = len(self.data[self.ref])
        fl = [f for f in self.floors if f != arm and self.have(f)]
        if not fl:
            return None
        lr, ka, kf = self.per_text(arm, fl)
        ok = [v for v in lr if v is not None]
        if len(ok) < 8:
            return None
        dkl = lambda idx: (sum(ka[t][0] for t in idx) / max(1, sum(ka[t][1] for t in idx)) -
                           sum(kf[t][0] for t in idx) / max(1, sum(kf[t][1] for t in idx)))
        rng = random.Random(rng_seed)
        boots, dk = [], []
        for _ in range(NBOOT):
            pick = [rng.randrange(T) for _ in range(T)]
            x = [lr[t] for t in pick if lr[t] is not None]
            if x:
                boots.append(sum(x) / len(x))
            dk.append(dkl(pick))
        m = sum(ok) / len(ok)
        se_b = sd(boots)
        # The floors are samples and the arm is one more draw from the same spread: s^2 (1 + 1/n), in log R and in mean KL alike.
        more = 1 + 1 / len(fl)
        se = math.sqrt(se_b ** 2 + self.floor_spread() ** 2 * more)
        fk = [self.mean_kl(f, range(T)) for f in self.floors if self.have(f)]
        se_k = math.sqrt(sd(dk) ** 2 + (sd(fk) ** 2 * more if len(fk) > 2 else 0.0))
        return {"R": math.exp(m), "r": math.exp(m) - 1, "se_r": math.exp(m) * se, "dkl": dkl(range(T)), "se_dkl": se_k,
                "texts": len(ok), "logR": m, "se_logR": se}

    _fs = None

    def floor_spread(self):
        """Each floor against the others: the spread of log R among them (0 with fewer than three floors: it can't be told)."""
        if self._fs is None:
            fl = [f for f in self.floors if self.have(f)]
            if len(fl) < 3:
                self._fs = 0.0
            else:
                T = len(self.data[self.ref])
                v = []
                for f in fl:
                    x = self.logratio(f, [g for g in fl if g != f], range(T))
                    v.append(sum(x) / len(x))
                self._fs = sd(v)
        return self._fs


def sd(x):
    if len(x) < 2:
        return 0.0
    m = sum(x) / len(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def fmt(x, d=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}g}"


def fit(points):
    """log r = log A + beta log sigma, weighted by each point's error in log r; points with r above twice their error. (A, beta,
    se of beta, number of points) or None."""
    p = [(math.log(s), math.log(r), se / r) for s, r, se in points if r > 2 * se and s > 0]
    if len(p) < 2:
        return None
    w = [1 / max(e, 1e-3) ** 2 for _, _, e in p]
    W = sum(w)
    mx = sum(wi * x for wi, (x, _, _) in zip(w, p)) / W
    my = sum(wi * y for wi, (_, y, _) in zip(w, p)) / W
    sxx = sum(wi * (x - mx) ** 2 for wi, (x, _, _) in zip(w, p))
    if sxx <= 0:
        return None
    b = sum(wi * (x - mx) * (y - my) for wi, (x, y, _) in zip(w, p)) / sxx
    a = my - b * mx
    return math.exp(a), b, math.sqrt(1 / sxx), len(p)


def report(plan_path, d):
    plan = tomllib.load(open(plan_path, "rb"))
    run = Run(plan, d)
    ref = run.data.get(plan["reference"])
    if ref is None:
        sys.exit(f"no w-{plan['reference']}.json in {d}")
    print(f"Reference {plan['reference']}; floors {', '.join(f for f in plan['floors'] if run.have(f))}; "
          f"{'one forced text, blocks of 100' if run.forced else str(len(ref)) + ' texts'}. Floor-to-floor spread of log R: {fmt(run.floor_spread())}.")
    fk = [run.mean_kl(f, range(len(ref))) for f in plan["floors"] if run.have(f)]
    if len(fk) > 2:
        print(f"Mean KL of the floors: {min(fk):.5f} to {max(fk):.5f}, spread {sd(fk):.5f}, counted in every +- below. An arm within its +- of 0 is not told "
              f"apart from a harmless change; that isn't a cost of 0.")
    print()
    print("| Arm | Same bits as the reference | r (R - 1) | +- | mean KL less the floor | +- | smallest r it could see | Predicted r | z |")
    print("|---|---|---|---|---|---|---|---|---|")
    rows = {}
    for a in [{"name": f, "role": "floor"} for f in plan["floors"]] + plan.get("arm", []):
        n = a["name"]
        if n not in run.data:
            print(f"| {n} | no answers | | | | | | | |")
            continue
        same, steps, diff = same_bits(ref, run.data[n])
        st = None if same else run.stat(n)          # the same bits: cost 0, and no KL to take a ratio of
        rows[n] = (a, st, same)
        pr = a.get("predict")
        z = (st["r"] - pr) / st["se_r"] if st and pr is not None and st["se_r"] > 0 else None
        bits = "yes: cost 0" if same else f"no, {diff} of {steps} steps"
        if st:
            print(f"| {n} | {bits} | {fmt(st['r'])} | {fmt(1.96 * st['se_r'], 2)} | {fmt(st['dkl'])} | {fmt(1.96 * st['se_dkl'], 2)} | "
                  f"{fmt(2.8 * st['se_r'], 2)} | {fmt(pr)} | {fmt(z, 2)} |")
        else:
            print(f"| {n} | {bits} | {'0' if same else '-'} | | {'0' if same else ''} | | | {fmt(pr)} | |")
    # Dose fits: arms of one place and mode with a sigma.
    groups = {}
    for n, (a, st, _) in rows.items():
        if st and a.get("sigma") and a.get("fit", True) and a.get("role") != "floor":
            groups.setdefault((a.get("place", "?"), a.get("mode", "?")), []).append((a["sigma"], st["r"], st["se_r"], n))
    if groups:
        print("\n**Dose fits**, r = A sigma^beta (sigma in %), from the arms whose r is above twice its error:\n")
        print("| Place | Mode | Points | A | beta | +- | Expected beta |")
        print("|---|---|---|---|---|---|---|")
        fits = {}
        for (place, mode), pts in sorted(groups.items()):
            f = fit([(s, r, se) for s, r, se, _ in pts])
            exp = plan.get("expect", {}).get(place, {}).get("beta")
            if f:
                fits[(place, mode)] = f
                print(f"| {place} | {mode} | {f[3]} of {len(pts)} | {fmt(f[0])} | {fmt(f[1])} | {fmt(1.96 * f[2], 2)} | {fmt(exp)} |")
            else:
                print(f"| {place} | {mode} | 0 of {len(pts)} | - | - | | {fmt(exp)} |")
        # The real rounding against the noise's fit: the test that the injection stands for the kernel.
        real = [(n, a, st) for n, (a, st, _) in rows.items() if st and a.get("real_of")]
        if real:
            print("\n**The real rounding against the noise that stands for it** (the noise's fit at the rounding's own size):\n")
            print("| Arm | Its sigma | r measured | r from the noise's fit | Ratio | z |")
            print("|---|---|---|---|---|---|")
            for n, a, st in real:
                f = fits.get((a.get("place"), a["real_of"]))
                if not f:
                    print(f"| {n} | {fmt(a['sigma'])} | {fmt(st['r'])} | no fit | | |")
                    continue
                pr = f[0] * a["sigma"] ** f[1]
                print(f"| {n} | {fmt(a['sigma'])} | {fmt(st['r'])} | {fmt(pr)} | {fmt(st['r'] / pr if pr else None, 2)} | "
                      f"{fmt((st['r'] - pr) / st['se_r'] if st['se_r'] else None, 2)} |")
    # Sets: measured together against the sum of the parts, paired over the same texts.
    sets = [(n, a) for n, (a, st, _) in rows.items() if a.get("parts")]
    if sets:
        print("\n**Sets**: measured together against the parts alone (additive: r adds; amplitude: square roots add):\n")
        print("| Set | r together | Sum of the parts | Amplitude sum | Together / sum | z (additive) |")
        print("|---|---|---|---|---|---|")
        for n, a in sets:
            st = rows[n][1]
            parts = [rows[p][1] for p in a["parts"] if p in rows and rows[p][1]]
            if not st or len(parts) != len(a["parts"]):
                print(f"| {n} | missing parts | | | | |")
                continue
            s = sum(p["r"] for p in parts)
            amp = sum(math.sqrt(max(p["r"], 0)) for p in parts) ** 2
            se = math.sqrt(st["se_r"] ** 2 + sum(p["se_r"] ** 2 for p in parts))
            print(f"| {n} | {fmt(st['r'])} | {fmt(s)} | {fmt(amp)} | {fmt(st['r'] / s if s else None, 2)} | {fmt((st['r'] - s) / se, 2)} |")
    # Coverage: of the arms with a prediction, how many fell within two standard errors.
    zs = [(st["r"] - a["predict"]) / st["se_r"] for a, st, _ in rows.values() if st and a.get("predict") is not None and st["se_r"] > 0]
    if zs:
        inside = sum(abs(z) <= 2 for z in zs)
        print(f"\n**Coverage:** {inside} of {len(zs)} predictions within two standard errors (about 95 % expected if the model and its "
              f"errors are right; far fewer means the model is wrong, all of them with wide errors means the run can't tell).")
        far = [a["name"] for a, st, _ in rows.values() if st and a.get("predict") and st["r"] > 0 and
               not (a["predict"] / 3 <= st["r"] <= a["predict"] * 3)]
        if far:
            print(f"Outside a factor of three of the prediction, to look into before using: {', '.join(far)}.")


def logs(plan_path, d):
    plan = tomllib.load(open(plan_path, "rb"))
    bad = 0
    for a in plan.get("arm", []) + [{"name": f, "rules": 1} for f in plan["floors"] if f.startswith("ulp")]:
        n = a["name"]
        want = a.get("rules", 0)
        if not want:
            continue
        txt = ""
        for f in sorted(os.listdir(d)):
            if f.startswith("serve-") and n in f:
                txt += open(os.path.join(d, f), errors="ignore").read()
        got = {int(l.split("rule ")[1].split()[0]) for l in txt.splitlines() if "g4r inject: rule " in l and " reached" in l}
        miss = [k for k in range(1, want + 1) if k not in got]
        noap = [l for l in txt.splitlines() if "g4r inject:" in l and "not applied" in l]
        state = "ok" if not miss else f"rules never reached: {miss}"
        if miss:
            bad += 1
        print(f"{n}: {state}" + (f"; {len(noap)} 'not applied' lines, first: {noap[0].strip()}" if noap else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "identical":
        x, f1 = texts(a[1])
        y, f2 = texts(a[2])
        same, steps, diff = same_bits(x, y)
        print(f"{'identical' if same else 'not identical'}: {diff} of {steps} steps differ")
        sys.exit(0 if same else 1)
    elif len(a) == 3 and a[0] == "report":
        report(a[1], a[2])
    elif len(a) == 3 and a[0] == "logs":
        logs(a[1], a[2])
    else:
        sys.exit(__doc__)
