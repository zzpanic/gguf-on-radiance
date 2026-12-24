#!/usr/bin/env python3
"""The accuracy budget from tools/inject/model.toml: rough brackets, predictions, and how far the conclusions depend on the inputs.

    budget.py brackets                 the hand calculation first: what each rounding should roughly cost, before any model or run
    budget.py predict [--budget R]     each shortcut: its predicted r, the measured r where there is one, and the verdict
    budget.py sensitivity [--budget R] [--n N]
                                       every uncertain input moved over its range, one at a time, then all together: which verdicts
                                       hold, which inputs they hang on, and what to measure next
    budget.py combine                  the combining rules against the sets measured together
    budget.py allocate [--kl K,K] [--two]
                                       the candidates ranked by ms saved a step per 0.001 KL, then filled greedily into each KL
                                       budget: the first above today's served build, the second counted from zero (what the served
                                       shortcuts spend already taken off). --two uses the gains with two requests. Calculated only
    budget.py [--model FILE] ...       another model file (default: model.toml beside this script)

r is how much further a typical step moves than with a harmless change, less 1 (docs/INJECTION.md). A verdict:
    zero        the form gives the exact form's bytes: free, whatever any model says
    go          predicted r within the budget (--budget, default 0: only zero passes)
    no-go       predicted r above it
and beside it what a run could see: below 'amplified' even a run at amp times the error, scaled back, can't see it; below 'long' a
forced long text can't; below 'short' 132 short texts can't. Standard library only."""
import argparse
import math
import os
import random
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def tri(rng, lo, mid, hi):
    return lo if hi <= lo else rng.triangular(lo, hi, mid)


class Inputs:
    """Every uncertain number, by name, at one of its three values or a drawn one."""

    def __init__(self, m):
        self.m = m
        self.ranges = {}
        for k in ("mde_r_short", "mde_r_long", "mde_kl_short", "k_kl_per_r", "floor_kl", "noise_units", "text_factor"):
            self.ranges[f"measurement.{k}"] = m["measurement"][k]
        for p, d in m["place"].items():
            for k in ("A", "beta", "lean"):
                self.ranges[f"place.{p}.{k}"] = d[k]
        for i, s in enumerate(m["shortcut"]):
            for k in ("sigma", "bias"):
                self.ranges[f"shortcut.{i}.{k}"] = s[k]
        self.ranges["combine.saturate"] = m["combine"]["saturate"]

    def best(self):
        return {k: v[1] for k, v in self.ranges.items()}

    def at(self, name, which):
        v = self.best()
        v[name] = self.ranges[name][0 if which == "low" else 2]
        return v

    def draw(self, rng):
        return {k: tri(rng, *v) for k, v in self.ranges.items()}

    def varies(self):
        return [k for k, v in self.ranges.items() if not (v[0] == v[1] == v[2])]


def r_of(v, place, sigma, bias):
    """r = A sigma_eff^beta, sigma_eff^2 = sigma^2 + lean bias^2 (sigma and bias in %)."""
    if sigma == 0 and bias == 0:
        return 0.0
    A, beta, lean = (v[f"place.{place}.{k}"] for k in ("A", "beta", "lean"))
    se = math.sqrt(sigma * sigma + lean * bias * bias) * v.get("measurement.noise_units", 1.0)
    return A * se ** beta * v.get("measurement.text_factor", 1.0)


def shortcut_r(v, m, i):
    s = m["shortcut"][i]
    return r_of(v, s["place"], v[f"shortcut.{i}.sigma"], v[f"shortcut.{i}.bias"])


def detect(v, m, i, r):
    """What a run could see of r: 'short', 'long', 'amplified' or 'none' (the cheapest run that could)."""
    if r >= v["measurement.mde_r_short"]:
        return "short"
    if r >= v["measurement.mde_r_long"]:
        return "long"
    beta = v[f"place.{m['shortcut'][i]['place']}.beta"]
    if r * m["measurement"]["amp"] ** beta >= v["measurement.mde_r_long"]:
        return "amplified"
    return "none"


def verdict(m, i, r, budget):
    """zero: bytes shown equal. With a budget of 0 nothing else passes: a form predicted at r 0 that isn't shown exact needs its
    bytes compared first ('bytes?')."""
    if m["shortcut"][i].get("exact"):
        return "zero"
    if budget <= 0:
        return "bytes?" if r == 0 else "no-go"
    return "go" if r <= budget else "no-go"


def fmt(x):
    if x == 0:
        return "0"
    return f"{x:.3g}" if abs(x) < 100 else f"{x:.0f}"


def cmd_brackets(m):
    """The hand calculation: unit roundoff, growth with length, the measured places' sensitivity, the published anchors."""
    u_bf, u_f16, u_f32 = 2 ** -8, 2 ** -11, 2 ** -24
    rms = lambda u: u / math.sqrt(3) * 0.75      # nearest: uniform on +-u/2 of a step 2u at the leading bit; 0.75 for where in the binade
    g32 = 2.3 / 127 / math.sqrt(12)              # int8, one scale a 32 Gaussian values: largest about 2.3 sigma
    g256 = 3.0 / 127 / math.sqrt(12)
    print("Rough brackets, worked by hand before any model or run. Error: relative rms of the values. r: the typical step's excess.\n")
    print("| Rounding | Error, by hand | Growth | Order of r expected |")
    print("|---|---|---|---|")
    pl = m["place"]
    def rr(place, s):
        xs = [a * s ** b for a in pl[place]["A"] for b in pl[place]["beta"]]
        return f"{min(xs):.2g} to {max(xs):.2g} ({place})"
    rows = [
        ("bf16 store of any result", rms(u_bf) * 100, "once a step; sqrt(n) over n chained stores", rr("dense_out", rms(u_bf) * 100)),
        ("f16 precision (attention's cuts)", rms(u_f16) * 100, "toward zero: n, not sqrt(n)", "a lean of 0.04 %: about r " +
         f"{pl['dense_in']['A'][1] * (math.sqrt(pl['dense_in']['lean'][1]) * 0.04) ** pl['dense_in']['beta'][1]:.2g}"),
        ("f32 sum of 2,560 products", u_f32 * math.sqrt(2560) * 100, "sqrt(K) random, K if it leans", "0: far below bf16"),
        ("int8, one scale a 32 (experts)", g32 * 100, "a matrix keeps it: out as in", rr("expert_out", g32 * 100)),
        ("int8, one scale a 256 (KV cache)", g256 * 100, "kept: read again by every later token", "unknown place: injection needed"),
        ("bf16 residual, 96 writes", rms(u_bf) * math.sqrt(48) * 100, "sqrt(96/2)", "the bf16 model itself: no switch"),
    ]
    for name, e, g, r in rows:
        print(f"| {name} | {e:.3g} % | {g} | {r} |")
    print("\nAnchors for the whole: a harmless change moves mean KL by about 0.003 on short texts; everything served by 3.9 times as far as")
    print("that in a typical step; the Coder against llama.cpp reads 0.011; low-bit packs of Flash-Next against BF16 0.1-0.3 (others').")
    print("So the calculation's whole share is a few per cent of what the weights cost, and one kernel's r above about 1 needs a reason.")
    print("A prediction or a measurement outside these brackets is a warning to look into, not a result.")


def table(m, budget):
    I = Inputs(m)
    v = I.best()
    out = []
    for i, s in enumerate(m["shortcut"]):
        r = shortcut_r(v, m, i)
        lo = min(shortcut_r(I.at(k, w), m, i) for k in I.varies() for w in ("low", "high")) if not s.get("exact") else 0
        hi = max(shortcut_r(I.at(k, w), m, i) for k in I.varies() for w in ("low", "high")) if not s.get("exact") else 0
        meas = s.get("measured_r")
        agree = ""
        if meas:
            # Agreement: the measured range and the predicted range overlap; outside is a warning sign.
            agree = "agrees" if meas[0] <= hi and meas[2] >= lo else "OUTSIDE: look into it"
        out.append((s, r, lo, hi, meas, agree, verdict(m, i, r, budget), "-" if s.get("exact") else detect(v, m, i, r)))
    return out


def cmd_predict(m, budget):
    print(f"Budget r <= {budget:g}. Predicted r with every input at its best value; the range moves one input at a time.\n")
    print("| Shortcut | Place | sigma % | r predicted | range | r measured | | Verdict | A run sees it from |")
    print("|---|---|---|---|---|---|---|---|---|")
    for s, r, lo, hi, meas, agree, ver, det in table(m, budget):
        ms = f"{fmt(meas[1])} ({fmt(meas[0])}-{fmt(meas[2])})" if meas else "-"
        tag = " (data)" if s.get("data") else ""
        print(f"| {s['name']}{tag} | {s['place']} | {fmt(s['sigma'][1])} | {fmt(r)} | {fmt(lo)}-{fmt(hi)} | {ms} | {agree} | {ver} | {det} |")
    I = Inputs(m)
    v = I.best()
    tot = combine([shortcut_r(v, m, i) for i, s in enumerate(m["shortcut"]) if s.get("served") and not s.get("data")], m, v)
    print(f"\nThe served calculation (data left out), {m['combine']['rule']}: r {fmt(tot)}; as mean KL about "
          f"{fmt(tot * v['measurement.k_kl_per_r'])} above the floor's {fmt(v['measurement.floor_kl'])}.")


def combine(parts, m, v, rule=None):
    """Measured parts may read below 0 (noise); the additive sum keeps them, so its error stays fair. Amplitudes need r >= 0."""
    rule = rule or m["combine"]["rule"]
    if rule == "amplitude":
        return sum(math.sqrt(max(p, 0.0)) for p in parts) ** 2
    if rule == "saturate":
        return sum(parts) * v["combine.saturate"]
    return sum(parts)


def cmd_combine(m):
    """Each rule's sum against the set measured together, with the parts' own uncertainty: z = (sum - together) / combined error."""
    v = Inputs(m).best()
    print("| Set | Parts alone, r | Together, measured | additive | amplitude | saturate (s best) |")
    print("|---|---|---|---|---|---|")
    for c in m["combine"]["checks"]:
        t = c["together"]
        u_t = (t[2] - t[1]) / 3.92
        u_p = c.get("part_se", 0.04) * math.sqrt(len(c["parts"]))
        cells = []
        for rule in ("additive", "amplitude", "saturate"):
            p = combine(c["parts"], m, v, rule)
            z = (p - t[0]) / math.hypot(u_t, u_p)
            cells.append(f"{fmt(p)}, z {z:+.1f}{' (out)' if abs(z) > 2 else ''}")
        print(f"| {c['name']} | {', '.join(fmt(x) for x in c['parts'])} | {fmt(t[0])} ({fmt(t[1])}-{fmt(t[2])}) | " + " | ".join(cells) + " |")
    print("\nz: the rule's sum less the measured value, over their combined standard error (each part +-0.04 unless the set says, the measured")
    print("range taken as 95 %). |z| > 2 rejects the rule for that set. The amplitude rule is for parts that lean the same way.")


def cmd_sensitivity(m, budget, n):
    I = Inputs(m)
    base = I.best()
    names = I.varies()
    sc = m["shortcut"]
    served = [i for i, s in enumerate(sc) if s.get("served") and not s.get("data")]

    def outcomes(v):
        rs = [shortcut_r(v, m, i) for i in range(len(sc))]
        ver = [verdict(m, i, rs[i], budget) for i in range(len(sc))]
        det = ["-" if sc[i].get("exact") else detect(v, m, i, rs[i]) for i in range(len(sc))]
        return rs, ver, det, combine([rs[i] for i in served], m, v)

    rs0, ver0, det0, tot0 = outcomes(base)
    print(f"Budget r <= {budget:g}. One input at a time to the ends of its range; then {n} draws of all of them at once.\n")
    swings = []
    for k in names:
        lo, hi = outcomes(I.at(k, "low")), outcomes(I.at(k, "high"))
        flips = [sc[i]["name"] for i in range(len(sc)) if lo[1][i] != ver0[i] or hi[1][i] != ver0[i]]
        dflips = [sc[i]["name"] for i in range(len(sc)) if lo[2][i] != det0[i] or hi[2][i] != det0[i]]
        swings.append((abs(hi[3] - lo[3]), k, lo[3], hi[3], flips, dflips))
    swings.sort(reverse=True)
    print("**What the served total hangs on** (one at a time; the total at the input's low and high end):\n")
    print("| Input | Total at low | at high | Swing | Verdicts that change | What a run could see changes for |")
    print("|---|---|---|---|---|---|")
    for sw, k, lo, hi, flips, dflips in swings[:12]:
        if sw == 0 and not flips and not dflips:
            continue
        print(f"| {k} | {fmt(lo)} | {fmt(hi)} | {fmt(sw)} | {', '.join(flips) or '-'} | {', '.join(dflips) or '-'} |")
    rng = random.Random(1)
    cnt = [dict() for _ in sc]
    dcnt = [dict() for _ in sc]
    tots, rsd = [], [[] for _ in sc]
    for _ in range(n):
        rs, ver, det, tot = outcomes(I.draw(rng))
        tots.append(tot)
        for i in range(len(sc)):
            cnt[i][ver[i]] = cnt[i].get(ver[i], 0) + 1
            dcnt[i][det[i]] = dcnt[i].get(det[i], 0) + 1
            rsd[i].append(rs[i])
    tots.sort()
    q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]
    print(f"\n**All inputs at once** ({n} draws): served total r median {fmt(q(tots, .5))}, 90 % of draws {fmt(q(tots, .05))} to {fmt(q(tots, .95))}.\n")
    print("| Shortcut | r, 90 % of draws | Verdict, share of draws | Converged | A run sees it from (share) |")
    print("|---|---|---|---|---|")
    todo = []
    for i, s in enumerate(sc):
        xs = sorted(rsd[i])
        top = max(cnt[i].items(), key=lambda kv: kv[1])
        share = top[1] / n
        conv = share >= 0.9
        dtop = max(dcnt[i].items(), key=lambda kv: kv[1])
        vs = ", ".join(f"{k} {100 * c / n:.0f} %" for k, c in sorted(cnt[i].items(), key=lambda kv: -kv[1]))
        ds = ", ".join(f"{k} {100 * c / n:.0f} %" for k, c in sorted(dcnt[i].items(), key=lambda kv: -kv[1]))
        print(f"| {s['name']} | {fmt(q(xs, .05))}-{fmt(q(xs, .95))} | {vs} | {'yes' if conv and dtop[1] / n >= 0.9 else 'no'} | {ds} |")
        if not (conv and dtop[1] / n >= 0.9):
            # The input that moves this shortcut's r most is the one to measure.
            best = max(((abs(shortcut_r(I.at(k, 'high'), m, i) - shortcut_r(I.at(k, 'low'), m, i)), k) for k in names), default=(0, "-"))
            todo.append((s["name"], best[1]))
    if todo:
        print("\n**To converge, measure next** (the input that moves each unsettled shortcut most):\n")
        for name, k in todo:
            print(f"- {name}: {k} ({m['place'][k.split('.')[1]]['source'] if k.startswith('place.') else 'its own size: bench it against an exact sum'})")
    else:
        print("\nEvery verdict holds over the whole of every range: nothing more needs measuring for this budget.")


def cmd_allocate(m, budgets, two, step_ms, toks):
    """Gain over price: ms saved a step (gain_ms, best value) per 0.001 of mean KL (r times k_kl_per_r). Exact and order-only forms
    cost nothing above the floor, which is paid once, so they come first whatever their gain. Then each budget filled greedily."""
    I = Inputs(m)
    v = I.best()
    k = v["measurement.k_kl_per_r"]
    sc = m["shortcut"]
    served = combine([shortcut_r(v, m, i) for i, s in enumerate(sc) if s.get("served") and not s.get("data")], m, v) * k
    rows = []
    for i, s in enumerate(sc):
        g = s.get("gain_ms2" if two else "gain_ms") or (s.get("gain_ms") if two else None)
        if s.get("served") or s.get("data") or not g:
            continue
        r = 0.0 if s.get("exact") else max(0.0, shortcut_r(v, m, i))
        lo = 0.0 if s.get("exact") else max(0.0, min(shortcut_r(I.at(x, w), m, i) for x in I.varies() for w in ("low", "high")))
        hi = 0.0 if s.get("exact") else max(shortcut_r(I.at(x, w), m, i) for x in I.varies() for w in ("low", "high"))
        kl = r * k
        cls = "zero" if s.get("exact") else "order" if kl < 1e-6 else "lossy"
        rows.append(dict(name=s["name"], cls=cls, gain=g, r=r, kl=kl, klr=(lo * I.ranges["measurement.k_kl_per_r"][0],
                         hi * I.ranges["measurement.k_kl_per_r"][2]), ratio=g[1] / (kl / 0.001) if kl > 0 else math.inf,
                         excl=set(s.get("excludes", []))))
    rows.sort(key=lambda x: (-x["ratio"], -x["gain"][1]))
    print(f"Calculated, not measured: gains are each candidate's best estimate {'with two requests' if two else 'with one request'}, KL is the error model's"
          f" (r x {k:g}). zero = the same bits; order = only the order of exact sums changes (paid in the floor, once).\n")
    print("| Candidate | Class | ms saved a step (range) | r | mean KL | KL range | ms per 0.001 KL |")
    print("|---|---|---|---|---|---|---|")
    for x in rows:
        ra = "free" if x["ratio"] == math.inf else f"{x['ratio']:.2g}"
        print(f"| {x['name']} | {x['cls']} | {x['gain'][1]:g} ({x['gain'][0]:g}-{x['gain'][2]:g}) | {fmt(x['r'])} | {fmt(x['kl'])} | "
              f"{fmt(x['klr'][0])}-{fmt(x['klr'][1])} | {ra} |")
    for label, budget, spent in ((f"{budgets[0]:g} above today's build", budgets[0], 0.0),
                                 (f"{budgets[1]:g} from zero (the served shortcuts' {fmt(served)} taken off)", budgets[1], served)):
        used, gain, lo, hi, chosen, names = spent, 0.0, 0.0, 0.0, [], set()
        for x in rows:
            if x["gain"][1] <= 0 or x["excl"] & names or any(x["name"] in y["excl"] for y in chosen):
                continue
            if used + x["kl"] > budget:
                continue
            chosen.append(x); names.add(x["name"]); used += x["kl"]; gain += x["gain"][1]; lo += x["gain"][0]; hi += x["gain"][2]
        # Alternatives (one excludes another): swap a chosen one for a bigger-gain rival when the budget allows it.
        clash = lambda a, b: a["name"] in b["excl"] or b["name"] in a["excl"]
        for _ in range(len(rows)):
            best = None
            for x in chosen:
                for y in rows:
                    if y in chosen or y["gain"][1] <= x["gain"][1] or not clash(x, y):
                        continue
                    rest = [z for z in chosen if z is not x]
                    if any(clash(y, z) for z in rest) or used - x["kl"] + y["kl"] > budget:
                        continue
                    if best is None or y["gain"][1] - x["gain"][1] > best[2]:
                        best = (x, y, y["gain"][1] - x["gain"][1])
            if not best:
                break
            x, y, _ = best
            chosen[chosen.index(x)] = y
            used += y["kl"] - x["kl"]
        gain = sum(x["gain"][1] for x in chosen); lo = sum(x["gain"][0] for x in chosen); hi = sum(x["gain"][2] for x in chosen)
        t = step_ms - gain
        print(f"\n**Budget {label}:** {len(chosen)} candidates, {gain:.2f} ms a step ({lo:.2f}-{hi:.2f}), KL {fmt(used - spent)} of it new"
              f" (total {fmt(used)}); a {step_ms:g} ms step becomes {t:.2f}: {toks * step_ms / t:.0f} tok/s from {toks:g}, if acceptance holds.")
        for x in chosen:
            print(f"- {x['name']}: {x['gain'][1]:g} ms, KL {fmt(x['kl'])}")


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("cmd", nargs="?")
    ap.add_argument("--model", default=os.path.join(HERE, "model.toml"))
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--kl", default="0.004,0.015")
    ap.add_argument("--two", action="store_true")
    ap.add_argument("--step", type=float, default=15.53, help="ms a step now (the Coder, 23 Dec trace)")
    ap.add_argument("--toks", type=float, default=118.4, help="tok/s now")
    a = ap.parse_args()
    if a.cmd not in ("brackets", "predict", "sensitivity", "combine", "allocate"):
        sys.exit(__doc__)
    m = load(a.model)
    {"brackets": lambda: cmd_brackets(m), "predict": lambda: cmd_predict(m, a.budget), "combine": lambda: cmd_combine(m),
     "sensitivity": lambda: cmd_sensitivity(m, a.budget, a.n),
     "allocate": lambda: cmd_allocate(m, [float(x) for x in a.kl.split(",")], a.two, a.step, a.toks)}[a.cmd]()


if __name__ == "__main__":
    main()
