"""Tables for by-step.md from model.py. Run: python3 -I report.py > tables.md"""
import importlib.util, sys, math, copy
spec = importlib.util.spec_from_file_location("m", __file__.replace("report.py", "model.py"))
m = importlib.util.module_from_spec(spec); sys.argv = ["x", "central"]; spec.loader.exec_module(m)
base = dict(m.par)

def by_step(par):
    o = m.stack(par)
    agg = {}
    for (name, grp, k, res) in o["alone"]:
        a = agg.setdefault(name, {"n": 0, "dose": [0, 0, 0], "sm": [0, 0, 0], "third": [0, 0, 0], "k": k})
        a["n"] += 1
        for i, (sm, ch) in enumerate(res):
            a["dose"][i] += sm + ch; a["sm"][i] += sm
        if k in m.KIND:
            a["third"][min(m.KIND[k][1] // 16, 2)] += res[1][0] + res[1][1]
        else:
            a["third"][0 if k <= 2 else 2] += res[1][0] + res[1][1]
    for key in ("weights", "calc", "calc_alone"):
        for (name, grp, k, sm, ch) in o[key]:
            agg[name].setdefault(key, 0.0); agg[name][key] += sm + ch
    return agg

def table(par):
    agg = by_step(par)
    tot = [sum(a["dose"][i] for a in agg.values()) for i in range(3)]
    ref = par["kappa"]  # KL of the same eps at the output layer's input, per eps^2
    return agg, tot

agg, tot = table(base)
order = ["token embedding", "n-gram layer output"]
seen = set(order)
for (name, grp, k, g2, ch) in m.steps(base):
    if name not in seen:
        order.append(name); seen.add(name)
print("Total KL, every step alone summed, at 0.001 / 0.002 / 0.004:", " / ".join("%.3g" % t for t in tot))
print()
print("| # | Step | Places | KL at 0.001 | 0.002 | 0.004 | Share of 0.05 at 0.001 | 0.002 | 0.004 | Exponent | Per place, x the output layer's input | Early / middle / late layers |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
rows = []
for i, name in enumerate(order, 1):
    a = agg[name]
    sh = [0.05 * a["dose"][j] / tot[j] for j in range(3)]
    beta = math.log(a["dose"][2] / a["dose"][0]) / math.log(4) if a["dose"][0] > 0 else float("nan")
    per = a["dose"][1] / a["n"] / (base["kappa"] * 0.002 ** 2) if a["n"] else 0
    th = a["third"]; ts = sum(th)
    thirds = " / ".join("%d" % round(100 * t / ts) for t in th) + " %" if ts > 0 else "-"
    rows.append((name, a, sh, beta, per))
    print(f"| {i} | {name} | {a['n']} | {a['dose'][0]:.2e} | {a['dose'][1]:.2e} | {a['dose'][2]:.2e} | {sh[0]:.4f} | {sh[1]:.4f} | {sh[2]:.4f} | {beta:.2f} | {per:.0f} | {thirds} |")

print()
print("Stack (central): weights' KL, then the calculation's on top, and the calculation alone against full precision")
W = sum(a.get("weights", 0) for a in agg.values()); C = sum(a.get("calc", 0) for a in agg.values()); C0 = sum(a.get("calc_alone", 0) for a in agg.values())
print(f"weights {W:.4g}; calculation on top {C:.4g}; calculation alone {C0:.4g}")
print("| Step | Weights | Calculation on top of the weights | Calculation alone | Cumulative (weights + calculation, in this order) |")
print("|---|---|---|---|---|")
cum = 0.0
for name in order:
    a = agg[name]; w = a.get("weights", 0); c = a.get("calc", 0); c0 = a.get("calc_alone", 0)
    cum += w + c
    print(f"| {name} | {w:.2e} | {c:.2e} | {c0:.2e} | {cum:.4f} |")

# robustness: rank of each step at 0.002 as each input moves alone to its ends
print()
print("Robustness: rank at dose 0.002 (1 = needs accuracy most), central and each input at its low and high end")
ranks = {}
def rankof(par):
    ag, t = table(par)
    srt = sorted(ag, key=lambda n: -ag[n]["dose"][1])
    return {n: srt.index(n) + 1 for n in srt}, ag, t
r0, _, _ = rankof(base)
lo = {n: r0[n] for n in r0}; hi = {n: r0[n] for n in r0}
moves = {}
for key, (l, c, h, _) in m.P.items():
    for v in (l, h):
        p = dict(base); p[key] = v
        r, _, _ = rankof(p)
        for n in r:
            lo[n] = min(lo[n], r[n]); hi[n] = max(hi[n], r[n])
            if abs(r[n] - r0[n]) >= 3:
                moves.setdefault(n, set()).add(key)
print("| Step | Rank | Range of ranks | Inputs that move it 3 places or more |")
print("|---|---|---|---|")
for n in sorted(r0, key=lambda n: r0[n]):
    print(f"| {n} | {r0[n]} | {lo[n]}-{hi[n]} | {', '.join(sorted(moves.get(n, []))) or '-'} |")

# the choice channel weaker (dswap low) and the analytic strong: totals
for v in (m.P["dswap"][0] / 10, m.P["dswap"][0], m.P["dswap"][2]):
    p = dict(base); p["dswap"] = v
    ag, t = table(p)
    W = sum(a.get("weights", 0) for a in ag.values()); C0 = sum(a.get("calc_alone", 0) for a in ag.values()); C = sum(a.get("calc", 0) for a in ag.values())
    print(f"dswap {v:g}: alone-total {t[0]:.3g}/{t[1]:.3g}/{t[2]:.3g}, weights {W:.3g}, calc alone {C0:.3g}, calc on weights {C:.3g}")
