"""The main table of by-step.md, from model.py. Run: python3 -I main_table.py"""
import importlib.util, sys, math
spec = importlib.util.spec_from_file_location("m", __file__.replace("main_table.py", "model.py"))
m = importlib.util.module_from_spec(spec); sys.argv = ["x", "central"]; spec.loader.exec_module(m)
spec2 = importlib.util.spec_from_file_location("r", __file__.replace("main_table.py", "report.py"))
A = {  # what each row rests on, and how sure
 "token embedding": ("its error reaches every later router; embedding as large as one write", "low"),
 "n-gram layer output": ("its addition as large as one write (size unknown)", "low"),
 "hc read: normed streams N": ("four streams half-averaged by the read (mix 0.5)", "medium"),
 "hc read: low-rank d": ("a sigmoid passes 0.4 of a relative error in its input", "medium"),
 "hc read: element gates u": ("as N", "medium"),
 "hc write: gains a": ("a gain's error acts like an error in the block output, half-averaged", "medium"),
 "stream store after the write": ("an error relative to the whole stream at each of 96 writes, grown by the later layers", "medium"),
 "delta net: qkv projection": ("q, k and v errors add at the output (2.5x one)", "medium"),
 "delta net: conv and silu": ("as the qkv projection", "medium"),
 "delta net: z (output gate) projection": ("a sigmoid gate passes about half", "medium"),
 "delta net: decay input a": ("random decay errors average out over the memory span", "medium"),
 "delta net: write strength b": ("a write's error stays in the state, about 0.45 of it", "low"),
 "delta net: state, kept each token": ("an error put into the state at every token piles up over about 50 tokens (T_eff 100)", "low"),
 "delta net: output o": ("passes whole to the block output", "high"),
 "delta net: gated norm": ("passes whole", "high"),
 "delta net: out projection": ("is the block output", "high"),
 "router scores": ("the 10th and 11th scores are near-tied often enough to swap one expert per 0.5 tokens at 1 %", "low"),
 "experts: their shared input (one copy for all ten)": ("the same input error reaches all ten experts, so it doesn't average", "medium"),
 "routing weights": ("ten weights' errors average as the experts' outputs do", "medium"),
 "experts: gate and up": ("ten experts' independent errors average (cE2 0.43); gate and up both count", "medium"),
 "experts: silu(gate) x up": ("as above, once", "medium"),
 "experts: down": ("as above, once", "medium"),
 "shared expert: gate and up": ("the shared expert carries 0.4 of the block output", "medium"),
 "shared expert: act and down": ("as above", "medium"),
 "shared expert's gate": ("a sigmoid gate passes about half", "medium"),
 "MoE sum (routed + shared)": ("is the block output", "high"),
 "attention: q projection": ("a query error moves the scores by its size times their spread (sig_s^2 2)", "low"),
 "attention: gate projection": ("a sigmoid gate passes about half", "medium"),
 "attention: k (kept in cache)": ("as q: kept is no worse than fresh for iid errors (outliers aside)", "low"),
 "attention: v (kept in cache)": ("passes at its size", "medium"),
 "attention: scores": ("a relative error scales with each score's size, offset included", "low"),
 "attention: softmax weights": ("passes at its size", "medium"),
 "attention: output before o": ("passes whole", "high"),
 "attention: o projection": ("is the block output", "high"),
 "final read (to the output layer)": ("KL = 1.6 x relative^2; nothing after it chooses", "medium"),
 "logits": ("a relative error scales with the logits' size, offset included: 1/2 E[sum p(1-p) z^2] = 50", "low"),
 "MTP draft head": ("a wrong draft is rejected; the trunk alone decides the text", "high"),
}
agg = None
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    spec2.loader.exec_module(importlib.util.module_from_spec(spec2)) if False else None
# recompute directly
o = m.stack(m.par)
agg = {}
order = []
for (name, grp, k, res) in o["alone"]:
    if name not in agg:
        agg[name] = {"n": 0, "d": [0, 0, 0], "t": [0, 0, 0]}; order.append(name)
    a = agg[name]; a["n"] += 1
    for i, (sm, ch) in enumerate(res): a["d"][i] += sm + ch
    if k in m.KIND: a["t"][min(m.KIND[k][1] // 16, 2)] += sum(res[1])
    else: a["t"][0 if k <= 2 else 2] += sum(res[1])
first = ["token embedding", "n-gram layer output"]
order = first + [n for n in order if n not in first]
tot = [sum(a["d"][i] for a in agg.values()) for i in range(3)]
rank = {n: i + 1 for i, n in enumerate(sorted(agg, key=lambda n: -agg[n]["d"][1]))}
print("| # | Step | Places | KL at 0.001 | 0.002 | 0.004 | Share of 0.05 (at 0.001 / 0.004) | Grows as dose^ | Per place, x the output layer's input | Early / middle / late | Rank (1 = needs accuracy most) | Rests on | Confidence |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for i, n in enumerate(order, 1):
    a = agg[n]; d = a["d"]
    sh0, sh2 = 0.05 * d[0] / tot[0], 0.05 * d[2] / tot[2]
    beta = math.log(d[2] / d[0]) / math.log(4) if d[0] > 0 else float("nan")
    per = d[1] / a["n"] / (m.par["kappa"] * 0.002 ** 2)
    ts = sum(a["t"])
    th = " / ".join("%d" % round(100 * t / ts) for t in a["t"]) + " %" if ts else "-"
    b = "-" if math.isnan(beta) else "%.1f" % beta
    print(f"| {i} | {n} | {a['n']} | {d[0]:.1e} | {d[1]:.1e} | {d[2]:.1e} | {sh0:.4f} / {sh2:.4f} | {b} | {per:.0f} | {th} | {rank[n]} | {A[n][0]} | {A[n][1]} |")
print()
print("Totals at 0.001 / 0.002 / 0.004: %.4f / %.4f / %.4f; scale to 0.05: x%.1f / x%.1f / x%.1f" % (tot[0], tot[1], tot[2], 0.05/tot[0], 0.05/tot[1], 0.05/tot[2]))
