"""Ranges: each input of model.P moved alone to its low and high end.
Predictions for the PC's calibration runs, from model.py (central, low and high cases).
Run: python3 -I predictions.py"""
import importlib.util, sys, math
spec = importlib.util.spec_from_file_location("m", __file__.replace("predictions.py", "model.py"))
m = importlib.util.module_from_spec(spec); sys.argv = ["x", "central"]; spec.loader.exec_module(m)

def one(par, name, layer, eps, all_layers=False):
    layers = layer if isinstance(layer, (set, frozenset)) else None
    H, W = m.stream(par)
    tot_s = tot_c = 0.0; swaps_here = None
    for (n, grp, k, g2, ch) in m.steps(par):
        if n != name: continue
        if layers is not None:
            if k not in m.KIND or m.KIND[k][1] not in layers: continue
        elif not all_layers and (k not in m.KIND or m.KIND[k][1] != layer): continue
        if ch == "logits":
            tot_s += par["kappa_logit"] * eps * eps; continue
        kk = 2 if k == 2 else k
        Ds = m.propagate(par, H, W, kk, 1.0); ph = Ds[m.NW] / H[m.NW]
        if ch == "logits":
            tot_s += par["kappa_logit"] * eps * eps; continue
        if ch == "stream": g2 = H[kk] / W[kk]
        tot_s += par["kappa"] * eps * eps * g2 * W[kk] * ph
        tot_c += par["kappa"] * m.swaps(par, H, W, kk, Ds, eps, math.sqrt(g2))
        if ch == "router":
            Pown = min(par["Nphi"] * 1.13 * par["zr"] * eps, 3.0)
            tot_c += par["kappa"] * Pown * par["dswap"] * W[kk] * ph
            swaps_here = Pown
    return tot_s, tot_c, swaps_here

base = dict(m.par)
sweep = []
for key, (l, c, h, _) in m.P.items():
    for v in (l, h):
        p = dict(base); p[key] = v; sweep.append(p)
E8, L8 = frozenset(range(8)), frozenset(range(40, 48))
tests = [
    ("delta net: out projection", "all", [0.01, 0.02, 0.04], True),
    ("delta net: out projection", E8, [0.01, 0.04], False),
    ("delta net: out projection", L8, [0.01, 0.04], False),
    ("delta net: qkv projection", "all", [0.01, 0.04], True),
    ("router scores", "all", [0.003, 0.01, 0.03], True),
    ("experts: down", "all", [0.01, 0.02, 0.04], True),
    ("experts: their shared input (one copy for all ten)", "all", [0.006, 0.012, 0.024], True),
    ("attention: q projection", "all", [0.01, 0.04], True),
    ("attention: k (kept in cache)", "all", [0.01, 0.04], True),
    ("attention: v (kept in cache)", "all", [0.01, 0.04], True),
    ("delta net: out projection", 1, [0.01, 0.02, 0.04], False),
    ("delta net: out projection", 24, [0.01, 0.02, 0.04], False),
    ("delta net: out projection", 46, [0.01, 0.02, 0.04], False),
    ("router scores", 24, [0.003, 0.01, 0.03], False),
    ("attention: q projection", 23, [0.01, 0.04], False),
    ("attention: k (kept in cache)", 23, [0.01, 0.04], False),
    ("stream store after the write", None, [0.0033, 0.0067, 0.0134], True),
    ("experts: down", 24, [0.01, 0.04], False),
    ("logits", None, [0.005, 0.01, 0.02], True),
]
for name, layer, doses, al in tests:
    for eps in doses:
        s0, c0, sw0 = one(base, name, layer, eps, al)
        cs = (s0 + c0, s0, c0, sw0)
        vals = [sum(one(p, name, layer, eps, al)[:2]) for p in sweep]
        out = [cs, (min(vals),), (max(vals),)]
        sw = f", swaps a token at that router {cs[3]:.2f}" if cs[3] is not None else ""
        lab = "all" if layer == "all" else ("0-7" if layer == E8 else ("40-47" if layer == L8 else str(layer)))
        print(f"{name:32s} layers {lab:5s} {100*eps:5.2f} %: mean KL {cs[0]:.2e} (smooth {cs[1]:.1e}, swaps {cs[2]:.1e}); range {out[1][0]:.1e} to {out[2][0]:.1e}{sw}")
