"""Second-order accuracy budget for Flash-Next Coder, by calculation step. Speed plays no part.

KL ~ 1/2 d^T F d at small errors (F the Fisher information of the next-token distribution). Here F is
not computed from the model: each step's Fisher weight is built from the architecture with stated
guesses (block gains, stream growth, mixing factors), so the output is a bracket and a ranking to test,
not a measurement. Two channels per step:
  smooth  KL = kappa * eps^2 * g^2 * Phi_k   (the error's relative size reaching the output layer)
  choice  every router downstream of the error swaps a near-tied 10th expert with probability
          proportional to the perturbation's size (not its square), so KL grows as eps, not eps^2.
Run: python3 -I model.py [low|central|high]   (prints tables used in by-step.md)
"""
import math, sys, json

CASE = sys.argv[1] if len(sys.argv) > 1 else "central"
P = {  # name: (low, central, high, what it is)
 "kappa":      (0.6, 1.6, 4.0,  "KL per unit relative^2 at the output layer's input: 1/2 sigma_z^2 (1 - sum p^2)"),
 "kappa_logit":(15, 50, 150,    "KL per unit relative^2 on the logits themselves: 1/2 E[sum p(1-p) z^2]"),
 "gamma":      (0.6, 0.9, 1.2,  "a block's relative output change per relative change of its input"),
 "p":          (1.0, 1.3, 2.0,  "stream norm^2 grows as (k+1)^p over the 97 writes"),
 "mix4":       (0.3, 0.5, 1.0,  "relative^2 left after the read averages four streams (1 = no averaging)"),
 "f_r":        (0.4, 0.6, 0.8,  "routed experts' share of the MoE block output^2 (rest: shared expert)"),
 "cE2":        (0.25, 0.43, 1.0,"relative^2 of the sum of ten experts per relative^2 on each (1/(1+9 rho))"),
 "zr":         (1.5, 2.0, 3.0,  "|10th router logit| over the router logits' spread"),
 "Nphi":       (21.7, 21.7, 21.7,"N phi(z_q): 256 experts, top 10 (25 at 512)"),
 "dswap":      (0.0006, 0.0015, 0.005, "block-output relative^2 from one 10th/11th swap: 2(1-rho_tie) w10^2 cE2 f_r / sum w^2"),
 "Tgdn":       (5, 50, 500,     "linear-attention state: mean T_eff/2 over heads (error kept in the state)"),
 "sig_s2":     (0.5, 2.0, 8.0,  "attention score spread^2 (q or k error -> output)"),
 "eta":        (0.6, 0.75, 1.0, "output error per weight error (activation-aware rounding < 1)"),
 "ngram_w":    (0.3, 1.0, 3.0,  "the n-gram layer's addition^2 over an average write^2"),
 "emb_w":      (0.3, 1.0, 3.0,  "embedding^2 over the first write^2"),
}
par = {k: v[{"low": 0, "central": 1, "high": 2}[CASE]] for k, v in P.items()}
# 'high' means high sensitivity everywhere; gamma, p and Tgdn read the other way for some steps,
# so the sweep below moves each input alone as well.

L = 48; NW = 96
def kinds():
    out = {}
    for l in range(L):
        out[2 * l + 1] = ("attn" if l % 4 == 3 else "gdn", l)
        out[2 * l + 2] = ("moe", l)
    return out
KIND = kinds()

def stream(par):
    H = [par["emb_w"]] + [0.0] * NW
    base = [(k + 1) ** par["p"] for k in range(NW + 1)]
    for k in range(1, NW + 1):
        H[k] = H[k - 1] + (base[k] - base[k - 1])
    W = [H[0]] + [H[k] - H[k - 1] for k in range(1, NW + 1)]
    return H, W

def propagate(par, H, W, k, D):
    """Absolute^2 perturbation after each write j >= k, starting with D at write k."""
    g2 = par["gamma"] ** 2
    Ds = {k: D}
    for j in range(k + 1, NW + 1):
        D = D * (1 + g2 * W[j] / H[j - 1])
        Ds[j] = D
    return Ds

def phi(par, H, W, k):
    """Final relative^2 per unit absolute^2 put in at write k."""
    return propagate(par, H, W, k, 1.0)[NW] / H[NW]

def swaps(par, H, W, k, Ds_unit, eps, g):
    """Expected KL/kappa from expert swaps at routers downstream of write k (choice channel).
    The perturbation is relative eps*g on write k's output; the router of MoE write j reads the
    stream after write j-1."""
    tot = 0.0
    for j in range(k + 1, NW + 1):
        if KIND[j][0] != "moe":
            continue
        rho = eps * g * math.sqrt(W[k] * Ds_unit[j - 1] / H[j - 1])
        P = min(par["Nphi"] * 1.13 * rho, 3.0)
        tot += P * par["dswap"] * W[j] * phi(par, H, W, j)
    return tot

def steps(par):
    """(name, group, write index, g^2, kind of channel). g^2: relative^2 of the block output per eps^2."""
    S = []
    mix, gam2, fr, fs, cE2 = par["mix4"], par["gamma"] ** 2, par["f_r"], 1 - par["f_r"], par["cE2"]
    S.append(("token embedding", "embedding", 0, 1.0, "out"))
    S.append(("n-gram layer output", "n-gram", 2, par["ngram_w"], "out"))
    for k in range(1, NW + 1):
        kind, l = KIND[k]
        S += [("hc read: normed streams N", "hc read", k, mix * gam2, "out"),
              ("hc read: low-rank d", "hc read", k, 0.16 * mix * gam2, "out"),
              ("hc read: element gates u", "hc read", k, mix * gam2, "out"),
              ("hc write: gains a", "hc write", k, mix, "out"),
              ("stream store after the write", "stream", k, None, "stream")]
        if kind == "gdn":
            S += [("delta net: qkv projection", "delta net", k, 2.5, "out"),
                  ("delta net: conv and silu", "delta net", k, 2.5, "out"),
                  ("delta net: z (output gate) projection", "delta net", k, 0.2, "out"),
                  ("delta net: decay input a", "delta net", k, 0.1, "out"),
                  ("delta net: write strength b", "delta net", k, 0.2, "out"),
                  ("delta net: state, kept each token", "delta net state", k, par["Tgdn"], "out"),
                  ("delta net: output o", "delta net", k, 1.0, "out"),
                  ("delta net: gated norm", "delta net", k, 1.0, "out"),
                  ("delta net: out projection", "delta net", k, 1.0, "out")]
        elif kind == "attn":
            S += [("attention: q projection", "attention", k, par["sig_s2"], "out"),
                  ("attention: gate projection", "attention", k, 0.25, "out"),
                  ("attention: k (kept in cache)", "attention KV", k, par["sig_s2"], "out"),
                  ("attention: v (kept in cache)", "attention KV", k, 1.0, "out"),
                  ("attention: scores", "attention", k, 1.5 * par["sig_s2"], "out"),
                  ("attention: softmax weights", "attention", k, 1.0, "out"),
                  ("attention: output before o", "attention", k, 1.0, "out"),
                  ("attention: o projection", "attention", k, 1.0, "out")]
        else:
            zr = par["zr"]
            S += [("router scores", "router", k, (zr * 0.93) ** 2 * cE2 * fr, "router"),
                  ("experts: their shared input (one copy for all ten)", "experts", k, 0.8 * fr, "out"),
                  ("routing weights", "routing", k, cE2 * fr, "out"),
                  ("experts: gate and up", "experts", k, 2 * cE2 * fr, "out"),
                  ("experts: silu(gate) x up", "experts", k, cE2 * fr, "out"),
                  ("experts: down", "experts", k, cE2 * fr, "out"),
                  ("shared expert: gate and up", "shared expert", k, 2 * fs, "out"),
                  ("shared expert: act and down", "shared expert", k, 2 * fs, "out"),
                  ("shared expert's gate", "shared expert", k, 0.25 * fs, "out"),
                  ("MoE sum (routed + shared)", "MoE sum", k, 1.0, "out")]
    S.append(("final read (to the output layer)", "output", NW + 1, 1.0, "final"))
    S.append(("logits", "logits", NW + 1, None, "logits"))
    S.append(("MTP draft head", "drafter", NW + 1, 0.0, "none"))
    return S

def evaluate(par, eps_of_step=None, doses=(0.001, 0.002, 0.004)):
    """KL of each step occurrence alone at each dose: smooth + choice channels."""
    H, W = stream(par)
    cache = {}
    def prop_unit(k):
        if k not in cache:
            Ds = propagate(par, H, W, k, 1.0)
            cache[k] = (Ds, Ds[NW] / H[NW])
        return cache[k]
    rows = []
    for (name, grp, k, g2, ch) in steps(par):
        res = []
        for eps in doses:
            if ch == "none":
                kl = 0.0
            elif ch == "logits":
                kl = par["kappa_logit"] * eps ** 2
            elif ch == "final":
                kl = par["kappa"] * eps ** 2
            else:
                kk = 2 if k == 2 else k
                Ds, ph = prop_unit(kk)
                if ch == "stream":
                    a = H[kk] / W[kk]           # in units of the write
                    smooth = eps ** 2 * a * W[kk] * ph
                    g = math.sqrt(a)
                else:
                    smooth = eps ** 2 * g2 * W[kk] * ph
                    g = math.sqrt(g2)
                choice = swaps(par, H, W, kk, Ds, eps, g)
                if ch == "router":   # its own choice: relative eps on the logits themselves
                    choice += min(par["Nphi"] * 1.13 * par["zr"] * eps, 3.0) * par["dswap"] * W[kk] * ph
                kl = par["kappa"] * (smooth + choice)
            res.append(kl)
        rows.append((name, grp, k, res))
    return rows

if __name__ == "__main__":
    rows = evaluate(par)
    by = {}
    for name, grp, k, res in rows:
        by.setdefault(name, [0, 0, 0, grp])
        for i in range(3):
            by[name][i] += res[i]
    tot = [sum(v[i] for v in by.values()) for i in range(3)]
    print("total KL at 0.001, 0.002, 0.004:", ["%.3g" % t for t in tot])
    for name, v in sorted(by.items(), key=lambda kv: -kv[1][1]):
        sh = [0.05 * v[i] / tot[i] for i in range(3)]
        beta = math.log(v[2] / v[0]) / math.log(4) if v[0] > 0 else float("nan")
        print(f"{name:42s} {v[0]:9.2e} {v[1]:9.2e} {v[2]:9.2e}  share {sh[0]:.4f} {sh[1]:.4f} {sh[2]:.4f}  beta {beta:.2f}")

# ---------------------------------------------------------------- the stack: weights, then calculation
# Relative output error each step gets from the pack's weights (layer 2) and from the served calculation
# (layer 3). Sources: weight_error_sim.py for the types; project records for which tensor has which type.
WT = {"q6_K": 0.0197, "q5_K": 0.0395, "q4_K": 0.0796, "iq4_nl": 0.0875, "iq4_xs": 0.0875,
      "iq3_s": 0.1226, "iq3_xxs": 0.1845, "iq2_s": 0.2614, "q2_0": 0.3946, "bf16": 0.0}
def spread(counts, l, n):
    """Type of layer l when `counts` (type: layers) are interleaved over n layers (an assumption)."""
    seq = []
    for t, c in counts:
        seq += [t] * c
    # interleave: sort by the fraction of the way through each type's run
    order = sorted(range(len(seq)), key=lambda i: ((i - sum(c for t, c in counts[:[t for t, _ in counts].index(seq[i])])) + 0.5)
                   / dict(counts)[seq[i]])
    return seq[order[l % n]]
GU = [("iq2_s", 20), ("iq3_xxs", 17), ("iq3_s", 10), ("iq4_xs", 1)]
DN = [("iq4_nl", 39), ("q2_0", 9)]
QKV = [("q6_K", 22), ("q5_K", 14)]
SSMO = [("q6_K", 29), ("q5_K", 7)]
ZG = [("q6_K", 14), ("q5_K", 22)]

def weight_err(name, l, gdn_i):
    e = None
    if name == "token embedding": e = WT["iq4_nl"]
    elif name == "n-gram layer output": e = WT["iq4_xs"]       # the table's type is not in the records
    elif name == "delta net: qkv projection": e = WT[spread(QKV, gdn_i, 36)]
    elif name == "delta net: z (output gate) projection": e = WT[spread(ZG, gdn_i, 36)]
    elif name == "delta net: out projection": e = WT[spread(SSMO, gdn_i, 36)]
    elif name in ("attention: q projection", "attention: gate projection", "attention: k (kept in cache)",
                  "attention: v (kept in cache)", "attention: o projection"): e = WT["q6_K"]
    elif name == "experts: gate and up": e = WT[spread(GU, l, 48)]
    elif name == "experts: down": e = WT[spread(DN, l, 48)]
    elif name in ("shared expert: gate and up", "shared expert: act and down"): e = WT["iq4_xs"]
    elif name == "final read (to the output layer)": e = WT["q6_K"]   # the output layer's weights act here
    return (e or 0.0) * par["eta"]

BF = 0.00167; I8 = 0.006; KV8 = 0.007; F16 = 0.00021
def calc_err(name):
    """The served calculation's error at each step, as relative rms at its output (int8 inputs are put
    at the output of the matmul they feed). Sources: injection/design.md and the repo's kernels."""
    i8 = {"delta net: qkv projection", "delta net: z (output gate) projection", "delta net: gated norm",
          "attention: q projection", "attention: gate projection", "attention: output before o",
          "shared expert: gate and up", "shared expert: act and down",
          "experts: their shared input (one copy for all ten)", "experts: silu(gate) x up"}
    kv = {"attention: k (kept in cache)", "attention: v (kept in cache)"}
    f16 = {"attention: scores", "attention: softmax weights"}
    f32 = {"delta net: state, kept each token", "logits", "MTP draft head"}
    if name in kv: return math.hypot(KV8, BF)
    if name in i8: return math.hypot(I8, BF)
    if name in f16: return F16
    if name in f32: return 0.0
    return BF

def stack(par):
    """Per step: KL alone at three doses; the weights' KL; the calculation's KL on top of the weights.
    The smooth channel adds; the choice channel is shared at every router: its swap count grows with the
    root of the summed squared perturbations, so a step's share is its square's share."""
    H, W = stream(par)
    occ = steps(par)
    gdn_seen = {}
    units = {}
    def unit(k):
        if k not in units:
            Ds = propagate(par, H, W, k, 1.0); units[k] = (Ds, Ds[NW] / H[NW])
        return units[k]
    routers = [j for j in range(1, NW + 1) if KIND[j][0] == "moe"]
    # rho^2 at each router from each occurrence, per unit eps^2; and the smooth KL per unit eps^2
    rec = []
    for (name, grp, k, g2, ch) in occ:
        kk = 2 if k == 2 else k
        if ch in ("none",):
            rec.append((name, grp, k, 0.0, {}, 0.0, 0.0)); continue
        if ch == "logits":
            rec.append((name, grp, k, par["kappa_logit"], {}, 0.0, calc_err(name))); continue
        if ch == "final":
            rec.append((name, grp, k, par["kappa"], {}, weight_err(name, 47, 0), calc_err(name))); continue
        Ds, ph = unit(kk)
        if ch == "stream":
            g2 = H[kk] / W[kk]
        smooth = par["kappa"] * g2 * W[kk] * ph
        r2 = {}
        for j in routers:
            if j > kk:
                r2[j] = g2 * W[kk] * Ds[j - 1] / H[j - 1]
        if ch == "router":
            r2[kk] = r2.get(kk, 0.0) + par["zr"] ** 2
        l = KIND.get(k, ("", 0))[1] if k in KIND else 0
        gi = gdn_seen.setdefault(l, len(gdn_seen)) if (k in KIND and KIND[k][0] == "gdn") else 0
        rec.append((name, grp, k, smooth, r2, weight_err(name, l, gi), calc_err(name)))
    # the choice channel's KL per swap at router j
    perswap = {j: par["kappa"] * par["dswap"] * W[j] * unit(j)[1] for j in routers}
    def choice_total(eps_of):
        rho2 = {j: 0.0 for j in routers}
        for i, r in enumerate(rec):
            e = eps_of(i)
            for j, v in r[4].items():
                rho2[j] += e * e * v
        return rho2
    def ckl(rho2):
        return sum(min(par["Nphi"] * 1.13 * math.sqrt(rho2[j]), 3.0) * perswap[j] for j in routers)
    out = {"alone": [], "weights": None, "calc": None}
    # alone at the doses (each occurrence alone)
    for i, r in enumerate(rec):
        res = []
        for eps in (0.001, 0.002, 0.004):
            sm = r[3] * eps * eps
            ch = sum(min(par["Nphi"] * 1.13 * eps * math.sqrt(v), 3.0) * perswap[j] for j, v in r[4].items())
            res.append((sm, ch))
        out["alone"].append((r[0], r[1], r[2], res))
    # weights, then calculation on top
    rw = choice_total(lambda i: rec[i][5]); rc = choice_total(lambda i: math.hypot(rec[i][5], rec[i][6]))
    Cw, Cwc = ckl(rw), ckl(rc)
    attrib_w, attrib_c = [], []
    for i, r in enumerate(rec):
        ew, ec = r[5], r[6]
        smw, smc = r[3] * ew * ew, r[3] * ec * ec
        chw = sum(min(par["Nphi"] * 1.13 * math.sqrt(rw[j]), 3.0) * perswap[j] * (ew * ew * v / rw[j])
                  for j, v in r[4].items() if rw[j] > 0)
        chc = sum((min(par["Nphi"] * 1.13 * math.sqrt(rc[j]), 3.0) - min(par["Nphi"] * 1.13 * math.sqrt(rw[j]), 3.0))
                  * perswap[j] * (ec * ec * v / (rc[j] - rw[j])) for j, v in r[4].items() if rc[j] > rw[j])
        attrib_w.append((r[0], r[1], r[2], smw, chw)); attrib_c.append((r[0], r[1], r[2], smc, chc))
    # the calculation alone against full precision (no weight error)
    r0 = choice_total(lambda i: rec[i][6])
    attrib_c0 = []
    for i, r in enumerate(rec):
        ec = r[6]
        ch0 = sum(min(par["Nphi"] * 1.13 * math.sqrt(r0[j]), 3.0) * perswap[j] * (ec * ec * v / r0[j])
                  for j, v in r[4].items() if r0[j] > 0)
        attrib_c0.append((r[0], r[1], r[2], r[3] * ec * ec, ch0))
    out["weights"], out["calc"], out["calc_alone"] = attrib_w, attrib_c, attrib_c0
    return out
