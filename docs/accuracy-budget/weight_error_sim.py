"""Relative rms weight error of each GGUF block type, by simulation.

Weights: Student-t (nu=6) values, a stand-in for trained weights (heavier tails than Gaussian).
Quantiser: best scale per block from a search (no importance matrix, no error feedback), grids
from vendor/libquant/lq_ggml_tables.cpp (ggml's own tables). Sub-block scales are kept continuous,
which flatters the K and IQ types by a few per cent. Output: ||W - Q(W)|| / ||W||.
Run: python3 -I weight_error_sim.py PATH/TO/lq_ggml_tables.cpp
"""
import re, sys
import numpy as np

rng = np.random.default_rng(1)
N = 1 << 15
W = rng.standard_t(6, N).astype(np.float64)

src = open(sys.argv[1]).read()
def table(name):
    m = re.search(r"GGML_TABLE_BEGIN\([^,]+,\s*%s\s*,[^)]*\)(.*?)GGML_TABLE_END" % name, src, re.S)
    return [int(v, 0) for v in re.findall(r"0x[0-9a-fA-F]+|-?\d+", m.group(1))]

def grid(name, dim):
    ent = table(name)
    g = np.array([[(e >> (8 * i)) & 0xFF for i in range(dim)] for e in ent], dtype=np.float64)
    return g

def rel(Q):
    return np.linalg.norm(W - Q) / np.linalg.norm(W)

def blocks(x, b):
    return x.reshape(-1, b)

def scalar_levels(levels, b, tries=np.linspace(0.5, 1.3, 41)):
    """Nearest of `levels` (already in units of d) per block of b, best d by search."""
    X = blocks(W, b)
    L = np.asarray(levels, dtype=np.float64)
    best = None; besterr = None
    amax = np.abs(X).max(1, keepdims=True)
    for t in tries:
        d = amax / np.abs(L).max() * t
        idx = np.abs(X[:, :, None] / d[:, :, None] - L[None, None, :]).argmin(2)
        Q = L[idx] * d
        e = ((X - Q) ** 2).sum(1)
        if best is None:
            best, besterr = Q, e
        else:
            m = e < besterr
            best[m], besterr[m] = Q[m], e[m]
    return best.reshape(-1)

def asym(bits, b):
    """x ~ d*q - m, q in 0..2^bits-1 (q4_K, q5_K style), min/max with a search over the range."""
    X = blocks(W, b); n = 2 ** bits - 1
    lo, hi = X.min(1, keepdims=True), X.max(1, keepdims=True)
    best = None; besterr = None
    for a in np.linspace(0.0, 0.25, 11):
        for c in np.linspace(0.0, 0.25, 11):
            l2, h2 = lo * (1 - a), hi * (1 - c)
            d = (h2 - l2) / n
            q = np.clip(np.rint((X - l2) / d), 0, n)
            Q = q * d + l2
            e = ((X - Q) ** 2).sum(1)
            if best is None: best, besterr = Q, e
            else:
                m = e < besterr; best[m], besterr[m] = Q[m], e[m]
    return best.reshape(-1)

def vq(g, gdim, sub, parity, tries=np.linspace(0.6, 1.4, 25)):
    """Grid VQ: groups of gdim magnitudes from grid g, signs from the weights (with even parity
    over 8 values when `parity`), one scale per sub-block of `sub`, best scale by search."""
    X = blocks(W, sub)
    A = np.abs(X); S = np.sign(X); S[S == 0] = 1
    nb = X.shape[0]
    gmax = g.max()
    best = None; besterr = None
    for t in tries:
        d = (A.max(1, keepdims=True) / gmax) * t
        Y = (A / d).reshape(-1, gdim)                    # groups of magnitudes in grid units
        dist = ((Y[:, None, :] - g[None, :, :]) ** 2).sum(2)   # [groups, G]
        Qm = None
        if parity:
            per8 = 8 // gdim
            neg = (S.reshape(-1, 8) < 0).sum(1) % 2       # odd count of negatives in 8
            # cost of flipping one value's sign, per group: 4*min_j y_j*g_j
            flip = 4 * (Y[:, None, :] * g[None, :, :]).min(2)   # [groups, G]
            if per8 == 1:
                cost = dist + neg[:, None] * flip
                k = cost.argmin(1)
                Gq = g[k]; Sq = S.reshape(-1, 8).copy()
                j = (Y * Gq).argmin(1)
                rows = np.nonzero(neg)[0]
                Sq[rows, j[rows]] *= -1
            else:   # two 4-dim groups share one parity over 8: flip in the cheaper group
                k = dist.argmin(1)
                Gq = g[k]
                Sq = S.reshape(-1, 8).copy()
                Yp = Y.reshape(-1, 8); Gp = Gq.reshape(-1, 8)
                j = (Yp * Gp).argmin(1)
                rows = np.nonzero(neg)[0]
                Sq[rows, j[rows]] *= -1
            Qm = (Gq.reshape(-1, sub) * d) * Sq.reshape(-1, sub)
        else:
            k = dist.argmin(1)
            Qm = (g[k].reshape(-1, sub) * d) * S
        e = ((X - Qm) ** 2).sum(1)
        if best is None: best, besterr = Qm, e
        else:
            m = e < besterr; best[m], besterr[m] = Qm[m], e[m]
    return best.reshape(-1)

res = {}
res["q8_0 (8.5 bpw)"] = rel(scalar_levels(np.arange(-127, 128), 32))
res["q6_K (6.56)"] = rel(scalar_levels(np.arange(-32, 32), 16))
res["q5_K (5.5)"] = rel(asym(5, 32))
res["q4_K (4.5)"] = rel(asym(4, 32))
res["q3_K (3.44)"] = rel(scalar_levels(np.arange(-4, 4), 16))
iq4 = np.array(table("kvalues_iq4nl"), dtype=np.float64)
res["iq4_nl (4.5)"] = rel(scalar_levels(iq4, 32))
res["iq4_xs (4.25)"] = rel(scalar_levels(iq4, 32))
res["q2_0 (2.25)"] = rel(scalar_levels(np.array([-1, 0, 1, 2.0]), 64))
res["iq3_s (3.44)"] = rel(vq(grid("iq3s_grid", 4), 4, 16, False))
res["iq3_xxs (3.06)"] = rel(vq(grid("iq3xxs_grid", 4), 4, 32, True))
res["iq2_s (2.56)"] = rel(vq(grid("iq2s_grid", 8), 8, 16, False))
res["iq2_xs (2.31)"] = rel(vq(grid("iq2xs_grid", 8), 8, 16, True))
res["iq2_xxs (2.06)"] = rel(vq(grid("iq2xxs_grid", 8), 8, 32, True))
# floating formats on the same values
def fround(x, m):
    e = np.floor(np.log2(np.abs(x) + 1e-300)); q = 2.0 ** (e - m)
    return np.round(x / q) * q
res["bf16"] = rel(fround(W, 7)); res["f16"] = rel(fround(W, 10)); res["e4m3 (no range)"] = rel(fround(W, 3))
for k, v in res.items():
    print(f"{k:18s} {100*v:7.3f} %")
