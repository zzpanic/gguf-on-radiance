#!/usr/bin/env python3
"""tests/stock_folds_check.py: CPU checks for the two same-bits folds over Radiance's kernels (stock-kernels push, 24 Dec).

G4R_GDN_RG (g4r_gdn_ru.hip): the update stores value head hv at ho = (hv % (H / ng)) * ng + hv / (H / ng). That has to be where
g4r_ssm_regroup (g4r_kernels.hip) moves it: y head p takes x head (p % ng) * (H / ng) + p / ng. Checked for every H up to 128 and
every ng dividing it, as a whole permutation and on a made-up output array.

G4R_HC=4 (g4r_hc.hip): the fold makes h' = f2bf(bf16(h) + g * bf16(y)) one value at a time where Radiance's hc_write_kernel packs
eight with f2bf8 (pairs through f2bf2). Both round by adding 0x8000 and keeping the top half; checked on 200,000 float pairs,
including ties, that a pair packed by f2bf2 holds the two halves f2bf gives. The float arithmetic itself is the same expression
(one multiply, one add, -ffp-contract=off) in both, so it isn't simulated. Standard library only; seconds."""
import random
import struct
import sys

bad = 0

# ---- the regroup map
for H in range(1, 129):
    for ng in range(1, H + 1):
        if H % ng:
            continue
        per = H // ng
        regroup_from = [(p % ng) * per + p // ng for p in range(H)]          # y head p <- x head
        fold_to = [(hv % per) * ng + hv // per for hv in range(H)]           # x head hv -> stored head
        if sorted(fold_to) != list(range(H)):
            print(f"H {H} ng {ng}: the fold's map is not a permutation"); bad += 1; continue
        for p in range(H):
            if fold_to[regroup_from[p]] != p:
                print(f"H {H} ng {ng}: head {p} differs"); bad += 1; break
# a made-up [T, H, V] output, both ways, at 32 value heads in 16 key groups (Qwen3-Next's split) and at 48 in 16
for H, ng, V, T in ((32, 16, 128, 3), (48, 16, 128, 2)):
    per = H // ng
    rnd = random.Random(H)
    o = [[[rnd.getrandbits(16) for _ in range(V)] for _ in range(H)] for _ in range(T)]
    y_stock = [[o[t][(p % ng) * per + p // ng] for p in range(H)] for t in range(T)]
    y_fold = [[None] * H for _ in range(T)]
    for t in range(T):
        for hv in range(H):
            y_fold[t][(hv % per) * ng + hv // per] = o[t][hv]
    if y_fold != y_stock:
        print(f"H {H} ng {ng}: the folded store differs from update + regroup"); bad += 1

# ---- f2bf against f2bf2's halves
def bits(f):
    return struct.unpack("<I", struct.pack("<f", f))[0]
def f2bf(u):
    return ((u + 0x8000) & 0xFFFFFFFF) >> 16
def f2bf2(ua, ub):          # __builtin_amdgcn_perm(ub + 0x8000, ua + 0x8000, 0x07060302): {b_hi16, a_hi16}
    a = (ua + 0x8000) & 0xFFFFFFFF
    b = (ub + 0x8000) & 0xFFFFFFFF
    return ((b >> 16) << 16) | (a >> 16)
rnd = random.Random(7)
for i in range(200000):
    if i % 4 == 0:      # ties: the discarded half exactly 0x8000
        ua = (rnd.getrandbits(16) << 16) | 0x8000
        ub = (rnd.getrandbits(16) << 16) | 0x8000
    else:
        ua = bits(rnd.uniform(-8, 8)); ub = bits(rnd.gauss(0, 1e-3))
    w = f2bf2(ua, ub)
    if (w & 0xFFFF) != f2bf(ua) or (w >> 16) != f2bf(ub):
        print(f"f2bf2 {ua:08x} {ub:08x} -> {w:08x}, f2bf {f2bf(ua):04x} {f2bf(ub):04x}"); bad += 1; break

print("stock folds: all same" if not bad else f"stock folds: {bad} FAILED")
sys.exit(1 if bad else 0)
