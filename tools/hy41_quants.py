#!/usr/bin/env python3
"""ISTA-DASLab's four Hy4.1-flash GGUF builds: which block type each tensor has, what each weighs, and how much system RAM each needs
beside one 32 GB R9700.

    tools/hy41_quants.py types     the types of each build, by part of the model, and which have a kernel here
    tools/hy41_quants.py sizes     GiB of each build by part, against the publisher's file sizes
    tools/hy41_quants.py ram       the memory tables of docs/SERVE.md, Hy4.1-flash section (between its ram-hy41 marks)
    tools/hy41_quants.py check     the type counts against the counts in each allocation file's header

The types are copied from the publisher's tensor-allocation files (ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF, commit c7fc5b4f, read 27-28 Dec
2026); `check` proves each table against its file's own count of every type. Shapes are from the model's config (docs/attempts/
2026-12-28-hy41-flash.md). The system RAM sum and its constants are under ram(); which of its figures were measured is said there."""
import sys
from collections import Counter

# bytes a block, values a block
BLOCK = {"q1_0": (18, 128), "iq2_xxs": (66, 256), "iq2_xs": (74, 256), "iq2_s": (82, 256), "q2_K": (84, 256), "iq3_xxs": (98, 256),
         "iq3_s": (110, 256), "q3_K": (110, 256), "iq4_xs": (136, 256), "q4_K": (144, 256), "q5_K": (176, 256), "q8_0": (34, 32),
         "bf16": (2, 1), "f32": (4, 1)}


def bpw(t):
    b, n = BLOCK[t]
    return 8 * b / n


# Per build: one line a layer, "LAYER gate up down attn_gate attn_output" for the routed experts and the two wide attention rows; layer 0 has
# no routed experts. Then the output layer. Everything else is the same type in all four builds: attn_q_b and the shared expert q8_0;
# attn_q_a, attn_kv_a_mqa, attn_k_b, attn_v_b, the latent in and out of the experts (ffn_routed_*), layer 0's dense FFN, the embedding and
# the lookup table bf16; router, norms, hyper-connections and indexer f32 or bf16.
BUILDS = {
    "IQ2_XXS": ("2.25", 44.41, {"BF16": 307, "F32": 700, "IQ2_S": 16, "IQ2_XS": 29, "IQ2_XXS": 48, "IQ3_S": 1, "IQ3_XXS": 3, "IQ4_XS": 59,
                                "Q1_0": 27, "Q4_K": 25, "Q8_0": 165}, """
0 - - - iq4_xs q4_K
1 q1_0 q1_0 q1_0 iq4_xs iq4_xs
2 q1_0 q1_0 q1_0 iq4_xs iq4_xs
3 q1_0 q1_0 q1_0 iq4_xs iq4_xs
4 q1_0 q1_0 q1_0 iq4_xs iq4_xs
5 q1_0 q1_0 iq2_xxs iq4_xs iq4_xs
6 q1_0 q1_0 q1_0 iq4_xs iq4_xs
7 q1_0 q1_0 iq2_xxs iq4_xs iq4_xs
8 iq2_xxs iq2_xxs iq2_xxs iq4_xs iq4_xs
9 iq2_xxs iq2_xxs iq2_xxs iq4_xs q4_K
10 iq2_xxs iq2_xxs q1_0 iq4_xs iq4_xs
11 q1_0 q1_0 q1_0 iq4_xs iq4_xs
12 iq2_xxs iq2_xxs iq2_xxs q4_K iq4_xs
13 q1_0 q1_0 iq2_xxs iq4_xs q4_K
14 q1_0 q1_0 iq2_xxs iq4_xs iq4_xs
15 iq2_xxs iq2_xxs iq2_xxs iq4_xs iq4_xs
16 iq2_xxs iq2_xxs iq2_xxs iq4_xs q4_K
17 iq2_xxs iq2_xxs iq2_xxs iq4_xs q4_K
18 iq2_xxs iq2_xxs iq2_xs iq4_xs iq4_xs
19 iq2_xxs iq2_xxs iq2_xs iq4_xs iq4_xs
20 iq2_xxs iq2_xxs iq2_xxs iq4_xs iq4_xs
21 iq2_xs iq2_xs iq2_xs q4_K q4_K
22 iq2_xxs iq2_xxs iq2_xxs q4_K q4_K
23 iq2_xs iq2_xs iq2_s iq4_xs iq4_xs
24 iq2_xs iq2_xs iq2_s iq4_xs q4_K
25 iq2_xs iq2_xs iq2_xs iq4_xs q4_K
26 iq2_xxs iq2_xxs iq2_xxs iq4_xs q4_K
27 iq2_s iq2_s iq2_s q4_K iq4_xs
28 iq2_s iq2_s iq3_xxs iq4_xs q4_K
29 iq2_xs iq2_xs iq2_s q4_K iq4_xs
30 iq2_xxs iq2_xxs iq2_s q4_K q4_K
31 iq2_xs iq2_xs iq2_xs iq4_xs iq4_xs
32 iq2_xs iq2_xs iq2_s iq4_xs iq4_xs
33 iq2_s iq2_s iq2_xs iq4_xs iq4_xs
34 iq3_xxs iq3_xxs iq2_xs iq4_xs iq4_xs
35 iq2_xs iq2_xs iq2_xs q4_K q4_K
36 iq2_xs iq2_xs iq2_xxs iq4_xs q4_K
37 iq2_xxs iq2_xxs iq2_xxs iq4_xs q4_K
38 iq2_xxs iq2_xxs iq2_xs iq4_xs iq4_xs
39 iq2_xxs iq2_xxs iq2_s iq4_xs q4_K
40 iq2_xs iq2_xs iq2_s q4_K iq4_xs
41 iq2_s iq2_s iq2_xxs iq4_xs q4_K
output iq3_s"""),
    "IQ2_S": ("2.75", 54.10, {"BF16": 307, "F32": 700, "IQ2_S": 34, "IQ2_XS": 14, "IQ2_XXS": 31, "IQ3_S": 16, "IQ3_XXS": 21, "IQ4_XS": 66,
                              "Q1_0": 7, "Q4_K": 19, "Q8_0": 165}, """
0 - - - iq4_xs q4_K
1 q1_0 q1_0 iq2_xxs iq4_xs iq4_xs
2 q1_0 q1_0 q1_0 iq4_xs iq4_xs
3 q1_0 q1_0 iq2_xxs iq4_xs iq4_xs
4 iq2_xxs iq2_xxs iq2_xxs iq4_xs iq4_xs
5 iq2_xxs iq2_xxs iq2_xxs iq4_xs iq4_xs
6 iq2_xxs iq2_xxs iq2_xxs iq4_xs iq4_xs
7 iq2_xxs iq2_xxs iq2_xs iq4_xs iq4_xs
8 iq2_xxs iq2_xxs iq2_xxs iq4_xs iq4_xs
9 iq2_s iq2_s iq2_xs iq4_xs iq4_xs
10 iq2_xxs iq2_xxs iq2_xs iq4_xs iq4_xs
11 iq2_xxs iq2_xxs iq2_xs iq4_xs iq4_xs
12 iq2_xs iq2_xs iq2_xs iq4_xs iq4_xs
13 iq2_xxs iq2_xxs iq2_xxs iq4_xs iq4_xs
14 iq2_xxs iq2_xxs iq2_xxs iq4_xs iq4_xs
15 iq2_xxs iq2_xxs iq2_xxs iq4_xs q4_K
16 iq2_s iq2_s iq2_s iq4_xs iq4_xs
17 iq2_s iq2_s iq2_s iq4_xs q4_K
18 iq3_xxs iq3_xxs iq2_s iq4_xs iq4_xs
19 iq2_s iq2_s iq2_s iq4_xs iq4_xs
20 iq3_xxs iq3_xxs iq3_s iq4_xs q4_K
21 iq2_s iq2_s iq2_s iq4_xs iq4_xs
22 iq2_xs iq2_xs iq2_s iq4_xs q4_K
23 iq2_s iq2_s iq3_s iq4_xs iq4_xs
24 iq2_xs iq2_xs iq3_s iq4_xs q4_K
25 iq3_xxs iq3_xxs iq3_s iq4_xs q4_K
26 iq3_xxs iq3_xxs iq3_xxs iq4_xs q4_K
27 iq2_s iq2_s iq3_s q4_K iq4_xs
28 iq3_s iq3_s iq3_s q4_K q4_K
29 iq3_s iq3_s iq3_xxs iq4_xs iq4_xs
30 iq3_s iq3_s iq3_xxs q4_K q4_K
31 iq3_xxs iq3_xxs iq2_s iq4_xs iq4_xs
32 iq2_s iq2_s iq3_s iq4_xs iq4_xs
33 iq3_xxs iq3_xxs iq3_xxs iq4_xs iq4_xs
34 iq3_xxs iq3_xxs iq2_s iq4_xs iq4_xs
35 iq2_s iq2_s iq3_xxs q4_K q4_K
36 iq2_s iq2_s iq3_s iq4_xs q4_K
37 iq2_xxs iq2_xxs iq2_xs iq4_xs q4_K
38 iq2_xs iq2_xs iq3_xxs iq4_xs iq4_xs
39 iq2_s iq2_s iq2_s iq4_xs q4_K
40 iq2_s iq2_s iq3_xxs q4_K iq4_xs
41 iq3_s iq3_s iq2_s iq4_xs iq4_xs
output iq4_xs"""),
    "Q2_K_XL": ("3.00", 58.93, {"BF16": 307, "F32": 700, "IQ4_XS": 58, "Q2_K": 101, "Q3_K": 22, "Q4_K": 26, "Q5_K": 1, "Q8_0": 165}, """
0 - - - iq4_xs iq4_xs
1 q2_K q2_K q2_K q4_K q4_K
2 q2_K q2_K q2_K iq4_xs iq4_xs
3 q2_K q2_K q2_K iq4_xs iq4_xs
4 q2_K q2_K q2_K iq4_xs iq4_xs
5 q2_K q2_K q2_K iq4_xs q4_K
6 q2_K q2_K q2_K iq4_xs iq4_xs
7 q2_K q2_K q2_K iq4_xs iq4_xs
8 q2_K q2_K q2_K iq4_xs iq4_xs
9 q2_K q2_K q2_K q4_K iq4_xs
10 q2_K q2_K q2_K iq4_xs iq4_xs
11 q2_K q2_K q2_K iq4_xs iq4_xs
12 q2_K q2_K q2_K iq4_xs iq4_xs
13 q2_K q2_K q2_K iq4_xs q4_K
14 q2_K q2_K q2_K iq4_xs iq4_xs
15 q2_K q2_K q2_K iq4_xs iq4_xs
16 q2_K q2_K q2_K iq4_xs iq4_xs
17 q2_K q2_K q2_K iq4_xs q4_K
18 q2_K q2_K q2_K iq4_xs iq4_xs
19 q2_K q2_K q2_K iq4_xs iq4_xs
20 q2_K q2_K q3_K iq4_xs q4_K
21 q2_K q2_K q2_K q4_K q4_K
22 q2_K q2_K q5_K q4_K q4_K
23 q3_K q3_K q3_K iq4_xs iq4_xs
24 q2_K q2_K q3_K iq4_xs q4_K
25 q3_K q3_K q3_K iq4_xs q4_K
26 q2_K q2_K q2_K iq4_xs q4_K
27 q2_K q2_K q2_K iq4_xs q4_K
28 q3_K q3_K q3_K iq4_xs q4_K
29 q3_K q3_K q3_K q4_K iq4_xs
30 q2_K q2_K q2_K q4_K q4_K
31 q2_K q2_K q3_K iq4_xs iq4_xs
32 q2_K q2_K q3_K iq4_xs iq4_xs
33 q2_K q2_K q3_K iq4_xs iq4_xs
34 q3_K q3_K q2_K iq4_xs iq4_xs
35 q2_K q2_K q2_K q4_K q4_K
36 q2_K q2_K q2_K iq4_xs q4_K
37 q2_K q2_K q2_K iq4_xs q4_K
38 q2_K q2_K q2_K iq4_xs iq4_xs
39 q2_K q2_K q2_K iq4_xs q4_K
40 q2_K q2_K q2_K q4_K iq4_xs
41 q3_K q3_K q2_K iq4_xs q4_K
output q3_K"""),
    "Q3_K_S": ("3.50", 68.67, {"BF16": 307, "F32": 700, "IQ4_XS": 71, "Q2_K": 44, "Q3_K": 55, "Q4_K": 36, "Q5_K": 2, "Q8_0": 165}, """
0 - - - iq4_xs q4_K
1 q2_K q2_K q2_K q4_K iq4_xs
2 q2_K q2_K q2_K q4_K q4_K
3 q2_K q2_K q2_K iq4_xs iq4_xs
4 q2_K q2_K q2_K q4_K iq4_xs
5 q2_K q2_K q2_K iq4_xs iq4_xs
6 q2_K q2_K q2_K iq4_xs q4_K
7 q2_K q2_K q2_K iq4_xs iq4_xs
8 q2_K q2_K q3_K iq4_xs iq4_xs
9 q2_K q2_K q3_K q4_K q4_K
10 q2_K q2_K q2_K iq4_xs iq4_xs
11 q2_K q2_K q2_K iq4_xs iq4_xs
12 q2_K q2_K q3_K iq4_xs q4_K
13 q2_K q2_K q2_K iq4_xs q4_K
14 q2_K q2_K q2_K iq4_xs q4_K
15 q2_K q2_K q3_K iq4_xs iq4_xs
16 q3_K q3_K q3_K iq4_xs iq4_xs
17 q3_K q3_K q3_K iq4_xs iq4_xs
18 q3_K q3_K iq4_xs q4_K iq4_xs
19 q3_K q3_K iq4_xs iq4_xs iq4_xs
20 q3_K q3_K q4_K q4_K q4_K
21 q3_K q3_K q3_K iq4_xs iq4_xs
22 q3_K q3_K q2_K q4_K q4_K
23 iq4_xs iq4_xs q3_K iq4_xs q4_K
24 iq4_xs iq4_xs iq4_xs iq4_xs iq4_xs
25 q3_K q3_K iq4_xs q4_K q4_K
26 q3_K q3_K iq4_xs iq4_xs q4_K
27 q3_K q3_K q3_K q4_K q5_K
28 iq4_xs iq4_xs iq4_xs q4_K q4_K
29 iq4_xs iq4_xs iq4_xs q4_K iq4_xs
30 q3_K q3_K q3_K q4_K q4_K
31 q3_K q3_K q3_K iq4_xs iq4_xs
32 q3_K q3_K iq4_xs iq4_xs q4_K
33 iq4_xs iq4_xs q3_K iq4_xs q5_K
34 iq4_xs iq4_xs iq4_xs iq4_xs iq4_xs
35 q3_K q3_K q3_K q4_K iq4_xs
36 q3_K q3_K q3_K iq4_xs q4_K
37 q2_K q2_K q3_K q4_K q4_K
38 q3_K q3_K q3_K iq4_xs iq4_xs
39 q3_K q3_K q3_K iq4_xs iq4_xs
40 q3_K q3_K q3_K q4_K iq4_xs
41 iq4_xs iq4_xs q3_K q4_K q4_K
output q4_K"""),
}

# The model's shapes (config; the attempts record). 42 layers: 12 sparse (32 heads), 30 sliding (64 heads); a head is 256 wide in q_b,
# the gate and the output. Which layers are sparse isn't in the allocation files, so attn_gate and attn_output are priced at the average
# layer's width (3.62 B values over 84 tensors); iq4_xs and q4_K differ by 6 %, so the error is a few MiB.
H, LAT, VOCAB, E, TOPK, NL = 3072, 1536, 120832, 512, 16, 42
EXPERT = LAT * LAT                                   # one routed matrix
GO_AVG = (12 * 2 * H * 32 * 256 + 30 * 2 * H * 64 * 256) / 84
Q8 = 12 * 1024 * 32 * 256 + 30 * 1024 * 64 * 256 + 41 * 3 * H * 1536     # attn_q_b, the shared expert (1,536 wide)
EMBED = VOCAB * H * 2                                # bf16 in every build


def table(name):
    rows, out = {}, None
    for line in BUILDS[name][3].strip().splitlines():
        p = line.split()
        if p[0] == "output":
            out = p[1]
        else:
            rows[int(p[0])] = p[1:]
    return rows, out


def parts(name):
    """Bytes of each part that differs between builds."""
    rows, out = table(name)
    ex = sum(E * EXPERT * (bpw(g) + bpw(u) + bpw(d)) / 8 for g, u, d, _, _ in (r for l, r in rows.items() if l))
    row = sum(TOPK * EXPERT * (bpw(g) + bpw(u) + bpw(d)) / 8 for g, u, d, _, _ in (r for l, r in rows.items() if l))
    go = sum(GO_AVG * (bpw(r[3]) + bpw(r[4])) / 8 for r in rows.values())
    return dict(experts=ex, expert_row=row, gate_out=go, output=VOCAB * H * bpw(out) / 8, q8=Q8 * 8.5 / 8)


# Everything else is the same in all four, worked out from IQ2_XXS: its file (ISTA's 44.41 GB) less the parts above and the embedding.
COMMON = BUILDS["IQ2_XXS"][1] * 1e9 - sum(v for k, v in parts("IQ2_XXS").items() if k != "expert_row") - EMBED
GiB = 2**30


def sizes_of(name):
    p = parts(name)
    dense = p["gate_out"] + p["output"] + p["q8"] + COMMON
    return dict(experts=p["experts"] / GiB, dense=dense / GiB, embedding=EMBED / GiB, expert_row=p["expert_row"] / GiB,
                file_gb=(p["experts"] + dense + EMBED) / 1e9)


KERNEL = {  # what serves each type here, on Radiance 2.14.0 with this branch's plugin (g4r_kernels' rows, tests/claims.expected)
    "q1_0": "ours: exact, int8, prompt",
    "iq2_xxs": "ours: int8 (above stock's decode row), prompt stock's",
    "iq2_xs": "ours: exact, int8, prompt",
    "iq2_s": "ours: exact, int8, prompt",
    "iq3_xxs": "ours: int8, prompt stock's",
    "iq3_s": "ours: exact, int8, prompt",
    "iq4_xs": "ours: exact, prompt (no int8 expert form on purpose)",
    "q2_K": "none until this branch: G4R_Q2K=1 (exact and prompt)",
    "q3_K": "ours: exact, prompt; no int8 expert form",
    "q4_K": "ours: exact, prompt; no int8 expert form",
    "q5_K": "dense: stock's; experts: G4R_Q5K_MOE=1 on this branch",
    "q8_0": "stock's",
}


def types():
    for name in BUILDS:
        rows, out = table(name)
        moe = Counter(t for l, r in rows.items() if l for t in r[:3])
        ga = Counter(t for r in rows.values() for t in r[3:])
        print(f"{name}: experts (tensors) " + ", ".join(f"{t} {n}" for t, n in moe.most_common())
              + "; attention gate and output " + ", ".join(f"{t} {n}" for t, n in ga.most_common()) + f"; output {out}")
    used = sorted({t for name in BUILDS for r in table(name)[0].values() for t in r if t != "-"} | {table(n)[1] for n in BUILDS})
    for t in used:
        print(f"  {t:8s} {KERNEL.get(t, '?')}")


def sizes():
    print("| build | bpw (ISTA) | file, GB (ISTA) | file, GB (this sum) | routed experts, GiB | everything else, GiB | embedding, GiB | experts read a token row, MiB |")
    print("|---|---|---|---|---|---|---|---|")
    for name, (b, gb, _, _) in BUILDS.items():
        s = sizes_of(name)
        print(f"| {name} | {b} | {gb:.2f} | {s['file_gb']:.2f} | {s['experts']:.2f} | {s['dense']:.2f} | {s['embedding']:.2f} | {s['expert_row'] * 1024:.0f} |")


def check():
    bad = 0
    for name, (_, _, want, _) in BUILDS.items():
        rows, out = table(name)
        assert sorted(rows) == list(range(NL)), name
        got = Counter(t.upper() for r in rows.values() for t in r if t != "-") + Counter({out.upper(): 1})
        got["Q8_0"] += 42 + 41 * 3
        for t, n in want.items():
            if t in ("BF16", "F32"):
                continue
            if got.get(t, 0) != n:
                print(f"{name}: {t} {got.get(t, 0)} here, {n} in the allocation file's header")
                bad += 1
        extra = set(got) - set(want)
        if extra:
            print(f"{name}: {sorted(extra)} here and not in the header")
            bad += 1
    print("FAILED" if bad else "all four builds match their headers")
    return bad


# ---------------------------------------------------------------- system RAM
# Calibrated on IQ2_XXS served on Radiance 2.13.0 (measured, docs/attempts/2026-12-28-hy41-flash.md):
#   - at 65,536 tokens of i8 KV with prompt chunks of 2,048, Radiance left 23.17 GiB of the card for experts and cache, with the image
#     tower in RAM and no draft model; the pool of 14,336 MiB held the rest of the experts and the embedding;
#   - the draft model (bf16, on the card) needs the pool 2,048 MiB larger (16,384);
# so the card holds, beside experts and KV, 32 GiB less 23.17. That part is taken to be the same for every build: their dense parts
# differ by at most 0.5 GiB (sizes), which is added where a build's is larger.
CARD_FREE = 23.17          # GiB for experts and KV, IQ2_XXS's dense part on the card (measured)
DRAFT = 1.60               # GiB, the DFly2.1 draft model in bf16 on the card (measured: the pool had to grow by 2 GiB, 1.6 of it this)
KV = (("i8", 6.8), ("bf16", 13.5))   # KiB a token: 12 sparse layers keep the whole context (kv_lora 512 + rope 64, and the indexer's keys)
SLIDE = 0.06               # GiB a request: 30 sliding layers' window of 512 rows (both formats, rounded up)
TOWER = 0.87               # GiB, the image tower in RAM (measured, the pack's mmproj)
SERVER = 1.04              # GiB, the server itself (Flash-Next's startup logs; not measured on Hy4.1)
SPARE = 1.0                # GiB of room in the pool (Flash-Next's figure; Radiance asks for it)
SYSTEM = 6.0               # GiB left for the system, as for Flash-Next
MISSED = 3.4               # GiB the server held above this sum: IQ2_XXS's benchmark, 2 x 128K with the draft model and a 1 GiB prefix cache, 21.9 GiB (29 Dec 2026)
MACHINES = (24, 32, 40, 48, 64, 96)


def ram_need(name, contexts, tokens, kib, draft):
    s = sizes_of(name)
    d0 = sizes_of("IQ2_XXS")["dense"]
    on_card = CARD_FREE - (s["dense"] - d0) - (DRAFT if draft else 0) - contexts * (tokens * kib / 2**20 + SLIDE)
    pool = max(0.0, s["experts"] - on_card) + s["embedding"] + SPARE
    return pool + TOWER + SERVER + SYSTEM + MISSED, max(0.0, s["experts"] - on_card), on_card


def ram():
    fit = ["| GGUF build | KV cache | " + " | ".join(f"{m} GB" + " system RAM" * (m == MACHINES[0]) for m in MACHINES) + " |",
           "|" + "---|" * (len(MACHINES) + 2)]
    for name in BUILDS:
        for f, kib in KV:
            need = [ram_need(name, c, 2**18, kib, False)[0] for c in (1, 2, 3, 4)]
            n = [sum(x <= m for x in need) for m in MACHINES]
            fit.append(f"| {name} | `{f}`{' (default)' * (f == 'i8')} | " + " | ".join(f"{c} x 256K" if c else "-" for c in n) + " |")
    one = ["| GGUF build | all weights, GiB | experts, GiB | experts on the card, 1 x 128K | experts in system RAM | system RAM, 1 x 32K | 1 x 128K | 1 x 256K | 2 x 256K | 1 x 128K with the draft model |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for name in BUILDS:
        s = sizes_of(name)
        need, off, on = ram_need(name, 1, 2**17, KV[0][1], False)
        one.append(f"| {name} | {s['experts'] + s['dense'] + s['embedding']:.1f} | {s['experts']:.1f} | {on:.1f} | {off:.1f} | "
                   + " | ".join(f"{ram_need(name, c, t, KV[0][1], d)[0]:.1f} GiB" for c, t, d in ((1, 2**15, False), (1, 2**17, False), (1, 2**18, False), (2, 2**18, False), (1, 2**17, True)))
                   + " |")
    import os
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "SERVE.md")
    t = open(p).read()
    for tag, L in (("ram-hy41-one", one), ("ram-hy41-fit", fit)):
        a, b = f"<!-- {tag}: tools/hy41_quants.py ram -->\n", f"<!-- end {tag} -->"
        if a not in t:
            print("\n".join(L))
            continue
        i, j = t.index(a) + len(a), t.index(b)
        t = t[:i] + "\n".join(L) + "\n" + t[j:]
    open(p, "w").write(t)


if __name__ == "__main__":
    a = sys.argv[1:] or ["types"]
    r = {"types": types, "sizes": sizes, "ram": ram, "check": check}[a[0]]()
    sys.exit(1 if r else 0)
