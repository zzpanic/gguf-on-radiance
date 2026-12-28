#!/usr/bin/env python3
"""The accuracy budget step by step: what each place in the calculation may get wrong, and which form of its kernel meets that.

    tolerance.py report REC.bin --pack PACK.rad --list PACK.list VARIANT=OUT.tsv ... [--budget KL] [--bad OUT.tsv --bad-error 3]
        the calculation in running order, each place with its kernels' errors, their price, and the cheapest form that is good enough
    tolerance.py chart --trace KERNEL_TRACE.csv --list PACK.list [--error 0.6] [--budget KL]
        where to spend accuracy and where not to: each place's price for an error, predicted and corrected by what was measured, beside its
        time in a served step, its floor and what is left between them
    tolerance.py times --list PACK.list NAME=KERNEL_TRACE.csv ...
        the time of each place in several traces side by side: what a change of kernels saved, and where
    tolerance.py choice ROUTE.log [--error 0.1 0.2 0.5 1 3]
        for the places that choose: how often an error in the scores changes which experts run, and how much weight moves
    tolerance.py names REC.bin --pack PACK.rad --list PACK.list
        which tensor each recorded place is
    tolerance.py env VARIANT        the switches of a variant (tools/tolerance.sh)

REC.bin comes from tests/tol_rec.hip, OUT.tsv from tests/tol_check.cpp, PACK.list from `rad-info -v PACK.rad`, ROUTE.log from G4R_ROUTE_LOG.
tools/tolerance.sh runs all of it. The places, laws and limits are in tools/tolerances.toml.

A kernel's error is what it adds to a perfect kernel's: the exact sum, rounded once. Three figures, because they stack differently over the
layers (docs/KL.md, Each place's tolerance):
  spread   the size of the error where it goes either way: over n layers it grows as the square root of n
  lean     its centre: all outputs a little too small, say. The same way in every layer it adds up n times; alternating, it cancels
  known to how well the run knows each: the centre takes many more samples than the spread
The two together have to fit the limit with that added. Too few samples is no pass. Standard library only."""
import argparse
import collections
import math
import os
import random
import re
import struct
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MIN_SAMPLES, MIN_OUTPUTS = 8, 800
# bytes a block, where its f16 scale sits, values a block (tests/block_scales.h)
SCALE = {"q4_K": (144, 0, 256), "q5_K": (176, 0, 256), "q6_K": (210, 208, 256), "q3_K": (110, 108, 256), "iq4_xs": (136, 0, 256),
         "iq2_s": (82, 0, 256), "iq3_s": (110, 0, 256), "iq3_xxs": (98, 0, 256), "iq2_xxs": (66, 0, 256), "iq2_xs": (74, 0, 256),
         "iq4_nl": (18, 0, 32), "q2_0": (18, 0, 64), "q4_0": (18, 0, 32), "q5_0": (22, 0, 32),
         "q1_0": (18, 0, 128)}
KEY = 20        # bytes of scales that name a tensor: ten blocks'
ENTRY = re.compile(r"^\s+(\S+)\s+(\S+)\s+(\d+(?:x\d+)*)\s+[\d.]+ (?:[KMGT]i)?B\s+@(\d+)")
PLANE = re.compile(r"^\s+plane\s+(\S+)\s+(\S+).*@(\d+)\s*$")
LAYER = re.compile(r"blk\.(\d+)\.")


# ---------------------------------------------------------------- the recording, and which tensor each place is

def recording(path):
    """[dict(op, type, N, K, rb, R, S, samples=[(step, row, rows, expert, rank)], weights=[bytes of the first weight row a sample])]"""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"G4RTOL01":
        sys.exit(f"{path}: no recording")
    n, at, out = struct.unpack_from("<I", data, 8)[0], 12, []
    for _ in range(n):
        op, ty, N, K, rb, R, S, size = struct.unpack_from("<16s16sqqqiiq", data, at)
        at += 72
        text = lambda b: b.split(b"\0")[0].decode()
        p = dict(op=text(op), type=text(ty), N=N, K=K, rb=rb, R=R, S=S)
        p["samples"] = [struct.unpack_from("<5I", data, at + 64 + 32 * s) for s in range(S)]
        w0 = at + 64 + 32 * S + S * K * 2
        first = [w0 + (s * R * rb if p["op"] == "moe" else 0) for s in range(S)]
        p["weights"] = [data[o:o + rb] for o in first]
        at += size
        out.append(p)
    return out


def scale_key(ty, row):
    if ty not in SCALE:
        return None
    size, off, _ = SCALE[ty]
    return b"".join(row[b + off:b + off + 2] for b in range(0, len(row), size))[:KEY]


def scale_index(pack, listing):
    """{the first scales of a tensor: its name}. A pack stores a block's fields apart; the f16 scales are stored as they are."""
    name, want = None, []
    with open(listing) as f:
        for line in f:
            if m := PLANE.match(line):
                if m[2] == "f16" and name:
                    want.append((int(m[3]), name))
            elif m := ENTRY.match(line):
                name = m[1]
    out = {}
    with open(pack, "rb") as f:
        for off, n in sorted(want):
            f.seek(off)
            out.setdefault(f.read(KEY), []).append(n)
    if not out:
        sys.exit(f"{listing}: no f16 scales listed (it wants rad-info -v)")
    return out


def name_places(rec, index):
    """Per place, per sample: the tensor's name, or None. An expert's name must carry the expert the recorder says it was."""
    out = []
    for p in rec:
        names = []
        for (step, _, _, expert, _), w in zip(p["samples"], p["weights"]):
            hit = index.get(scale_key(p["type"], w) or b"", [])
            n = hit[0] if len(set(hit)) == 1 else None
            if n and p["op"] == "moe" and not re.search(rf"_exps\.{expert}\.", n):
                sys.exit(f"recorded as expert {expert}, but the weights are {n}: the recording pairs the wrong rows")
            names.append(n)
        out.append(names)
    return out


# ---------------------------------------------------------------- the table of places

def table(path=None):
    with open(path or os.path.join(HERE, "tolerances.toml"), "rb") as f:
        t = tomllib.load(f)
    for p in t["place"]:
        p["bench"] = "match" in p and "why" not in p
        if p["bench"] and p.get("law") not in t["law"]:
            sys.exit(f"{p['name']}: no law {p.get('law')}")
        if not p["bench"] and "why" not in p:
            sys.exit(f"{p['name']}: neither measured by the bench nor a why")
        if p["travel"] not in ("blended", "chained", "kept", "last", "choice"):
            sys.exit(f"{p['name']}: travel {p['travel']}?")
    return t


def fit(points):
    """KL = A x error^b, by least squares on the logarithms."""
    x, y = [math.log(e) for e, _ in points], [math.log(k) for _, k in points]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    return math.exp(my - b * mx), b


def theory():
    """docs/accuracy-budget/model.py: {step: KL at a relative error}, its middle guesses."""
    argv, sys.argv = sys.argv, ["model.py"]
    sys.path.insert(0, os.path.join(HERE, "..", "docs", "accuracy-budget"))
    try:
        import model
    finally:
        sys.argv = argv
    par = {k: v[1] for k, v in model.P.items()}
    grid = [0.01 * 2.5 ** i for i in range(9)]                     # errors in %: between them, straight lines on the logarithms
    by = collections.defaultdict(lambda: [0.0] * len(grid))
    for name, _, _, res in model.evaluate(par, doses=[e / 100 for e in grid]):
        by[name] = [x + y for x, y in zip(by[name], res)]

    def kl(steps, error):
        lost = [x for x in steps if x not in by]
        if lost:
            sys.exit(f"tolerances.toml names steps the theory doesn't have: {', '.join(lost)}")
        y = [sum(by[x][i] for x in steps) for i in range(len(grid))]
        if not y[0]:
            return 0.0
        i = min(max(0, sum(e <= error for e in grid) - 1), len(grid) - 2)
        slope = math.log(y[i + 1] / y[i]) / math.log(grid[i + 1] / grid[i])
        return y[i] * (error / grid[i]) ** slope
    return kl


class Prices:
    """An error's KL at a place: the theory's, and with its group's measurement put in place of the group's prediction."""

    def __init__(self, t):
        self.t, self.kl = t, theory()
        self.group = collections.defaultdict(list)
        for p in t["place"]:
            if p.get("law"):
                self.group[p["law"]] += p["theory"]

    def factor(self, law, error):
        """Measured over predicted for a whole group at this error."""
        a, b = fit(self.t["law"][law]["points"])
        return a * error ** b / self.kl(self.group[law], error)

    def price(self, p, error):
        if error <= 0:
            return 0.0
        k = self.kl(p["theory"], error)
        return k * self.factor(p["law"], error) if p.get("law") else k

    def limit(self, p):
        """The largest error in % that keeps the place inside its limit_kl, or None."""
        if not p.get("limit_kl"):
            return None
        lo, hi = 1e-4, 100.0
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if self.price(p, mid) < p["limit_kl"] else (lo, mid)
        return lo


# ---------------------------------------------------------------- the measurements

def read_tsv(path):
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        rows = [dict(zip(head, line.rstrip("\n").split("\t"))) for line in f if line.strip()]
    if head[:3] != ["place", "op", "type"]:
        sys.exit(f"{path}: not tol_check's output")
    for r in rows:
        for k in ("place", "N", "K", "rows", "sample", "step", "expert", "rank", "n", "faults"):
            r[k] = int(r[k])
        for k in ("se", "si", "ss", "sds", "worst"):
            r[k] = float(r[k])
    return rows


def figures(rows):
    """(spread, lean, by-layer list) in %, of rows that carry a `layer`. The spread has the lean and the perfect kernel's one rounding taken out."""
    def one(rs):
        ss = sum(r["ss"] for r in rs)
        if ss <= 0:
            return 0.0, 0.0
        lean = sum(r["sds"] for r in rs) / ss
        return 100 * math.sqrt(max(0.0, (sum(r["se"] - r["si"] for r in rs)) / ss - lean * lean)), 100 * lean
    by = collections.defaultdict(list)
    for r in rows:
        by[r["layer"]].append(r)
    layers = [one(rs) for _, rs in sorted(by.items())]
    n = len(layers)
    # Every layer counts the same, as it does in the chain, whatever the size of its values.
    return math.sqrt(sum(s * s for s, _ in layers) / n), sum(m for _, m in layers) / n, layers


def measure(rows, chain, boots=300):
    """One place, one variant, one count of token rows."""
    spread, lean, layers = figures(rows)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["layer"]].append(r)
    rng, d = random.Random(1), []
    for _ in range(boots):                       # samples drawn again within each layer: the layers are the machine, not a sample of it
        d.append(figures([r for rs in by.values() for r in rng.choices(rs, k=len(rs))])[:2])
    outputs = sum(r["n"] for r in rows)
    half = lambda i, m: 1.96 * math.sqrt(sum((x[i] - m) ** 2 for x in d) / len(d))
    # A layer with one sample can't vary in the draw above: the count of outputs sets the least uncertainty there is.
    us = max(half(0, spread), 1.96 * spread / math.sqrt(2 * outputs))
    size = math.hypot(spread, 100 * math.sqrt(sum(r["si"] for r in rows) / sum(r["ss"] for r in rows)))      # the one rounding hides the centre too
    ul = max(half(1, lean), 1.96 * size / math.sqrt(outputs))
    n = max(chain, 1)
    return dict(spread=spread, us=us, lean=lean, ul=ul, outputs=outputs, samples=len(rows), layers=len(layers), faults=sum(r["faults"] for r in rows),
                worst=max(100 * r["worst"] / math.sqrt(r["ss"] / r["n"]) for r in rows if r["ss"] > 0),
                # Over the whole chain, as it was measured: leans keep their sign, so opposite ones cancel; spreads add as squares.
                chain_lean=n * lean, chain_abs=n * sum(abs(m) for _, m in layers) / len(layers), chain_spread=math.sqrt(n) * spread)


def verdict(m, limit):
    """(word, why). `limit`: the error in % this place may have at each layer, spread and lean together."""
    if m["faults"]:
        return "FAIL", f"{m['faults']} outputs wrong outright"
    if limit is None:
        return "no limit", "no limit_kl set for this place"
    size, u = math.hypot(m["spread"], m["lean"]), math.hypot(m["us"], m["ul"])
    if size - u > limit:
        return "FAIL", f"over {limit:.2f} %"
    if m["samples"] < MIN_SAMPLES or m["outputs"] < MIN_OUTPUTS:
        return "MORE SAMPLES", f"{m['samples']} samples and {m['outputs']} outputs of at least {MIN_SAMPLES} and {MIN_OUTPUTS}"
    if size + u > limit:
        return "MORE SAMPLES", "the limit lies inside the uncertainty"
    return "PASS", ""


def report(a):
    t = table(a.places)
    laws, prices = t["law"], Prices(t)
    rec = recording(a.rec)
    names = name_places(rec, scale_index(a.pack, a.list))
    order = {v["name"]: i for i, v in enumerate(t["variant"])}
    runs = []
    for x in a.runs:
        n, eq, path = x.partition("=")
        if not eq or n not in order:
            sys.exit(f"{x}: VARIANT=FILE, with a variant of tolerances.toml ({', '.join(order)})")
        runs.append((n, read_tsv(path)))
    runs.sort(key=lambda r: order[r[0]])
    if a.bad:
        runs.append(("bad", read_tsv(a.bad)))
    # A row's tensor, place and layer.
    pats = [(p, re.compile(p["match"])) for p in t["place"] if p["bench"]]
    lost = set()
    place_rows = {n: collections.defaultdict(list) for n, _ in runs}
    for n, rows in runs:
        for r in rows:
            name = names[r["place"]][r["sample"]]
            hit = [p for p, rx in pats if name and rx.fullmatch(name)]
            if len(hit) != 1:
                lost.add(f"{r['op']} {r['type']} N={r['N']} K={r['K']}: {name or 'not found in the pack'}")
                continue
            m = LAYER.search(name)
            r["layer"] = int(m[1]) if m else 0
            place_rows[n][hit[0]["name"]].append(r)
    print("## The calculation, step by step\n")
    print("What each place may get wrong, and which form of its kernel is good enough. Error: what the kernel adds to a perfect one, in % of its outputs. "
          "Spread goes either way; lean is its centre. Over the chain: what they come to after all its layers.\n")
    print("| Place | Travels | Allowed a layer | Kernel form (types) | Token rows | Spread | Lean | Over the chain: spread, lean | Price, KL | Verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    total, good, bad_seen, leans, missing = collections.Counter(), {}, [], [], []
    for p in t["place"]:
        if not p["bench"]:
            print(f"| {p['name']} | {p['travel']}, x{p['chain']} | - | - | - | - | - | - | - | not measured here: {p['why']} |")
            continue
        limit, chain = prices.limit(p), p["chain"]
        for n, _ in runs:
            rows = place_rows[n].get(p["name"])
            if not rows:
                if n != "bad":
                    missing.append(f"{p['name']} ({n})")
                continue
            by_m = collections.defaultdict(list)
            for r in rows:
                by_m[r["rows"]].append(r)
            res = {m: measure(rs, chain, a.boots) for m, rs in by_m.items()}
            words = {m: verdict(x, limit) for m, x in res.items()}
            rank = {"FAIL": 3, "MORE SAMPLES": 2, "no limit": 1, "PASS": 0}
            m = max(res, key=lambda k: (rank[words[k][0]], res[k]["spread"]))           # the token-row count it does worst at
            x, (word, why) = res[m], words[m]
            if n == "bad":
                bad_seen.append((p["name"], x, word, limit))
                continue
            kl = prices.price(p, math.hypot(x["spread"], x["lean"]))
            total[n] += kl
            lo = min(e for e, _ in laws[p["law"]]["points"])
            types = "/".join(sorted({r["type"] for r in rows}))
            print(f"| {p['name']} | {p['travel']}, x{chain} | {f'{limit:.2f} %' if limit else 'not set'} | {n} ({types}) | {m} | {x['spread']:.3f} % +- {x['us']:.3f} | "
                  f"{x['lean']:+.4f} % +- {x['ul']:.4f} | {x['chain_spread']:.2f} %, {x['chain_lean']:+.2f} % | {kl:.5f}{' (read back)' if 0 < x['spread'] < lo else ''} | "
                  f"{word}{': ' + why if why else ''} |")
            if word == "PASS":
                good[p["name"]] = n                                                       # later variants are the cheaper ones
            if abs(x["chain_lean"]) - chain * x["ul"] > x["chain_spread"]:
                leans.append(f"{p['name']} with {n}")
    print("\n## Which form goes where\n")
    limited = [p for p in t["place"] if p.get("limit_kl")]
    if not limited:
        print("No place has a limit yet (`limit_kl` in tools/tolerances.toml), so nothing is passed. The prices above are what each form would spend.")
    else:
        for p in limited:
            print(f"- {p['name']}: {good.get(p['name'], '**no form measured is good enough**')}")
        need = sorted(set(good.values()), key=lambda n: order[n])
        print(f"\nForms needed: {', '.join(need) or 'none passed'}." + (" One form can't serve every place: a kernel has to be chosen by place, which the plugin's switches can't do yet." if len(need) > 1 else ""))
    for n, _ in runs:
        if n != "bad":
            print(f"- All priced places with `{n}`: KL {total[n]:.5f}" + (f", {'inside' if total[n] <= a.budget else '**over**'} a budget of {a.budget:g}" if a.budget else ""))
    print("\nPrices add the places up as if they were independent, and split each group's measured law by a predicted share. The whole set's own score decides.")
    for x in leans:
        print(f"- {x} leans one way, and over its layers that outweighs its spread. Injected leans cost no more than random errors of their size where "
              "that was tried (attention and output projections); try it here before trusting the price.")
    rc = 0
    if a.bad:
        off = [f"{n} read {x['spread']:.2f} %" for n, x, _, _ in bad_seen if abs(x["spread"] / a.bad_error - 1) > 0.15]
        kept = [n for n, x, w, lim in bad_seen if lim and lim < a.bad_error / 1.2 and w != "FAIL"]
        if not bad_seen or off or kept:
            print(f"\n**The check itself failed:** a known error of {a.bad_error:g} % " + ("reached no place" if not bad_seen else "; ".join(off + [f"passed at {n}" for n in kept])) + ". Nothing above counts.")
            rc = 1
        else:
            print(f"\nA known error of {a.bad_error:g} % put in on purpose was read back within 15 % at all {len(bad_seen)} places" + (", and failed wherever the limit is below it." if limited else "."))
    for x in sorted(lost):
        print(f"- **no place for** {x}")
    for x in dict.fromkeys(missing):
        print(f"- **not recorded:** {x}")
    if any(r["faults"] for n, rows in runs for r in rows if n != "bad"):
        rc = 1
    return 1 if rc or lost or missing else 0


# ---------------------------------------------------------------- accuracy beside time

SPEED = 639e9       # bytes a second, the card's measured memory speed (tests/vram_bw.sh)
LAUNCH = 2.2        # us a launch costs in a chained step with no work to speak of (the smallest kernels of a trace)
UNITS = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
SIZED = re.compile(r"^\s+(\S+)\s+(\S+)\s+(\d+(?:x\d+)*)\s+([\d.]+) ((?:[KMG]i)?B)\s+@(\d+)")
DISTINCT = 16       # different experts a layer in a step of two token rows, of 20 routed (docs/SHORTCUTS.md)


def kernel(name):
    n = re.sub(r"^(void|static)\s+", "", name.replace("(anonymous namespace)::", "").strip())
    depth = 0
    for i, ch in enumerate(n):
        depth += (ch == "<") - (ch == ">")
        if ch == "(" and depth <= 0 and i:
            return n[:i]
    return n


def is_expert(n):
    """An expert kernel by its name: the int8 ones, or a plain one whose third template argument says so."""
    return n.startswith("gg_i8") or re.match(r"gg_gemv_kernel<\d+, \d+, true\b", n) is not None


def is_output(n):
    return re.match(r"gg_gemv(_exact)?_kernel<[^>]*\bfloat\b", n) is not None


def block_places(names):
    """The place of each launch of one block, hyper-connection read to write, from the order the model runs them in."""
    has = lambda x: any(x in n for n in names)
    kind = "gdn" if has("gdn_recurrent") else "attn" if has("attn_decode") else "moe" if has("router_gemm") else None
    if not kind:
        return None, None
    dense = {"gdn": ["linear attention: qkv", "linear attention: gate", "linear attention: output"],
             "attn": ["attention: k", "attention: v", "attention: q and gate", "attention: output"]}.get(kind, [])
    dense = iter(dense)
    is_shared = lambda n: n.startswith("q8w_") or (n.startswith("gg_") and not is_expert(n))
    ours = [n for n in names if is_shared(n)]
    out, shared, experts = [], 0, 0
    for n in names:
        if n.startswith(("hc_", "g4r_hc")):                       # g4r_hcg_*: the write before it folded into the read
            out.append("hyper-connections: writing the stream" if n.startswith("hc_write") else "hyper-connections: reading the stream")
        elif kind != "moe":
            if n.startswith("gg_"):
                out.append(next(dense, None))
            elif kind == "gdn":
                out.append("linear attention: state update")
            else:
                out.append("attention: block choice" if n.startswith(("qsa_", "r4dchain_gemm")) else "attention: scores and softmax")
        elif n.startswith("router"):
            out.append("router: which ten experts")
        elif is_shared(n):
            shared += 1
            out.append("shared expert: down" if shared == len(ours) else "shared expert: gate and up")
        elif n.startswith("gg_"):
            experts += 1
            out.append("experts: gate and up" if experts == 1 else "experts: down" if experts == 2 else None)
        else:
            out.append("activations and the experts' sum")
    return kind, out


BLOCK = ("hc_read_g", "g4r_hcg_down")        # the launch a block starts with


def step_places(names):
    """The place of every launch of one decode step, in launch order. Stops if the step isn't 48 layers of this model."""
    start = next((i for i, n in enumerate(names) if n.startswith("hc_enter")), None)
    if start is None:
        sys.exit("no hc_enter launch: not a Flash-Next step")
    out = ["draft head and step upkeep"] * start
    kinds, i = collections.Counter(), start
    while i < len(names):
        n = names[i]
        if n.startswith(BLOCK):
            j = next((j - (not names[j].startswith("hc_write")) for j in range(i + 1, len(names)) if names[j].startswith(("hc_write", "hc_read_fused", *BLOCK))), None)
            kind, got = block_places(names[i:j + 1]) if j else (None, None)
            if not got or None in got:
                sys.exit(f"launch {i}: a block that isn't linear attention, attention or experts: {names[i:(j or i) + 1]}")
            kinds[kind] += 1
            out += got
            i = j + 1
            continue
        out.append("hyper-connections: writing the stream" if n.startswith("hc_enter") else "final read" if n.startswith("hc_read_fused") else
                   "output layer" if is_output(n) else "attention: scores and softmax" if n.startswith("gen_qk_rope") else
                   "n-gram layer" if i < len(names) - 4 else "final read")
        i += 1
    if (kinds["gdn"], kinds["attn"], kinds["moe"]) != (36, 12, 48):
        sys.exit(f"a step of {dict(kinds)} blocks, not 36 linear attention, 12 attention and 48 expert ones")
    return out


def step_times(path, steps):
    """({place: own us a step}, {place: launches a step}, {place: {kernel: launches a step}}, span us, idle us, steps) over the last `steps` decode steps of a rocprofv3 trace.
    Own time as in tools/profile/trace_excl.py: from the end of the launch before to its own end, so the parts add up to the step."""
    import csv
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append((int(r["End_Timestamp"]), int(r["Start_Timestamp"]), int(r["Dispatch_Id"]), r["Kernel_Name"]))
    rows.sort()
    short = {n: kernel(n) for n in {r[3] for r in rows}}
    last = [i for i, r in enumerate(rows) if is_output(short[r[3]])]
    long = max((rows[i][0] - rows[i][1] for i in last), default=0) / 2          # a prompt's last row is short: its step isn't a decode step
    cuts = [i for i in last if rows[i][0] - rows[i][1] > long][-steps - 1:]
    if len(cuts) < 2:
        sys.exit(f"{path}: no output layer launches: not a trace of this model decoding")
    us, count, spans, idles, used = collections.Counter(), collections.Counter(), 0.0, 0.0, 0
    forms = collections.defaultdict(collections.Counter)
    sizes = collections.Counter(b - a for a, b in zip(cuts, cuts[1:]))
    usual = sizes.most_common(1)[0][0]
    for a, b in zip(cuts, cuts[1:]):
        if abs(b - a - usual) > 8:                       # another number of drafts, or a new prompt
            continue
        prev, own, idle = rows[a][0], {}, 0
        for e, s, d, _ in rows[a + 1:b + 1]:
            own[d] = max(0, e - max(prev, s))
            idle += max(0, s - prev)
            prev = max(prev, e)
        seg = sorted(rows[a + 1:b + 1], key=lambda r: r[2])
        for r, p in zip(seg, step_places([short[r[3]] for r in seg])):
            us[p] += own[r[2]] / 1e3
            count[p] += 1
            forms[p][short[r[3]].split("<")[0].split("::")[-1]] += 1
        spans += (rows[b][0] - rows[a][0]) / 1e3
        idles += idle / 1e3
        used += 1
    return {p: v / used for p, v in us.items()}, {p: v / used for p, v in count.items()}, forms, spans / used, idles / used, used


def place_bytes(t, listing, exact=False):
    """{place: bytes a step reads}: every tensor once, of the experts DISTINCT a layer. Hyper-connection matrices count at their served 8 bits, or as
    the pack has them (exact)."""
    pats = [(p, re.compile(p["match"])) for p in t["place"] if "match" in p]
    out, expert = collections.Counter(), re.compile(r"_exps\.(\d+)\.")
    with open(listing) as f:
        for line in f:
            m = SIZED.match(line)
            if not m or m[1].startswith("v."):
                continue
            e = expert.search(m[1])
            size = float(m[4]) * UNITS[m[5]]
            for p, rx in pats:
                if rx.fullmatch(m[1]):
                    if "_hc_" in m[1] and m[2] == "bf16" and p["form"] == "8-bit weights" and not exact:
                        size /= 2
                    if p["name"] == "token lookup":
                        size = 0
                    # Every expert of a layer has the same size: the first DISTINCT stand for the ones a step picks.
                    out[p["name"]] += size if not e or int(e[1]) < DISTINCT else 0
                    break
    if not out:
        sys.exit(f"{listing}: no tensors with sizes (it wants rad-info -v)")
    return out


def times(a):
    t = table(a.places)
    size = place_bytes(t, a.list, exact=True)
    runs = []
    for x in a.traces:
        n, eq, path = x.partition("=")
        if not eq:
            sys.exit(f"{x}: NAME=TRACE.csv")
        runs.append((n, step_times(path, a.steps)))
    print(f"Own time a step at each place, ms. Floor: the pack's bytes at {SPEED / 1e9:.0f} GB/s, or {LAUNCH} us a launch if that is more.\n")
    print("| Place | Floor | " + " | ".join(n for n, _ in runs) + " |\n|---|---|" + "---|" * len(runs))
    for p in t["place"]:
        name = "draft head and step upkeep" if p["name"] == "draft head" else p["name"]
        fl = max(size.get(p["name"], 0) / SPEED * 1e3, max(r[1].get(name, 0) for _, r in runs) * LAUNCH / 1e3)
        print(f"| {p['name']} | {fl:.2f} | " + " | ".join(f"{r[0].get(name, 0) / 1e3:.2f}" for _, r in runs) + " |")
    print("| **Kernels** | | " + " | ".join(f"**{(r[3] - r[4]) / 1e3:.2f}**" for _, r in runs) + " |")
    print("| no kernel running | | " + " | ".join(f"{r[4] / 1e3:.2f}" for _, r in runs) + " |")
    print("| **Step** | | " + " | ".join(f"**{r[3] / 1e3:.2f}**" for _, r in runs) + " |")
    print("| steps read | | " + " | ".join(str(r[5]) for _, r in runs) + " |")
    return 0


def chart(a):
    t = table(a.places)
    prices = Prices(t)
    us, count, forms, span, idle, used = step_times(a.trace, a.steps)
    size = place_bytes(t, a.list)
    print("## The theory against what was measured\n")
    print("The KL of the same error at every place of a group: predicted by docs/accuracy-budget/model.py with its middle guesses, and measured above a harmless change.\n")
    print("| Group | Error | Predicted | Measured | Measured / predicted |\n|---|---|---|---|---|")
    factors = []
    for g, law in t["law"].items():
        for e, k in law["points"]:
            kl = prices.kl(prices.group[g], e)
            factors.append(k / kl)
            print(f"| {g} | {e:g} % | {kl:.4f} | {k:.5f} | {k / kl:.2f} |")
    e = a.error
    spent = t["spent"]
    print(f"\n## Accuracy beside time, place by place\n\nOne decode step: {span / 1e3:.2f} ms, {idle / 1e3:.2f} of it with no kernel running ({used} steps, traced). "
          f"Price: the KL of an error of {e:g} % at every layer of the place, about what int8 inputs make. *Corrected*: the group was measured; *theory*: it wasn't, "
          f"and the measured groups came out at {min(factors):.2f} to {max(factors):.1f} times their prediction. A measured group is known to about 0.0013. Floor: its bytes at {SPEED / 1e9:.0f} GB/s, or {LAUNCH} us a launch if that is more.\n")
    print("| Place | Travels | Served as | Price | Time, ms | Floor | Left | Price a ms left |\n|---|---|---|---|---|---|---|---|")
    rows = []
    for p in t["place"]:
        name = "draft head and step upkeep" if p["name"] == "draft head" else p["name"]
        now, n = us.pop(name, 0.0) / 1e3, count.pop(name, 0)
        fl = max(size.get(p["name"], 0) / SPEED * 1e3, n * LAUNCH / 1e3)
        k = prices.price(p, e) if p["theory"] else None
        rows.append((p, k, now, fl, max(0.0, now - fl)))
    if us:
        sys.exit(f"launches with no place: {dict(us)}")
    for p, k, now, fl, left in rows:
        basis = "" if k is None else "free" if p["name"] == "draft head" else f"{k:.5f} {'corrected' if p.get('law') else 'theory'}"
        print(f"| {p['name']} | {p['travel']}, x{p['chain']} | {p['form']} ({p['kernel']}) | {basis or 'not predicted'} | {now:.2f} | {fl:.2f} | {left:.2f} | "
              f"{f'{k / left:.4f}' if k and left >= 0.05 else '-'} |")
    print(f"| **Sum** | | | | {sum(r[2] for r in rows):.2f} | {sum(r[3] for r in rows):.2f} | {sum(r[4] for r in rows):.2f} | |")
    print("\nA place can show less time than its floor: its weights load while the kernel before it still runs, and that kernel is charged for it.\n")
    print("## One kernel, several places\n")
    print("Our kernels only: these can have a second form. The most exact form is written first; a faster one goes where its error is affordable. "
          "Price: as above, for one layer, against the kernel's least sensitive place.\n")
    print("| Kernel | Places, by what an error costs there | Most over least |\n|---|---|---|")
    each = collections.defaultdict(dict)
    for p, k, *_ in rows:
        if p["kernel"] == "ours" and k and p["bench"]:
            for n in forms.get(p["name"], ()):
                each[n][p["name"]] = k / p["chain"]
    for n, w in sorted(each.items(), key=lambda x: -len(x[1])):
        lo = min(w.values())
        print(f"| `{n}` | " + ", ".join(f"{x} {v / lo:.1f}" for x, v in sorted(w.items(), key=lambda y: -y[1])) + f" | {max(w.values()) / lo:.1f} |")
    print(f"\n## What it says\n\nSpent already by today's rounding forms: {spent['total']:.4f}, measured together" + (f", of a budget of {a.budget:g}" if a.budget else "") + ".\n")
    done = [r for r in rows if r[0]["form"] in ("int8", "8-bit weights") and r[0]["name"] != "draft head"]
    rest = [r for r in rows if r not in done and r[1]]
    room = (a.budget - spent["total"]) if a.budget else None
    print("**In 8 bits already** (what is left there is work on the kernel's speed, not on its accuracy): " + "; ".join(f"{r[0]['name']} {r[4]:.2f} ms" for r in sorted(done, key=lambda r: -r[4]) if r[4] >= 0.05) + ".")
    small = [r for r in rest if r[4] < a.least]
    print(f"\n**Keep exact, nothing to gain** (under {a.least:g} ms left): " + ("; ".join(r[0]["name"] for r in small) or "none") + ".")
    print("\n**Worth weighing,** cheapest accuracy first:\n")
    for r in sorted((r for r in rest if r[4] >= a.least), key=lambda r: r[1] / r[4]):
        p, k, now, fl, left = r
        word = "set a budget to decide"
        if room is not None:
            word = "fits the budget" if k <= room else "**keep at peak precision:** costs more than the budget has"
            room -= k if k <= room else 0
        print(f"- {p['name']}: at most {left:.2f} ms for a KL of about {k:.4f} ({'corrected' if p.get('law') else 'theory only: measure it first'}); {word}")
    print("\nAt most: an 8-bit form can't take back more than the time left, and usually takes a part of it. Prices of places add as if they were independent.")
    return 0


# ---------------------------------------------------------------- the places that choose

def choice(a):
    import route_study
    rng = random.Random(1)
    n = 0
    ranks, swaps, moved = collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    seen = collections.Counter()
    ties = 0
    for _, layer, rows in route_study.read(a.log):
        band = "0-15" if layer < 16 else "16-31" if layer < 32 else "32 on"
        for r in rows:
            k = len(r["chosen"])
            w = sorted((x for _, x in r["chosen"]), reverse=True)
            s2, s = sum(x * x for x in w) or 1.0, sum(w) or 1.0
            for i, x in enumerate(w):
                ranks[i + 1] += x * x / s2
            top = r["top"]
            if len(top) <= k:
                sys.exit("the log lists no scores past the chosen ones")
            before = {e for e, _ in sorted(top, key=lambda x: -x[1])[:k]}
            ties += top[k - 1][1] == top[k][1]
            seen[band] += 1
            n += 1
            wt = dict(r["chosen"])
            for e in a.error:
                after = {x for x, _ in sorted(((x, v * (1 + rng.gauss(0, e / 100))) for x, v in top), key=lambda y: -y[1])[:k]}
                gone = before - after
                swaps[e][band] += bool(gone)
                moved[e][band] += sum(wt.get(x, 0.0) for x in gone) / s
    if not n:
        sys.exit(f"{a.log}: no routing in it")
    bands = [b for b in ("0-15", "16-31", "32 on") if seen[b]]
    print(f"## The router's choice\n\n{n} choices. In {100 * ties / n:.1f} % the last expert in and the first one out have the same score: any change decides those.\n")
    print("An error here isn't a size but a different set of experts, so its measure is how often the set changes, and how much of the routing weight goes with it.\n")
    print("| Error in the scores | " + " | ".join(f"layers {b}: changed, weight moved" for b in bands) + " |\n|---|" + "---|" * len(bands))
    for e in a.error:
        print(f"| {e:g} % | " + " | ".join(f"{100 * swaps[e][b] / seen[b]:.1f} %, {100 * moved[e][b] / seen[b]:.2f} %" for b in bands) + " |")
    tot = sum(ranks.values())
    print("\nWhat each rank's error counts for in the blended answer, the experts' errors being independent (weight squared):\n")
    print("| Rank | " + " | ".join(str(i) for i in sorted(ranks)) + " |\n|---|" + "---|" * len(ranks))
    print("| Part | " + " | ".join(f"{100 * ranks[i] / tot:.0f} %" for i in sorted(ranks)) + " |")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--places", help="another tolerances.toml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report"); p.add_argument("rec"); p.add_argument("runs", nargs="+"); p.add_argument("--pack", required=True); p.add_argument("--list", required=True)
    p.add_argument("--budget", type=float); p.add_argument("--bad"); p.add_argument("--bad-error", type=float, default=3.0); p.add_argument("--boots", type=int, default=300)
    p = sub.add_parser("chart"); p.add_argument("--trace", required=True); p.add_argument("--list", required=True); p.add_argument("--error", type=float, default=0.6)
    p.add_argument("--budget", type=float); p.add_argument("--least", type=float, default=0.1); p.add_argument("--steps", type=int, default=60)
    p = sub.add_parser("times"); p.add_argument("traces", nargs="+"); p.add_argument("--list", required=True); p.add_argument("--steps", type=int, default=60)
    p = sub.add_parser("choice"); p.add_argument("log"); p.add_argument("--error", type=float, nargs="+", default=[0.1, 0.2, 0.5, 1.0, 3.0])
    p = sub.add_parser("names"); p.add_argument("rec"); p.add_argument("--pack", required=True); p.add_argument("--list", required=True)
    p = sub.add_parser("env"); p.add_argument("variant")
    a = ap.parse_args()
    if a.cmd == "report":
        return report(a)
    if a.cmd == "choice":
        return choice(a)
    if a.cmd == "chart":
        return chart(a)
    if a.cmd == "times":
        return times(a)
    if a.cmd == "env":
        v = [v for v in table(a.places)["variant"] if v["name"] == a.variant]
        if not v:
            sys.exit(f"no variant {a.variant}")
        print(v[0]["env"])
        return 0
    rec = recording(a.rec)
    named = name_places(rec, scale_index(a.pack, a.list))
    for p, n in zip(rec, named):
        print(f"{p['op']:6s} {p['type']:7s} N={p['N']:<6d} K={p['K']:<5d} steps {min(s[0] for s in p['samples'])}-{max(s[0] for s in p['samples'])}  {', '.join(sorted({str(x) for x in n}))}")
    return 0 if all(all(n) for n in named) else 1


if __name__ == "__main__":
    sys.exit(main())
