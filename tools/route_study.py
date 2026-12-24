#!/usr/bin/env python3
"""tools/route_study.py LOG [--resident F] [--expert-mb MB] [--miss-ms MS] [--gbps G]: what fewer experts a token would save, from a routing log.

The log comes from a served run with G4R_ROUTE_LOG=FILE (plugins/qwen4exp_gguf/arch/rad_block_moe_q.h): one line a layer of every decode
and verify step. No card is needed here. For each way of dropping experts it prints how much routing weight goes (the error's size, before
renormalising), how many different experts a step still reads, and how many of those would be fetched from system RAM.

Residency is a model, not a measurement: the F most often routed experts of each layer over the whole log are taken to be on the card
(F = --resident, a share of a layer's experts). That is the best a popularity cache can do, so the misses it counts are a lower limit.
Calibrate F against the served run's hit rate before reading the milliseconds. The milliseconds are bounded: fewer misses can't save
more than the step's whole miss time, printed first.

    tools/route_study.py route.log --resident 0.38            # Flash-Next IQ3_S, served at 256K: about 18 of 47 GiB of experts on the card
    tools/route_study.py --self-test
"""
import argparse
import collections
import math
import random
import sys


def parse(line):
    """One layer record: (step, layer, rows); a row is dict(chosen=[(expert, weight)], top=[(expert, score)], lo=, hi=)."""
    p = line.split()
    if len(p) < 10 or p[0] != "S":
        return None
    step, layer, k = int(p[1]), int(p[3]), int(p[7])
    rows = []
    for part in " ".join(p[10:]).split("|")[1:]:
        f = part.split()
        lo, hi = float(f[0]), float(f[1])
        slash = f.index("/")
        chosen = [(int(a), float(b)) for a, b in (x.split(":") for x in f[2:slash])]
        top = [(int(a), float(b)) for a, b in (x.split(":") for x in f[slash + 1:])]
        if len(chosen) != k:
            return None
        rows.append(dict(chosen=chosen, top=top, lo=lo, hi=hi))
    return (step, layer, rows) if rows else None


def read(path):
    with open(path) as f:
        for line in f:
            r = parse(line)
            if r:
                yield r


def softmax_top(top, ids):
    """The router's renormalised weights for the chosen ids, from the logged scores (norm_topk: softmax over the chosen)."""
    sc = dict(top)
    m = max(sc[e] for e in ids)
    w = {e: math.exp(sc[e] - m) for e in ids}
    s = sum(w.values())
    return [(e, w[e] / s) for e in ids]


def cache_prior(row, k, resident, lam, avg_range):
    """Cache-Prior (arXiv 2412.00099): add lam x the average score range to the experts on the card, take the top k of the biased
    scores, and weight them by the router's own scores. Only the 32 logged scores can be chosen, which is enough for k = 10 and a bias
    below about a third of the range."""
    biased = sorted(row["top"], key=lambda e: -(e[1] + (lam * avg_range if e[0] in resident else 0.0)))[:k]
    return softmax_top(row["top"], [e for e, _ in biased])


def keep_topk(row, n):
    return sorted(row, key=lambda e: -e[1])[:n]


def keep_tau(row, tau):
    """Drops slots whose share of the row's weight is under tau, always keeping the first."""
    s = sum(w for _, w in row) or 1.0
    r = sorted(row, key=lambda e: -e[1])
    return [e for i, e in enumerate(r) if i == 0 or e[1] / s >= tau]


def keep_tau_missing(row, tau, resident):
    """Drops only experts that are not on the card, when their share is under tau (the form a residency-aware switch would take)."""
    s = sum(w for _, w in row) or 1.0
    r = sorted(row, key=lambda e: -e[1])
    return [e for i, e in enumerate(r) if i == 0 or e[0] in resident or e[1] / s >= tau]


def study(records, frac, expert_mb, miss_ms, gbps, out=sys.stdout):
    records = list(records)
    if not records:
        print("route_study: no records in the log", file=out)
        return 1
    k = len(records[0][2][0]["chosen"])
    count = collections.defaultdict(collections.Counter)
    n_exp = collections.defaultdict(int)
    rng = []
    for _, layer, rows in records:
        for row in rows:
            rng.append(row["hi"] - row["lo"])
            for e, _ in row["chosen"]:
                count[layer][e] += 1
                n_exp[layer] = max(n_exp[layer], e + 1)
    avg_range = sum(rng) / len(rng)
    resident = {}
    for layer, c in count.items():
        n = max(n_exp[layer], 1)
        hot = [e for e, _ in c.most_common(int(round(frac * n)))]
        resident[layer] = set(hot)
    steps = len({s for s, _, _ in records})
    layers = len(count)
    print(f"{len(records)} layer records, {steps} steps, {layers} layers, top_k {k}; resident share {frac:.2f} by popularity over this log",
          file=out)

    # Weight by rank, after the router's renormalisation over k.
    rank = [0.0] * k
    nrow = 0
    for _, _, rows in records:
        for row in rows:
            row = row["chosen"]
            s = sum(w for _, w in row) or 1.0
            for i, (_, w) in enumerate(sorted(row, key=lambda e: -e[1])):
                rank[i] += w / s
            nrow += 1
    print("weight by rank: " + " ".join(f"{100 * r / nrow:.1f}" for r in rank) + " %", file=out)

    def run(name, keep):
        dropped, worst, distinct, misses, hits_all = [], 0.0, 0, 0, 0
        for _, layer, rows in records:
            used = set()
            for full in rows:
                row = full["chosen"]
                s = sum(w for _, w in row) or 1.0
                kept = keep(row, layer) if not getattr(keep, "full", False) else keep(full, layer)
                # The error's size: the served weights of the experts no longer run (after renormalising, the rest move by as much).
                gone = {e for e, _ in row} - {e for e, _ in kept}
                d = sum(w for e, w in row if e in gone) / s
                dropped.append(d)
                worst = max(worst, d)
                used.update(e for e, _ in kept)
            distinct += len(used)
            m = sum(1 for e in used if e not in resident[layer])
            misses += m
            hits_all += len(used) - m
        a = distinct / steps
        mi = misses / steps
        hit = hits_all / max(distinct, 1)
        mean = sum(dropped) / len(dropped)
        p99 = sorted(dropped)[int(0.99 * (len(dropped) - 1))]
        return dict(name=name, mean=mean, p99=p99, worst=worst, experts=a, misses=mi, hit=hit)

    base = run(f"top-{k} (served)", lambda row, layer: row)
    cut_ms = lambda r: (base["misses"] - r["misses"]) * miss_ms + (base["experts"] - r["experts"]) * expert_mb / gbps
    print(f"\nserved: {base['experts']:.0f} different experts a step, {base['misses']:.1f} from RAM (hit rate {100 * base['hit']:.2f} %)", file=out)
    print(f"ceiling: all misses cost about {base['misses'] * miss_ms:.2f} ms a step and all expert bytes {base['experts'] * expert_mb / gbps:.2f} ms;"
          " no row below can save more than their sum", file=out)
    rows_out = [base]
    for n in range(k - 1, max(k - 5, 0), -1):
        rows_out.append(run(f"G4R_TOPK={n}", lambda row, layer, n=n: keep_topk(row, n)))
    for tau in (0.02, 0.04, 0.06, 0.08):
        rows_out.append(run(f"drop under {tau:.2f}", lambda row, layer, t=tau: keep_tau(row, t)))
    for tau in (0.04, 0.08, 0.12):
        rows_out.append(run(f"drop RAM experts under {tau:.2f}", lambda row, layer, t=tau: keep_tau_missing(row, t, resident[layer])))
    for lam in (0.05, 0.1, 0.2, 0.3):
        f = lambda full, layer, l=lam: cache_prior(full, k, resident[layer], l, avg_range)
        f.full = True
        rows_out.append(run(f"cache-prior {lam:.2f}", f))
    print(f"\naverage router score range {avg_range:.2f}; a cache-prior bias is that times its factor", file=out)
    print("\n| form | weight dropped: mean | p99 | worst | experts a step | from RAM | ms saved, at most |", file=out)
    print("|---|---|---|---|---|---|---|", file=out)
    ceiling = base["misses"] * miss_ms + base["experts"] * expert_mb / gbps
    bad = 0
    for r in rows_out:
        ms = cut_ms(r)
        flag = ""
        if ms > ceiling + 1e-9:
            flag, bad = " RECHECK: above the ceiling", 1
        print(f"| {r['name']} | {100 * r['mean']:.2f} % | {100 * r['p99']:.1f} % | {100 * r['worst']:.1f} % | {r['experts']:.0f} | {r['misses']:.1f} |"
              f" {ms:.2f}{flag} |", file=out)
    return bad


def self_test():
    """A made-up log in G4R_ROUTE_LOG's format: popular experts score higher, scores fall off by rank. Checks the parsing, that the
    router's weights are recovered from the logged scores, the share top-8 drops, and that nothing claims more than the ceiling."""
    import io
    rnd = random.Random(1)
    ne, k, lines = 64, 10, []
    for step in range(150):
        for layer in range(3):
            T, parts = 2, []
            for _ in range(T):
                sc = [rnd.gauss(0, 1) - 0.05 * e for e in range(ne)]
                order = sorted(range(ne), key=lambda e: -sc[e])
                ids = order[:k]
                mx = sc[ids[0]]
                w = [math.exp(sc[e] - mx) for e in ids]
                tot = sum(w)
                parts.append(f"| {min(sc):.5g} {max(sc):.5g} " + " ".join(f"{e}:{x / tot:.5g}" for e, x in zip(ids, w)) + " / "
                             + " ".join(f"{e}:{sc[e]:.5g}" for e in order[:32]))
            lines.append(f"S {step} L {layer} T {T} k {k} E {ne} " + " ".join(parts))
    recs = [parse(l) for l in lines]
    ok = all(r is not None for r in recs)
    # The weights the router served are the softmax of the logged scores over the chosen experts.
    err = max(abs(w - v) for _, _, rows in recs for row in rows
              for (e, w), (_, v) in zip(row["chosen"], softmax_top(row["top"], [e for e, _ in row["chosen"]])))
    ok = ok and err < 2e-4
    want = sum(sum(sorted((w for _, w in row["chosen"]), reverse=True)[8:]) for _, _, rows in recs for row in rows) / (len(recs) * 2)
    buf = io.StringIO()
    rc = study(recs, 0.4, 2.09, 0.18, 639.0, out=buf)
    text = buf.getvalue()
    line = [l for l in text.splitlines() if l.startswith("| G4R_TOPK=8 ")]
    got = float(line[0].split("|")[2].strip().rstrip(" %")) / 100 if line else -1
    ok = ok and rc == 0 and "RECHECK" not in text and abs(got - want) < 2e-4 and "cache-prior 0.10" in text
    print(text if not ok else f"route_study self-test: passed (weights recovered within {err:.1e}; top-8 drops {100 * got:.2f} %, expected {100 * want:.2f} %)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", nargs="?")
    ap.add_argument("--resident", type=float, default=0.38, help="share of each layer's experts on the card (IQ3_S served: about 0.38)")
    ap.add_argument("--expert-mb", type=float, default=2.09, help="MB of one expert's gate, up and down (IQ3_S and the Coder: 2.09)")
    ap.add_argument("--miss-ms", type=float, default=0.18, help="ms to read one expert from system RAM (PCIe 3.0 x16: 0.18)")
    ap.add_argument("--gbps", type=float, default=639.0, help="the card's memory speed, GB/s (MB / GB/s = ms)")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.log:
        ap.error("a log, or --self-test")
    return study(read(a.log), a.resident, a.expert_mb, a.miss_ms, a.gbps)


if __name__ == "__main__":
    sys.exit(main())
