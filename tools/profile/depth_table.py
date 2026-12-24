#!/usr/bin/env python3
"""Which draft depth pays on this card: a step-cost table and the drafts' acceptance give tokens a ms for each depth. CPU only.

  depth_table.py AB_DIR [--ctx N] [--arms A,B,...] [--depth ARM=D ...]
      A served run of tools/ab/ab.sh whose arms differ in num-speculative-tokens (yaml:num-speculative-tokens=D; an arm without it
      is depth 1, as serve/coder-default.yaml). Reads each arm's one-request rows at context N (default: the smallest), takes the
      medians of ms a step and tokens a step, and works out the rest. One arm a depth: the first, or those named by --arms.
  depth_table.py --steps D:MS,... --tok D:TOK,...
      The same from figures typed in: the step time and tokens a step measured at each depth.
  depth_table.py --rows R:MS,... --draft MS --accept A1,A2,...
      A forecast. ROWS: a verify step's time at R token rows without its draft passes (a trace's step less its "draft pass" line, or
      a row sweep); DRAFT: one draft pass (the MTP head runs once a draft, in series); ACCEPT: the chance that draft k is accepted
      when the ones before it were (a1 = tokens a step at depth 1 less 1). Depth d costs ROWS[d+1] + d * DRAFT.
      --draft-once MS instead: a drafter that writes all its drafts in one pass (DFlash2), the same cost at any depth.

Tokens a step at depth d are 1 + a1 + a1 a2 + ... + a1...ad. From served depths 1 to d the a's follow in turn (a_k is the gain in tokens a
step from depth k-1 to k over a1...a(k-1)); that holds when draft k's chance doesn't depend on how many follow it, true of the serial MTP
head at temperature 0, roughly with coupling. For each depth it prints tokens a step, the step, tokens a second, and the step time at which
it would tie the best shallower depth: how much cheaper its rows must get before it pays."""
import glob, json, os, re, statistics as st, sys


def tokens(acc, d):
    t, p = 1.0, 1.0
    for a in acc[:d]:
        p *= a
        t += p
    return t


def accept_from(tok):
    """Conditional acceptance a1..ad from tokens a step at depths 1..d (each needs the one before it)."""
    acc, p = [], 1.0
    for d in range(1, max(tok) + 1):
        if d not in tok or (d - 1) not in tok and d > 1:
            break
        prev = tok.get(d - 1, 1.0)
        a = (tok[d] - prev) / p if p > 0 else 0.0
        acc.append(a)
        p *= a
    return acc


def from_ab(path, ctx, over, only=None):
    arms = {}
    for line in open(os.path.join(path, "arms.txt")):
        f = line.split()
        if not f or f[0].startswith("#") or (only and f[0] not in only):
            continue
        d = 1
        for kv in f[3:]:
            m = re.fullmatch(r"yaml:num-speculative-tokens=(\d+)", kv)
            if m:
                d = int(m.group(1))
        arms[f[0]] = over.get(f[0], d)
    got = {}
    for fn in sorted(glob.glob(os.path.join(path, "ctx-*.txt"))):
        tag = os.path.basename(fn)[4:-4]
        if tag.startswith("w-"):
            continue
        arm = tag.rsplit("-", 1)[0]
        for line in open(fn):
            if line.startswith("{"):
                r = json.loads(line)
                if r.get("ms_step"):
                    got.setdefault((arm, r["depth_target"]), []).append(r)
    if not got:
        sys.exit(f"{path}: no one-request rows (ctx-*.txt)")
    ctx = ctx or min(k[1] for k in got)
    steps, tok, texts = {}, {}, {}
    for arm, d in arms.items():
        v = got.get((arm, ctx))
        if not v:
            continue
        if d in steps:
            print(f"note: two arms at depth {d}; using the first ({arm} left out)")
            continue
        steps[d] = st.median(x["ms_step"] for x in v)
        tok[d] = st.median(x["tok_step"] for x in v)
        texts[d] = sorted({json.dumps(x["text"]) for x in v})
    print(f"{path}, one request at {ctx} tokens of context, medians of each arm's boots")
    if 0 in texts:
        for d in sorted(texts):
            if d:
                print(f"  depth {d}: text {'the same as' if texts[d] == texts[0] else 'DIFFERS from'} depth 0")
    return steps, tok


def pairs(s, f=float):
    out = {}
    for x in s.split(","):
        k, v = x.split(":")
        out[int(k)] = f(v)
    return out


def table(steps, tok, acc):
    rate = {d: tok[d] / steps[d] for d in steps}
    best = max(rate, key=rate.get)
    print(f"{'depth':>5s} {'tokens a step':>14s} {'ms a step':>10s} {'tok/s':>7s} {'ties the best shallower at':>27s}")
    for d in sorted(steps):
        shallower = [rate[e] for e in rate if e < d]
        tie = f"{tok[d] / max(shallower):.2f} ms" if shallower else ""
        mark = "  <- best" if d == best else ""
        print(f"{d:5d} {tok[d]:14.3f} {steps[d]:10.2f} {1000 * rate[d]:7.1f} {tie:>27s}{mark}")
    if acc:
        print("acceptance of draft k when the ones before it were accepted: " + ", ".join(f"a{i + 1} {a:.3f}" for i, a in enumerate(acc)))
    return best


def main(a):
    if not a or a[0] in ("-h", "--help"):
        sys.exit(__doc__)
    opt = {}
    over = {}
    pos = []
    i = 0
    while i < len(a):
        if a[i] == "--depth":
            k, v = a[i + 1].split("=")
            over[k] = int(v)
            i += 2
        elif a[i].startswith("--"):
            opt[a[i]] = a[i + 1]
            i += 2
        else:
            pos.append(a[i])
            i += 1
    if pos:
        only = set(opt["--arms"].split(",")) if "--arms" in opt else None
        steps, tok = from_ab(pos[0], int(opt.get("--ctx", 0)), over, only)
        acc = accept_from(tok)
    elif "--rows" in opt:
        rows = pairs(opt["--rows"])
        acc = [float(x) for x in opt["--accept"].split(",")]
        once = "--draft-once" in opt
        dr = float(opt["--draft-once"] if once else opt.get("--draft", 0))
        steps, tok = {}, {}
        for d in range(0, len(acc) + 1):
            if d + 1 in rows:
                steps[d] = rows[d + 1] + (dr if once and d else d * dr)
                tok[d] = tokens(acc, d)
    else:
        steps, tok = pairs(opt["--steps"]), pairs(opt["--tok"])
        acc = accept_from(tok)
    if not steps:
        sys.exit("no depth has both a step time and tokens a step")
    table(steps, tok, acc)


if __name__ == "__main__":
    main(sys.argv[1:])
