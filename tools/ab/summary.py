# summary.py DIR: medians, spreads, text and acceptance per arm of a run of tools/ab/ab.sh. The first arm in arms.txt is the
# control; warm-up boots (w-*) are left out. A difference counts only beyond both arms' spreads (min-max) and 0.1 ms (OPTIMISING.md, rule 10).
import json, os, sys, glob, statistics
d = sys.argv[1]
arms = [l.split()[0] for l in open(os.path.join(d, "arms.txt")) if l.strip() and not l.lstrip().startswith("#")]
def rows(prefix):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, prefix + "-*.txt"))):
        tag = os.path.basename(f)[len(prefix) + 1:-4]
        if tag.startswith("w-"): continue
        arm = tag.rsplit("-", 1)[0]
        for line in open(f):
            line = line.strip()
            if not line.startswith("{"): continue
            r = json.loads(line)
            out.setdefault((arm, r["depth_target"]), []).append(r)
    return out
for prefix, label in (("ctx", "one request"), ("ctx2", "two requests")):
    rs = rows(prefix)
    if not rs: continue
    depths = sorted({k[1] for k in rs})
    print(f"## {label}")
    for dep in depths:
        ctl = None
        for a in arms:
            v = rs.get((a, dep))
            if not v: print(f"  {a:14s} {dep:>7d}: no rows"); continue
            ms = [x["ms_step"] for x in v if x["ms_step"] is not None]
            med = statistics.median(ms); lo, hi = min(ms), max(ms)
            texts = sorted({json.dumps(x["text"]) for x in v})
            acc = sorted({(x["accepted"], x["drafted"]) for x in v})
            steps = sorted({x["steps"] for x in v})
            tps = statistics.median([1000 * x["tok_step"] / x["ms_step"] for x in v if x["ms_step"]])
            pf = [x["prefill_s"] for x in v if "prefill_s" in x]
            pfs = f"  prefill {statistics.median(pf):.1f} s ({min(pf):.1f}-{max(pf):.1f})" if pf else ""
            line = f"  {a:14s} {dep:>7d}: median {med:7.2f} ms  (min {lo:.2f} max {hi:.2f}, spread {hi-lo:.2f}, n={len(ms)})  {tps:.1f} tok/s{pfs}  steps {steps}  accepted/drafted {acc}  text {texts}"
            if ctl is None: ctl = (med, lo, hi, texts)
            else:
                dm = med - ctl[0]
                beyond = (hi < ctl[1] or lo > ctl[2]) and abs(dm) >= 0.1
                line += f"  | vs {arms[0]}: {dm:+.2f} ms {'BEYOND spread' if beyond else 'within noise'}; text {'same' if texts == ctl[3] else 'DIFFERS'}"
            print(line)
