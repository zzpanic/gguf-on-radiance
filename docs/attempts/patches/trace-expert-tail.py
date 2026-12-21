# trace-expert-tail.py TRACE [chain|own] -- the gg_i8 expert-tail analysis, two modes.
# TRACE: a kernel_trace.csv, or a directory to glob trace/**/*kernel_trace.csv in (the g8-vattn
# vctx traces and this round's step-2 traces both fit).
#
# chain (the 21 Dec round's predecessor, g8-vattn): queue 2 only, own time of every gg_i8 launch
#   after its predecessor's end (a chained launch's duration includes its predecessors' wait),
#   percentiles and the >120us tail per context group. Kept so the g8-vattn numbers re-read.
# own (the 21 Dec worklist step 2.2, for an UNCHAINED trace -- RADIANCE_AQL_HOST_CHAIN=0, where a
#   launch's duration IS its own):
#   - every queue's work timed (busy = union of its kernel intervals, not just queue 2),
#   - the gg_i8 duration distribution per context group, and the tail (>120us) still there?,
#   - for every >120us launch: what overlapped it on the other queues (copies, prefetch, KV
#     moves -- aggregated by kernel, plus the share of slow launches with nothing overlapping),
#   - the gap before each launch (end of the previous gg_i8 -> this start), slow vs fast: is the
#     tail in the kernel (duration) or before it (the launch waits on something outside itself)?
#
# Steps are delimited by the per-step dense marker launch (gg_gemv_kernel<2,...> at grid 31040 on
# the Coder; MARKER below), groups by gaps > 1 s between markers (one group per context depth).
import csv, glob, sys, os, collections, bisect

MARKER_GRID = 31040          # the Coder's once-per-step dense gemv launch (gg_gemv_kernel<2,...>)
SLOW_US = 120.0              # the tail's threshold, as in the g8-vattn read

def q(v, p): return v[min(len(v) - 1, int(p * len(v)))]

def load(path):
    if os.path.isdir(path):
        f = glob.glob(os.path.join(path, "trace", "**", "*kernel_trace.csv"), recursive=True)
        if not f: f = glob.glob(os.path.join(path, "**", "*kernel_trace.csv"), recursive=True)
        if len(f) != 1: sys.exit(f"{path}: {len(f)} traces, want 1")
        path = f[0]
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append((int(r["Queue_Id"]), int(r["Start_Timestamp"]), int(r["End_Timestamp"]),
                     r["Kernel_Name"], int(r["Grid_Size_X"]) // max(1, int(r["Workgroup_Size_X"]))))
    rows.sort(key=lambda r: r[1])
    return path, rows

def groups_of(rows):
    """Context groups: marker launches on queue 2, split where the gap exceeds 1 s."""
    lm = [i for i, r in enumerate(rows) if r[0] == 2 and r[4] == MARKER_GRID]
    groups, cur = [], [lm[0]]
    for a, b in zip(lm, lm[1:]):
        if rows[b][1] - rows[a][2] > 1e9: groups.append(cur); cur = [b]
        else: cur.append(b)
    groups.append(cur)
    return [g for g in groups if len(g) >= 150]

def busy(iv):
    """Union of [start, end) intervals, in ns."""
    iv = sorted(iv); tot = 0; cs = ce = None
    for s, e in iv:
        if cs is None: cs, ce = s, e
        elif s > ce: tot += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    if cs is not None: tot += ce - cs
    return tot / 1e6

def mode_chain(rows):
    for gi, g in enumerate(groups_of(rows)):
        steps = len(g) - 1; pe = 0; own = []
        for qi, s, e, nm, _ in rows[g[0]:g[-1] + 1]:
            if qi != 2: continue
            if "gg_i8" in nm: own.append(max(0, e - max(s, pe)) / 1000)
            pe = max(pe, e)
        own.sort(); slow = [x for x in own if x > SLOW_US]
        print(f"chain g{gi} steps {steps} n/step {len(own)/steps:.0f} own us p10 {q(own,.1):.0f} "
              f"p50 {q(own,.5):.0f} p75 {q(own,.75):.0f} p90 {q(own,.9):.0f} p99 {q(own,.99):.0f} "
              f"max {own[-1]:.0f} | sum {sum(own)/1000/steps:.2f} ms/step; >{SLOW_US:.0f}us: "
              f"{len(slow)/steps:.1f}/step carrying {sum(slow)/1000/steps:.2f} ms/step")

def mode_own(rows):
    # 1. every queue's work
    per_q = collections.defaultdict(list); qn = collections.Counter()
    for qi, s, e, nm, _ in rows:
        per_q[qi].append((s, e)); qn[(qi, nm[:56])] += 1
    print("queues (busy ms, launches, top kernels):")
    for qi in sorted(per_q):
        top = [(n, c) for (q, n), c in qn.most_common() if q == qi][:3]
        print(f"  q{qi}: {busy(per_q[qi]):.0f} ms, {sum(1 for r in rows if r[0]==qi)} launches; "
              + "; ".join(f"{c}x {n}" for n, c in top))
    # 2./3. gg_i8 durations per group, and the tail
    i8 = [(s, e) for qi, s, e, nm, _ in rows if qi == 2 and "gg_i8" in nm]
    other = [(qi, s, e, nm[:56]) for qi, s, e, nm, _ in rows if qi != 2]
    ostarts = [o[1] for o in other]
    o_by_name = collections.defaultdict(lambda: [0, 0.0, 0])   # name -> [overlaps, overlap us, slow launches touched]
    per_group = []
    for gi, g in enumerate(groups_of(rows)):
        t0, t1 = rows[g[0]][1], rows[g[-1]][2]
        steps = len(g) - 1
        gl = [(s, e) for s, e in i8 if t0 <= s <= t1]
        durs = sorted((e - s) / 1000 for s, e in gl)
        slow = [x for x in durs if x > SLOW_US]
        # gap before each launch: previous gg_i8's end -> this start
        gaps_slow, gaps_fast = [], []
        prev_end = None
        for s, e in gl:
            d = (e - s) / 1000
            if prev_end is not None:
                (gaps_slow if d > SLOW_US else gaps_fast).append((s - prev_end) / 1000)
            prev_end = e
        # overlap of every slow launch with the other queues
        touched = 0
        for s, e in gl:
            if (e - s) / 1000 <= SLOW_US: continue
            j = bisect.bisect_left(ostarts, s - 50_000_000)   # nothing starts >50 ms before and still overlaps
            hit = False
            while j < len(other) and other[j][1] < e:
                qi, os_, oe, onm = other[j]
                if oe > s:
                    ov = (min(oe, e) - max(os_, s)) / 1000
                    a = o_by_name[onm]; a[0] += 1; a[1] += ov; hit = True
                j += 1
            touched += hit
        per_group.append((gi, steps, durs, slow))
        print(f"own g{gi} steps {steps} n/step {len(gl)/steps:.0f} dur us p10 {q(durs,.1):.0f} "
              f"p50 {q(durs,.5):.0f} p75 {q(durs,.75):.0f} p90 {q(durs,.9):.0f} p99 {q(durs,.99):.0f} "
              f"max {durs[-1]:.0f} | sum {sum(durs)/1000/steps:.2f} ms/step; >{SLOW_US:.0f}us: "
              f"{len(slow)/steps:.1f}/step carrying {sum(slow)/1000/steps:.2f} ms/step; "
              f"slow with overlap {touched}/{len(slow)}")
        if gaps_slow:
            print(f"  gap before launch us (prev gg_i8 end -> start): slow median {q(sorted(gaps_slow),.5):.0f} "
                  f"p90 {q(sorted(gaps_slow),.9):.0f}; fast median {q(sorted(gaps_fast),.5):.0f} "
                  f"p90 {q(sorted(gaps_fast),.9):.0f}")
    # aggregate overlap table over all groups
    print(f"overlap of >{SLOW_US:.0f}us gg_i8 launches with the other queues (all groups):")
    for nm, (n, ov, _) in sorted(o_by_name.items(), key=lambda kv: -kv[1][1])[:12]:
        print(f"  {ov/1000:9.1f} ms in {n:6d} overlaps (mean {ov/n:6.1f} us)  {nm}")
    if not o_by_name:
        print("  none: no slow launch overlapped any copy/prefetch/KV kernel")

path, rows = load(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "own"
print(f"{path}: {len(rows)} rows, mode {mode}")
(mode_chain if mode == "chain" else mode_own)(rows)
