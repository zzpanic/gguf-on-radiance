#!/usr/bin/env python3
"""The pack round-trip check: every tensor of the GGUF (and of the mmproj) is rebuilt from the pack and compared with the
file it came from. A pack that changed any weight can't pass. tools/pack_roundtrip.sh runs it; tools/pack.sh runs that last.

  python3 tools/pack_roundtrip.py plan   --pack PACK.rad --list PACK.list --planes PACK.planes --gguf GGUF --sources SOURCES.jsonl
                                         [--mmproj MMPROJ] [--skeleton SKELDIR] [--ple-key FILE]
                                         [--donor DONOR.rad --donor-planes DONOR.planes] --jobs JOBS --state STATE.json
  python3 tools/pack_roundtrip.py report --state STATE.json --results RESULTS --out REPORT.jsonl

PACK.list is `rad-info -v PACK.rad`, PACK.planes `rad-info --planes '*' PACK.rad`, SOURCES.jsonl the plan pass's
`rad-convert --plan-only --sources` (tools/pack.sh keeps it in build/pack/). `plan` checks the plain weights itself and
writes one job a quantised GGUF weight for tools/pack_roundtrip (C++), which rebuilds its blocks; `report` joins the two,
writes one JSON line a source tensor and a summary line, prints the summary and exits 1 on any failure.

What counts:

- A block-quantised GGUF tensor passes when every one of its rows is held by ggufimport weights whose blocks rebuild byte
  for byte and whose planes are exactly the blocks unpacked (tools/pack_roundtrip.cpp). Which weight holds which rows is
  ggufimport's documented map (plugins/ggufimport/ggufimport.cpp), written again here, and must agree with the tensors
  the plan pass says each weight reads.
- A float tensor passes when the pack's values are the file's values, bit for bit, after the skeleton's one declared
  layout change (the delta net's value heads regrouped, tools/skeleton.py's HEAD_ROWS and PER_HEAD). Stored wider
  (f16 as f32) or narrower with every value exact is reported, and passes; a value that changed fails.
- Not from the GGUF, each listed by name: the MTP head (compared with the donor's planes when --donor is given, its plain
  weights with the skeleton), what the skeleton derives (ssm_a_log, the PLE tables: recomputed), and the Q2_0 build's
  ple_key, which the pack takes in bf16 from the IQ2_XS GGUF (docs/PACK.md; compared with --ple-key's file).
- A pack weight that fits none of these, or a source tensor no weight holds, fails."""
import argparse
import json
import math
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also under python -I
import gguflib  # noqa: E402
from skeleton import HEAD_ROWS, PER_HEAD  # noqa: E402
from vision import BLOCK as VISION_BLOCK  # noqa: E402

ENTRY = re.compile(r"^\s+(\S+)\s+(\S+)\s+(\d+(?:x\d+)*)\s+[\d.]+ (?:[KMGT]i)?B\s+@(\d+)\s*(.*?)\s*$")
PLAIN = {"bf16": 2, "f16": 2, "f32": 4, "i32": 4, "i64": 8}
FLOAT_SIZE = {"f32": 4, "f16": 2, "bf16": 2}
GGUF_FLOAT = {0: "f32", 1: "f16", 30: "bf16", 26: "i32", 27: "i64"}
MXFP4 = 39
CHUNK = 1 << 24
BIG = 1 << 30           # a plain weight larger than this is compared in chunks


# ---------------------------------------------------------------- reading the inputs

def listing(path):
    """{name: (encoding, shape, offset, rule)} from `rad-info -v`."""
    out = {}
    with open(path) as f:
        for line in f:
            m = ENTRY.match(line)
            if m:
                name, enc, shape, off, rule = m.groups()
                out[name] = (enc, [int(d) for d in shape.split("x")], int(off), rule)
    if not out:
        sys.exit(f"{path}: no weights listed (it wants rad-info -v)")
    return out


def planes(path, names):
    """{weight: [(role, offset, bytes)]} from `rad-info --planes '*'` (`offset bytes name` lines). A plane's name is its
    weight's name, then a separator, then its role; a weight's only plane may carry no role."""
    out, by_len = {}, sorted(names, key=len, reverse=True)
    with open(path) as f:
        for line in f:
            parts = line.split(None, 2)
            if len(parts) != 3 or not parts[0].isdigit() or not parts[1].isdigit():
                continue
            off, size, name = int(parts[0]), int(parts[1]), parts[2].strip()
            w = name if name in names else next((n for n in by_len if name.startswith(n) and name[len(n)] in ":./[ "), None)
            if w is None:
                out.setdefault("", []).append((name, off, size))       # a plane of no listed weight
                continue
            out.setdefault(w, []).append((name[len(w):].lstrip(":./[ ").rstrip("]"), off, size))
    if not out:
        sys.exit(f"{path}: no `offset bytes name` lines (it wants rad-info --planes '*')")
    return out


def sources(path):
    """{engine weight: [skeleton tensors it reads, in order]} from the plan pass."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                w = json.loads(line)
                out[w["name"]] = [p["tensor"] for p in w.get("pieces", []) + w.get("scales", []) if p]
    return out


def safetensors(folder):
    """{name: (dtype, shape, path, offset, nbytes)} of a skeleton's model.safetensors."""
    path = os.path.join(folder, "model.safetensors")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return {k: (v["dtype"].lower(), v["shape"], path, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
            for k, v in hdr.items() if k != "__metadata__"}


def read(path, off, n):
    with open(path, "rb") as f:
        f.seek(off)
        data = f.read(n)
    if len(data) != n:
        raise ValueError(f"{path}: short read at {off}")
    return data


def rows_of(t):
    return math.prod(t.ne[1:])


# ---------------------------------------------------------------- the GGUF map, as ggufimport documents it

def gguf_pieces(g, name, blk=None):
    """[(tensor, first row, rows, value rows)] that ggufimport takes for engine weight NAME, or None. ggufimport.cpp's
    table: experts split from ffn_{gate,up,down}_exps, ffn_gate_up_shexp and ssm_inz joined, attn_qg from attn_q,
    ffn_swiglu_gate_shexp from ffn_gate_shexp, ffn_gate_shexp from ffn_gate_inp_shexp, ple_ngram from
    per_layer_token_embd, anything else by its own name."""
    if blk is not None:
        name = re.sub(r"^blk\.\d+\.", f"blk.{blk}.", name)
    inner = int(g.get("qwen4exp.ssm.inner_size", 0))
    hk, hv = int(g.get("qwen4exp.ssm.group_count", 0)), int(g.get("qwen4exp.ssm.time_step_rank", 0))

    def whole(n):
        t = g.tensors.get(n)
        if t is None:
            return None
        value = inner if hv > hk > 0 and re.search(r"\.attn_(qkv|gate)\.weight$", n) else 0
        return (n, 0, rows_of(t), value)

    def expert(n, e):
        t = g.tensors.get(n)
        if t is None or len(t.ne) != 3 or not 0 <= e < t.ne[2]:
            return None
        return (n, e * t.ne[1], t.ne[1], 0)

    m = re.match(r"^(blk\.\d+\.)ffn_(gate_up|down)_exps\.(\d+)\.weight$", name)
    if m:
        pre, part, e = m.group(1), m.group(2), int(m.group(3))
        if part == "down":
            got = [expert(pre + "ffn_down_exps.weight", e)]
        else:
            got = ([expert(pre + "ffn_gate_exps.weight", e)] if pre + "ffn_gate_exps.weight" in g.tensors else []) + \
                  [expert(pre + "ffn_up_exps.weight", e)]
        return None if None in got else got
    m = re.match(r"^(blk\.\d+\.)(ffn_gate_up_shexp|ssm_inz)\.weight$", name)
    if m:
        a, b = ("ffn_gate_shexp", "ffn_up_shexp") if m.group(2) == "ffn_gate_up_shexp" else ("attn_qkv", "attn_gate")
        got = [whole(m.group(1) + a + ".weight"), whole(m.group(1) + b + ".weight")]
        return None if None in got else got
    m = re.match(r"^(blk\.\d+\.)(attn_qg|ffn_swiglu_gate_shexp|ffn_gate_shexp)\.weight$", name)
    if m:
        src = {"attn_qg": "attn_q", "ffn_swiglu_gate_shexp": "ffn_gate_shexp", "ffn_gate_shexp": "ffn_gate_inp_shexp"}[m.group(2)]
        got = whole(m.group(1) + src + ".weight")
        return got and [got]
    if re.match(r"^blk\.\d+\.ple_ngram\.weight$", name):
        got = whole("per_layer_token_embd.weight")
        return got and [got]
    got = whole(name)
    return got and [got]


# ---------------------------------------------------------------- float tensors

def to_f32_bits(data, dtype):
    """Bytes of f32 bit patterns holding the same values (exact for f16 and bf16)."""
    if dtype == "f32":
        return bytes(data)
    if dtype == "bf16":
        out = bytearray(len(data) * 2)
        out[2::4], out[3::4] = data[0::2], data[1::2]
        return bytes(out)
    if dtype == "f16":
        n = len(data) // 2
        return struct.pack(f"<{n}f", *struct.unpack(f"<{n}e", data))
    raise ValueError(dtype)


def compare_values(got, got_dtype, want, want_dtype):
    """'' when the values are the same, bit for bit (dtypes may differ), else the reason. Integer tables by bytes."""
    if got_dtype == want_dtype or got_dtype not in FLOAT_SIZE or want_dtype not in FLOAT_SIZE:
        if got_dtype != want_dtype:
            return f"stored as {got_dtype}, the source is {want_dtype}"
        if bytes(got) == bytes(want):
            return ""
        i = next(i for i in range(len(got)) if got[i] != want[i])
        return f"byte {i} differs"
    n = len(want) // FLOAT_SIZE[want_dtype]
    if len(got) // FLOAT_SIZE[got_dtype] != n:
        return f"{len(got) // FLOAT_SIZE[got_dtype]} values, the source has {n}"
    changed, first = 0, None
    step = CHUNK // 4
    for i in range(0, n, step):
        k = min(step, n - i)
        a = to_f32_bits(got[i * FLOAT_SIZE[got_dtype]:(i + k) * FLOAT_SIZE[got_dtype]], got_dtype)
        b = to_f32_bits(want[i * FLOAT_SIZE[want_dtype]:(i + k) * FLOAT_SIZE[want_dtype]], want_dtype)
        if a != b:
            for j in range(k):
                if a[4 * j:4 * j + 4] != b[4 * j:4 * j + 4]:
                    changed += 1
                    if first is None:
                        first = i + j
    if changed:
        return f"stored as {got_dtype} from {want_dtype}: {changed} of {n} values changed, the first at index {first}"
    return ""


def compare_stream(pack, off, got_dtype, gguf, t):
    """compare_values over a large float tensor stored in the same order, a chunk at a time, so it needn't fit in memory."""
    want_dtype = GGUF_FLOAT[t.type]
    gs, ws = PLAIN[got_dtype], PLAIN[want_dtype]
    m = gguf._maps[t.path]
    step, changed, first, why = CHUNK // 4, 0, None, ""
    with open(pack, "rb") as f:
        f.seek(off)
        for i in range(0, t.count, step):
            k = min(step, t.count - i)
            got = f.read(k * gs)
            want = m[t.offset + i * ws:t.offset + (i + k) * ws]
            why = compare_values(got, got_dtype, want, want_dtype)
            if why and got_dtype in FLOAT_SIZE and want_dtype in FLOAT_SIZE and "values changed" in why:
                n, at = re.search(r": (\d+) of \d+ values changed, the first at index (\d+)", why).groups()
                changed += int(n)
                first = i + int(at) if first is None else first
                why = ""
            elif why:
                return f"{why} (in the values from {i})"
    if changed:
        return f"stored as {got_dtype} from {want_dtype}: {changed} of {t.count} values changed, the first at index {first}"
    return ""


def regroup(data, n_rows, value_rows, hk, hv):
    """The skeleton's layout change, as ggufimport's source_row orders rows: grouped row <- llama.cpp's tiled row, over
    the last VALUE_ROWS of N_ROWS rows."""
    if not value_rows:
        return data
    row = len(data) // n_rows
    base, unit, ratio = n_rows - value_rows, value_rows // hv, hv // hk
    out = bytearray(data[:base * row])
    for v in range(value_rows):
        grouped = v // unit
        tiled = (grouped % ratio) * hk + grouped // ratio
        src = base + tiled * unit + v % unit
        out += data[src * row:(src + 1) * row]
    return bytes(out)


def layout_rows(g, name, t):
    """Value rows the skeleton regroups in GGUF float tensor NAME (0: none)."""
    hk, hv = int(g.get("qwen4exp.ssm.group_count", 0)), int(g.get("qwen4exp.ssm.time_step_rank", 0))
    inner = int(g.get("qwen4exp.ssm.inner_size", 0))
    if not (hk > 0 and hv > hk) or not name.startswith("blk."):
        return 0
    layer = ".".join(name.split(".")[:2])
    if f"{layer}.ssm_out.weight" not in g.tensors:
        return 0
    leaf = name.split(".", 2)[-1]
    return inner if leaf in HEAD_ROWS else hv if leaf in PER_HEAD else 0


def vision_source(skel_name):
    """The mmproj tensors behind a skeleton `model.visual.` tensor (tools/vision.py's names, inverted)."""
    rest = skel_name[len("model.visual."):]
    if rest == "patch_embed.proj.weight":
        return ["v.patch_embd.weight", "v.patch_embd.weight.1"]
    fixed = {"patch_embed.proj.bias": "v.patch_embd.bias", "pos_embed.weight": "v.position_embd.weight"}
    if rest in fixed:
        return [fixed[rest]]
    for src, dst in (("v.post_ln", "merger.norm"), ("mm.0", "merger.linear_fc1"), ("mm.2", "merger.linear_fc2")):
        for leaf in ("weight", "bias"):
            if rest == f"{dst}.{leaf}":
                return [f"{src}.{leaf}"]
    m = re.match(r"^blocks\.(\d+)\.(.+)\.(weight|bias)$", rest)
    inv = {v: k for k, v in VISION_BLOCK.items()}
    if m and m.group(2) in inv:
        return [f"v.blk.{m.group(1)}.{inv[m.group(2)]}.{m.group(3)}"]
    return None


# ---------------------------------------------------------------- plan

def plan(a):
    g = gguflib.GGUF(a.gguf)
    mm = gguflib.GGUF(a.mmproj) if a.mmproj else None
    lst = listing(a.list)
    pl = planes(a.planes, set(lst))
    src = sources(a.sources)
    skel = safetensors(a.skeleton) if a.skeleton else {}
    donor = listing(a.donor_list) if a.donor_list else {}
    dpl = planes(a.donor_planes, set(donor)) if a.donor_planes else {}
    layers = int(g.get("qwen4exp.block_count", 0))
    head = lambda n: n.startswith("mtp.") or n.startswith(f"blk.{layers}.")      # noqa: E731

    weights, covers, problems, jobs = {}, {}, [], []

    def cover(kind, tensor, how, weight, first=0, rows=None):
        covers.setdefault(f"{kind}:{tensor}", []).append(dict(how=how, weight=weight, first=first, rows=rows))

    def done(name, frm, ok_or_reason, **kw):
        weights[name] = dict(frm=frm, ok=ok_or_reason == "", detail=ok_or_reason, **kw)

    if "" in pl:
        problems.append(f"{len(pl[''])} planes belong to no listed weight, such as {pl[''][0][0]}")
    for name, (enc, shape, off, rule) in lst.items():
        count = math.prod(shape)
        reads = src.get(name)
        if enc in PLAIN:                                   # ------------------------------ plain weights
            size = count * PLAIN[enc]
            got = read(a.pack, off, size) if size <= BIG else None      # a large one is read in chunks below
            if reads is None:
                reads = [name] if name in g.tensors else None
            if not reads:
                done(name, "unknown", "the plan pass lists no source for it and the GGUF has no tensor of its name")
                continue
            if all(r in g.tensors for r in reads):
                ts = [g.tensors[r] for r in reads]
                replaced = len(ts) == 1 and ts[0].type not in GGUF_FLOAT and reads[0].endswith(".ple_key.weight")
                for r in reads:
                    cover("gguf", r, "replaced by the bf16 ple_key from the IQ2_XS GGUF (docs/PACK.md)" if replaced else "values",
                          name)
                if any(t.type not in GGUF_FLOAT for t in ts):
                    if replaced and a.ple_key and got is not None:
                        with open(a.ple_key, "rb") as f:
                            want = f.read()
                        done(name, "ple-key file", compare_values(got, enc, want, "bf16"))
                    elif replaced:
                        done(name, "ple-key file", "the GGUF holds it quantised and no --ple-key file was given to compare with")
                    else:
                        done(name, "gguf", f"plain {enc}, but its GGUF source {reads[0]} is block-quantised: a conversion")
                    continue
                if got is None and (len(ts) > 1 or layout_rows(g, reads[0], ts[0])):
                    done(name, "gguf", f"{size} bytes, too large to compare in memory, and joined or regrouped")
                    continue
                if got is None:
                    if ts[0].count != count:
                        done(name, "gguf", f"{count} values, its GGUF source {ts[0].count}")
                        continue
                    done(name, "gguf", compare_stream(a.pack, off, enc, g, ts[0]), stored=enc, source=GGUF_FLOAT[ts[0].type])
                    continue
                dts = {GGUF_FLOAT[t.type] for t in ts}
                if len(dts) != 1:
                    done(name, "gguf", "its GGUF sources are of different types")
                    continue
                want = b"".join(regroup(g.data(r), t.shape[0] if t.shape else 1, layout_rows(g, r, t),
                                        int(g.get("qwen4exp.ssm.group_count", 0)), int(g.get("qwen4exp.ssm.time_step_rank", 0)))
                                for r, t in zip(reads, ts))
                done(name, "gguf", compare_values(got, enc, want, dts.pop()), stored=enc, source=GGUF_FLOAT[ts[0].type])
                continue
            if got is None:
                done(name, "unknown", f"{size} bytes, too large to compare in memory, and not one GGUF tensor")
                continue
            if mm and all(r.startswith("model.visual.") for r in reads):
                vs = [vision_source(r) for r in reads]
                if None in vs or any(s not in mm.tensors for v in vs for s in v):
                    done(name, "mmproj", f"no mmproj tensor for {reads[0]}")
                    continue
                parts = []
                for v in vs:
                    if len(v) == 2:     # the patch embedding: llama.cpp's two frames, interleaved per input plane
                        t = mm.tensors[v[0]]
                        f0, f1 = mm.data(v[0]), mm.data(v[1])
                        step = t.shape[2] * t.shape[3] * FLOAT_SIZE[GGUF_FLOAT[t.type]]
                        parts.append(b"".join(f[i:i + step] for i in range(0, len(f0), step) for f in (f0, f1)))
                    else:
                        parts.append(mm.data(v[0]))
                dt = {GGUF_FLOAT.get(mm.tensors[s].type) for v in vs for s in v}
                why = compare_values(got, enc, b"".join(parts), dt.pop()) if len(dt) == 1 else "mixed mmproj types"
                done(name, "mmproj", why, stored=enc)
                for v in vs:
                    for s in v:
                        cover("mmproj", s, "values" if not why else "values differ", name)
                continue
            # not a GGUF or mmproj tensor: the head's plain weights, or something the skeleton derives
            frm = "head (donor, tools/drafter.py)" if head(name) else "derived by tools/skeleton.py"
            why = ""
            if len(reads) == 1 and reads[0].endswith(".ssm_a_log") and reads[0][:-4] in g.tensors:
                a_src = reads[0][:-4]
                t = g.tensors[a_src]
                av = struct.unpack(f"<{t.count}f", regroup(g.data(a_src), t.shape[0], layout_rows(g, a_src, t),
                                                           int(g.get("qwen4exp.ssm.group_count", 0)),
                                                           int(g.get("qwen4exp.ssm.time_step_rank", 0))))
                want = struct.pack(f"<{t.count}f", *(math.log(-v) if v < 0 else float("nan") for v in av))
                why = compare_values(got, enc, want, "f32")
                cover("gguf", a_src, "as ssm_a_log = log(-ssm_a)" if not why else "ssm_a_log differs", name)
            elif len(reads) == 1 and re.match(r"^blk\.\d+\.ple_(mult|vocab_sizes|offsets)$", reads[0]):
                key = {"ple_mult": "layer_multipliers", "ple_vocab_sizes": "head_vocab_sizes",
                       "ple_offsets": "head_offsets"}[reads[0].split(".")[-1]]
                vals = g.get(f"qwen4exp.ple.{key}") or []
                why = compare_values(got, enc, struct.pack(f"<{len(vals)}q", *vals), "i64")
            elif skel and len(reads) == 1 and reads[0] in skel:
                sdt, _, spath, soff, sn = skel[reads[0]]
                why = compare_values(got, enc, read(spath, soff, sn), sdt)
                frm += ", compared with the skeleton"
            else:
                frm += ", not compared" + ("" if skel else " (no --skeleton)")
            done(name, frm, why)
            continue
        # ---------------------------------------------------------------------------- quantised weights
        mine = pl.get(name)
        if not mine:
            done(name, "unknown", "rad-info --planes lists no plane of it")
            continue
        if rule.startswith("ggufimport"):
            blk = re.search(r"\bblk=(-?\d+)", rule)
            pieces = gguf_pieces(g, name, int(blk.group(1)) if blk and int(blk.group(1)) >= 0 else None)
            if not pieces:
                done(name, "gguf", "ggufimport's map gives it no GGUF tensor")
                continue
            if reads is not None and [p[0] for p in pieces] != [r for r in reads if r in g.tensors] and \
                    [p[0] for p in pieces] != reads:
                done(name, "gguf", f"the plan pass reads {reads}, ggufimport's map {[p[0] for p in pieces]}")
                continue
            rows = shape[0] if len(shape) > 1 else 1
            jobs.append(" ".join([name, str(rows), str(shape[-1]), str(len(mine))] +
                                 [f"{r or '-'} {o} {b}" for r, o, b in mine] + [str(len(pieces))] +
                                 [f"{t} {f} {n} {v}" for t, f, n, v in pieces]))
            weights[name] = dict(frm="gguf", ok=None, detail="rebuilt by tools/pack_roundtrip", pieces=pieces)
            continue
        if head(name):
            if name in donor and name in dpl:
                theirs = sorted(dpl[name])
                if [(r, b) for r, _, b in sorted(mine)] != [(r, b) for r, _, b in theirs]:
                    done(name, "head (donor)", "its planes differ in role or size from the donor's")
                    continue
                bad = [r for (r, o, b), (_, o2, _) in zip(sorted(mine), theirs) if read(a.pack, o, b) != read(a.donor, o2, b)]
                done(name, "head (donor), compared with the donor", f"plane {bad[0]} differs from the donor's" if bad else "")
            else:
                done(name, "head (donor), not compared (no --donor)", "")
            continue
        done(name, "unknown", f"a quantised weight with rule '{rule}', neither ggufimport's nor the head's")

    tensors = {f"gguf:{n}": dict(type=t.type, rows=rows_of(t)) for n, t in g.tensors.items()}
    if mm:
        tensors.update({f"mmproj:{n}": dict(type=t.type, rows=rows_of(t)) for n, t in mm.tensors.items()})
    with open(a.jobs, "w") as f:
        f.writelines(j + "\n" for j in jobs)
    with open(a.state, "w") as f:
        json.dump(dict(pack=os.path.basename(a.pack), gguf=os.path.basename(a.gguf),
                       mmproj=os.path.basename(a.mmproj) if a.mmproj else None, weights=weights, covers=covers,
                       tensors=tensors, problems=problems), f)
    print(f"{len(lst)} pack weights: {len(jobs)} to rebuild from the GGUF, {len(lst) - len(jobs)} checked here")


# ---------------------------------------------------------------- report

def report(a):
    with open(a.state) as f:
        s = json.load(f)
    weights, covers, problems = s["weights"], s["covers"], list(s["problems"])
    seen = set()
    with open(a.results) as f:
        for line in f:
            parts = line.rstrip("\n").split(" ", 3)
            if len(parts) < 3 or parts[0] not in ("OK", "FAIL") or parts[1] not in weights:
                continue
            w = weights[parts[1]]
            seen.add(parts[1])
            w["type"] = parts[2]
            if parts[0] == "OK":
                w["ok"], w["detail"] = True, f"{parts[3].split()[1]} blocks rebuilt and unpacked, byte for byte"
            else:
                w["ok"], w["detail"] = False, parts[3] if len(parts) > 3 else "failed"
    for name, w in weights.items():
        if w.get("pieces") is not None:
            if name not in seen:
                w["ok"], w["detail"] = False, "tools/pack_roundtrip gave no result for it"
            for t, first, rows, _ in w["pieces"]:
                covers.setdefault(f"gguf:{t}", []).append(
                    dict(how="rebuilt" if w["ok"] else "rebuild failed", weight=name, first=first, rows=rows))
    out, failed = [], 0
    for key, t in s["tensors"].items():
        cs = covers.get(key, [])
        why = ""
        if not cs:
            why = "no pack weight holds it"
        elif any(not weights.get(c["weight"], {}).get("ok") for c in cs):
            bad = next(c for c in cs if not weights.get(c["weight"], {}).get("ok"))
            why = f"{bad['weight']}: {weights.get(bad['weight'], {}).get('detail', 'failed')}"
        else:
            spans = sorted((c["first"], c["first"] + c["rows"]) for c in cs if c["rows"] is not None)
            if spans:     # rebuilt in row ranges: every row once or more
                at = 0
                for lo, hi in spans:
                    if lo > at:
                        break
                    at = max(at, hi)
                if at < t["rows"]:
                    why = f"rows from {at} of {t['rows']} are in no pack weight"
        failed += bool(why)
        kind, name = key.split(":", 1)
        out.append(dict(file=kind, tensor=name, ok=not why, how=sorted({c["how"] for c in cs}),
                        weights=sorted({c["weight"] for c in cs})[:4] + (["..."] if len({c["weight"] for c in cs}) > 4 else []),
                        detail=why))
    other = {n: w for n, w in weights.items() if w["frm"] not in ("gguf", "mmproj", "ple-key file")}
    bad_other = [n for n, w in other.items() if not w["ok"]]
    failed += len(bad_other) + len(problems)
    groups = {}
    for n, w in other.items():
        groups.setdefault(w["frm"], []).append(n)
    summary = dict(summary=True, pack=s["pack"], gguf=s["gguf"], mmproj=s["mmproj"], result="FAIL" if failed else "PASS",
                   tensors=len(out), tensors_failed=sum(not o["ok"] for o in out),
                   rebuilt=sum("rebuilt" in o["how"] for o in out),
                   stored_otherwise=sorted({f"{w['source']} as {w['stored']}" for w in weights.values()
                                            if w.get("stored") and w.get("source") and w["stored"] != w["source"] and w["ok"]}),
                   not_from_the_files={k: len(v) for k, v in groups.items()},
                   failures=[f"{o['file']} {o['tensor']}: {o['detail']}" for o in out if not o["ok"]][:20] +
                            [f"pack {n}: {other[n]['detail']}" for n in bad_other][:20] + problems)
    with open(a.out, "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
        for n, w in sorted(other.items()):
            f.write(json.dumps(dict(file="pack", weight=n, ok=w["ok"], how=w["frm"], detail=w["detail"])) + "\n")
        f.write(json.dumps(summary) + "\n")
    print(f"{summary['result']}: {summary['tensors']} source tensors, {summary['tensors_failed']} failed, "
          f"{summary['rebuilt']} rebuilt from block planes; not from the GGUF: "
          + (", ".join(f"{v} {k}" for k, v in summary["not_from_the_files"].items()) or "none"))
    for k in summary["stored_otherwise"]:
        print(f"  stored otherwise, every value exact: {k}")
    for line in summary["failures"]:
        print("  " + line)
    if failed:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    for k in ("pack", "list", "planes", "gguf", "sources", "jobs", "state"):
        p.add_argument("--" + k, required=True)
    for k in ("mmproj", "skeleton", "ple-key", "donor", "donor-list", "donor-planes"):
        p.add_argument("--" + k)
    r = sub.add_parser("report")
    for k in ("state", "results", "out"):
        r.add_argument("--" + k, required=True)
    a = ap.parse_args()
    if a.cmd == "plan":
        if bool(a.donor) != bool(a.donor_planes) or bool(a.donor) != bool(a.donor_list):
            ap.error("--donor, --donor-list and --donor-planes go together")
        plan(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
