#!/usr/bin/env python3
"""Tests of the pack round-trip check (tools/pack_roundtrip.py and .cpp) on a small made-up GGUF and pack.

  python3 tests/pack_roundtrip_test.py HELPER FAKE      (tests/pack_roundtrip_test.sh builds both in the SDK image and runs this)

HELPER is tools/pack_roundtrip.cpp built, FAKE tests/pack_roundtrip_fake.cpp built. The GGUF has q4_K, q8_0 experts,
iq2_xxs experts, a q8_0 attn_qkv and attn_gate with regrouped value heads, iq4_xs and three f32 tensors; the pack holds them
as ggufimport and the skeleton would (one narrowed to bf16 with every value exact, ssm_a as ssm_a_log) and one head weight.
Each case changes one thing and says what the check must report. Prints one line a case and `all passed`, or exits 1."""
import hashlib
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "tools")
sys.path.insert(0, TOOLS)
import gguflib  # noqa: E402

MXFP4 = (39, ("mxfp4", 32, 17))


def regroup(b, nrows, vr, hk=2, hv=4):
    row, base, unit, ratio = len(b) // nrows, nrows - vr, vr // hv, hv // hk
    out = bytearray(b[:base * row])
    for v in range(vr):
        g = v // unit
        s = base + ((g % ratio) * hk + g // ratio) * unit + v % unit
        out += b[s * row:(s + 1) * row]
    return bytes(out)


def build(d, fake, with_mx=False, drop=None, flip=None, conv_wrong=False, narrow=False, head=False, src16=False, big=False,
          off_by_one=False):
    rng = random.Random(5)
    gguflib.TYPES.setdefault(MXFP4[0], MXFP4[1])

    def blocks(t, n):
        _, blk, size = gguflib.TYPES[t]
        out = bytearray(rng.randbytes(n // blk * size))
        if t == 8:
            for i in range(0, len(out), 34):
                out[i:i + 2] = struct.pack("<e", 0.01)
        return bytes(out)

    kv = [gguflib.kv_record("general.architecture", gguflib.STRING, "qwen4exp")]
    for k, v in (("block_count", 2), ("ssm.inner_size", 8), ("ssm.group_count", 2), ("ssm.time_step_rank", 4)):
        kv.append(gguflib.kv_record("qwen4exp." + k, 4, v))
    quant = [("blk.0.attn_output.weight", [256, 8], 12), ("blk.0.ffn_gate_exps.weight", [64, 4, 3], 8),
             ("blk.0.ffn_up_exps.weight", [64, 4, 3], 8), ("blk.0.ffn_down_exps.weight", [256, 2, 3], 16),
             ("blk.0.attn_qkv.weight", [64, 12], 8), ("blk.0.attn_gate.weight", [64, 8], 8),
             ("blk.0.ssm_out.weight", [256, 4], 23)] + ([("blk.0.ffn_mx.weight", [64, 2], 39)] if with_mx else [])
    data = {n: blocks(t, math.prod(ne)) for n, ne, t in quant}
    data["blk.0.attn_norm.weight"] = struct.pack("<64f", *[rng.random() for _ in range(64)])
    data["blk.0.ssm_a"] = struct.pack("<4f", -1.0, -2.0, -3.0, -4.0)
    cv = [rng.randint(-50, 50) / 8 for _ in range(80)]
    if big:
        cv[3] = 3.4e38       # rounds to infinity in bf16
    data["blk.0.ssm_conv1d.weight"] = struct.pack("<80e" if src16 else "<80f", *cv)
    floats = [("blk.0.attn_norm.weight", [64]), ("blk.0.ssm_a", [4]), ("blk.0.ssm_conv1d.weight", [4, 20])]
    ftype = {"blk.0.ssm_conv1d.weight": 1} if src16 else {}
    gguflib.write(f"{d}/model.gguf", kv, [(n, ne, t, data[n]) for n, ne, t in quant] +
                  [(n, ne, ftype.get(n, 0), data[n]) for n, ne in floats])

    jobs = ["blk.0.attn_output.weight 8 256 1 blk.0.attn_output.weight 0 8 0"]
    for e in range(3):
        jobs.append(f"blk.0.ffn_gate_up_exps.{e}.weight 8 64 2 blk.0.ffn_gate_exps.weight {4 * e} 4 0 "
                    f"blk.0.ffn_up_exps.weight {4 * e} 4 0")
        jobs.append(f"blk.0.ffn_down_exps.{e}.weight 2 256 1 blk.0.ffn_down_exps.weight {2 * e} 2 0")
    jobs.append("blk.0.ssm_inz.weight 20 64 2 blk.0.attn_qkv.weight 0 12 8 blk.0.attn_gate.weight 0 8 8")
    jobs.append("blk.0.ssm_out.weight 4 256 1 blk.0.ssm_out.weight 0 4 0")
    if with_mx:
        jobs.append("blk.0.ffn_mx.weight 2 64 1 blk.0.ffn_mx.weight 0 2 0")
    if drop:
        jobs = [j for j in jobs if not j.startswith(drop)]
    pack, lst, pls = f"{d}/pack.rad", f"{d}/pack.list", f"{d}/pack.planes"
    with open(pack, "wb") as f:
        f.write(bytes(4096))
    with open(lst, "w") as f:
        f.write("pack.rad: qwen4exp\n")
    open(pls, "w").close()
    subprocess.run([fake, f"{d}/model.gguf", pack, lst, pls], input="".join(j + "\n" for j in jobs), text=True, check=True)
    src = []
    for j in jobs:
        p = j.split()
        src.append(dict(name=p[0], rows=int(p[1]), cols=int(p[2]), pieces=[dict(tensor=p[4 + 4 * i]) for i in range(int(p[3]))],
                        scales=[]))
    a_log = struct.pack("<4f", *[math.log(-x) for x in struct.unpack("<4f", regroup(data["blk.0.ssm_a"], 4, 4))])
    conv = regroup(struct.pack("<80f", *cv), 20, 0 if conv_wrong else 8)
    conv_bf16 = bytearray()
    for (w,) in struct.iter_unpack("<I", conv):          # round to nearest even, as tools/rewrites.py does
        w = w if (w & 0x7F800000) == 0x7F800000 else w + 0x7FFF + ((w >> 16) & 1)
        conv_bf16 += struct.pack("<H", (w >> 16) & 0xFFFF)
    if off_by_one:
        conv_bf16[0] ^= 1
    conv_bf16 = bytes(conv_bf16)
    plain = [("blk.0.attn_norm.weight", "f32", [64], data["blk.0.attn_norm.weight"]), ("blk.0.ssm_a_log", "f32", [4], a_log),
             ("blk.0.ssm_conv1d.weight", "bf16", [20, 4], conv_bf16) if narrow else ("blk.0.ssm_conv1d.weight", "f32", [20, 4], conv)]
    with open(pack, "ab") as f, open(lst, "a") as L, open(pls, "a") as P:
        for n, dt, sh, b in plain:
            f.write(bytes(-f.tell() % 256))
            L.write(f"  {n} {dt} {'x'.join(map(str, sh))} 1.0 KiB  @{f.tell()}  checkpoint\n")
            P.write(f"{f.tell()} {len(b)} {n}\n")
            f.write(b)
            src.append(dict(name=n, pieces=[dict(tensor=n)], scales=[]))
        if head:
            f.write(bytes(-f.tell() % 256))
            L.write(f"  mtp.draft_head.weight u2 4x64 64 B  @{f.tell()}  rtn codes=u2\n")
            L.write(f"          plane codes u2 64 B  @{f.tell()}\n")
            P.write(f"{f.tell()} 64 mtp.draft_head.weight\n")
            f.write(rng.randbytes(64))
    with open(f"{d}/sources.jsonl", "w") as f:
        f.writelines(json.dumps(s) + "\n" for s in src)
    if flip:
        plane, at, mask = flip
        weight, _, role = plane.partition(":")
        rows = [line.split() for line in open(lst)]
        i = next(i for i, r in enumerate(rows) if r and r[0] == weight)
        off = next(int(r[-1][1:]) for r in rows[i + 1:] if r[:2] == ["plane", role]) if role else \
            next(int(x[1:]) for x in rows[i] if x[0] == "@")
        with open(pack, "r+b") as f:
            f.seek(off + at)
            b = f.read(1)
            f.seek(off + at)
            f.write(bytes([b[0] ^ mask]))


PERMIT = '[[rewrite]]\nmodel = "m"\ntensor = "blk.*.ssm_conv1d.weight"\nkind = "{kind}"\nfrom = "{frm}"\nto = "bf16"\n' \
         'approved = "2026-12-21"\nnote = "a test"\n'
LOSSY = PERMIT.format(kind="lossy", frm="f32") + 'kl = "a test"\nspeed = "a test"\n'


def blank(d, sums="right"):
    """The published checksums of the GGUF's quantised tensors in d/sums, and zeros where those tensors were: what a streamed build has."""
    g = gguflib.GGUF(f"{d}/model.gguf")
    q = {n: (t, hashlib.sha256(bytes(g.data(n))).hexdigest()) for n, t in g.tensors.items() if t.type not in gguflib.FLOAT_TYPES}
    del g
    with open(f"{d}/sums", "w") as f:
        for k, (n, (_, h)) in enumerate(q.items()):
            if sums == "wrong" and k == 0:
                h = h[::-1]
            if not (sums == "missing" and k == 0):
                f.write(f"{h}  {n}\n")
    with open(f"{d}/model.gguf", "r+b") as f:
        for t, _ in q.values():
            f.seek(t.offset)            # GGUF() gives it from the start of the file
            f.write(bytes(t.nbytes))


def run(d, helper, model=None, permit="", sums=None):
    tool = os.path.join(TOOLS, "pack_roundtrip.py")
    with open(f"{d}/rewrites.toml", "w") as f:
        f.write(permit)
    extra = ["--rewrites", f"{d}/rewrites.toml"] + (["--model", model] if model else [])
    subprocess.run([sys.executable, "-I", tool, "plan", "--pack", f"{d}/pack.rad", "--list", f"{d}/pack.list",
                    "--planes", f"{d}/pack.planes", "--gguf", f"{d}/model.gguf", "--sources", f"{d}/sources.jsonl",
                    "--jobs", f"{d}/jobs", "--state", f"{d}/state.json"] + extra, check=True, capture_output=True)
    with open(f"{d}/jobs") as jobs, open(f"{d}/results", "w") as res:
        subprocess.run([helper, f"{d}/pack.rad", f"{d}/model.gguf"] + ([f"{d}/sums"] if sums else []), stdin=jobs, stdout=res, stderr=subprocess.DEVNULL, check=True)
    r = subprocess.run([sys.executable, "-I", tool, "report", "--state", f"{d}/state.json", "--results", f"{d}/results",
                        "--out", f"{d}/report.jsonl"], capture_output=True, text=True)
    return r.returncode, r.stdout


CASES = [  # name, build options, exit code, a line of the output must contain this
    ("as imported", {}, 0, "PASS: 10 source tensors, 0 failed, 7 rebuilt"),
    ("an f32 tensor stored as bf16, every value exact", {"narrow": True}, 1,
     "gguf blk.0.ssm_conv1d.weight: blk.0.ssm_conv1d.weight: is f32 in the source and bf16 in the pack: a type conversion"),
    ("an f32 tensor stored as bf16, no entry for this pack", {"narrow": True}, 1,
     "no entry in rewrites.toml permits it for this pack", {"model": "m", "permit": PERMIT.format(kind="exact", frm="f16")}),
    ("an f32 tensor stored as bf16, a lossy entry", {"narrow": True}, 0,
     "CONVERTED, as rewrites.toml permits: blk.0.ssm_conv1d.weight: lossy f32 -> bf16", {"model": "m", "permit": LOSSY}),
    ("a lossy entry, for another pack", {"narrow": True}, 1, "no entry in rewrites.toml permits it", {"model": "x",
                                                                                                     "permit": LOSSY}),
    ("a lossy entry, a value that became infinite", {"narrow": True, "big": True}, 1,
     "permitted by rewrites.toml, but value 3 is", {"model": "m", "permit": LOSSY}),
    ("an f16 tensor stored as bf16, an exact entry", {"narrow": True, "src16": True}, 0,
     "exact f16 -> bf16", {"model": "m", "permit": PERMIT.format(kind="exact", frm="f16")}),
    ("an exact entry, one value not the same", {"narrow": True, "src16": True, "off_by_one": True}, 1,
     "not the same number", {"model": "m", "permit": PERMIT.format(kind="exact", frm="f16")}),
    ("mxfp4 written as q8_0", {"with_mx": True}, 1, "mxfp4 has no plane layout"),
    ("one code byte flipped", {"flip": ("blk.0.ffn_down_exps.1.weight:codes", 3, 1)}, 1,
     "blk.0.ffn_down_exps.1.weight: rebuilt row 0 (blk.0.ffn_down_exps.weight row 2) differs from block 0"),
    ("a bit that packing back ignores", {"flip": ("blk.0.ffn_down_exps.0.weight:signs", 5, 0x80)}, 1,
     "plane 'signs' holds bits the GGUF's blocks don't give"),
    ("a joined weight's second half", {"flip": ("blk.0.ssm_inz.weight:codes", 64 * 13, 1)}, 1,
     "gguf blk.0.attn_gate.weight: blk.0.ssm_inz.weight: rebuilt row 13"),
    ("a float value changed", {"flip": ("blk.0.attn_norm.weight", 9, 4)}, 1,
     "gguf blk.0.attn_norm.weight: blk.0.attn_norm.weight: 1 of 64 values differ, the first at index 2"),
    ("float value heads not regrouped", {"conv_wrong": True}, 1, "blk.0.ssm_conv1d.weight: blk.0.ssm_conv1d.weight: 14 of 80 values differ, the first at index 56"),
    ("a tensor no weight holds", {"drop": "blk.0.ssm_out"}, 1, "gguf blk.0.ssm_out.weight: no pack weight holds it"),
    ("a shared plane changed", {"flip": ("blk.0.ffn_down_exps.2.weight:grid", 7, 1)}, 1, "shared plane 'grid' differs"),
    ("a head with no donor to check it", {"head": True}, 1, "pack mtp.draft_head.weight: not compared: give the donor"),
]


SHA = "rebuilt from the pack, has sha256"
SUMS = {   # the cases whose message is another one when the check is against checksums
    "one code byte flipped": "blk.0.ffn_down_exps.weight, " + SHA,
    "a joined weight's second half": "blk.0.attn_gate.weight, " + SHA,
}


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    helper, fake = (os.path.abspath(p) for p in sys.argv[1:])
    bad = 0
    cases = [(*c[:4], c[4] if len(c) > 4 else {}, None) for c in CASES]
    cases += [("against checksums: " + n, o, c, SUMS.get(n, w), r, "right") for n, o, c, w, r, _ in cases]
    cases += [("against checksums: one that isn't the file's", {}, 1, SHA, {}, "wrong"),
              ("against checksums: one missing", {}, 1, "no sha256 was given for", {}, "missing")]
    for name, opts, code, want, ro, sums in cases:
        with tempfile.TemporaryDirectory() as d:
            build(d, fake, **opts)
            if sums:
                blank(d, sums)
            got, out = run(d, helper, sums=sums, **ro)
        ok = got == code and want in out
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": exit {got}, wanted {code} and '{want}' in:\n{out}"))
    if bad:
        sys.exit(f"{bad} of {len(cases)} cases failed")
    print("all passed")


if __name__ == "__main__":
    main()
