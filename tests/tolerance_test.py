#!/usr/bin/env python3
"""The accuracy budget's tools on made-up data: no card, no SDK, ten seconds. tools/check.sh runs it.

The recorder (tests/tol_rec.hip) and the bench (tests/tol_check.cpp) run on the CPU through tests/inject_emu, around a made-up plugin whose
errors are known; then tools/tolerance.py has to name the places, read the known errors back, pass and fail what it should, and find each
launch's place in a made-up trace."""
import contextlib
import importlib.util
import io
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("tolerance", os.path.join(ROOT, "tools", "tolerance.py"))
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print(("ok    " if ok else "FAIL  ") + what + (f": {more}" if more and not ok else ""))


def run(*argv):
    """tolerance.py ARGV: (exit code, its output)."""
    out, old = io.StringIO(), sys.argv
    sys.argv = ["tolerance.py", *argv]
    try:
        with contextlib.redirect_stdout(out):
            rc = T.main()
    except SystemExit as e:
        rc = e.code
    finally:
        sys.argv = old
    return rc, out.getvalue()


def build(d):
    inc = ["-I", f"{HERE}/inject_emu", "-I", HERE, "-std=c++20", "-O1", "-pthread", "-x", "c++", f"{HERE}/tolerance_check.cpp"]
    jobs = [subprocess.Popen(["g++", "-DTOL_TEST_REC", *inc, "-o", f"{d}/rec", "-ldl"]),
            subprocess.Popen(["g++", *inc, "-x", "c++", f"{HERE}/tol_check.cpp", "-o", f"{d}/run", "-ldl"])]
    return all([j.wait() == 0 for j in jobs])


def made_up_pack(d):
    """The weights the made-up plugin serves, and a pack and listing that hold their scales apart, as a real pack does."""
    r, K, N = random.Random(3), 640, 96
    rb = K // 64 * 18
    names = ["blk.3.attn_output.weight", "blk.7.attn_output.weight", "output.weight"] + [f"blk.5.ffn_down_exps.{e}.weight" for e in range(6)]
    rows = [N, N, 128] + [N] * 6
    weights, pack, listing = bytearray(), bytearray(), []
    for n, R in zip(names, rows):
        blocks = [struct.pack("<H", (r.choice((13, 14)) << 10) | r.randrange(1024)) + r.randbytes(16) for _ in range(R * rb // 18)]
        weights += b"".join(blocks)
        listing += [f"      {n}    affine:codes=u2[1x1],scale=f16[1x64] {R}x{K}    1.00 KiB  @{len(pack)}   ggufimport",
                    f"          plane scale        f16         1.00 KiB  @{len(pack)}"]
        pack += b"".join(b[:2] for b in blocks)
    for name, data in (("w.bin", weights), ("pack.rad", pack)):
        with open(f"{d}/{name}", "wb") as f:
            f.write(data)
    with open(f"{d}/pack.list", "w") as f:
        f.write("\n".join(listing) + "\n")
    return names


def places(d, limit):
    """The real table with a limit on the three places the made-up plugin has, and no others to measure."""
    with open(os.path.join(ROOT, "tools", "tolerances.toml")) as f:
        head, *parts = re.split(r"(?=\[\[place\]\]\n)", f.read())
    keep = []
    for p in parts:
        name = re.search(r'name = "([^"]+)"', p)[1]
        if name in ("attention: output", "experts: down", "output layer"):
            p += f"limit_kl = {limit}\n"
        elif "why" not in p:
            p += 'why = "not in this test"\n'
        keep.append(p)
    with open(f"{d}/places.toml", "w") as f:
        f.write(head + "".join(keep))
    return f"{d}/places.toml"


def row_sizes():
    """tol_case.h's block sizes against gguflib's: a wrong one reads every weight row but the first from the wrong place."""
    import gguflib
    with open(os.path.join(HERE, "tol_case.h")) as f:
        here = {m[1]: (int(m[2]), int(m[3])) for m in re.finditer(r'\{ "(\w+)", (\d+), (\d+) \}', f.read())}
    want = {n: (v, b) for n, v, b in gguflib.TYPES.values()}
    check("block sizes agree with gguflib", len(here) == 15 and all(want.get(n) == v for n, v in here.items()), here)


def bench(d):
    env = dict(os.environ, TOL_REC=f"{d}/t.rec", TOL_EVERY="3", TOL_SAMPLES="12")
    p = subprocess.run([f"{d}/rec", f"{d}/w.bin", "50"], env=env, capture_output=True, text=True)
    check("the recorder writes every place", p.returncode == 0 and "4 places written" in p.stderr, p.stderr)
    plain = {k: v for k, v in env.items() if k != "TOL_REC"}
    subprocess.run([f"{d}/rec", f"{d}/w.bin", "1"], env=plain, check=True, capture_output=True)
    out = {}
    for tag, e in (("exact", {}), ("served", {"FAKE_ERR": "0.01"}), ("bad", {"FAKE_ERR": "0.12"}), ("lean", {"FAKE_LEAN": "0.01"})):
        p = subprocess.run([f"{d}/run", "none", f"{d}/t.rec", f"{d}/{tag}.tsv", "1", "2", "4"], env=dict(os.environ, BENCH_TOL_FROM="0", **e),
                           capture_output=True, text=True)
        check(f"the bench runs ({tag})", p.returncode == 0 and p.stdout.startswith("0 faults"), p.stdout + p.stderr)
        out[tag] = T.read_tsv(f"{d}/{tag}.tsv")
    return out


def figures(rows):
    for r in rows:
        r["layer"] = r["place"]
    return T.measure(rows, 12)


def main():
    row_sizes()
    with tempfile.TemporaryDirectory() as d:
        if not build(d):
            sys.exit("the CPU build failed")
        names = made_up_pack(d)
        tsv = bench(d)
        check("a perfect kernel adds no error", all(r["se"] == r["si"] for r in tsv["exact"]))
        lean = figures([r for r in tsv["lean"] if r["op"] == "moe"])
        check("a 1 % lean is read back as one", abs(lean["lean"] - 1) < 0.01 and lean["spread"] < 0.1, lean)
        check("over 12 layers it adds up 12 times", abs(lean["chain_lean"] - 12) < 0.2, lean["chain_lean"])
        served = figures([r for r in tsv["served"] if r["op"] == "dense"])
        check("a fair error stays in the spread", served["spread"] > 0.1 and abs(served["lean"]) < 3 * served["ul"], served)
        check("and grows as the root of the layers", abs(served["chain_spread"] / served["spread"] - 12 ** 0.5) < 1e-9)

        # Two layers that lean opposite ways: each is off, the chain isn't.
        opp = [dict(r, layer=r["place"], se=r["ss"] * 1e-4 + r["si"], sds=r["ss"] * (0.01 if r["place"] else -0.01)) for r in tsv["exact"] if r["op"] == "dense"]
        m = T.measure(opp, 12)
        check("opposite leans cancel over the chain", abs(m["chain_lean"]) < 0.2 and m["chain_abs"] > 11, m)

        rec = T.recording(f"{d}/t.rec")
        index = T.scale_index(f"{d}/pack.rad", f"{d}/pack.list")
        got = T.name_places(rec, index)
        check("every place gets its tensor's name", {x for n in got for x in n} <= set(names) and {n[0] for n in got[:3]} == set(names[:3]), got)
        rec[3]["samples"][0] = (0, 0, 2, (rec[3]["samples"][0][3] + 1) % 6, 0)
        try:
            T.name_places(rec, index)
            check("a sample under the wrong expert is refused", False)
        except SystemExit:
            check("a sample under the wrong expert is refused", True)

        size = {t: figures([r for r in tsv[t] if r["op"] == "dense"])["spread"] for t in ("served", "bad")}
        common = ["--pack", f"{d}/pack.rad", "--list", f"{d}/pack.list", f"exact={d}/exact.tsv", f"served={d}/served.tsv"]
        rc, out = run("--places", places(d, 0.0003), "report", f"{d}/t.rec", *common, "--boots", "60", "--bad", f"{d}/bad.tsv", "--bad-error", f"{size['bad']:.3f}")
        check("both forms pass a limit they meet, and the cheaper is chosen", rc == 0 and "- attention: output: served" in out, out[-1500:])
        check("the known error is read back and fails", "was read back within 15 % at all 3 places, and failed" in out, out[-600:])
        rc, out = run("--places", places(d, 1e-8), "report", f"{d}/t.rec", *common, "--boots", "60")
        check("a tight limit leaves only the exact form", "- output layer: exact" in out and "- output layer: served" not in out and "over 0.0" in out, out[-1500:])
        check("too few outputs is no pass", "768 outputs of at least 8 and 800" in out and "- experts: down: **no form measured is good enough**" in out, out[-1500:])
        rc, out = run("--places", places(d, 0.0003), "report", f"{d}/t.rec", *common, "--boots", "60", "--bad", f"{d}/exact.tsv")
        check("a check that misses the known error fails itself", rc == 1 and "The check itself failed" in out, out[-600:])

        # A trace: launches in the model's order, each 10 us, the output layer 900.
        hc = ["hc_read_g_down_kernel<2>", "hc_up_w_kernel<2>"]
        dense, act = "gg_gemv_exact_kernel<10, 1>", ["silu_mul_kernel<>", "act_mul_kernel<0>"]
        moe = hc + ["router_gemm_topk_scatter_kernel<8u>", "gg_i8_lean_kernel<2>", dense, dense, *act, dense, "gg_i8_lean_kernel<5>", "r4d_moegather::r4dchain_moe_gather10<256u>", "hc_write_kernel<>"]
        gdn = hc + [dense, dense, "r4dchain_gemm_bf16_nt_m64<1>", "r4d_gdn_recurrent_update_kernel<1>", "g4r_regroup_kernel<>", dense, "hc_write_kernel<>"]
        attn = hc + [dense, dense, dense, "r4dchain_attn_decode<2>", "qsa_work_bkey_tail_kernel<1>", dense, "hc_write_kernel<>"]
        step = ["argmax_kernel<1>", *hc, "gg_embed_kernel<1>", "hc_write_kernel<>", "ngram_ids_kernel<>", "hc_enter_kernel<>"]
        for layer in range(48):
            step += (attn if layer % 4 == 3 else gdn) + moe + (["ple_gate_kernel<>"] if layer == 1 else [])
        step += ["hc_read_fused_kernel<2>", "gather_rows_kernel<>", "gg_gemv_kernel<10, 1, false, float>"]
        lines, at, i = ['"Dispatch_Id","Kernel_Name","Start_Timestamp","End_Timestamp"'], 0, 0
        for _ in range(4):
            for n in step:
                took = 900_000 if "float" in n else 10_000
                lines.append(f'{i},"void (anonymous namespace)::{n}(int)",{at},{at + took}')
                at, i = at + took, i + 1
        with open(f"{d}/trace.csv", "w") as f:
            f.write("\n".join(lines) + "\n")
        us, count, forms, span, idle, used = T.step_times(f"{d}/trace.csv", 60)
        check("every launch of a step finds its place", used == 3 and abs(sum(us.values()) - span) < 1 and idle == 0, (used, span, sum(us.values())))
        want = {"linear attention: output": 36, "attention: q and gate": 12, "router: which ten experts": 48, "shared expert: down": 48, "shared expert: gate and up": 96,
                "experts: down": 48, "output layer": 1, "n-gram layer": 1}
        check("in the numbers the model has", all(count[k] == v for k, v in want.items()), dict(count))
        try:
            T.step_places([n for n in step if n != "r4d_gdn_recurrent_update_kernel<1>"])
            check("a step it can't place stops it", False)
        except SystemExit:
            check("a step it can't place stops it", True)
        rc, out = run("chart", "--trace", f"{d}/trace.csv", "--list", f"{d}/pack.list", "--budget", "0.006")
        check("the chart names what to keep exact", rc == 0 and "**keep at peak precision:** costs more than the budget has" in out, out[-900:])
        check("and shows one kernel at several places", re.search(r"`gg_gemv_exact_kernel` \| linear attention: qkv [\d.]+, .*attention: output", out) is not None, out[-2500:])

        rc, out = run("times", "--list", f"{d}/pack.list", f"a={d}/trace.csv", f"b={d}/trace.csv")
        check("traces side by side", rc == 0 and "| router: which ten experts | 0.11 | 0.48 | 0.48 |" in out, out[-2500:])

        with open(f"{d}/route.log", "w") as f:
            for s in range(200):
                r = random.Random(s)
                top = sorted((r.gauss(0, 1) + 3 for _ in range(32)), reverse=True)
                f.write(f"S {s} layer {s % 48} rows 1 k 10 x y | {top[-1]} {top[0]} " + " ".join(f"{e}:{0.2 - e * 0.02:.3f}" for e in range(10)) + " / " +
                        " ".join(f"{e}:{v:.5f}" for e, v in enumerate(top)) + "\n")
        rc, out = run("choice", f"{d}/route.log", "--error", "0.001", "3")
        got = [float(x) for x in re.findall(r"\| ([\d.]+) %, [\d.]+ %", out)]
        check("a larger error changes the choice more often", rc == 0 and len(got) == 6 and max(got[:3]) < 5 < min(got[3:]), out)
    print("FAILED" if bad else "all passed")
    return bad > 0


if __name__ == "__main__":
    sys.exit(main())
