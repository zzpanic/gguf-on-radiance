#!/usr/bin/env python3
"""Three questions put to the compiled instructions of every gfx1201 kernel, with no card:

  sunk    a lane exchange (DPP, v_permlane*, ds_bpermute, ds_swizzle) while exec is narrowed: after a v_cmpx or s_and_saveexec and
          before exec is put back. A wave sum whose last steps the compiler moved into `if (lane == 0)` reads lanes that are off, and
          sums wrongly (aiter #9613, gfx1201, ROCm 7.1: a block sum came out three quarters of the truth). Every hit is a suspect to
          read in the listing, not a proof: a branch whose condition is uniform in fact but held in a vector register looks the same.
  mul     v_mul_lo_u32 and v_mul_hi_u32 (quarter rate) in the kernel's innermost loop: where the operands are small, __mul24 or a
          float multiply is exact and four times as fast (RDNA boosts #57, ik_llama.cpp #2876).
  wait    s_wait_loadcnt 0x0 and exec-mask regions (s_and_saveexec, v_cmpx) in the innermost loop: a load issued under a mask can't
          be counted, so the compiler waits for every load before the group that uses one (vLLM #67341).

Input: a plugin .so (in the SDK image, as tools/profile/kernel_static.py, whose extraction this repeats), or a .s from
`clang -S --offload-arch=gfx1201` (tools/devcc.sh in the cloud). Prints one table a rule; --rule picks one, --match a kernel name part.

  podman run --rm --network none -v DIR:/w -v tools/profile/isa_rules.py:/s.py:ro SDK python3 -I /s.py /w/K.so
  python3 -I tools/profile/isa_rules.py build/devcc/g4r_kernels.s --rule sunk
"""
import argparse
import collections
import os
import re
import subprocess
import sys
import tempfile

B = "/opt/rocm/llvm/bin/"
LANE = re.compile(r"_dpp\b|_dpp8\b|^v_permlane|^ds_bpermute|^ds_swizzle|^ds_permute")
NARROW = re.compile(r"^v_cmpx_|^s_and_saveexec|^s_and_not1_saveexec|^s_andn2_saveexec")
WIDEN = re.compile(r"^s_(or|mov)_b(32|64)$")


def from_so(path):
    """{kernel: [(addr, op, args)]} from a plugin .so, as kernel_static.py extracts it."""
    run = lambda *a: subprocess.run(a, check=True, capture_output=True, text=True).stdout
    d = tempfile.mkdtemp()
    fat = d + "/fat"
    run(B + "llvm-objcopy", "--dump-section", ".hip_fatbin=" + fat, path, d + "/x")
    data = open(fat, "rb").read()
    starts = sorted({m.start() for m in re.finditer(rb"CCOB|__CLANG_OFFLOAD_BUNDLE__", data)})
    code = {}
    for n, s in enumerate(starts):
        f = f"{d}/b{n}"
        open(f, "wb").write(data[s:starts[n + 1] if n + 1 < len(starts) else len(data)])
        try:
            t = [x for x in run(B + "clang-offload-bundler", "--list", "--type=o", "--input=" + f).split() if "gfx1201" in x]
            if not t:
                continue
            run(B + "clang-offload-bundler", "--unbundle", "--type=o", "--targets=" + t[0], "--input=" + f, "--output=" + f + ".co")
        except subprocess.CalledProcessError:
            continue
        cur = None
        for l in run(B + "llvm-objdump", "-d", "--no-show-raw-insn", f + ".co").split("\n"):
            m = re.match(r"([0-9a-f]+) <(\S+)>:", l)
            if m:
                cur = m[2]
                code[cur] = []
                continue
            m = re.match(r"\s+(\S+)(.*?)//\s*([0-9A-F]+):", l)
            if m and cur:
                code[cur].append((int(m[3], 16), m[1], m[2].strip()))
    return code, "dis"


def from_s(path):
    """{function: [(index, op, args)]} from clang's assembly; labels kept as ops named ':LABEL'."""
    code, cur = {}, None
    for l in open(path):
        m = re.match(r"([A-Za-z_$.][\w$.]*):", l)
        if m and not m[1].startswith(".L"):
            cur = m[1]
            code[cur] = []
            continue
        if cur is None:
            continue
        if m:
            code[cur].append((len(code[cur]), ":" + m[1], ""))
            continue
        m = re.match(r"\t([a-z_][\w.]*)\s*(.*?)\s*(;.*)?$", l)
        if m and not m[1].startswith("."):
            code[cur].append((len(code[cur]), m[1], m[2]))
        if l.startswith("\t.size") or l.startswith("\t.end_amdgpu"):
            cur = None
    return code, "s"


def inner_loop(c, kind):
    """The innermost backward branch with the most instructions: (start, end) indices, or None."""
    loops = []
    if kind == "s":
        at = {op[1:]: i for i, op, _ in c if op.startswith(":")}
        for i, op, arg in c:
            if op.startswith(("s_cbranch", "s_branch")):
                t = at.get(arg.split(",")[0].strip())
                if t is not None and t <= i:
                    loops.append((t, i))
    else:
        at = {a: i for i, (a, _, _) in enumerate(c)}
        for i, (a, op, arg) in enumerate(c):
            m = re.search(r"\b(\d+)\b", arg)
            if op.startswith(("s_cbranch", "s_branch")) and m:
                o = int(m[1])
                o -= 65536 if o > 32767 else 0
                t = at.get(a + 4 + 4 * o)
                if t is not None and t <= i:
                    loops.append((t, i))
    inner = [x for x in loops if not any(y != x and x[0] <= y[0] and y[1] <= x[1] for y in loops)]
    return max(inner, key=lambda x: x[1] - x[0], default=None)


def sunk(c):
    """Lane exchanges while exec is narrowed: [(index, op, args, the narrowing op)]."""
    hits, depth, why = [], 0, None
    for i, op, arg in c:
        if NARROW.match(op):
            depth += 1
            why = op
        elif WIDEN.match(op) and arg.startswith("exec"):
            depth = max(0, depth - 1)
        elif op in ("s_endpgm", "s_setpc_b64") or op.startswith(("s_branch", "s_cbranch")):
            depth = 0        # a branch may leave the narrowed block: don't carry the state over
        if depth and LANE.search(op):
            hits.append((i, op, arg, why))
    return hits


def demangle(names):
    for tool in (B + "llvm-cxxfilt", "llvm-cxxfilt-20", "llvm-cxxfilt", "c++filt"):
        try:
            out = subprocess.run([tool], input="\n".join(names), capture_output=True, text=True, check=True).stdout.split("\n")
            return [re.sub(r"\(anonymous namespace\)::|^void |\(.*$", "", x) for x in out]
        except (OSError, subprocess.CalledProcessError):
            continue
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", help="a plugin .so, or a .s for gfx1201")
    ap.add_argument("--rule", choices=("sunk", "mul", "wait", "all"), default="all")
    ap.add_argument("--match", default="", help="only kernels whose demangled name contains this")
    ap.add_argument("--show", type=int, default=3, help="suspects listed a kernel (sunk)")
    a = ap.parse_args()
    code, kind = from_s(a.file) if a.file.endswith(".s") else from_so(a.file)
    code = {k: v for k, v in code.items() if any(op.startswith(("v_", "s_")) for _, op, _ in v)}
    names = dict(zip(code, demangle(list(code))))
    keys = [k for k in code if a.match in names[k]]
    bad = 0
    if a.rule in ("sunk", "all"):
        print("# sunk: lane exchanges while exec is narrowed (suspects; read each in the listing)")
        print("kernel\tlane_ops\tsunk")
        for k in keys:
            c = code[k]
            n = sum(1 for _, op, _ in c if LANE.search(op))
            h = sunk(c)
            if not n:
                continue
            print(f"{names[k]}\t{n}\t{len(h)}")
            for i, op, arg, why in h[:a.show]:
                print(f"\t  at {i}: {op} {arg}  (after {why})")
            bad += bool(h)
        print(f"# {bad} of {sum(1 for k in keys if any(LANE.search(op) for _, op, _ in code[k]))} kernels with lane exchanges have suspects")
    if a.rule in ("mul", "wait", "all"):
        print("# innermost loop: quarter-rate multiplies, full load waits, exec-mask regions")
        print("kernel\tloop_insts\tv_mul_lo_u32\tv_mul_hi\ts_wait_loadcnt_0\texec_regions")
        for k in keys:
            c = code[k]
            lo = inner_loop(c, kind)
            if not lo:
                continue
            body = c[lo[0]:lo[1] + 1]
            cnt = collections.Counter()
            for _, op, arg in body:
                if op.startswith("v_mul_lo_u32"):
                    cnt["mul"] += 1
                if op.startswith(("v_mul_hi_u32", "v_mul_hi_i32")):
                    cnt["hi"] += 1
                if op == "s_wait_loadcnt" and re.match(r"(0x0|0)\b", arg):
                    cnt["wait"] += 1
                if NARROW.match(op):
                    cnt["exec"] += 1
            ni = sum(1 for _, op, _ in body if not op.startswith(":"))
            print(f"{names[k]}\t{ni}\t{cnt['mul']}\t{cnt['hi']}\t{cnt['wait']}\t{cnt['exec']}")
    return 1 if bad and a.rule == "sunk" else 0


if __name__ == "__main__":
    sys.exit(main())
