#!/usr/bin/env python3
"""Static resources of every gfx1201 kernel in a plugin .so: registers, waves a SIMD they allow, static LDS, scratch, spills, and the
instruction mix of its hottest loop (innermost, by instruction count). CPU only, in the SDK image:
  podman run --rm --network none -v DIR:/w -v tools/profile/kernel_static.py:/s.py:ro SDK python3 -I /s.py /w/K.so > /w/K.tsv
VGPRs come in steps of 24 and a SIMD has 1,536, at most 16 waves (docs/NEW-KERNELS.md). LDS here is the static part: the launch adds more."""
import re, subprocess, sys, tempfile, os, collections
B = "/opt/rocm/llvm/bin/"
def run(*a): return subprocess.run(a, check=True, capture_output=True, text=True).stdout
d = tempfile.mkdtemp(); fat = d + "/fat"
run(B + "llvm-objcopy", "--dump-section", ".hip_fatbin=" + fat, sys.argv[1], d + "/x")
data = open(fat, "rb").read()
starts = sorted({m.start() for m in re.finditer(rb"CCOB|__CLANG_OFFLOAD_BUNDLE__", data)})
rows = []
for n, s in enumerate(starts):
    f = f"{d}/b{n}"; open(f, "wb").write(data[s:starts[n + 1] if n + 1 < len(starts) else len(data)])
    try:
        t = [x for x in run(B + "clang-offload-bundler", "--list", "--type=o", "--input=" + f).split() if "gfx1201" in x]
        if not t: continue
        run(B + "clang-offload-bundler", "--unbundle", "--type=o", "--targets=" + t[0], "--input=" + f, "--output=" + f + ".co")
    except subprocess.CalledProcessError as e:
        print("skipped a bundle:", e.stderr[:120], file=sys.stderr); continue
    notes = run(B + "llvm-readobj", "--notes", f + ".co"); meta = {}
    for blk in re.split(r"\n\s+- (?=\.a)", notes):
        g = lambda k: (re.search(r"\." + k + r":\s+'?([^\s']+)", blk) or [0, "0"])[1]
        if ".vgpr_count" in blk: meta[g("symbol").replace(".kd", "")] = [int(g(k)) for k in ("vgpr_count", "sgpr_count", "group_segment_fixed_size", "private_segment_fixed_size", "vgpr_spill_count", "sgpr_spill_count", "max_flat_workgroup_size")]
    dis = run(B + "llvm-objdump", "-d", "--no-show-raw-insn", f + ".co"); cur = None; code = {}
    for l in dis.split("\n"):
        m = re.match(r"([0-9a-f]+) <(\S+)>:", l)
        if m: cur = m[2]; code[cur] = []; continue
        m = re.match(r"\s+(\S+)(.*?)//\s*([0-9A-F]+):", l)
        if m and cur: code[cur].append((int(m[3], 16), m[1], m[2]))
    for k, v in meta.items():
        c = code.get(k, []); at = {a: i for i, (a, _, _) in enumerate(c)}; loops = []
        for i, (a, op, arg) in enumerate(c):
            m = re.search(r"\b(\d+)\b", arg)
            if op.startswith(("s_cbranch", "s_branch")) and m:
                o = int(m[1]); o -= 65536 if o > 32767 else 0; t = at.get(a + 4 + 4 * o)
                if t is not None and t <= i: loops.append((t, i))
        inner = [x for x in loops if not any(y != x and x[0] <= y[0] and y[1] <= x[1] for y in loops)]
        lo = max(inner, key=lambda x: x[1] - x[0], default=(0, -1)); mix = collections.Counter()
        for _, op, arg in c[lo[0]:lo[1] + 1]:
            mix["valu" if op.startswith("v_") else "lds" if op.startswith("ds_") else "load" if op.startswith(("global_load", "flat_load")) else "store" if "store" in op
                else "wait" if op.startswith("s_wait") else "delay" if op == "s_delay_alu" else "smem" if op.startswith("s_load") else "salu"] += 1
            if op.startswith(("v_dot", "v_fma", "v_fmac")): mix["mac"] += 1
            if op.startswith("v_dual"): mix["dual"] += 1
        rows.append((k, v, len(c), mix))
names = subprocess.run([B + "llvm-cxxfilt"], input="\n".join(r[0] for r in rows), capture_output=True, text=True).stdout.split("\n")
print("kernel\tvgpr\twaves\tsgpr\tlds\tscratch\tvspill\tsspill\twg\tinsts\tloop\tvalu\tmac\tdual\tlds_ops\tloads\twaits\tdelays")
for nm, (k, v, n, x) in zip(names, rows):
    w = min(16, 1536 // max(24, -(-v[0] // 24) * 24)); nm = re.sub(r"\(anonymous namespace\)::|^void |\(.*$", "", nm.replace("(anonymous namespace)::", ""))
    print("\t".join(map(str, [nm, v[0], w, v[1], v[2], v[3], v[4], v[5], v[6], n, sum(x.values()) - x["mac"] - x["dual"], x["valu"], x["mac"], x["dual"], x["lds"], x["load"], x["wait"], x["delay"]])))
