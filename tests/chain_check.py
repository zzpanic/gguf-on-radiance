#!/usr/bin/env python3
"""chain_check.py PLUGIN.so [--objdump LLVM_OBJDUMP]: checks a built plugin's gfx1201 machine code. No GPU needed.

Fails (exit 1) when a chained kernel (`r4dchain` in its name) reads anything through the scalar cache before emptying it:
its first scalar load must come after `s_dcache_inv` and a wait for it. Argument slots are reused, so a stale record from
an earlier launch could otherwise pass the chain's own check (Radiance PR 1104, found here by an outside audit in Dec
2026). The source has the flush (r4d_chain.h), but the compiler may move loads, so this looks at what it produced.

Also fails when a chained kernel loads through the scalar cache from anywhere but its argument segment after the chain's
acquire (`global_inv`) without flushing the scalar cache again after it: such a load can read a value the kernel in front
wrote, from a stale cache line. r4d_chain_wait_vec() leaves that flush out, so only kernels without such loads may use it.
This is radiance-ktq's rule 2 (tools/chain_scalar_audit_oot.py, read at aa26e62); Radiance's own audit compiles the source.

Also reports, without failing, kernels that use scratch memory (spills) or all 256 vector registers.
tests/chain_check.sh runs it in the SDK image."""
import re, struct, subprocess, sys, tempfile, os


def regs(o):
    """The scalar registers an operand names: s5 -> [5], s[4:7] -> [4, 5, 6, 7]; anything else -> []."""
    m = re.fullmatch(r"s\[(\d+):(\d+)\]", o)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"s(\d+)", o)
    return [int(m.group(1))] if m else []

args = sys.argv[1:]
objdump = args[args.index("--objdump") + 1] if "--objdump" in args else "/opt/rocm/llvm/bin/llvm-objdump"
data = open(args[0], "rb").read()
kernels = chained = 0
bad, scratch, full, late = [], [], [], []
pos = 0
while (pos := data.find(b"\x7fELF\x02\x01", pos)) >= 0:
    shoff, = struct.unpack_from("<Q", data, pos + 0x28)
    size, count = struct.unpack_from("<HH", data, pos + 0x3A)
    flags, = struct.unpack_from("<I", data, pos + 0x30)
    if struct.unpack_from("<H", data, pos + 18)[0] != 224 or flags & 0xFF != 0x4E:   # EM_AMDGPU, gfx1201
        pos += 4
        continue
    end = pos + shoff + size * count
    with tempfile.NamedTemporaryFile(suffix=".elf", delete=False) as t:
        t.write(data[pos:end])
    pos = end
    p = subprocess.Popen([objdump, "-d", "--no-show-raw-insn", "--no-leading-addr", t.name], stdout=subprocess.PIPE, text=True)
    name = None
    for line in p.stdout:
        m = re.match(r"^(?:[0-9a-f]+ )?<(\S+)>:", line)
        if m:
            name = m.group(1) if not m.group(1).startswith((".", "$")) else name
            kernels += 1
            is_chained = "r4dchain" in name
            chained += is_chained
            flushed = waited = settled = acquired = reflushed = False
            karg = {0, 1}                                  # s[0:1]: the argument segment, and what is computed from it
            rec = set()                                    # the chain record's address (s[0:1] + 992) and its copies, kept
            continue
        if name is None:
            continue
        op = line.split()[0] if line.split() else ""
        if is_chained and not settled:
            if op == "s_dcache_inv":
                flushed = True
            elif flushed and op == "s_wait_kmcnt":
                waited = True
            elif op.startswith(("s_load", "s_buffer_load")):
                settled = True
                if not waited:
                    bad.append(name)
        if is_chained:
            code = line.split("//")[0].split(None, 1)                # the disassembler's comment holds the encoding
            ops = [o.strip() for o in code[1].split(",")] if len(code) > 1 else []
            if op == "global_inv":
                acquired = True
            elif acquired and op == "s_dcache_inv":
                reflushed = True
            elif ops and regs(ops[0]) and not op.startswith(("s_load", "s_buffer_load", "s_cmp", "s_bitcmp", "s_wait", "s_cbranch",
                                                                "s_branch", "s_setpc", "s_swappc", "s_sendmsg")):
                dst, src = regs(ops[0]), [r for o in ops[1:] for r in regs(o)]
                if op.startswith("s_") and (any(r in rec for r in src) or
                                            (any(r in (0, 1) for r in src) and "0x3e0" in ops[-1])):
                    rec.update(dst)
                if op.startswith("s_") and any(r in karg for r in src):
                    karg.update(dst)                       # an address computed from the argument segment's
                else:
                    karg.difference_update(dst)
            if op.startswith(("s_load", "s_buffer_load")) and ops:
                karg.difference_update(regs(ops[0]))       # a value loaded is not an address in the segment
            if acquired and not reflushed and op.startswith(("s_load", "s_buffer_load")):
                base = re.match(r"s\[(\d+):", ops[1]) if len(ops) > 1 else None
                if op.startswith("s_buffer_load") or not base or int(base.group(1)) not in karg | rec | {0}:   # s[0:1] always, as radiance-ktq: the scan is blind to branches
                    if not late or late[-1][0] != name:
                        late.append((name, code[0] + " " + code[1].strip()))
        if op.startswith("scratch_") and (not scratch or scratch[-1] != name):
            scratch.append(name)
        if "v255" in line and (not full or full[-1] != name):
            full.append(name)
    if p.wait():
        sys.exit("chain_check: the disassembler failed")
    os.unlink(t.name)
if not chained:
    sys.exit(f"chain_check: no chained kernels among {kernels}: wrong file, or compressed code objects")
def family(n):
    """gg_gemv_kernel<2,4,...>: the kernel's name and its first numbers, without the rest of the mangling."""
    m = re.search(r"\d+((?:gg|q4g|g4r)_[a-z0-9_]+?_kernel)(?:I((?:L[ib]\d+E)+))?", n)
    return (m.group(1), ",".join(re.findall(r"L[ib](\d+)E", m.group(2) or ""))) if m else (n[:60], "")
for title, names in (("scratch memory", scratch), ("all 256 vector registers", full)):
    print(f"{len(names)} kernels use {title}")
    groups = {}
    for n in names:
        groups.setdefault(family(n)[0], set()).add(family(n)[1])
    for k, v in sorted(groups.items()):
        print(f"  {k}: " + " ".join(f"<{x}>" for x in sorted(v)))
for n in bad:
    print("FAIL scalar load before the flush:", n)
for n, ins in late:
    print(f"FAIL scalar load of data after the acquire, with no flush after it: {n} ({ins})")
print(f"chain_check: {chained} chained of {kernels} kernels, {len(bad)} with a load before the flush, {len(late)} with a load after the acquire")
sys.exit(1 if bad or late else 0)
