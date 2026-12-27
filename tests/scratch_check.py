#!/usr/bin/env python3
"""scratch_check.py PLUGIN.so EXPECTED: every gfx1201 kernel that uses scratch memory, against the known ones (tests/scratch.expected).
Scratch is ordinary memory: a kernel gets it when it runs out of registers, or when a small table indexed by a variable doesn't fit in them. In
a weight loop that costs speed, and nothing in a log or a result says so. A new kernel here, or one that uses more, fails until it is
either fixed or added to the list with the reason it may stay. Run by tests/scratch_check.sh in the SDK image."""
import re, struct, subprocess, sys, tempfile, os, collections
B="/opt/rocm/llvm/bin/"; run=lambda *a: subprocess.run(a,capture_output=True,text=True).stdout
d=open(sys.argv[1],"rb").read(); i=0; rows=[]; t=tempfile.mkdtemp()
while (i:=d.find(b"\x7fELF\x02\x01",i))>=0:
    shoff,=struct.unpack_from("<Q",d,i+0x28); es,num=struct.unpack_from("<HH",d,i+0x3a)
    if struct.unpack_from("<H",d,i+18)[0]!=224: i+=4; continue
    end=i+shoff+es*num; f=t+"/co"; open(f,"wb").write(d[i:end]); i=end
    meta={}
    for blk in re.split(r"\n\s+- (?=\.a)",run(B+"llvm-readobj","--notes",f)):
        g=lambda k:(re.search(r"\."+k+r":\s+'?([^\s']+)",blk) or [0,"0"])[1]
        if ".vgpr_count" in blk and int(g("private_segment_fixed_size")): meta[g("symbol").replace(".kd","")]=[int(g(k)) for k in ("private_segment_fixed_size","vgpr_spill_count","sgpr_spill_count","vgpr_count")]
    if not meta: continue
    cur=None; code=collections.defaultdict(list)
    p=subprocess.Popen([B+"llvm-objdump","-d","--no-show-raw-insn","--disassemble-symbols="+",".join(meta),f],stdout=subprocess.PIPE,text=True)
    for l in p.stdout:
        m=re.match(r"([0-9a-f]+) <(\S+)>:",l)
        if m: cur=m[2]; continue
        m=re.match(r"\s+(\S+)(.*?)//\s*([0-9A-F]+):",l)
        if m and cur in meta: code[cur].append((int(m[3],16),m[1],m[2]))
    for k,v in meta.items():
        c=code[k]; at={a:n for n,(a,_,_) in enumerate(c)}; loops=[]
        for n,(a,op,arg) in enumerate(c):
            m=re.search(r"\b(\d+)\b",arg)
            if op.startswith(("s_cbranch","s_branch")) and m:
                o=int(m[1]); o-=65536 if o>32767 else 0; q=at.get(a+4+4*o)
                if q is not None and q<=n: loops.append((q,n))
        s=[n for n,(_,op,_) in enumerate(c) if op.startswith("scratch_")]; inl=[n for n in s if any(q<=n<=e for q,e in loops)]
        rows.append((k,v,len(c),len(s),len(inl)))
nm=subprocess.run([B+"llvm-cxxfilt"],input="\n".join(r[0] for r in rows),capture_output=True,text=True).stdout.split("\n")
found = {}
for n, (k, v, ln, s, inl) in zip(nm, rows):
    n = re.sub(r"\(anonymous namespace\)::|^void ", "", n); n = re.sub(r"\(.*$", "", n)
    found[n] = max(found.get(n, 0), v[0])
    print(f"{v[0]:5d} B  spilled {v[1]:3d}  scratch instructions {s:3d}, {inl:3d} in a loop  {n[:140]}")
known = {}
for l in open(sys.argv[2]):
    l = l.split("#")[0].strip()
    if l: b, n = l.split(None, 1); known[n] = int(b)
bad = [f"NEW: {n}, {b} B" for n, b in found.items() if n not in known] + \
      [f"MORE: {n}, {b} B, was {known[n]}" for n, b in found.items() if b > known.get(n, b)]
gone = sorted(set(known) - set(found))
print("\n".join(sorted(bad)))
if gone: print("gone, take them off the list:", "; ".join(gone))
print("scratch_check: " + (f"FAILED, {len(bad)} kernels" if bad else f"PASS, {len(found)} kernels use scratch, all known"))
sys.exit(1 if bad else 0)
