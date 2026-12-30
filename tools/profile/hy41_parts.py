"""hy41_parts.py KERNEL_TRACE.csv: where a Hy4.1-flash decode step goes, part by part, from a trace tools/profile/trace.sh made. Own time as in trace_excl.py; the last 300
steps of each long reply. The experts' wait for copies from RAM is estimated: a launch over 1.5 times what the same position in the step usually takes (the median of
its quicker half) counts as one that waited, for the time beyond that."""
import csv,re,sys,collections,statistics as st
f=sys.argv[1]; rows=[]; nm={}
def kn(n):
    n=re.sub(r"^(void|static)\s+","",n.replace("(anonymous namespace)::","").strip()); d=0
    for i,c in enumerate(n):
        d+=c=="<"; d-=c==">"
        if c=="(" and d<=0 and i: return n[:i]
    return n
for r in csv.DictReader(open(f,newline="")):
    k=r["Kernel_Name"]; k=nm.setdefault(k,kn(k)); rows.append((int(r["End_Timestamp"]),int(r["Start_Timestamp"]),k))
rows.sort(key=lambda x:x[:2])
heads=collections.Counter(k for _,_,k in rows if "float" in k and k.startswith("gg_")); print("output layer candidates",heads.most_common(4))
mark=heads.most_common(1)[0][0]; cut=[i for i,r in enumerate(rows) if r[2]==mark]
print(len(cut),"output-layer calls")
runs=[[cut[0]]]
for a,b in zip(cut,cut[1:]):
    if rows[b][0]-rows[a][0]<2e8 and b-a<2500: runs[-1].append(b)
    else: runs.append([b])
runs=[r for r in runs if len(r)>=20]          # a reply of 20 steps or more; the last 300 are used
if not runs: sys.exit("no reply of 20 steps in this trace")
def part(k,first):
    if k.startswith("gg_i8"): return "experts"
    if k.startswith("q8w"): return "q8_0 dense"
    if k.startswith("gg_gemv_exact_kernel<1"): return "iq4_xs dense"
    if k.startswith("gg_gemv_exact_kernel<0"): return "q4_K dense"
    if k.startswith("gg_gemv_kernel"): return "output layer"
    if "gemm_bf16_nt_m64" in k: return "bf16 dense"
    if "gemm_nt_f32" in k: return "router"
    if "bias" in k or "engram" in k: return "Engram layers"
    if re.search("mla_|merge_sink|kv_project",k): return "attention itself"
    if re.search("ihc|hc_enter",k): return "hyper-connections"
    return "small"
for ri, r in enumerate(runs):
    name = ("first time (table rows from SSD)" if ri == 0 else "repeated" if ri == 1 else f"reply {ri + 1}")
    cs=r[-301:]; n=len(cs)-1; P=collections.Counter(); X=collections.defaultdict(list); gap=collections.Counter()
    for a,b in zip(cs,cs[1:]):
        p=rows[a][0]; j=0; prev=rows[a][2]
        for e,s,k in rows[a+1:b+1]:
            o=max(0,e-max(p,s))/1e3; g=max(0,s-p)/1e3
            if g: gap[k[:60]]+=g
            q=part(k,0); P[q]+=o
            if q=="experts": X[(j,k)].append(o); j+=1
            p=max(p,e); prev=k
    base=ex=0; hit=0; calls=0
    for key,v in X.items():
        if len(v)<100: base+=sum(v); continue
        v=sorted(v); u=st.median(v[:len(v)//2]); base+=sum(min(x,u*1.5) for x in v); w=[x for x in v if x>u*1.5]; ex+=sum(w)-u*1.5*len(w); hit+=len(w); calls+=len(v)
    print("\n==",name); [print(f"  {v/n/1e3:6.2f} ms {k}") for k,v in P.most_common()]
    print(f"  experts: {base/n/1e3:.2f} ms reading, {ex/n/1e3:.2f} ms over that, in {hit/n:.1f} of {calls/n:.0f} launches a step; = up to {ex/n/1e6*11.9*1e3:.0f} MB a step at 11.9 GB/s")
    print("  nothing running, before:"); [print(f"    {v/n/1e3:6.2f} ms {k}") for k,v in gap.most_common(6)]
