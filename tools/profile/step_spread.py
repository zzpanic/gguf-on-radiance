"""How step times spread over a decode trace, what the slow steps spend and where the card waits: step_spread.py KERNEL_TRACE.csv
(the last 250 steps, cut at the output layer). trace_excl.py shows a median step, which hides slow ones."""
import csv,sys,re,statistics as st,collections
p,mark=sys.argv[1],"gg_gemv_kernel<2, 1, false, float"
R=[]
with open(p,newline="") as f:
    for r in csv.DictReader(f):
        n=re.sub(r"^(void|static)\s+","",r["Kernel_Name"].replace("(anonymous namespace)::","")); R.append((int(r["End_Timestamp"]),int(r["Start_Timestamp"]),n[:70]))
R.sort(); C=[i for i,r in enumerate(R) if mark in r[2]]
C=C[-250:]; S=[]
for a,b in zip(C,C[1:]):
    prev=R[a][0]; idle=0; gaps=[]; own=collections.Counter(); prevn=R[a][2]
    for e,s,n in R[a+1:b+1]:
        g=max(0,s-prev)/1e3; idle+=g
        if g>100: gaps.append((round(g),prevn[:38],n[:38]))
        own[n.split('<')[0][:26]]+=max(0,e-max(prev,s))/1e3
        if e>=prev: prev=e; prevn=n
    S.append(((R[b][0]-R[a][0])/1e3,idle,b-a,own,gaps))
sp=[x[0] for x in S]; q=lambda v,f: sorted(v)[int(f*(len(v)-1))]
print(p.split('/')[2],"steps",len(S),"mean %.0f median %.0f p10 %.0f p25 %.0f p75 %.0f p90 %.0f p99 %.0f max %.0f"%(st.mean(sp),st.median(sp),*[q(sp,f) for f in(.1,.25,.75,.9,.99,1)]))
print(" idle mean %.0f median %.0f"%(st.mean(x[1] for x in S),st.median(x[1] for x in S)))
print(" spans in order (ms):",' '.join('%.0f'%(x/1e3) for x in sp[:250]))
o=sorted(S,key=lambda x:x[0]); lo,hi=o[:60],o[-60:]
A=lambda g,k: sum(x[3][k] for x in g)/len(g)
keys=set(k for x in S for k in x[3]); d=sorted(keys,key=lambda k:A(lo,k)-A(hi,k))[:9]
print(" slowest 60 against fastest 60: idle %.0f vs %.0f; "%(st.mean(x[1] for x in hi),st.mean(x[1] for x in lo))+'; '.join('%s %.0f vs %.0f'%(k,A(hi,k),A(lo,k)) for k in d))
G=collections.defaultdict(list)
for x in S:
    for g,a,b in x[4]: G[a.split('<')[0],b.split('<')[0]].append(g)
for k,v in sorted(G.items(),key=lambda kv:-sum(kv[1]))[:8]: print("  gap %s -> %s: %d gaps, %.0f us a step, median %.0f us"%(*k,len(v),sum(v)/len(S),st.median(v)))
