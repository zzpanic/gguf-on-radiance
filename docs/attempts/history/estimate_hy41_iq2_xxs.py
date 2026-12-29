# Hy4.1-flash IQ2_XXS: sizes and bytes a decode step, from the allocation file and the config.
bpw={'Q1_0':1.125,'IQ2_XXS':2.0625,'IQ2_XS':2.3125,'IQ2_S':2.5625,'IQ3_XXS':3.0625,'IQ3_S':3.4375,
     'IQ4_XS':4.25,'Q4_K':4.5,'Q8_0':8.5,'BF16':16}
# layer: (gate, up, down) for layers 1..41, from tensor-allocation/...IQ2_XXS.rco-allocation.txt
L={1:'Q1_0 Q1_0 Q1_0',2:'Q1_0 Q1_0 Q1_0',3:'Q1_0 Q1_0 Q1_0',4:'Q1_0 Q1_0 Q1_0',5:'Q1_0 Q1_0 IQ2_XXS',
6:'Q1_0 Q1_0 Q1_0',7:'Q1_0 Q1_0 IQ2_XXS',8:'IQ2_XXS IQ2_XXS IQ2_XXS',9:'IQ2_XXS IQ2_XXS IQ2_XXS',
10:'IQ2_XXS IQ2_XXS Q1_0',11:'Q1_0 Q1_0 Q1_0',12:'IQ2_XXS IQ2_XXS IQ2_XXS',13:'Q1_0 Q1_0 IQ2_XXS',
14:'Q1_0 Q1_0 IQ2_XXS',15:'IQ2_XXS IQ2_XXS IQ2_XXS',16:'IQ2_XXS IQ2_XXS IQ2_XXS',17:'IQ2_XXS IQ2_XXS IQ2_XXS',
18:'IQ2_XXS IQ2_XXS IQ2_XS',19:'IQ2_XXS IQ2_XXS IQ2_XS',20:'IQ2_XXS IQ2_XXS IQ2_XXS',21:'IQ2_XS IQ2_XS IQ2_XS',
22:'IQ2_XXS IQ2_XXS IQ2_XXS',23:'IQ2_XS IQ2_XS IQ2_S',24:'IQ2_XS IQ2_XS IQ2_S',25:'IQ2_XS IQ2_XS IQ2_XS',
26:'IQ2_XXS IQ2_XXS IQ2_XXS',27:'IQ2_S IQ2_S IQ2_S',28:'IQ2_S IQ2_S IQ3_XXS',29:'IQ2_XS IQ2_XS IQ2_S',
30:'IQ2_XXS IQ2_XXS IQ2_S',31:'IQ2_XS IQ2_XS IQ2_XS',32:'IQ2_XS IQ2_XS IQ2_S',33:'IQ2_S IQ2_S IQ2_XS',
34:'IQ3_XXS IQ3_XXS IQ2_XS',35:'IQ2_XS IQ2_XS IQ2_XS',36:'IQ2_XS IQ2_XS IQ2_XXS',37:'IQ2_XXS IQ2_XXS IQ2_XXS',
38:'IQ2_XXS IQ2_XXS IQ2_XS',39:'IQ2_XXS IQ2_XXS IQ2_S',40:'IQ2_XS IQ2_XS IQ2_S',41:'IQ2_S IQ2_S IQ2_XXS'}
H=3072; LAT=1536; FF=1536; E=512; K=16
m=LAT*FF  # one expert matrix
ex_total=0; ex_tok=0; per_expert=[]
from collections import Counter; c=Counter()
for l,s in L.items():
    g,u,d=s.split()
    b=m*(bpw[g]+bpw[u]+bpw[d])/8
    per_expert.append(b); ex_total+=E*b; ex_tok+=K*b
    for t in (g,u,d): c[t]+=1
print('expert type counts (gate,up,down tensors):',dict(c))
print(f'routed experts: total {ex_total/1e9:.2f} GB, per token (16 x 41) {ex_tok/1e6:.0f} MB, one expert {min(per_expert)/1e6:.2f}-{max(per_expert)/1e6:.2f} MB, mean {sum(per_expert)/len(per_expert)/1e6:.2f}')
# Attention (MLA). sparse: 32 heads, swa: 64 heads; qk 192+64, v 256, q_lora 1024, kv_lora 512.
def attn(nh):
    return dict(q_a=H*1024, q_b=1024*nh*256, kv_a=H*(512+64), k_b=512*nh*192, v_b=512*nh*256,
                out=nh*256*H, gate=H*nh*256)
sparse=attn(32); swa=attn(64); ns,nw=12,30
def tot(key): return ns*sparse[key]+nw*swa[key]
# gate/output: 84 tensors IQ4_XS 59, Q4_K 25 -> weighted mean
go_bpw=(59*4.25+25*4.5)/84
dense={
 'attn gate+output (IQ4_XS/Q4_K)': (tot('gate')+tot('out'))*go_bpw/8,
 'attn q_b (Q8_0)': tot('q_b')*8.5/8,
 'attn q_a, kv_a, k_b, v_b (BF16)': (tot('q_a')+tot('kv_a')+tot('k_b')+tot('v_b'))*2,
 'shared expert (Q8_0), assumed 3072x1536': 41*3*H*1536*8.5/8,
 'latent in/out ffn_routed_up/down (BF16)': 41*2*H*LAT*2,
 'dense FFN layer 0 (BF16)': 3*H*13824*2,
 'output (IQ3_S)': 120832*H*3.4375/8,
 'engram kv projections (BF16), est.': 4*2*1536*H*2,
}
dt=sum(dense.values())
for k,v in dense.items(): print(f'  {k:45s} {v/1e9:6.2f} GB')
print(f'dense trunk read every step: {dt/1e9:.2f} GB')
params = ex_total*0  # count params
p_ex=41*E*3*m
p_dense=(tot('gate')+tot('out')+tot('q_b')+tot('q_a')+tot('kv_a')+tot('k_b')+tot('v_b'))+41*3*H*1536+41*2*H*LAT+3*H*13824+120832*H+4*2*1536*H
print(f'params: experts {p_ex/1e9:.1f}B, rest {p_dense/1e9:.2f}B, sum {(p_ex+p_dense)/1e9:.1f}B (card: 155.2B backbone without embedding)')
print(f'bytes: {ex_total/1e9+dt/1e9:.2f} GB (card: 43.66 GB on GPU incl. embedding 0.74 -> 42.9 without)')
import json; json.dump(dict(ex_total=ex_total,ex_tok=ex_tok,dense=dt,per_expert=per_expert),open('/home/user/hy41/sizes.json','w'))

# ---------------------------------------------------------------- fit on the card
GiB = 2**30
card = 32*GiB
reserve = {'dense trunk': dt, 'DFly2.1 draft, Q8_0': 0.91e9,
           'KV, i8, 1 x 256K (12 sparse layers x ~8.4 KB/token)': 2.2e9,
           'workspace, scratch, buffers (Flash-Next leaves ~10 GiB besides dense; assumed 3-5 GiB here)': 4*GiB}
room = card - sum(reserve.values())
print('\non the card besides experts:'); [print(f'  {k:85s} {v/GiB:5.1f} GiB') for k, v in reserve.items()]
print(f'room for experts {room/GiB:.1f} GiB of {ex_total/GiB:.1f} GiB: {room/ex_total*100:.0f} % resident by bytes, '
      f'{(ex_total-room)/GiB:.1f} GiB in the host pool')

# ---------------------------------------------------------------- decode step
# Calibration (repo figures): the Coder's step is 15.6 ms against a 9.8 ms floor at 639 GB/s -> x1.6 (range 1.4-1.9).
# Flash-Next IQ3_S: 38 % of expert bytes on the card -> 94.75 % of routed experts hit (another project's measurement), 0.18 ms a copy.
BW = 639e9; PCIE = 11.9e9
mean_ex = sum(per_expert)/len(per_expert)
copy_ms = (mean_ex/PCIE)*1e3 + 0.02   # + a little latency a copy
def step(rows, distinct, hit, ratio, ngram_ms, draft):
    oncard = dt + ex_tok*distinct + (0.91e9 if draft else 0)
    t_card = oncard/BW*1e3*ratio
    t_copy = 656*distinct*(1-hit)*copy_ms
    return t_card, t_copy, ngram_ms, t_card+t_copy+ngram_ms
print(f'\none copy over PCIe 3.0: {copy_ms:.3f} ms (mean expert {mean_ex/1e6:.2f} MB)')
cases = {  # name: rows (tokens a step), distinct expert rows, hit rate, ratio to floor, n-gram wait ms, drafting
 'no draft, best':    (1.0, 1.0, 0.98, 1.4, 0.5, False),
 'no draft, central': (1.0, 1.0, 0.97, 1.6, 1.2, False),
 'no draft, worst':   (1.0, 1.0, 0.93, 1.9, 3.0, False),
 'draft, best':       (1.85, 1.7, 0.98, 1.4, 0.6, True),
 'draft, central':    (1.65, 1.7, 0.97, 1.6, 1.5, True),
 'draft, worst':      (1.4, 1.7, 0.93, 1.9, 3.5, True),
}
for k, (tok, dis, hit, r, ng, d) in cases.items():
    a, b, c, s = step(tok, dis, hit, r, ng, d)
    print(f'  {k:18s} on card {a:5.1f} + copies {b:4.1f} + n-gram {c:3.1f} = {s:5.1f} ms, {tok:.2f} tok a step -> {tok/s*1e3:5.1f} tok/s')

# ---------------------------------------------------------------- the same sum on two packs we have measured
# Flash-Next IQ3_S: dense + hc + draft 3906 MiB, experts 979 MiB a row, 480 expert reads a row, 2.0 MB an expert, 94.75 % hit.
# Flash-Next IQ3_XXS: 3585 MiB, 846 MiB a row, 1.75 MB an expert, hit rate not measured (97 % assumed).
for name, dense_mib, row_mib, mb, hit, published in (('IQ3_S', 3906, 979, 2.0, 0.9475, 24.2), ('IQ3_XXS', 3585, 846, 1.75, 0.97, 18.7)):
    t = (dense_mib + row_mib*1.7)*2**20/BW*1e3*1.6 + 480*1.7*(1-hit)*(mb*1e6/PCIE*1e3 + 0.02) + 1.0
    print(f'  back-check Flash-Next {name}: {t:.1f} ms a step from this sum, {published} from its published speed')
