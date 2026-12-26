"""Each served shortcut's predicted accuracy cost (KL on top of the pack's weights, and alone against full
precision), from model.py, against the ms the PC measured it saves. Run: python3 -I shortcuts.py"""
import importlib.util, sys, math
spec = importlib.util.spec_from_file_location("m", __file__.replace("shortcuts.py", "model.py"))
m = importlib.util.module_from_spec(spec); sys.argv = ["x", "central"]; spec.loader.exec_module(m)
BF, I8, KV8 = m.BF, m.I8, m.KV8
E4M3 = 0.0267 * m.par["eta"] / 0.75 * 0.75   # 2.7 % weight error on the mixing matrices, taken as output error
F16 = 0.00021
SC = {  # name: (steps, error with the shortcut, layer filter or None)
 "int8 expert inputs": ({"experts: their shared input (one copy for all ten)", "experts: silu(gate) x up"}, I8),
 "int8 dense: delta-net qkv": ({"delta net: qkv projection"}, I8),
 "int8 dense: delta-net gate": ({"delta net: z (output gate) projection"}, I8),
 "int8 dense: attention q, gate, k, v": ({"attention: q projection", "attention: gate projection"}, I8),
 "int8 dense: output projections": ({"delta net: gated norm", "attention: output before o"}, I8),
 "int8 dense: shared expert": ({"shared expert: gate and up", "shared expert: act and down"}, I8),
 "8-bit hyper-connection weights (B)": ({"hc read: low-rank d", "hc read: element gates u", "hc write: gains a"}, E4M3),
 "16-bit linear-attention state (B fastest)": ({"delta net: state, kept each token"}, F16),
 "i8 KV cache": ({"attention: k (kept in cache)", "attention: v (kept in cache)"}, KV8),
 "bf16 stream storage": ({"stream store after the write"}, BF),
 "bf16 router scores": ({"router scores"}, BF),
}
def run(errs_extra, base_without):
    """KL of the calculation on top of the weights, with each step's error from calc_err except the overrides."""
    orig = m.calc_err
    def ce(name):
        e = orig(name)
        for steps, val, mode in errs_extra:
            if name in steps:
                e = val if mode == "set" else math.hypot(e, val)
        return e
    m.calc_err = ce
    try:
        o = m.stack(m.par)
    finally:
        m.calc_err = orig
    on = sum(x[3] + x[4] for x in o["calc"]); alone = sum(x[3] + x[4] for x in o["calc_alone"])
    early = sum(x[3] + x[4] for x in o["calc"] if x[2] in m.KIND and m.KIND[x[2]][1] < 16)
    return on, alone, early, o
# the served calculation of set A: calc_err as in model.py (int8 inputs, i8 KV, bf16 elsewhere, f32 state)
A_on, A_alone, _, _ = run([], None)
B = [(SC["8-bit hyper-connection weights (B)"][0], E4M3, "add"), (SC["16-bit linear-attention state (B fastest)"][0], F16, "set")]
B_on, B_alone, _, _ = run(B, None)
print(f"set A calculation on top of the weights {A_on:.5f} (alone {A_alone:.5f}); B fastest {B_on:.5f} (alone {B_alone:.5f})")
for name, (steps, val) in SC.items():
    if name.startswith("8-bit") or name.startswith("16-bit"):
        on, al, early, _ = run(B, None)
        on0, al0, early0, _ = run([b for b in B if b[0] != steps], None)
    else:
        repl = {"i8 KV cache": BF, "bf16 stream storage": 0.0, "bf16 router scores": 0.0}.get(name, BF)
        on, al, early, _ = run([], None)
        on0, al0, early0, _ = run([(steps, repl, "set")], None)
    d_on, d_al = on - on0, al - al0
    print(f"{name:44s} on top of weights {d_on:.6f}  alone {d_al:.6f}  share of set A's calc {100*d_on/A_on:5.1f} %  first 16 layers {100*(early-early0)/d_on if d_on>0 else 0:4.0f} %")
