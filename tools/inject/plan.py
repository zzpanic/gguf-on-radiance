#!/usr/bin/env python3
"""The injection runs, stage by stage, with every arm's expected result written down before the run (docs/INJECTION.md, Run plan).

    plan.py list                       the stages and their arms
    plan.py write STAGE OUTDIR PLUGINS [IMAGE]
                                       OUTDIR/arms.txt for tools/ab/ab.sh (the reference first) and OUTDIR/plan.toml for analyse.py,
                                       each arm's predicted r taken from tools/inject/model.toml as it stands now

The reference of every stage is the served setup with the int8 expert and dense kernels off (G4R_I8=0, G4R_GV_I8=0) and the i8 KV cache: the reference of
24 December's added-error study, so its sensitivities compare. A stage whose arms use the model's own places (router, moe.block,
stream, read) adds a sham arm of those places: the plugin then issues their ops in another order, and analyse.py takes the sham as
the reference if its bits differ. Standard library only."""
import os
import sys
import tomllib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import budget  # noqa: E402

IMAGE = "docker.io/stilldeadcode/radiance:2.13.0"
REF_ENV = "G4R_I8=0 G4R_GV_I8=0"      # both int8 kernels, which serve/coder-default.env has on


def ref_env(env=""):
    """The reference's switches, less those an arm sets itself: each variable stands once."""
    own = {x.split("=")[0] for x in env.split()}
    return " ".join(x for x in REF_ENV.split() if x.split("=")[0] not in own)
KV = "yaml:kv-cache-dtype=i8"
# A stage whose question is the KV cache itself takes a bf16 cache as its reference; its real arm asks for i8 again.
STAGE_KV = {"2d-kept": "yaml:kv-cache-dtype=bf16"}

# The size of each mode's error on Gaussian values, as relative rms in %: tests/inject_check.sh measures the same.
def sigma_of(mode, dose=0.0, group=32, bits=7):
    if mode in ("rel", "rms"):
        return dose * 100
    if mode in ("grp", "qgrp"):
        return dose * (0.534 if group == 32 else 0.70 if group == 256 else 0.534 * (group / 32) ** 0.12)
    if mode == "mant":
        return 0.167 * 2 ** (7 - bits)
    if mode == "sr":
        return 0.167 * 2 ** (7 - bits) * 2 ** 0.5
    if mode == "trunc":
        return 0.167 * 2 ** (7 - bits) * 2
    return 0.0


def rule(site, mode, dose=None, **kw):
    s = f"site={site},mode={mode}"
    if dose is not None:
        s += f",dose={dose:g}"
    for k, v in kw.items():
        s += f",{k}={v}"
    return s


def arm(name, rules, place=None, mode=None, sigma=None, real_of=None, parts=None, env="", fit=True, predict=None, bias=0.0):
    return {"name": name, "rules": rules, "place": place, "mode": mode, "sigma": sigma, "real_of": real_of, "parts": parts,
            "env": env, "fit": fit, "predict": predict, "bias": bias}


# Every stage measures its own floor, in the same run as its arms: three single last-bit changes in the dense layers' outputs (one
# value in 10,000, other seeds) and G4R_HC=2, Radiance's hyper-connections for ours. One harmless change is one sample of the floor.
FLOORS = [arm(f"floor-dense-s{s}", [f"site=dense.out,mode=ulp,dose=0.0001,seed={s}"], predict=0.0, fit=False) for s in (1, 2, 3)] + \
         [arm("harmless-hc", [], env="G4R_HC=2", predict=0.0, fit=False)]

# Shapes are filled from the census (stage 0): until then the dense and expert rules take every shape of their op.
STAGES = {
    "0-identity": ("Instrumentation costs nothing: these arms must give the reference's bits (no floors: nothing may differ)", [
        arm("unset", [], predict=0.0, fit=False),
        arm("sham-kernels", [rule("dense.out", "sham"), rule("moe.out", "sham"), rule("logits.out", "sham")], predict=0.0, fit=False),
        arm("sham-inputs", [rule("dense.in", "sham"), rule("moe.in", "sham")], predict=0.0, fit=False),
        arm("sham-model", [rule("router", "sham"), rule("moe.block", "sham"), rule("stream", "sham"), rule("read", "sham")],
            predict=0.0, fit=False),
        arm("census", [], env="G4R_INJ_CENSUS=1", predict=0.0, fit=False),
    ]),
    "1-floors": ("Where the floor comes from: the same smallest change before the first router and after the last; and paid once", [
        *[arm(f"ulp-stream-s{s}", [rule("stream", "ulp", 0.001, layer=0, seed=s)], predict=0.0, fit=False) for s in (1, 2, 3)],
        *[arm(f"ulp-logits-s{s}", [rule("logits.in", "ulp", 0.001, seed=s)], predict=-0.9, fit=False) for s in (1, 2, 3)],
        *[arm(f"ulp-router-s{s}", [rule("router", "ulp", 0.001, seed=s)], predict=0.0, fit=False) for s in (1, 2)],
        arm("ulp-five-places", [rule("stream", "ulp", 0.001, layer=k, seed=k + 1) for k in (0, 10, 20, 30, 40)], predict=0.0, fit=False),
    ]),
    "2a-bridge": ("The three places 24 December measured, again with this tool: the bridge to those figures", [
        *[arm(f"expert-out-{d}", [rule("moe.out", "rel", d / 100)], "expert_out", "rel", d) for d in (1.5, 3, 6)],
        *[arm(f"dense-out-{d}", [rule("dense.out", "rel", d / 100)], "dense_out", "rel", d) for d in (1, 2, 4)],
        *[arm(f"logits-out-{d}", [rule("logits.out", "rms", d / 100)], "output", "rms", d) for d in (0.5, 1, 2)],
    ]),
    "2b-real": ("The real roundings against the kernels that make them: emulation and kernel must agree", [
        *[arm(f"expert-in-q{d}", [rule("moe.in", "qgrp", d, group=32)], "expert_in", "qgrp", sigma_of("qgrp", d)) for d in (2, 4, 8)],
        arm("expert-in-q1", [rule("moe.in", "qgrp", 1, group=32)], "expert_in", "qgrp", sigma_of("qgrp", 1), real_of="qgrp", fit=False),
        arm("expert-int8-kernel", [], "expert_in", None, sigma_of("qgrp", 1), env="G4R_I8=1", fit=False),
        *[arm(f"dense-in-q{d}", [rule("dense.in", "qgrp", d, group=32)], "dense_in", "qgrp", sigma_of("qgrp", d)) for d in (2, 4, 8)],
        arm("dense-in-q1", [rule("dense.in", "qgrp", 1, group=32)], "dense_in", "qgrp", sigma_of("qgrp", 1), real_of="qgrp", fit=False),
        arm("dense-int8-kernel", [], "dense_in", None, sigma_of("qgrp", 1), env="G4R_GV_I8=4", fit=False),
    ]),
    "2c-places": ("The places nobody has measured: the stream, the router, what attention keeps, the linear attention", [
        *[arm(f"stream-bits{b}", [rule("stream", "mant", bits=b)], "stream", "mant", sigma_of("mant", bits=b)) for b in (6, 5, 4)],
        *[arm(f"router-rel-{d}", [rule("router", "rel", d / 100)], "router", "rel", d) for d in (0.3, 1, 3)],
        arm("router-bits6", [rule("router", "mant", bits=6)], "router", "mant", sigma_of("mant", bits=6), real_of="rel", fit=False),
        *[arm(f"read-rel-{d}", [rule("read", "rel", d / 100)], "dense_in", "rel", d, fit=False) for d in (0.5, 2)],
        *[arm(f"block-rel-{d}", [rule("moe.block", "rel", d / 100)], "expert_out", "rel", d, fit=False) for d in (0.5, 2)],
    ]),
    "2d-kept": ("Errors that are kept: the KV cache's rounding on keys and values, against the same on a query that isn't kept", [
        # Shapes from the pack's tensor list (27 Dec): only attn_k and attn_v have 512 outputs, only attn_q 12,288 (half of it the gate).
        *[arm(f"kv-q{d}", [rule("dense.out", "qgrp", d, group=256, bits=16, N=512)], "attention_kept", "qgrp", sigma_of("qgrp", d, 256))
          for d in (1, 2, 4)],
        *[arm(f"q-only-q{d}", [rule("dense.out", "qgrp", d, group=256, bits=16, N=12288)], "dense_out", "qgrp", sigma_of("qgrp", d, 256),
              fit=False) for d in (1, 4)],
        arm("kv-i8-real", [], "attention_kept", None, sigma_of("qgrp", 1, 256), env="yaml:kv-cache-dtype=i8", fit=False),
    ]),
    # K 6144: the 12 attention outputs and the 36 linear-attention outputs, which no rule can tell apart; the noise arms take the same 48.
    "2e-lean": ("Errors that lean: the same size with and without a direction, where Radiance's cut-offs act", [
        *[arm(f"attn-out-lean-{b}", [rule("dense.in", "rel", 0, bias=-b / 100, K=6144)], "dense_in", "rel", 0.0, bias=-b, fit=False)
          for b in (0.4, 1.2, 4)],
        *[arm(f"attn-out-rel-{b}", [rule("dense.in", "rel", b / 100, K=6144)], "dense_in", "rel", b, fit=False) for b in (1.2, 4)],
    ]),
    "3-sets": ("Parts together, each set's expected r written down from its parts (stage 2's runs)", [
        arm("set-expert-dense", [rule("moe.out", "rel", 0.03), rule("dense.out", "rel", 0.02)], parts=["expert-out-3", "dense-out-2"]),
        arm("set-stream-router", [rule("stream", "mant", bits=5), rule("router", "rel", 0.01)], parts=["stream-bits5", "router-rel-1"]),
        arm("set-lean-same", [rule("dense.in", "rel", 0, bias=-0.012, K=6144), rule("dense.out", "rel", 0, bias=-0.012)],
            parts=["attn-out-lean-1.2"]),
        arm("set-real-calc", [], env="G4R_I8=1 G4R_GV_I8=4", parts=["expert-int8-kernel", "dense-int8-kernel"]),
        # B fastest's two rounding switches, as served: neither has been measured on this text.
        arm("hc-8bit-real", [], "stream", None, None, env="RADIANCE_HC_QUANT_E4M3=1", fit=False),
        arm("gdn-f16-real", [], "gdn_kept", None, None, env="G4R_GDN_F16=1", fit=False),
        arm("set-large", [rule("moe.out", "rel", 0.06), rule("dense.out", "rel", 0.04), rule("stream", "mant", bits=4)],
            parts=["expert-out-6", "dense-out-4", "stream-bits4"]),
    ]),
}


def cmd_list():
    for k, (what, arms) in STAGES.items():
        print(f"{k}: {what} ({len(arms)} arms)")
        for a in arms:
            print(f"    {a['name']:22s} {';'.join(a['rules']) or '-'} {a['env']}")


def cmd_write(stage, out, plugins, image):
    if stage not in STAGES:
        sys.exit(f"no stage {stage}: {', '.join(STAGES)}")
    m = budget.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.toml"))
    v = budget.Inputs(m).best()
    what, arms = STAGES[stage]
    if stage != "0-identity":
        arms = FLOORS + arms
    os.makedirs(out, exist_ok=True)
    kv = STAGE_KV.get(stage, KV)
    model_sites = any(any(r.split(",")[0].split("=")[1] in ("router", "moe.block", "stream", "read") for r in a["rules"]) for a in arms)
    ref = "reference"
    lines = [f"# {stage}: {what}", f"{ref} {plugins} {image} opt:--user=0:0 {REF_ENV} {kv}"]
    plan = [f'# {stage}: {what}\n# Written by tools/inject/plan.py before the run, from model.toml as it stood.',
            f'reference = "{ref}"', "floors = [" + ", ".join(f'"{a["name"]}"' for a in FLOORS) + "]" if stage != "0-identity" else "floors = []", ""]
    if model_sites and stage != "0-identity":
        lines.append(f"sham-model {plugins} {image} opt:--user=0:0 {REF_ENV} {kv} G4R_INJ=" +
                     ";".join(rule(s, "sham") for s in ("router", "moe.block", "stream", "read")))
        plan.append('# If the sham-model arm does not have the reference\'s bits (analyse.py identical), make it the reference.\n')
    for a in arms:
        if a["name"] in [f["name"] for f in FLOORS]:
            lines.append(f"{a['name']} {plugins} {image} opt:--user=0:0 {ref_env(a['env'])} {kv} {a['env']}" +
                         (f" G4R_INJ={';'.join(a['rules'])}" if a["rules"] else ""))
            continue
        for r in a["rules"]:
            for ph in ("KV_N", "Q_N", "ATTN_K"):
                if ph in r:
                    sys.exit(f"{a['name']}: replace {ph} in plan.py with the shape the census (stage 0) found, then write again")
        env = " ".join(x for x in (ref_env(a["env"]), a["env"]) if x)
        inj = f" G4R_INJ={';'.join(a['rules'])}" if a["rules"] else ""
        lines.append(f"{a['name']} {plugins} {image} opt:--user=0:0 {kv} {env}{inj}".replace("  ", " ").rstrip())
        pr = a["predict"]
        if pr is None and a["parts"]:
            pr = None                                # a set's expectation is the sum of its parts' measured r: analyse.py does it
        elif pr is None and a["place"] and a["sigma"] is not None:
            pr = budget.r_of(v, a["place"], a["sigma"], a.get("bias", 0.0))
        p = [f'[[arm]]', f'name = "{a["name"]}"', f'rules = {len(a["rules"])}']
        for k in ("place", "mode", "real_of"):
            if a[k]:
                p.append(f'{k} = "{a[k]}"')
        if a["sigma"] is not None:
            p.append(f'sigma = {a["sigma"]:.6g}')
        if pr is not None:
            p.append(f'predict = {pr:.6g}')
        if not a["fit"]:
            p.append("fit = false")
        if a["parts"]:
            p.append("parts = [" + ", ".join(f'"{x}"' for x in a["parts"]) + "]")
        plan.append("\n".join(p) + "\n")
    open(os.path.join(out, "arms.txt"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(out, "plan.toml"), "w").write("\n".join(plan))
    print(f"{out}: {len(arms)} arms of stage {stage}, and the reference{' and a sham of the model places' if model_sites and stage != '0-identity' else ''}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["list"]:
        cmd_list()
    elif len(a) in (4, 5) and a[0] == "write":
        cmd_write(a[1], a[2], a[3], a[4] if len(a) == 5 else IMAGE)
    else:
        sys.exit(__doc__)
