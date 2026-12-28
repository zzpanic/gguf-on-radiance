#!/bin/bash
# tools/ab/accuracy.sh STEP PLUGINS [short|depth]: what each shortcut of the calculation does to the text, one at a time.
#   short  KLD_PROMPTS=FILE.jsonl, standard texts (docs/KL.md). Arms: exact, again, harmless, experts8, dense, kv8, served
#   depth  G4R_CORPUS=FOLDER, 24 documents cut to 1000, 8000 and 28000 tokens. Arms: exact, harmless, kv8, served
#   cr     the standard texts, for a -DG4R_CR build (tests/build_variants.sh cr). Arms: exact, harmless, cr, cr-again, cr2, served
#          (cr: G4R_CR=1, the decode rows correctly rounded; cr2: prompts too; docs/EXACT.md)
# Each arm writes greedy text; KL(exact || arm) is taken where both had written the same so far. "harmless" changes only last bits: its KL is
# the noise floor, and a shortcut that costs no more than that is free. Needs MODEL=PACK.rad. Takes BASEYAML, IMAGE, MEM as ab.sh does,
# ARMS=FILE with more arms (ab.sh's lines), DRY=1 to write the files and stop. Two to seven minutes an arm; times don't matter, so
# a build may run beside it.
set -eu
[ $# -ge 2 ] || { sed -n 2,10p "$0"; exit 2; }
here=$(cd "$(dirname "$0")/../.." && pwd)
step=$1; plug=$(realpath "$2"); kind=${3:-short}; : "${MODEL:?set MODEL to the pack}"; MODEL=$(realpath "$MODEL"); export MODEL
o=$here/build/ab/$step-in; mkdir -p "$o"
python3 -I - "$here" "$plug" "$kind" "$o" "${BASEYAML:-$here/serve/coder-default.yaml}" "${IMAGE:-docker.io/stilldeadcode/radiance:2.14.0}" "$MODEL" "${G4R_CORPUS:-}" "${ARMS:-}" <<'P'
import json, os, random, re, sys
here, plug, kind, o, base, image, model, corpus, more = sys.argv[1:]
y = open(base).read()
for k, v in (("model", "/model/" + os.path.basename(model)), ("max-model-len", 32768), ("max-num-seqs", 1), ("min-tokens", 32768),
             ("max-tokens", 65536), ("kv-cache-dtype", "bf16"), ("prefix-cache-mib", 2048)):
    y, n = re.subn(rf"(?m)^(\s+{k}:) \S+", lambda m: f"{m[1]} {v}", y)
    assert n == 1, f"{base}: {n} lines with {k}"
open(o + "/base.yaml", "w").write(y)
env = dict(l.strip().split("=", 1) for l in open(here + "/serve/coder-default.env") if "=" in l and not l.startswith("#"))
fast = "RADIANCE_HC_QUANT_E4M3=0 G4R_GDN_F16=0"      # the faster path's two that round
dense = "G4R_GV_K56=0 G4R_GV_FACT=0 G4R_GV_IQ4DOT=0 G4R_GV_DOTX=0 G4R_GV_LOGITS=0 G4R_GV_I8=0"
assert env["G4R_I8"] == "1" and all(k.split("=")[0] in env for k in dense.split()), "the served switches have changed: update this script"
exact, kv = "G4R_I8=0 " + dense + " " + fast, " yaml:kv-cache-dtype=i8"
# Every served switch is either turned off in the exact arm or known to keep the bits: a new one must be classed here, or "exact"
# quietly keeps it (G4R_GV_I8=4 went into the served file on 24 Dec and stayed on in this arm until 25 Dec).
same_bits = {"RADIANCE_AQL_HOST_CHAIN", "G4R_HC", "G4R_DRAFT_RERANK", "G4R_GV_TIGHT", "G4R_I8_LEAN", "G4R_GV_PAD", "G4R_GV_FENCE", "G4R_GV_XS12", "G4R_DOWN_RGPI", "G4R_OVERLAP", "G4R_HEAT_DECODE",
             "G4R_I8_TRI", "G4R_I8_WIDE", "G4R_I8_HOLD", "G4R_NGRAM_SCALES",
             "G4R_GV_I8_WIDE"}                        # says where G4R_GV_I8 acts: nothing once that is 0
left = set(env) - same_bits - {k.split("=")[0] for k in exact.split()}
assert not left, f"serve/coder-default.env has switches the exact arm leaves on and nobody classed as the same bits: {sorted(left)}"
arms = {"exact": exact, "again": exact, "harmless": exact + " G4R_HC=2", "experts8": dense + " " + fast, "dense": "G4R_I8=0 " + fast, "kv8": exact + kv, "served": kv}
if kind == "cr":
    cr = exact + " G4R_CR=1"
    arms = {"exact": exact, "harmless": arms["harmless"], "cr": cr, "cr-again": cr, "cr2": exact + " G4R_CR=2", "served": kv}
if kind == "depth":
    arms = {k: arms[k] for k in ("exact", "harmless", "kv8", "served")}
    texts = []
    for d, _, names in os.walk(corpus, followlinks=True):
        for n in sorted(names):
            try: s = open(os.path.join(d, n), encoding="utf-8").read()
            except (OSError, UnicodeDecodeError): continue
            if len(s) > 500: texts.append((os.path.join(d, n), s))
    texts.sort(); random.Random(7).shuffle(texts); t = "\n\n".join(s for _, s in texts)
    assert len(t) > 5e6, f"depth needs G4R_CORPUS, a folder with 5 MB of text; {corpus!r} has {len(t)}"
    step = (len(t) - 200000) // 24
    with open(o + "/prompts.jsonl", "w") as f:
        for depth in (1000, 8000, 28000):
            for i in range(24):
                f.write(json.dumps({"prompt": f"Document {depth}-{i}.\n" + t[i * step:][:200000 * depth // 28000 + 2000], "cut": depth}) + "\n")
with open(o + "/arms.txt", "w") as f:
    for k, v in arms.items(): f.write(f"{k} {plug} {image} opt:--user=0:0 {v}\n")
    if more: f.write(open(more).read())
print(*arms, "+ " + more if more else "")
P
[ "$kind" = short ] || [ "$kind" = cr ] || KLD_PROMPTS=$o/prompts.jsonl
export KLD_PROMPTS=$(realpath "${KLD_PROMPTS:?set KLD_PROMPTS to the standard texts}") KLD_TOKENS=${KLD_TOKENS:-48} KLD_SRC=unused CYCLES=0 BASEYAML=$o/base.yaml
[ -z "${DRY:-}" ] || { echo "$o"; exit 0; }
"$here/tools/ab/ab.sh" "$step" "$o/arms.txt" || { tail -3 "$here/build/ab/$step/log.txt"; exit 1; }
cd "$here/build/ab/$step"; python3 -I "$here/tests/kld_decode.py" direct w-exact.json $(ls w-*.json | grep -v '^w-exact.json$')
