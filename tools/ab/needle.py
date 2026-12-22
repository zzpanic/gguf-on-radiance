"""needle.py TOKENS SEED [--restore]: can the model still find three codes hidden at 10, 50 and 90 % of a long document?
Exit 1 if not. --restore: then reads another document to push the first out of VRAM, and asks again; the reply must be the same."""
import os, random, sys, time
import client as c
target, seed = int(sys.argv[1]), int(sys.argv[2]); files = c.corpus()
WORDS = ["amber", "cobalt", "juniper", "saffron", "indigo", "vermilion"], ["kestrel", "marlin", "osprey", "heron", "plover", "tern"]
def build(seed, want):
    fs = files[:]; random.Random(seed).shuffle(fs); parts, n = [], 0
    for f in fs:
        t = open(f, errors="replace").read(); parts.append(f"\n===== {os.path.basename(f)} =====\n" + t); n += len(t) / 3.0
        if n >= want * 1.04: break
    r = random.Random(seed * 7 + 1); codes = [f"{r.choice(WORDS[0])}-{r.randint(1000, 9999)}-{r.choice(WORDS[1])}" for _ in range(3)]
    for i, (at, code) in enumerate(zip((0.1, 0.5, 0.9), codes), 1):
        parts[int(len(parts) * at)] += f"\n\nNOTE {i}: the access code number {i} is {code}. Remember it exactly.\n"
    return "".join(parts) + ("\n\nThe text above contains three notes of the form 'NOTE n: the access code number n is CODE'. Reply "
                             "with only the three codes, one per line, in order, nothing else."), codes
def make(seed, target):
    want = target; p, codes = build(seed, want); n = c.tokens(p)
    for _ in range(5):
        if abs(n - target) / target <= 0.03: break
        want = int(want * target / n); p, codes = build(seed, want); n = c.tokens(p)
    return p, codes, n
def ask(tag, prompt, codes):
    t = time.time(); r = c.chat(prompt, 700); dt = time.time() - t; m = r["choices"][0]["message"]; got = m.get("content") or ""
    ok = all(x in got for x in codes) and got.count("\n") < 8; h = c.digest(m, 12)
    print(f"{tag}: prompt {r['usage']['prompt_tokens']} tok, {dt:.1f} s, exact={ok}, msg-hash {h}, answer={got.strip()[:160]!r}", flush=True)
    return ok, h
p, codes, n = make(seed, target); print(f"doc seed {seed}: {n} tokens, codes {codes}", flush=True)
ok, h = ask("cold", p, codes)
if "--restore" in sys.argv:
    q, other, _ = make(seed + 100, int(target * 0.8)); ask("other document", q, other)
    ok2, h2 = ask("restored", p, codes); print("same reply after the restore:", h == h2); ok = ok and ok2 and h == h2
sys.exit(0 if ok else 1)
