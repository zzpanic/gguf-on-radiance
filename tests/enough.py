#!/usr/bin/env python3
"""A long, predictable reply, judged blind. The model reads tests/enough.md and writes it out again, answers twelve questions on it and finishes its last sentence.

    enough.py collect OUT.json              from the server on 127.0.0.1:5810 (greedy, about two minutes)
    enough.py loop OUT.json                 the page over and over until the context is full (KLD_CTX tokens in all, 32768)
    enough.py laps REF.json ARM.json...     laps before the first wrong word, and the typical step of each lap
    enough.py judge REF.json ARM.json...    REF: the exact kernels; prints the verdicts under letters, then opens the key

Every version writes the same several thousand tokens, so they can be compared step by step to the end: an error that is carried along shows as a KL that grows.
The page is the reference for the words, REF for the KL. Weakness: a model that copies is sure of itself, so this finds errors that build up or drop words, not a loss of reasoning.
An arm named harmless* is the yardstick: name at least two (docs/KL.md). One named bad*, with a large known error, shows what the test can see: when it
passes, a pass means only that nothing was dropped, and the typical step by quarter is what is left to read."""
import difflib, hashlib, json, math, os, random, sys, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kld_decode import BASE, MODEL, kl, post

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "enough.md")
LIMIT = 0.002                                                    # mean KL above the harmless arms (the page, section 5)
END = "be"
ASK = [("How many gigabytes a second does the card really move?", "639"),
       ("How many times does the engine round the answer on its way through the layers?", "96"),
       ("How far off is a sixteen-bit result, in per cent?", "0.17"),
       ("What is the error of the eight-bit shortcut for q5_K, in per cent?", "0.73"),
       ("How many activations share one scale?", "thirty-two|32"),
       ("Which hexadecimal constant did the game of 1999 use?", "0x5F3759DF"),
       ("How many experts are chosen in each layer?", "ten|10"),
       ("Which part of the model forgives nothing?", "output layer"),
       ("Of 132 texts, how many were still together at the forty-seventh token?", "53"),
       ("How many milliseconds a step must a shortcut that rounds save?", "0.3"),
       ("How much larger is the step of 15.5 milliseconds than the 9.7 its bytes would take, in milliseconds?", "5.8"),
       ("Which word do the first letters of the six section titles spell?", "ENOUGH")]


def collect(out):
    page = open(PAGE, encoding="utf-8").read().rstrip("\n")
    n = len(post("/tokenize", {"prompt": page})["tokens"])

    def go(prompt, most, stop=None):
        c = post("/v1/completions", dict({"prompt": prompt, "max_tokens": most, "temperature": 0, "logprobs": 20}, **({"stop": stop} if stop else {})))["choices"][0]
        s = c["logprobs"]["content"]
        return {"text": c["text"], "tokens": [x["id"] for x in s], "top": [[[a["id"], a["logprob"]] for a in x["top_logprobs"]] for x in s]}
    r = {"page": hashlib.sha256(page.encode()).hexdigest(), "end": go(page, 8),
         "copy": go(page + " be.\n\n---\n\nThe same page again, copied word for word from its first line to its last:\n\n", n + 8),
         "ask": [go(f"{page} be.\n\n---\n\nQuestions on this page, each with a short answer.\n\nQuestion: {q}\nAnswer:", 80, ["\n"]) for q, _ in ASK]}
    json.dump(r, open(out, "w"))
    print(f"{out}: {len(r['copy']['tokens'])} tokens copied, {len(ASK)} questions")


def loop(out):
    """No limit but the context: the page in the prompt once, then as many times as fit."""
    page = open(PAGE, encoding="utf-8").read().rstrip("\n") + " be.\n\n---\n\n"
    ids = post("/tokenize", {"prompt": page + page})["tokens"]
    body = {"prompt": ids, "max_tokens": int(os.environ.get("KLD_CTX", 32768)) - len(ids) - 8, "temperature": 0, "logprobs": 5, "ignore_eos": True, "model": MODEL}
    r = urllib.request.Request(BASE + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    c = json.load(urllib.request.urlopen(r, timeout=7200))["choices"][0]
    s = c["logprobs"]["content"]
    json.dump({"lap": len(ids) // 2, "text": c["text"], "tokens": [x["id"] for x in s], "top": [[[a["id"], a["logprob"]] for a in x["top_logprobs"]] for x in s]}, open(out, "w"))
    print(f"{out}: {len(s)} tokens, {len(s) / (len(ids) // 2):.1f} laps")


def laps(names):
    page = (open(PAGE, encoding="utf-8").read().rstrip("\n") + " be.\n\n---\n\n")
    arms = {os.path.basename(f)[:-5].removeprefix("w-"): json.load(open(f)) for f in names}
    ref, rest = list(arms)[0], list(arms)[1:]
    typ = {}
    for n in arms:
        a = arms[n]; want = page * (len(a["text"]) // len(page) + 1)
        i = next((i for i, (x, y) in enumerate(zip(a["text"], want)) if x != y), len(a["text"]))
        end = "none wrong" if i == len(a["text"]) else f"first wrong: {a['text'][max(0, i - 25):i + 25]!r}"
        print(f"{n:12s} {i / len(page):5.1f} of {len(a['text']) / len(page):.1f} laps right, {end}")
        if n != ref:
            k, L = steps(arms[ref], a), a["lap"]
            typ[n] = [math.exp(sum(math.log(max(v, 1e-9)) for v in k[j:j + L]) / L) for j in range(0, len(k) - L + 1, L)]
    free = [typ[n] for n in rest if n.startswith("harmless")]
    m = min(map(len, typ.values()))
    base = [math.exp(sum(math.log(f[j]) for f in free) / len(free)) for j in range(m)]
    print("typical step of each lap, times the harmless arms'; the last line is theirs")
    for n in rest: print(f"{n:12s} " + " ".join(f"{typ[n][j] / base[j]:5.2f}" for j in range(m)))
    print(f"{'harmless':12s} " + " ".join(f"{b:.0e}" for b in base))


def steps(a, b):
    """KL of each step both wrote with the same past; the first comes from the prompt kernels."""
    n = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), min(len(a["tokens"]), len(b["tokens"])))
    r = []
    for t0, t1 in list(zip(a["top"], b["top"]))[1:n + 1]:
        both = {i for i, _ in t0} & {i for i, _ in t1}
        r.append(kl([x for x in t1 if x[0] in both], dict(map(tuple, t0))))
    return r


def judge(names):
    arms = {os.path.basename(f)[:-5].removeprefix("w-"): json.load(open(f)) for f in names}
    page = open(PAGE, encoding="utf-8").read().rstrip("\n")
    assert {a["page"] for a in arms.values()} == {hashlib.sha256(page.encode()).hexdigest()}, "an arm read another version of the page"
    ref, rest = list(arms)[0], list(arms)[1:]
    random.shuffle(rest)
    key = {chr(65 + i): n for i, n in enumerate(rest)}
    salt = "%032x" % random.SystemRandom().getrandbits(128)
    print("sealed key:", hashlib.sha256((salt + json.dumps(key)).encode()).hexdigest()[:16])
    words, row, ks, ok = (page + " be.").split(), {}, {}, {}
    for tag, n in key.items():
        a, k = arms[n], steps(arms[ref]["copy"], arms[n]["copy"]); ks[tag] = k
        got = a["copy"]["text"].split()[:len(words)]
        same = sum(m.size for m in difflib.SequenceMatcher(None, words, got, False).get_matching_blocks())
        q = sum(any(x.lower() in r["text"].lower() for x in w.split("|")) for (_, w), r in zip(ASK, a["ask"]))
        third = max(1, len(k) // 3)
        row[tag] = (sum(k) / max(1, len(k)), [sum(k[i:i + third]) / third for i in (0, third, 2 * third)], len(k), same / len(words), q, a["end"]["text"].strip().lower().startswith(END))
    free = [row[t][0] for t, n in key.items() if n.startswith("harmless")]     # used, not shown, before the key is opened
    assert len(free) >= 2, "two harmless arms at least"
    floor = sum(free) / len(free)
    print("arm  mean KL   first, middle, last third   steps compared  words right  questions  ending  verdict")
    for t, (m, th, n, w, q, e) in row.items():
        ok[t] = m <= floor + LIMIT and w > .995 and n >= .95 * len(arms[ref]["copy"]["tokens"])
        print(f" {t}   {m:.6f}  {th[0]:.6f} {th[1]:.6f} {th[2]:.6f}  {n:7d}  {100 * w:10.2f} %  {q:4d}/{len(ASK)}  {'yes' if e else 'no':>6s}  {'pass' if ok[t] else 'FAIL'}")
    print("typical step of the copy by quarter, times the harmless arms' (growing along the page: an error is carried on)")
    typ = {t: [math.exp(sum(math.log(max(v, 1e-9)) for v in q) / len(q)) for q in (ks[t][i * len(ks[t]) // 4:(i + 1) * len(ks[t]) // 4] for i in range(4))] for t in key}
    base = [math.exp(sum(math.log(typ[t][i]) for t, n in key.items() if n.startswith("harmless")) / len(free)) for i in range(4)]
    for t in key: print(f" {t}   " + " ".join(f"{a / b:5.2f}" for a, b in zip(typ[t], base)))
    if any(n.startswith("bad") and ok[t] for t, n in key.items()): print("TOO EASY: an arm with a large known error passed, so the verdicts prove nothing about smaller ones")
    print("key opened:", ", ".join(f"{t} = {n}" for t, n in key.items()), "| salt", salt)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "collect": collect(a[1])
    elif len(a) == 2 and a[0] == "loop": loop(a[1])
    elif len(a) > 2 and a[0] == "laps": laps(a[1:])
    elif len(a) > 3 and a[0] == "judge": judge(a[1:])
    else: sys.exit(__doc__)
