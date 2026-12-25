"""kld_forced.py collect OUT.json REF    the server writes the texts of a recording of the original (tools/kld_import.py), token by token
The reply is forced by a grammar, as in tests/enough.py, so the decode kernels are scored: `kld-ref` reads the same texts as prompts and runs the
prompt kernels only. score() then holds each step against the original: KL over the server's 20 likeliest tokens and one bucket for the rest
(at most the full KL, alike for every arm), the next-token loss over the original's, and whether the first choices agree.
A character split over tokens can't be forced: of each text the longest stretch without one is used, all before it is prompt."""
import array, json, os, struct, sys, urllib.error, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kld_decode import BASE, MODEL, kl, post

def collect(out, ref):
    docs = json.load(open(ref + "/kld.json"))["docs"]; ids = array.array("i"); ids.frombytes(open(ref + "/tokens.i32", "rb").read()); half, at, r = {}, 0, {"rows": [], "tokens": [], "lp": [], "top": []}
    def split(i):
        if i not in half:
            try: x = post("/detokenize", {"tokens": [i]})["prompt"]; half[i] = not x or "\ufffd" in x
            except (urllib.error.HTTPError, UnicodeDecodeError): half[i] = True
        return half[i]
    assert sum(d["tokens"] for d in docs) == len(ids), "tokens.i32 isn't the documents one after another"
    for k, d in enumerate(docs):
        t = ids[at:at + d["tokens"]].tolist(); at += d["tokens"]; end = docs[k + 1]["row0"] if k + 1 < len(docs) else None
        first = d["tokens"] - 1 - (end - d["row0"]) if end is not None else docs[k]["tokens"] - 1 - (json.load(open(ref + "/kld.json"))["rows"] - d["row0"])
        best, s = (0, 0), first + 1                              # row j of a text predicts token first + j + 1
        for i in range(first + 1, len(t) + 1):
            if i == len(t) or split(t[i]):
                if i - s > best[1] - best[0]: best = (s, i)
                s = i + 1
        a, b = best
        if b - a < 40: print(f"{d['source']}: no stretch of 40 tokens without a split character, left out"); continue
        body = {"prompt": t[:a], "max_tokens": b - a, "temperature": 0, "logprobs": 20, "model": MODEL, "grammar": "root ::= " + " ".join(f"<[{i}]>" for i in t[a:b])}
        q = urllib.request.Request(BASE + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        got = json.load(urllib.request.urlopen(q, timeout=7200))["choices"][0]["logprobs"]["content"]
        assert [x["id"] for x in got] == t[a:b], f"{d['source']}: the reply isn't the forced one"
        got = got[1:]; r["rows"] += range(d["row0"] + a - first, d["row0"] + b - first - 1)   # the first step is the prompt kernels'
        r["tokens"] += [x["id"] for x in got]; r["lp"] += [x["logprob"] for x in got]; r["top"] += [[[y["id"], y["logprob"]] for y in x["top_logprobs"]] for x in got]
        print(f"{d['source']}: {len(got)} of {d['tokens'] - 1} steps")
    json.dump(r, open(out, "w")); print(f"{out}: {len(r['rows'])} steps")

def score(ref, d):
    m = json.load(open(ref + "/kld.json")); n = m["top"]; k, w, s = [], [], []
    rows = array.array("f"); rows.frombytes(open(ref + "/rows.f32", "rb").read())
    with open(ref + "/top.bin", "rb") as f:
        for r, lp, top in zip(d["rows"], d["lp"], d["top"]):
            f.seek(r * 8 * n); x = struct.unpack("<" + "if" * n, f.read(8 * n)); o = dict(zip(x[::2], x[1::2]))
            k.append(kl([y for y in top if y[0] in o], o)); w.append(-lp - rows[3 * r]); s.append(max(top, key=lambda y: y[1])[0] == x[0])
    return k, w, s

if __name__ == "__main__": collect(*sys.argv[2:4])
