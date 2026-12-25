"""prompts.py REF OUT.json: what tools/ab/suite.py and long forced texts read, cut from a recording of tests/kld_decode.py's form (REF/kld.json,
tokens.i32): code, tool calls, agent sessions at several depths, prose. Token ids, the same for every arm. With `long` after OUT: the agent
sessions only, three places of 1,000 tokens to read and 16,000 to write (KLD_FORCE=OUT.json tests/enough.py cipher)."""
import array, json, os, sys
ref, out = sys.argv[1:3]
docs = json.load(open(os.path.join(ref, "kld.json")))["docs"]; ids = array.array("i"); ids.frombytes(open(os.path.join(ref, "tokens.i32"), "rb").read())
at = 0
for d in docs: d["at"] = at; at += d["tokens"]                   # a document has one token more than rows (tests/kld_forced.py)
assert at == len(ids), "tokens.i32 isn't the documents one after another"
text = lambda d: ids[d["at"]:d["at"] + d["tokens"]].tolist()
of = lambda *n: [d for d in docs if d["source"].split("/")[0] in n]
flask, hands = of("agent-trace")[0], of("swe-rebench-openhands")[0]
if sys.argv[3:] == ["long"]:
    json.dump({"read": 1000, "write": 16000, "texts": [text(flask)[:20000], text(flask)[80000:100000], text(hands)[:20000]]}, open(out, "w")); sys.exit()
p = []
for kind, names, most, least in (("code", ("stackv2-edu", "the-stack-smol-xl"), 10, 900), ("tools", ("glaive-fc-v2", "hermes-fc"), 8, 530), ("prose", ("fineweb-edu", "wikipedia", "libretexts"), 4, 500)):
    for d in [d for d in of(*names) if d["tokens"] >= least][:most]: p.append({"kind": kind, "ids": text(d)[:d["tokens"] * 2 // 3]})
for d, n in ((flask, 3000), (hands, 8000), (flask, 16000), (of("swe-smith")[0], 5000), (hands, 24000), (flask, 32000)): p.append({"kind": "agent", "ids": text(d)[:n]})
json.dump(p, open(out, "w")); print(len(p), "prompts", {k: sum(x["kind"] == k for x in p) for k in ("code", "tools", "prose", "agent")})
