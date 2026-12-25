"""suite.py TAG PROMPTS.json: sampled replies (the server's own sampling defaults) of 256 tokens to every prompt, alone and then two at a time, one JSON line each.
The seed is the prompt's number and the cycle's (the number TAG ends in), so arms in a cycle pair up and cycles bring new text.
A prompt is read first by a request of its own, so its step counters hold decode only. A warm-up boot (TAG w-...) reads four prompts."""
import json, os, re, sys, threading, time, urllib.request
import client as c
tag, prompts = sys.argv[1], json.load(open(sys.argv[2])); warm = tag.startswith("w-")
cycle = 0 if warm else int(tag.rsplit("-", 1)[1])
if warm: prompts = prompts[::7][:4]

def places():                                                    # drafts verified and taken, by place in the chain
    m = urllib.request.urlopen(c.URL + "/metrics", timeout=30).read().decode(); r = {}
    for name, at, v in re.findall(r'^radiance:draft_position_(reached|accepted)_total\{[^}]*position="(\d+)"[^}]*\} (\S+)', m, re.M): r[name[0] + at] = float(v)
    return r

def ask(i, n, got=None):
    r = c.post("/v1/completions", {"model": c.MODEL, "prompt": prompts[i]["ids"], "max_tokens": n, "ignore_eos": True, "seed": 1000 * cycle + i})
    if got is not None: got[i] = r
    return r

def go(which):
    for i in which: ask(i, 1)
    time.sleep(0.3); a, pa, t, got = c.counters(), places(), time.time(), {}
    th = [threading.Thread(target=ask, args=(i, 256, got)) for i in which]
    [x.start() for x in th]; [x.join() for x in th]
    wall = time.time() - t; time.sleep(0.2)
    steps, secs, drafted, accepted = (y - x for x, y in zip(a, c.counters())); pb = places()
    if len(got) != len(which) or not steps: sys.exit(f"{tag} {which}: a request failed or no decode step was counted")
    n = sum(r["usage"]["completion_tokens"] for r in got.values())
    print(json.dumps({"tag": tag, "cycle": cycle, "prompt": which, "kind": prompts[which[0]]["kind"], "requests": len(which), "read": sum(len(prompts[i]["ids"]) for i in which), "tokens": n, "steps": steps,
                      "ms_step": 1000 * secs / steps, "tok_s": n / secs, "wall_s": wall, "drafted": drafted, "accepted": accepted,
                      "places": {k: pb[k] - pa.get(k, 0) for k in pb}, "text": [c.digest({"t": got[i]["choices"][0]["text"]}) for i in which]}), flush=True)
for i in range(len(prompts)): go([i])
if os.environ.get("SUITE_ONE"): sys.exit()                        # one request at a time only
short = [i for i, p in enumerate(prompts) if len(p["ids"]) <= 8000]
for a, b in zip(short[::2], short[1::2]): go([a, b])
