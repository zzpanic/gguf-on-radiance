"""decode.py TAG [--two] [--reads=N] DEPTH...: decode time a step with DEPTH tokens of context, one JSON line a depth.
One request: a first request reads the document (1 token), then the same document with a question decodes 500 greedy tokens from
the prefix cache, so the server's step counters around it hold decode only. --two: two documents, two replies at once; its time a
step is the pool's, and its text is no gate, since which steps the two share changes from boot to boot.
--reads=N: afterwards the document is read N more times, each behind a first line of its own, so the prefix cache holds none of it while its
n-gram pages are in RAM: `reads_s`, the prompt's time on the card without the drive's. A first read is 35 s of drive on a 46 s prompt."""
import json, sys, threading, time
import client as c
args = [a for a in sys.argv[1:] if not a.startswith("--")]; reads = next((int(a[8:]) for a in sys.argv if a.startswith("--reads=")), 0); two = "--two" in sys.argv; tag, depths = args[0], [int(x) for x in args[1:]]
files = c.corpus()
for T in depths:
    docs = [c.document(files, s, T) for s in ((T, T + 100000) if two else (T,))]
    t = time.time()
    for d, _ in docs: first = c.chat(d + "\n\nSay OK.", 1)
    prefill = time.time() - t; time.sleep(2)
    got = [None] * len(docs); a = c.counters(); t = time.time()
    def go(i): got[i] = c.chat(docs[i][0] + c.QUESTION, 500, seed=1234 + 20 * i)
    th = [threading.Thread(target=go, args=(i,)) for i in range(len(docs))]
    [x.start() for x in th]; [x.join() for x in th]
    wall = time.time() - t; steps, secs, drafted, accepted = (y - x for x, y in zip(a, c.counters()))
    if None in got or not steps: sys.exit(f"{tag} at {T}: a request failed or no decode step was counted")
    n = sum(r["usage"]["completion_tokens"] for r in got); text = [c.digest(r["choices"][0]["message"]) for r in got]
    row = dict(tag=tag, depth_target=T, requests=len(docs), prompt_tokens=[r["usage"]["prompt_tokens"] for r in got])
    if not two: row["prefill_s"] = round(prefill, 1)
    if reads and not two:
        row["reads_s"] = []
        for k in range(reads):
            t = time.time(); u = c.chat(f"Copy {k + 1}, {tag}.\n{docs[0][0]}\n\nSay OK.", 1)["usage"]; row["reads_s"].append(round(time.time() - t, 2))
            hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            if hit > 256: sys.exit(f"{tag} at {T}: {hit} tokens of read {k + 1} came from the prefix cache")
    print(json.dumps(dict(row, wall_s=round(wall, 1), tokens=n, steps=steps, ms_step=round(1000 * secs / steps, 2),
                          tok_step=round(n / steps, 3), accepted=accepted, drafted=drafted, text=text)), flush=True)
