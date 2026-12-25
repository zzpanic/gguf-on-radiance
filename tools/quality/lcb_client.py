"""lcb_client.py collect OUT.json PROMPTS.json     (tools/ab/ab.sh with KLD_SRC=lcb:PROMPTS.json)
Sends every problem at reasoning effort xhigh with Qwen's sampling, one at a time, and appends each whole answer to OUT.json.jsonl; run again, it goes
on where it stopped. LCB_ONLY=N: the first N of a fixed shuffle (a smoke test). LCB_PASS picks the seed, the same one for both arms."""
import json, os, random, sys, time, urllib.error, urllib.request
BASE, MODEL = os.environ.get("G4R_URL", "http://127.0.0.1:5810"), os.environ.get("G4R_MODEL_ID", "qwen3.8-flash-next-coder")
SET = {"reasoning_effort": "xhigh", "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0, "max_tokens": 260000}

def post(path, body, timeout=600):
    return json.load(urllib.request.urlopen(urllib.request.Request(BASE + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout))

def ask(text, **more):
    return post("/v1/chat/completions", dict({"model": MODEL, "messages": [{"role": "user", "content": text}]}, **{**SET, **more}), 4 * 3600)

def gate():
    """The effort must reach the prompt. The template's text for each effort is rendered by /tokenize (chat_template_kwargs; it ignores a plain
    reasoning_effort), and a real request at that effort must count exactly as many prompt tokens. Efforts of one length couldn't be told apart: stop."""
    msg, want, got = [{"role": "user", "content": "Say hi."}], {}, {}
    for e in ("low", "medium", "xhigh"):
        t = post("/tokenize", {"model": MODEL, "messages": msg, "add_generation_prompt": True, "chat_template_kwargs": {"reasoning_effort": e}})["tokens"]; want[e] = len(t)
        got[e] = ask("Say hi.", reasoning_effort=e, max_tokens=1)["usage"]["prompt_tokens"]
        if e == "xhigh": text = post("/detokenize", {"model": MODEL, "tokens": t})["prompt"]
    print("prompt tokens by effort: the template's", want, "a request's", got, "\nxhigh reads", json.dumps(text))
    if got != want or want["xhigh"] in (want["low"], want["medium"]) or "xhigh" not in text: sys.exit("GATE FAILED: a request's reasoning effort isn't what the template renders")

def collect(out, prompts):
    P = json.load(open(prompts)); assert len(P) == 175, f"{len(P)} problems, 175 wanted"
    gate(); order = list(range(175)); random.Random(6).shuffle(order); order = order[:int(os.environ.get("LCB_ONLY", 175))]; log = out + ".jsonl"
    done = {json.loads(l)["id"] for l in open(log)} if os.path.exists(log) else set()
    for i in order:
        p = P[i]
        if p["id"] in done: continue
        t = time.time(); seed = 100000 * int(os.environ.get("LCB_PASS", 1)) + i
        try: r = ask(p["prompt"], seed=seed)
        except (TimeoutError, urllib.error.URLError) as x:
            if not isinstance(x, TimeoutError) and not isinstance(getattr(x, "reason", None), TimeoutError): raise
            r = {"choices": [{"message": {}, "finish_reason": "timeout"}], "usage": {"completion_tokens": 0, "prompt_tokens": 0}}   # four hours: counted as not solved
        c = r["choices"][0]; m = c["message"]
        with open(log, "a") as f:
            f.write(json.dumps({"id": p["id"], "content": m.get("content"), "reasoning": m.get("reasoning") or m.get("reasoning_content"), "finish": c["finish_reason"], "tokens": r["usage"]["completion_tokens"],
                                "prompt_tokens": r["usage"]["prompt_tokens"], "seconds": round(time.time() - t, 1)}) + "\n")
        print(p["id"], c["finish_reason"], r["usage"]["completion_tokens"], round(time.time() - t), "s", flush=True)
    json.dump({"answers": log, "settings": SET}, open(out, "w"))
if __name__ == "__main__": collect(*sys.argv[2:4])
