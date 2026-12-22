"""What the A/B scripts share: the server, its step counters, and prompts of a wanted length made from a fixed folder of files.
G4R_URL (default the test port), G4R_MODEL_ID, and G4R_CORPUS: a folder of text files that doesn't change between runs. A prompt
depends on the corpus, the seed and the length only, so two runs on one corpus read the same text."""
import glob, hashlib, json, os, random, re, sys, urllib.request
URL = os.environ.get("G4R_URL", "http://127.0.0.1:5810")
MODEL = os.environ.get("G4R_MODEL_ID", "qwen3.8-flash-next-coder")
KINDS = ("md", "hip", "cpp", "h", "py", "sh", "yaml", "out", "log")
SKIP = ("/isa/", "/tr/", "/wm/", "/g2/")
QUESTION = ("\n\nList the file names that appear in the text above as a numbered list, one per line, and after each name add a "
            "one-sentence guess of what it is for. Continue as long as you can.")

def post(path, body, timeout=3000):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

def chat(text, max_tokens, **more):
    return post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": text}],
                                         "max_tokens": max_tokens, "temperature": 0, **more})

def tokens(text):
    return post("/tokenize", {"model": MODEL, "prompt": text})["count"]

def digest(message, n=10):   # the whole message: with only `content`, a reply that is all reasoning hashes as empty
    return hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()[:n]

def counters():
    """decode steps, their seconds, drafted tokens, accepted drafts"""
    m = urllib.request.urlopen(URL + "/metrics", timeout=30).read().decode()
    names = ("engine_steps_decode_total", "engine_step_seconds_decode_total", "draft_tokens_total", "draft_accepted_total")
    return [sum(float(x) for x in re.findall(r"^radiance:%s(?:\{[^}]*\})? (\S+)" % n, m, re.M)) for n in names]

def corpus():
    root = os.environ.get("G4R_CORPUS") or sys.exit("set G4R_CORPUS to a folder of text files that stays as it is (docs/TESTS.md)")
    out = sorted({f for k in KINDS for f in glob.glob(f"{root}/**/*.{k}", recursive=True)
                  if os.path.isfile(f) and not any(s in f for s in SKIP) and 2000 < os.path.getsize(f) < 400000})
    return out or sys.exit(f"no usable text files under G4R_CORPUS={root}")

def document(files, seed, target):
    """(text, tokens): files in an order the seed picks, cut to about `target` tokens"""
    def build(chars):
        fs = files[:]; random.Random(seed).shuffle(fs); s = f"[ctx {seed}]\n"
        for f in fs:
            s += f"\n===== {os.path.basename(f)} =====\n" + open(f, errors="replace").read()
            if len(s) >= chars: break
        return s[:chars]
    if target <= 1500: return build(target * 3), target
    chars = int(target * 2.7); text = build(chars); n = tokens(text)
    for _ in range(5):
        if abs(n - target) / target <= 0.03: break
        chars = int(chars * target / n); text = build(chars); n = tokens(text)
    return text, n
