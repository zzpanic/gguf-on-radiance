#!/usr/bin/env python3
"""The list of outside repositories we have read for ideas (mined.toml), and which have changed since.

What we mine them for is mostly their comments and gotchas: a measured fact about the hardware, a trap someone hit, why a kernel is
shaped the way it is. Those go into the checklists (docs/NEW-KERNELS.md, docs/OPTIMISING.md) with the source's name and commit;
`took` says what went in. Re-reading a source that moved means reading its new commits' comments and docs, not its whole tree.

    mined.py check [NAME...]       each source's current head against the one we read; prints the ones that moved
    mined.py read NAME [HEAD]      record that NAME was read at HEAD (default: its current head) today
    mined.py add NAME URL KIND WHY add a source not read yet (KIND: engine, kernels, quant, model, tool, list)
    mined.py primary NAME          mark a primary reference: listed first, and re-read whenever it moves

The file is written only by this tool. Its entries hold what we took and what to look for next time: edit those two fields with
`mined.py note NAME took|next TEXT`. Reads use `git ls-remote` for code and the Hub's API for models: nothing is cloned or run."""
import datetime, json, os, re, subprocess, sys, tomllib, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(HERE, "mined.toml")
KEYS = ("url", "kind", "primary", "read", "date", "why", "took", "next")
KINDS = ("engine", "kernels", "quant", "model", "tool", "list")


def load():
    d = tomllib.load(open(PATH, "rb"))
    for n, s in d["source"].items():
        bad = set(s) - set(KEYS)
        assert not bad and s.get("kind") in KINDS and s.get("url", "").startswith("https://"), f"{n}: bad entry {bad or s}"
    return d


def q(v):
    return json.dumps(v, ensure_ascii=False)


def save(d):
    out = ["# Outside repositories read for ideas, and what to look for when they change.",
           "# WRITTEN BY tools/mined.py: don't edit by hand. `tools/mined.py check` lists the ones that moved since we read them.", ""]
    for n in sorted(d["source"], key=str.lower):
        out.append(f"[source.{q(n)}]")
        out += [f"{k:7} = {q(d['source'][n][k])}" for k in KEYS if k in d["source"][n]]
        out.append("")
    t = "\n".join(out)
    tomllib.loads(t)
    open(PATH + ".tmp", "w").write(t)
    os.replace(PATH + ".tmp", PATH)


def head(url):
    m = re.match(r"https://huggingface\.co/(datasets/|spaces/)?([^/]+/[^/]+)$", url)
    if m:
        kind = {"datasets/": "datasets", "spaces/": "spaces"}.get(m.group(1), "models")
        r = urllib.request.Request(f"https://huggingface.co/api/{kind}/{m.group(2)}", headers={"User-Agent": "mined-check"})
        return json.load(urllib.request.urlopen(r, timeout=30))["sha"][:7]
    if "huggingface.co/collections/" in url:
        return None
    r = subprocess.run(["git", "ls-remote", url, "HEAD"], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if r.returncode or not r.stdout:
        raise RuntimeError((r.stderr.strip().splitlines() or ["no HEAD"])[-1])
    return r.stdout.split()[0][:7]


def check(*names):
    d = load()
    for n in names or sorted(d["source"], key=lambda n: (not d["source"][n].get("primary"), n.lower())):
        s = d["source"][n]
        try:
            h = head(s["url"])
        except Exception as e:
            print(f"{('* ' if s.get('primary') else '  ') + n:44} UNREACHABLE  {e}"); continue
        n = ("* " if s.get("primary") else "  ") + n
        if h is None:
            print(f"{n:42} (a collection: look by hand)")
        elif not s.get("read"):
            print(f"{n:42} NOT READ     head {h}")
        elif h != s["read"]:
            print(f"{n:42} MOVED        read {s['read']} ({s.get('date', '?')}), now {h}: read the comments and docs of "
                  f"{s['read']}..{h}. Look for: {s.get('next', '-')}")
        else:
            print(f"{n:42} same         {h}")


def read(name, h=None):
    d = load(); s = d["source"][name]
    s["read"] = h or head(s["url"]); s["date"] = datetime.date.today().isoformat(); save(d); print(name, "read at", s["read"])


def add(name, url, kind, why):
    d = load(); assert name not in d["source"], f"{name} is already listed"
    d["source"][name] = dict(url=url, kind=kind, why=why); save(d); print("added", name)


def primary(name):
    d = load(); d["source"][name]["primary"] = True; save(d)


def note(name, field, *text):
    assert field in ("took", "next", "why")
    d = load(); d["source"][name][field] = " ".join(text); save(d)


if __name__ == "__main__":
    a = sys.argv[1:] or ["check"]
    {"check": check, "read": read, "add": add, "note": note, "primary": primary}[a[0]](*a[1:])
