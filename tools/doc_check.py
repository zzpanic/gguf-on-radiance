#!/usr/bin/env python3
"""tools/doc_check.py links | private | pages | switches: checks on the tracked files, for tools/check.sh.
  links    every relative link in a page points at a file that exists, and its #anchor at a heading there
  private  no home folder, private address, e-mail address, session link or machine name in a benchmark run (AGENTS.md, Releasing)
  pages    the pages in docs/ are all on the map and say what is true now: no dated headings, STATUS.md on one screen
  switches the overlay image sets the switches of the served config"""
import os, re, subprocess, sys
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILES = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True).stdout.split("\0")[:-1]
FILES = [f for f in FILES if os.path.exists(f)]
bad = []

def anchors(page):
    out, fence = set(), False
    for line in open(page, encoding="utf-8"):
        fence ^= line.startswith("```")
        m = None if fence else re.match(r"#{1,6} (.*)", line)
        if m:
            text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", m[1].strip())
            a = base = re.sub(r"[^\w\- ]", "", text.lower()).replace(" ", "-"); n = 0
            while a in out: n += 1; a = f"{base}-{n}"
            out.add(a)
        out.update(re.findall(r'<a (?:id|name)="([^"]+)"', line))
    return out

def links():
    for f in FILES:
        if not f.endswith(".md") or f.startswith(("docs/attempts/history/", "vendor/")): continue
        text = re.sub(r"```.*?```", "", open(f, encoding="utf-8").read(), flags=re.S); text = re.sub(r"`[^`\n]*`", "", text)
        for url in re.findall(r"\]\(([^)\s]+)\)", text):
            if re.match(r"[a-z]+:", url): continue
            path, _, tag = url.partition("#"); to = os.path.normpath(os.path.join(os.path.dirname(f), path)) if path else f
            if not os.path.exists(to): bad.append(f"{f}: no file {url}")
            elif tag and to.endswith(".md") and tag not in anchors(to): bad.append(f"{f}: no heading {url}")

def private():
    rules = {"home folder": r"/(?:home|Users)/(?!you\b|user\b|runner\b)[a-z]\w*", "private address": r"\b(?:192\.168|10\.\d+|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b",
             "e-mail address": r"\b[\w.+-]+@(?:gmail|outlook|hotmail|icloud|proton)\w*\.\w+", "machine name": r'"host": *"(?!test host"|")[^"]+"|\*\*host\*\*: (?!test host)\S+|BetterBench [\d.]+ · [^<]* · (?!test host)[^<·]+</div>', "session link": r"claude\.ai/(?:code|chat)/|Claude-Session"}
    for f in FILES:
        if f == "tools/doc_check.py" or f.endswith((".png", ".bin", ".gz")): continue
        for n, line in enumerate(open(f, encoding="utf-8", errors="replace"), 1):
            for what, r in rules.items():
                m = re.search(r, line)
                if m: bad.append(f"{f}:{n}: {what}: {m[0]}")

def pages():
    here = [f for f in FILES if re.fullmatch(r"docs/[^/]+\.md", f)]; mapped = open("docs/README.md", encoding="utf-8").read()
    for f in here:
        text = open(f, encoding="utf-8").read().split("\n")
        if f != "docs/README.md" and f"({f[5:]})" not in mapped: bad.append(f"{f}: not in docs/README.md. Does another page have this subject?")
        for n, line in enumerate(text, 1):
            if re.match(r"#+ .*\b\d{1,2} (Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)", line): bad.append(f"{f}:{n}: a dated heading: history goes to docs/worklog or docs/attempts")
        if f == "docs/STATUS.md" and len(text) > 60: bad.append(f"{f}: {len(text)} lines; keep it to 60")

def switches():
    env = {l.strip() for l in open("serve/coder-default.env") if "=" in l and l[0] != "#"}
    image = set(re.findall(r"\b((?!RADIANCE_HOME)[A-Z][A-Z0-9_]*=\S+)", open("Dockerfile.overlay").read().split("\nENV ", 1)[1]))
    bad.extend(f"Dockerfile.overlay and serve/coder-default.env differ: {x}" for x in sorted(env ^ image))

def papers():
    """Every arXiv paper named in the docs has its line in docs/REFERENCES.md."""
    import re, subprocess, sys
    pat = re.compile(r"(?:arxiv\.org/\w+/|arXiv[: ]+)(\d{4}\.\d{5})", re.I)
    known = set(pat.findall(open("docs/REFERENCES.md", encoding="utf-8").read()))
    bad = [f"{f}: arXiv {i} has no line in docs/REFERENCES.md" for f in subprocess.check_output(["git", "ls-files", "*.md"], text=True).split()
           for i in sorted(set(pat.findall(open(f, encoding="utf-8").read())) - known)]
    print("\n".join(bad))
    sys.exit(bool(bad))


{"links": links, "papers": papers, "switches": switches, "private": private, "pages": pages}[sys.argv[1]]()
print("\n".join(bad)); sys.exit(bool(bad))
