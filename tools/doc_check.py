#!/usr/bin/env python3
"""tools/doc_check.py links | private: checks on the tracked files, for tools/check.sh.
  links    every relative link in a page points at a file that exists, and its #anchor at a heading there
  private  no home folder, private address, e-mail address or session link (AGENTS.md, Releasing)"""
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
             "e-mail address": r"\b[\w.+-]+@(?:gmail|outlook|hotmail|icloud|proton)\w*\.\w+", "session link": r"claude\.ai/(?:code|chat)/|Claude-Session"}
    for f in FILES:
        if f == "tools/doc_check.py" or f.endswith((".png", ".bin", ".gz")): continue
        for n, line in enumerate(open(f, encoding="utf-8", errors="replace"), 1):
            for what, r in rules.items():
                m = re.search(r, line)
                if m: bad.append(f"{f}:{n}: {what}: {m[0]}")

{"links": links, "private": private}[sys.argv[1]]()
print("\n".join(bad)); sys.exit(bool(bad))
