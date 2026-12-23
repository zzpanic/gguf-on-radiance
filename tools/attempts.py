#!/usr/bin/env python3
"""tools/attempts.py: the record of tried ideas (docs/attempts/).
  find WORDS...   lines holding every word (any case), under their section and its outcome
  index [--check] rewrite the index in docs/attempts/README.md from each section's "Outcome:" line; --check only compares
"""
import glob, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "docs", "attempts")
README = os.path.join(DIR, "README.md")
A, B = "<!-- index: tools/attempts.py index -->\n", "<!-- end index -->"

def anchor(h):   # GitHub's heading anchors
    return re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")

def files():
    return sorted(f for f in glob.glob(os.path.join(DIR, "*.md"))
                  if os.path.basename(f) != "README.md" and not os.path.basename(f).startswith(("REVIEW", "WORKLIST")))

def sections(path):
    """(heading, outcome, [(line number, text)]) for each ## section."""
    out = []
    for n, line in enumerate(open(path, encoding="utf-8").read().split("\n"), 1):
        if line.startswith("## "):
            out.append([line[3:], "", []])
        elif out:
            if line.startswith("Outcome: ") and not out[-1][1]:
                out[-1][1] = line[9:]
            out[-1][2].append((n, line))
    return out

def index():
    rows, bad = [], []
    for f in files():
        name = os.path.basename(f)
        title = open(f, encoding="utf-8").readline()[2:].strip()
        rows += ["", f"### [{title}]({name})", "", "| Section | Outcome |", "|---|---|"]
        for h, o, _ in sections(f):
            if not o:
                bad.append(f"{name}: '{h}' has no Outcome: line")
            rows.append(f"| [{h.replace('|', chr(92) + '|')}]({name}#{anchor(h)}) | {o} |")
    return "\n".join(rows).strip("\n") + "\n", bad

def main(a):
    if a[:1] == ["index"]:
        text = open(README, encoding="utf-8").read()
        pre, rest = text.split(A, 1)
        old, post = rest.split(B, 1)
        new, bad = index()
        for b in bad:
            print("attempts:", b)
        if "--check" in a:
            if old != new:
                print("attempts: the index is stale: run tools/attempts.py index")
            return 1 if bad or old != new else 0
        open(README, "w", encoding="utf-8").write(pre + A + new + B + post)
        return 1 if bad else 0
    if a[:1] == ["find"] and len(a) > 1:
        words, hits = [w.lower() for w in a[1:]], 0
        for f in files():
            for h, o, body in sections(f):
                got = [(n, l) for n, l in body if all(w in l.lower() for w in words)]
                if not got and not all(w in h.lower() for w in words):
                    continue
                hits += 1
                print(f"\n{os.path.relpath(f, ROOT)}: {h}\n  outcome: {o}")
                for n, l in got:
                    print(f"  {n}: {l if len(l) < 400 else l[:400] + ' ...'}")
        print(f"\n{hits} section(s)" if hits else "nothing tried under those words; try the switch name or a synonym")
        return 0
    print(__doc__)
    return 2

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
