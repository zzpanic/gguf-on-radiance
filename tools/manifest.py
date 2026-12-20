#!/usr/bin/env python3
"""sources.toml: what this repository builds against and what it copied. CPU only, seconds.
  tools/manifest.py get radiance.version              one value, for scripts
  tools/manifest.py check [--radiance CLONE]          the manifest against the tree; exit 1 on any problem
  tools/manifest.py upstream CLONE TAG [FILE]         per copy: what upstream changed since its base (FILE: the patch)
CLONE: a Radiance git clone holding the base tags and TAG (git fetch --depth 1 origin tag v2.9.0 tag v2.10.0 tag TAG)."""
import os, re, subprocess, sys, tomllib

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = tomllib.load(open(os.path.join(here, "sources.toml"), "rb"))
COPIES = [dict(c, **({"from": c.get("from", "radiance")})) for c in M["copies"]]

def git(clone, *a, text=True):
    r = subprocess.run(["git", "-C", clone, *a], capture_output=True, text=text)
    return r.stdout if r.returncode == 0 else None

def tracked():
    out = subprocess.run(["git", "-C", here, "ls-files"], capture_output=True, text=True).stdout.split()
    return [f for f in out if os.path.isfile(os.path.join(here, f))]

def get(key):
    v = M
    for k in key.split("."): v = v[k]
    print(v)

def check(clone):
    bad = []
    files = tracked()
    listed = {c["file"] for c in COPIES}
    third = open(os.path.join(here, "THIRD_PARTY.md")).read()
    for c in COPIES:
        f = c["file"]; p = os.path.join(here, f)
        if not os.path.exists(p): bad.append(f"{f}: listed but missing"); continue
        name = os.path.basename(f)
        if name not in third and f not in third: bad.append(f"{f}: not in THIRD_PARTY.md")
        if c["state"] == "modified" and not f.startswith("vendor/nemochonk"):
            head = open(p, errors="replace").read(1200)
            if not re.search(r"MODIFIED|copy of|cut-down copy|Radiance [0-9.]+'s|from Radiance|ggml-common\.h", head):
                bad.append(f"{f}: modified, but its first lines don't say where it came from")
        if clone and c["from"] == "radiance" and c["state"] == "same":
            up = git(clone, "show", f"{c['base']}:{c['path']}", text=False)
            if up is None: bad.append(f"{f}: no {c['path']} at {c['base']} in {clone}")
            elif up != open(p, "rb").read(): bad.append(f"{f}: marked same, but differs from {c['base']}:{c['path']}")
    # Unlisted copies: a file under plugins/ or vendor/ whose first lines say it came from Radiance.
    for f in files:
        if f in listed or not f.startswith(("plugins/", "vendor/")) or f.endswith(("LICENSE.radiance", ".md")): continue
        head = open(os.path.join(here, f), errors="replace").read(600)
        if re.search(r"MODIFIED from Radiance|copy of Radiance|Radiance [0-9.]+'s (libr4d|arch|libquant)", head):
            bad.append(f"{f}: says it came from Radiance, but isn't in sources.toml")
    # Version drift: Radiance versions named outside the historical files. A line that says what was measured on a version, or
    # where something came from ("Radiance 2.9.0's ..."), is a record and keeps its version; one that says what to run is checked.
    record = re.compile(r"[Mm]easured|[Ee]arlier|20\d\d|\(arch/|tested with")
    v = M["radiance"]["version"]; hist = tuple(M["check"]["historical"])
    pat = re.compile(r"radiance(?:-sdk)?:(\d+\.\d+\.\d+)|Radiance (\d+\.\d+\.\d+)|rad=(\d+\.\d+\.\d+)|abi=(\d+)")
    for f in files:
        if f.startswith(hist) or not f.endswith((".sh", ".py", ".md", ".yaml", "Containerfile", ".overlay", ".txt", ".toml")): continue
        for n, line in enumerate(open(os.path.join(here, f), errors="replace"), 1):
            for m in pat.finditer(line):
                got = m.group(1) or m.group(2) or m.group(3)
                possessive = line[m.end():m.end() + 2] == "'s"
                if got and got != v and not possessive and not record.search(line) and "MODIFIED" not in line \
                        and "copied" not in line.lower() and "from Radiance" not in line:
                    bad.append(f"{f}:{n}: names Radiance {got}, the manifest says {v}")
                if m.group(4) and int(m.group(4)) != M["radiance"]["abi"]:
                    bad.append(f"{f}:{n}: abi {m.group(4)}, the manifest says {M['radiance']['abi']}")
    for b in bad: print(b)
    print(f"manifest: {len(COPIES)} copies, {len(bad)} problems")
    return 1 if bad else 0

def upstream(clone, tag, one=None):
    if one:
        c = next((c for c in COPIES if c["file"] == one), None)
        if not c or c["from"] != "radiance": sys.exit(f"{one}: no Radiance copy of that name in sources.toml")
        sys.stdout.write(git(clone, "diff", c["base"], tag, "--", c["path"]) or ""); return 0
    print(f"{'ours':52} {'base':8} {'added':>7} {'removed':>7}  ours-vs-base")
    seen, status = set(), 0
    for c in COPIES:
        if c["from"] != "radiance":
            print(f"{c['file'][8:] if c['file'].startswith('plugins/') else c['file']:52} {c['from']:8} {'-':>7} {'-':>7}  check by hand"); continue
        if c["state"] == "part" or (c["path"], c["base"]) in seen and c["state"] != "same": continue
        seen.add((c["path"], c["base"]))
        if git(clone, "cat-file", "-e", f"{tag}:{c['path']}") is None:
            print(f"{c['file']}: {c['path']} is GONE or moved in {tag}"); status = 1; continue
        ns = (git(clone, "diff", "--numstat", c["base"], tag, "--", c["path"]) or "0\t0").split()[:2] or ["0", "0"]
        up = git(clone, "show", f"{c['base']}:{c['path']}", text=False)
        st = "same" if up == open(os.path.join(here, c["file"]), "rb").read() else "edited"
        name = c["file"][8:] if c["file"].startswith("plugins/") else c["file"]
        print(f"{name:52} {c['base']:8} {ns[0]:>7} {ns[1]:>7}  {st}")
    return status

if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    if a[0] == "get" and len(a) == 2: get(a[1]); sys.exit(0)
    if a[0] == "check":
        sys.exit(check(a[2] if len(a) == 3 and a[1] == "--radiance" else None))
    if a[0] == "upstream" and len(a) in (3, 4): sys.exit(upstream(a[1], a[2], a[3] if len(a) == 4 else None))
    sys.exit(__doc__)
