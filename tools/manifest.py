#!/usr/bin/env python3
"""tools/manifest.py: manages sources.toml, the record of what the plugins build against and of every copied file.
CPU only, seconds, standard library only. Never edit sources.toml by hand: these commands write it, in one layout,
after checking it against sources.schema.json.

  get KEY                               one value for a script, e.g. radiance.version
  check [--radiance CLONE]              the manifest against its schema and the tree; exit 1 on any problem
  upstream CLONE TAG [FILE]             per copy: what upstream changed since its base; with FILE, that patch
  set-radiance CLONE TAG                version, commit and ABI read from the clone at TAG; image and SDK tags follow
  import CLONE TAG UPSTREAM_PATH FILE   copy a Radiance file into the tree, byte for byte, and record it as `same`
  update CLONE TAG FILE... | --same     take TAG's bytes for unchanged copies and move their base to TAG
  modified FILE [NOTE]                  record a copy as changed here, and add the MODIFIED line at its top
  rebased FILE TAG                      after porting upstream's changes into a modified copy by hand: its base is now TAG
  part FILE PARENT                      record FILE as a piece split out of the modified copy PARENT
  remove FILE                           forget a copy (the file itself stays; git rm it if it should go)

CLONE is a Radiance git clone that has the tags involved: git fetch --depth 1 origin tag v2.10.0 tag TAG."""
import json, os, re, subprocess, sys, tomllib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN, SCHEMA = os.path.join(HERE, "sources.toml"), os.path.join(HERE, "sources.schema.json")

def die(msg): sys.exit(f"manifest: {msg}")

# ------------------------------------------------------------------ schema (the subset of JSON Schema the file uses)
def validate(v, s, at="sources.toml"):
    errs = []
    t = s.get("type")
    kinds = {"object": dict, "array": list, "string": str, "integer": int}
    if t and not (isinstance(v, kinds[t]) and not (t == "integer" and isinstance(v, bool))):
        return [f"{at}: should be {t}"]
    if "const" in s and v != s["const"]: errs.append(f"{at}: should be {s['const']!r}")
    if "enum" in s and v not in s["enum"]: errs.append(f"{at}: {v!r} is not one of {s['enum']}")
    if isinstance(v, str):
        if "pattern" in s and not re.search(s["pattern"], v): errs.append(f"{at}: {v!r} doesn't match {s['pattern']}")
        if len(v) < s.get("minLength", 0): errs.append(f"{at}: empty")
    if isinstance(v, int) and "minimum" in s and v < s["minimum"]: errs.append(f"{at}: below {s['minimum']}")
    if isinstance(v, dict):
        for k in s.get("required", []):
            if k not in v: errs.append(f"{at}: missing {k}")
        props = s.get("properties", {})
        for k, x in v.items():
            if k in props: errs += validate(x, props[k], f"{at}.{k}")
            elif s.get("additionalProperties") is False: errs.append(f"{at}: unknown key {k}")
    if isinstance(v, list) and "items" in s:
        for i, x in enumerate(v): errs += validate(x, s["items"], f"{at}[{i}]")
    return errs

def load():
    m = tomllib.load(open(MAN, "rb"))
    errs = validate(m, json.load(open(SCHEMA)))
    files = [c.get("file") for c in m.get("copies", [])]
    errs += [f"sources.toml: {f} is listed twice" for f in sorted({f for f in files if files.count(f) > 1})]
    for c in m.get("copies", []):
        if c.get("from", "radiance") == "radiance" and c.get("state") != "part" and "base" not in c:
            errs.append(f"sources.toml: {c.get('file')} comes from Radiance but has no base")
    return m, errs

# ------------------------------------------------------------------ writing (one layout, so diffs show only real changes)
HEADER = """#:schema ./sources.schema.json
# What the plugins build against, and every file in this repository that came from another project.
# WRITTEN BY tools/manifest.py: don't edit by hand (run it without arguments for the commands). THIRD_PARTY.md says the same
# for people, with the licences; `tools/manifest.py check` keeps the two, the files and this list in step.
# state: "same" = byte for byte upstream's file at `base`; "modified" = changed here, with a MODIFIED note at its top;
# "part" = a piece split out of a modified copy (`note` names it). from: "radiance" (the default) or "llama.cpp" (by hand).
"""
def q(s): return json.dumps(s, ensure_ascii=False)

def save(m):
    errs = validate(m, json.load(open(SCHEMA)))
    if errs: die("refusing to write an invalid manifest:\n  " + "\n  ".join(errs))
    keys = ["file", "from", "path", "base", "state", "note"]
    m["copies"].sort(key=lambda c: c["file"]); cs = m["copies"]
    w = {k: max((len(q(c[k])) for c in cs if k in c), default=0) for k in keys}
    out = [HEADER, f"schema = {m['schema']}", "", "copies = ["]
    for c in cs:
        parts = [f"{k} = {q(c[k])}" for k in keys if k in c]
        cells = [x + "," + " " * (len(k) + 3 + w[k] - len(x)) for k, x in zip([k for k in keys if k in c], parts)]
        cells[-1] = parts[-1]
        out.append("  { " + " ".join(cells) + " },")
    out += ["]", "", "[radiance]"] + [f"{k:8}= {q(v) if isinstance(v, str) else v}" for k, v in m["radiance"].items()]
    if "llamacpp" in m: out += ["", "[llamacpp]   # the reference the checks compare with; not built or shipped"] + [f"{k} = {q(v)}" for k, v in m["llamacpp"].items()]
    out += ["", "[check]", "# Files that may name other Radiance versions: records of what was measured then.",
            "historical = [" + ", ".join(q(h) for h in m["check"]["historical"]) + "]", ""]
    tmp = MAN + ".tmp"; open(tmp, "w").write("\n".join(out)); os.replace(tmp, MAN)
    m2, errs = load()
    if errs or m2 != m: die("written manifest doesn't read back the same (a bug in tools/manifest.py)")

# ------------------------------------------------------------------ helpers
def git(clone, *a, binary=False):
    r = subprocess.run(["git", "-C", clone, *a], capture_output=True, text=not binary)
    return r.stdout if r.returncode == 0 else None

def upstream_bytes(clone, tag, path):
    b = git(clone, "show", f"{tag}:{path}", binary=True)
    if b is None: die(f"no {path} at {tag} in {clone} (fetch the tag?)")
    return b

def entry(m, f):
    f = os.path.relpath(os.path.abspath(f), HERE) if os.path.exists(f) else f
    for c in m["copies"]:
        if c["file"] == f: return c
    die(f"{f} isn't in sources.toml")

def tracked():
    out = subprocess.run(["git", "-C", HERE, "ls-files"], capture_output=True, text=True).stdout.split()
    return [f for f in out if os.path.isfile(os.path.join(HERE, f))]

COMMENT = {".h": "//", ".hip": "//", ".cpp": "//", ".inc": "//", ".py": "#", ".sh": "#", ".recipe": "#", ".yaml": "#", ".cmake": "#"}
def add_modified_line(c, note):
    p = os.path.join(HERE, c["file"]); text = open(p).read()
    if re.search(r"MODIFIED from", text[:600]): return
    mark = COMMENT.get(os.path.splitext(p)[1])
    if not mark: die(f"{c['file']}: no comment syntax known; add its MODIFIED line by hand")
    line = f"{mark} MODIFIED from Radiance {c['base'][1:]} {c['path']} (Apache-2.0, see LICENSE.radiance). Changes: {note or 'see THIRD_PARTY.md'}.\n"
    if text.startswith("#!"): first, rest = text.split("\n", 1); text = first + "\n" + line + rest
    else: text = line + text
    open(p, "w").write(text)

# ------------------------------------------------------------------ commands
def check(clone):
    m, bad = load()
    if bad: [print(b) for b in bad]; print(f"manifest: schema: {len(bad)} problems"); return 1
    copies = m["copies"]; files = tracked(); listed = {c["file"] for c in copies}
    third = open(os.path.join(HERE, "THIRD_PARTY.md")).read()
    for c in copies:
        f = c["file"]; p = os.path.join(HERE, f); frm = c.get("from", "radiance")
        if not os.path.exists(p): bad.append(f"{f}: listed but missing"); continue
        if os.path.basename(f) not in third: bad.append(f"{f}: not in THIRD_PARTY.md")
        if c["state"] == "modified" and not f.startswith("vendor/"):
            if not re.search(r"MODIFIED|copy of|cut-down copy|Radiance [0-9.]+'s|from Radiance|ggml-common\.h", open(p, errors="replace").read(1200)):
                bad.append(f"{f}: modified, but its first lines don't say where it came from")
        if c["state"] == "part" and c.get("note") not in listed: bad.append(f"{f}: a part, but its note doesn't name a listed copy")
        if clone and frm == "radiance" and c["state"] == "same":
            up = git(clone, "show", f"{c['base']}:{c['path']}", binary=True)
            if up is None: bad.append(f"{f}: no {c['path']} at {c['base']} in {clone}")
            elif up != open(p, "rb").read(): bad.append(f"{f}: marked same, but differs from {c['base']}:{c['path']}")
    for f in files:
        if f in listed or not f.startswith(("plugins/", "vendor/")) or f.endswith(("LICENSE.radiance", ".md")): continue
        if re.search(r"MODIFIED from Radiance|copy of Radiance|Radiance [0-9.]+'s (libr4d|arch|libquant)", open(os.path.join(HERE, f), errors="replace").read(600)):
            bad.append(f"{f}: says it came from Radiance, but isn't in sources.toml (tools/manifest.py import or modified)")
    v, abi, hist = m["radiance"]["version"], m["radiance"]["abi"], tuple(m["check"]["historical"])
    pat = re.compile(r"radiance(?:-sdk)?:(\d+\.\d+\.\d+)|Radiance (\d+\.\d+\.\d+)|rad=(\d+\.\d+\.\d+)|abi=(\d+)")
    record = re.compile(r"[Mm]easured|[Ee]arlier|20\d\d|\(arch/|tested with")
    for f in files:
        if f.startswith(hist) or not f.endswith((".sh", ".py", ".md", ".yaml", "Containerfile", ".overlay", ".txt")): continue
        for n, line in enumerate(open(os.path.join(HERE, f), errors="replace"), 1):
            for x in pat.finditer(line):
                got = x.group(1) or x.group(2) or x.group(3)
                if got and got != v and line[x.end():x.end() + 2] != "'s" and not record.search(line) \
                        and "MODIFIED" not in line and "copied" not in line.lower() and "from Radiance" not in line:
                    bad.append(f"{f}:{n}: names Radiance {got} as current; the manifest says {v}")
                if x.group(4) and int(x.group(4)) != abi: bad.append(f"{f}:{n}: abi {x.group(4)}; the manifest says {abi}")
    for b in bad: print(b)
    print(f"manifest: {len(copies)} copies, {len(bad)} problems" + ("" if clone else " (no --radiance CLONE: `same` copies not compared)"))
    return 1 if bad else 0

def upstream(clone, tag, one=None):
    m, errs = load()
    if errs: die("\n  ".join(["invalid manifest:"] + errs))
    if one:
        c = entry(m, one)
        if c.get("from", "radiance") != "radiance": die(f"{one}: not a Radiance copy")
        if c["state"] == "part": c = entry(m, c["note"])
        sys.stdout.write(git(clone, "diff", c["base"], tag, "--", c["path"]) or ""); return 0
    print(f"{'ours':52} {'base':8} {'added':>7} {'removed':>7}  ours-vs-base")
    status = 0
    for c in sorted(m["copies"], key=lambda c: c["file"]):
        name = c["file"][8:] if c["file"].startswith("plugins/") else c["file"]
        if c.get("from", "radiance") != "radiance": print(f"{name:52} {c['from']:8} {'-':>7} {'-':>7}  check by hand"); continue
        if c["state"] == "part": continue
        if git(clone, "cat-file", "-e", f"{tag}:{c['path']}") is None:
            print(f"{name}: {c['path']} is GONE or moved in {tag}"); status = 1; continue
        ns = ((git(clone, "diff", "--numstat", c["base"], tag, "--", c["path"]) or "").split() + ["0", "0"])[:2]
        same = git(clone, "show", f"{c['base']}:{c['path']}", binary=True) == open(os.path.join(HERE, c["file"]), "rb").read()
        print(f"{name:52} {c['base']:8} {ns[0]:>7} {ns[1]:>7}  {'same' if same else 'edited'}")
    return status

def set_radiance(clone, tag):
    m, errs = load()
    if errs: die("\n  ".join(["invalid manifest:"] + errs))
    commit = (git(clone, "rev-list", "-n", "1", tag) or "").strip()
    if not commit: die(f"no tag {tag} in {clone}")
    hdr = upstream_bytes(clone, tag, "abi/rad_abi.h").decode()
    a = re.search(r"#define RAD_ABI_VERSION (\d+)u?", hdr)
    if not a: die(f"no RAD_ABI_VERSION in {tag}:abi/rad_abi.h")
    v = tag.lstrip("v"); r = m["radiance"]
    r.update(version=v, commit=commit[:7], abi=int(a.group(1)),
             image=re.sub(r":[0-9.]+$", ":" + v, r["image"]), sdk=re.sub(r":[0-9.]+$", ":" + v, r["sdk"]))
    save(m); print(f"radiance {v}, commit {commit[:7]}, ABI {r['abi']}. Now: tools/manifest.py check")

def do_import(clone, tag, path, f):
    m, errs = load()
    if errs: die("\n  ".join(["invalid manifest:"] + errs))
    if any(c["file"] == f for c in m["copies"]): die(f"{f} is already listed (use update)")
    p = os.path.join(HERE, f)
    if os.path.exists(p): die(f"{f} exists; move it away first, so nothing of ours is overwritten")
    os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(upstream_bytes(clone, tag, path))
    m["copies"].append(dict(file=f, path=path, base=tag, state="same")); save(m)
    print(f"{f}: {tag}:{path}, recorded as same. Add it to THIRD_PARTY.md; after changing it, run: tools/manifest.py modified {f}")

def update(clone, tag, fs):
    m, errs = load()
    if errs: die("\n  ".join(["invalid manifest:"] + errs))
    cs = [c for c in m["copies"] if c["state"] == "same" and c.get("from", "radiance") == "radiance"] if fs == ["--same"] else [entry(m, f) for f in fs]
    for c in cs:
        if c["state"] != "same": die(f"{c['file']} is {c['state']}: port by hand (tools/manifest.py upstream CLONE {tag} {c['file']}), then `rebased`")
        p = os.path.join(HERE, c["file"])
        if upstream_bytes(clone, c["base"], c["path"]) != open(p, "rb").read(): die(f"{c['file']} no longer matches its base: was it changed? (`modified`)")
        new = upstream_bytes(clone, tag, c["path"])
        changed = new != open(p, "rb").read()
        if changed: open(p, "wb").write(new)
        c["base"] = tag; print(f"{c['file']}: {'updated' if changed else 'unchanged upstream'}, base {tag}")
    save(m)

def modified(f, note):
    m, _ = load(); c = entry(m, f)
    c["state"] = "modified"
    if c.get("from", "radiance") == "radiance": add_modified_line(c, note)
    save(m); print(f"{c['file']}: modified. Say what changed in THIRD_PARTY.md")

def rebased(f, tag):
    m, _ = load(); c = entry(m, f)
    if c["state"] != "modified": die(f"{f} is {c['state']}, not modified")
    c["base"] = tag
    p = os.path.join(HERE, c["file"]); t = open(p).read()
    t2 = re.sub(r"(MODIFIED from Radiance )[0-9.]+", lambda x: x.group(1) + tag[1:], t, count=1)
    if t2 != t: open(p, "w").write(t2)
    save(m); print(f"{c['file']}: base {tag}")

def part(f, parent):
    m, _ = load(); pc = entry(m, parent)
    if pc["state"] != "modified": die(f"{parent} must be a modified copy")
    if any(c["file"] == f for c in m["copies"]): die(f"{f} is already listed")
    m["copies"].append({"file": f, "path": pc["path"], **({"base": pc["base"]} if "base" in pc else {}), "state": "part", "note": parent})
    save(m)

def remove(f):
    m, _ = load(); c = entry(m, f); m["copies"].remove(c); save(m); print(f"{c['file']}: forgotten (the file stays)")

def get(key):
    m, _ = load(); v = m
    for k in key.split("."): v = v[k]
    print(v)

if __name__ == "__main__":
    a = sys.argv[1:]
    cmds = {("get", 2): lambda: get(a[1]), ("check", 1): lambda: sys.exit(check(None)),
            ("upstream", 3): lambda: sys.exit(upstream(a[1], a[2])), ("upstream", 4): lambda: sys.exit(upstream(a[1], a[2], a[3])),
            ("set-radiance", 3): lambda: set_radiance(a[1], a[2]), ("import", 5): lambda: do_import(*a[1:]),
            ("modified", 2): lambda: modified(a[1], None), ("modified", 3): lambda: modified(a[1], a[2]),
            ("rebased", 3): lambda: rebased(a[1], a[2]), ("part", 3): lambda: part(a[1], a[2]), ("remove", 2): lambda: remove(a[1])}
    if a[:1] == ["check"] and len(a) == 3 and a[1] == "--radiance": sys.exit(check(a[2]))
    if a[:1] == ["update"] and len(a) >= 4: update(a[1], a[2], a[3:]); sys.exit(0)
    f = cmds.get((a[0], len(a))) if a else None
    f() if f else sys.exit(__doc__)
