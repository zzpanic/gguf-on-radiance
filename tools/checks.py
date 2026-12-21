#!/usr/bin/env python3
"""tools/checks.py: runs and records the release checks (checks.toml) against a build, and says whether a build may be packaged.
CPU only, standard library only. tools/package.sh runs `gate` and refuses a build it fails.

  fingerprint BUILD                  the build's fingerprint: sha256 of BUILD/BUILDINFO and BUILD/SHA256SUMS (tools/build.sh)
  adopt BUILD                        write BUILDINFO and SHA256SUMS for a build made before tools/build.sh wrote them
  run NAME BUILD [--pack P --modeldir M [--donor D]]
                                     run a check's command and record its result, passed or failed
  record NAME BUILD --log LOG (--passed | --exit N) [--pack P]
                                     record a check run some other way (a served test, a KL score, tools/pack.sh's round trip)
  status BUILD                       each check's state for this build
  gate BUILD [--notes NOTES.md]      exit 1 unless every required check passed on this build; warn on the others

BUILD is a build directory (build/, or a saved one: BUILD/release, BUILD/cmake, BUILD/stub_home). Each result goes to
BUILD/checks/NAME.json (NAME@PACK for a pack check) with its log, and a line in BUILD/checks/history.jsonl, so a failure stays on
record until the check passes. A result counts only for the fingerprint it was recorded with: rebuild, and every check is due again.

The shape follows radiance-ktq's tools/check_release_ready.py (Apache-2.0, keptn42; read at 3470b1c, docs/KTQ-STUDY.md): a named
list of checks, each with a verdict and a reason, tied to a hash. No code is copied from it. Unlike its release gate, a failed
result is saved too, so packaging can say which check failed."""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKS = os.environ.get("CHECKS_TOML") or os.path.join(HERE, "checks.toml")    # the variable: for tests
KERNELS = re.compile(r"^(lib)?(q4g|g4r)_kernels\.so$")


def die(msg):
    sys.exit(f"checks: {msg}")


def load():
    with open(CHECKS, "rb") as f:
        t = tomllib.load(f)
    checks = t.get("checks", {})
    for name, c in checks.items():
        if c.get("gate") not in ("required", "warn") or c.get("scope") not in ("build", "pack"):
            die(f"checks.toml: [checks.{name}] needs gate = required|warn and scope = build|pack")
    return t.get("release", {}).get("packs", []), checks


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fingerprint(build):
    parts = []
    for n in ("BUILDINFO", "SHA256SUMS"):
        p = os.path.join(build, n)
        if not os.path.isfile(p):
            die(f"{build} has no {n}: tools/build.sh writes it; for an older build, tools/checks.py adopt {build}")
        with open(p, "rb") as f:
            parts.append(f.read())
    return hashlib.sha256(parts[0] + b"\0" + parts[1]).hexdigest()


def sums_ok(build):
    """'' when every file SHA256SUMS lists is there and unchanged, else the reason."""
    with open(os.path.join(build, "SHA256SUMS")) as f:
        for line in f:
            if not line.strip():
                continue
            want, name = line.rstrip("\n").split(None, 1)
            p = os.path.join(build, name.lstrip("*"))
            if not os.path.isfile(p):
                return f"{name} is missing"
            if sha256(p) != want:
                return f"{name} changed since the build"
    return ""


def plugins(build):
    """The .so files a build holds, relative to it: what SHA256SUMS lists."""
    out = []
    for sub in ("release/radiance_home", "cmake/radiance_home", "stub_home"):
        for d, _, fs in os.walk(os.path.join(build, sub)):
            out += [os.path.relpath(os.path.join(d, f), build) for f in fs if f.endswith(".so")]
    return sorted(out)


def kernels(build, sub):
    found = [os.path.join(d, f) for d, _, fs in os.walk(os.path.join(build, sub)) for f in fs if KERNELS.match(f)]
    return found[0] if len(found) == 1 else None


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def key(name, pack):
    return f"{name}@{pack}" if pack else name


def save(build, name, pack, check, how, code, log, passed_by_hand=False):
    """Records one result (passed or not) with its log, and returns it."""
    d = os.path.join(build, "checks")
    os.makedirs(d, exist_ok=True)
    k = key(name, pack)
    kept = os.path.join(d, k + ".log")
    if os.path.abspath(log) != os.path.abspath(kept):
        shutil.copyfile(log, kept)
    with open(kept, errors="replace") as f:
        text = f.read()
    lines = [x for x in text.splitlines() if x.strip()]
    reason = ""
    if code != 0:
        reason = f"exit status {code}"
    elif check.get("passed") and not re.search(check["passed"], text, re.M):
        reason = f"no line of the log matches {check['passed']!r}"
    r = dict(check=name, pack=pack, fingerprint=fingerprint(build), recorded=now(), how=how, exit=code, passed=not reason,
             reason=reason or ("recorded as passed by hand" if passed_by_hand else ""), last_line=lines[-1][-200:] if lines else "",
             log=os.path.basename(kept), log_sha256=sha256(kept))
    with open(os.path.join(d, k + ".json"), "w") as f:
        json.dump(r, f, indent=1)
    with open(os.path.join(d, "history.jsonl"), "a") as f:
        f.write(json.dumps(r) + "\n")
    print(f"{k}: {'passed' if r['passed'] else 'FAILED: ' + r['reason']} (log {kept})")
    return r


def want(packs, checks):
    """[(check name, pack or None)] that a release needs."""
    out = []
    for name, c in checks.items():
        out += [(name, p) for p in packs] if c["scope"] == "pack" else [(name, None)]
    return out


def state(build, name, pack, fp):
    p = os.path.join(build, "checks", key(name, pack) + ".json")
    if not os.path.isfile(p):
        return "missing", "no result recorded for this build"
    with open(p) as f:
        r = json.load(f)
    if r.get("fingerprint") != fp:
        return "stale", f"recorded {r.get('recorded', '?')} for another build"
    if not r.get("passed"):
        return "failed", f"{r.get('reason')} (recorded {r.get('recorded', '?')}, log {r.get('log')})"
    return "passed", r.get("reason") or f"recorded {r.get('recorded', '?')}"


# ---------------------------------------------------------------- commands

def cmd_adopt(a):
    b = a.build
    if os.path.exists(os.path.join(b, "BUILDINFO")):
        die(f"{b}/BUILDINFO exists: this build has its fingerprint already")
    try:
        with open(os.path.join(b, "release", "COMMIT")) as f:
            commit = f.read().split()[0]
        with open(os.path.join(b, "release", "SOURCES")) as f:
            sources = f.read().strip()
    except OSError as e:
        die(f"{b}: no release/COMMIT or release/SOURCES ({e.strerror}), so it can't be adopted")
    try:
        man = tomllib.loads(subprocess.run(["git", "-C", HERE, "show", f"{commit}:sources.toml"], capture_output=True,
                                           text=True, check=True).stdout)
        rad = man["radiance"]
        radiance = f"{rad['version']} {rad['commit']} {rad['abi']}"
    except (subprocess.CalledProcessError, KeyError, tomllib.TOMLDecodeError):
        die(f"can't read sources.toml at {commit}, the commit the build names")
    write_buildinfo(b, sources, commit, radiance, "unknown (adopted: made before tools/build.sh recorded it)",
                    {"release": "-DQ4G_I8", "cmake": ""})
    if not os.path.exists(os.path.join(b, "SHA256SUMS")):
        write_sums(b)
    print(f"{b}: fingerprint {fingerprint(b)}")


def write_buildinfo(b, sources, commit, radiance, sdk, flags):
    lines = ["format: 1", f"sources: {sources}", f"commit: {commit}", f"radiance: {radiance}", f"sdk_image: {sdk}"]
    lines += [f"flags.{k}: {v}" for k, v in sorted(flags.items())]
    with open(os.path.join(b, "BUILDINFO"), "w") as f:
        f.write("\n".join(lines) + "\n")


def write_sums(b):
    files = plugins(b)
    if not files:
        die(f"{b} holds no plugins")
    with open(os.path.join(b, "SHA256SUMS"), "w") as f:
        f.writelines(f"{sha256(os.path.join(b, n))}  {n}\n" for n in files)


def cmd_buildinfo(a):
    """tools/build.sh: BUILDINFO and SHA256SUMS for the build just made."""
    write_buildinfo(a.build, a.sources, a.commit, a.radiance, a.sdk_image, dict(f.split("=", 1) for f in a.flags))
    write_sums(a.build)
    print(f"fingerprint {fingerprint(a.build)}")


def cmd_run(a):
    packs, checks = load()
    c = checks.get(a.name) or die(f"no check {a.name} in checks.toml")
    if "command" not in c:
        die(f"{a.name} has no command: record its result (tools/checks.py record {a.name} BUILD --log LOG ...)")
    pack = pack_name(a, c, packs)
    fingerprint(a.build)
    out = os.path.join(a.build, "checks", key(a.name, pack) + ".d")
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    sub = dict(build=os.path.abspath(a.build), out=os.path.abspath(out),
               so=kernels(a.build, "release/radiance_home") or "", exact_so=kernels(a.build, "cmake/radiance_home") or "")
    if c["scope"] == "pack":
        sub.update(pack=os.path.abspath(a.pack), modeldir=os.path.abspath(a.modeldir or die("--modeldir is needed")),
                   donor=os.path.abspath(a.donor) if a.donor else "--no-mtp")
    for k in ("so", "exact_so"):
        if "{" + k + "}" in c["command"] and not sub[k]:
            die(f"{a.build}: not one q4g_kernels .so under {'release' if k == 'so' else 'cmake'}/radiance_home")
    cmd = c["command"].format(**sub)
    log = os.path.join(out, "log")
    print(f"== {key(a.name, pack)}: {cmd}")
    with open(log, "w") as f:
        p = subprocess.Popen(["bash", "-c", cmd], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
        code = p.wait()
    r = save(a.build, a.name, pack, c, "run", code, log)
    sys.exit(0 if r["passed"] else 1)


def pack_name(a, c, packs):
    if c["scope"] != "pack":
        if a.pack:
            die(f"{a.name} is a build check: no --pack")
        return None
    if not a.pack:
        die(f"{a.name} is a pack check: --pack PACK.rad (or the pack's name)")
    name = os.path.basename(a.pack).removesuffix(".rad")
    if name not in packs:
        die(f"{name} is not one of the release's packs in checks.toml: {', '.join(packs)}")
    return name


def cmd_record(a):
    packs, checks = load()
    c = checks.get(a.name) or die(f"no check {a.name} in checks.toml")
    if a.passed == (a.exit is not None):
        die("give --passed (you saw it pass) or --exit N (its exit status)")
    if not os.path.isfile(a.log):
        die(f"no log at {a.log}: a recorded result keeps its log")
    pack = pack_name(a, c, packs)
    r = save(a.build, a.name, pack, c, "recorded", 0 if a.passed else a.exit, a.log, passed_by_hand=a.passed)
    sys.exit(0 if r["passed"] else 1)


def cmd_status(a):
    packs, checks = load()
    fp = fingerprint(a.build)
    print(f"{a.build}: fingerprint {fp[:16]}")
    for name, pack in want(packs, checks):
        st, why = state(a.build, name, pack, fp)
        print(f"  {st:8s} {checks[name]['gate']:8s} {key(name, pack)}: {why}")


def cmd_gate(a):
    packs, checks = load()
    fp = fingerprint(a.build)
    problems, warnings, rows = [], [], []
    bad = sums_ok(a.build)
    if bad:
        problems.append(f"SHA256SUMS: {bad}")
    for name, pack in want(packs, checks):
        st, why = state(a.build, name, pack, fp)
        g = checks[name]["gate"]
        rows.append(dict(check=name, pack=pack, gate=g, state=st, reason=why))
        if st != "passed":
            (problems if g == "required" else warnings).append(f"{key(name, pack)}: {st}, {why}")
    if a.notes:
        if not os.path.isfile(a.notes):
            problems.append(f"no release notes at {a.notes}")
        else:
            with open(a.notes) as f:
                text = f.read()
            with open(os.path.join(a.build, "BUILDINFO")) as f:
                rad = next((line.split()[1] for line in f if line.startswith("radiance:")), "")
            if rad and rad not in text:
                problems.append(f"{a.notes} doesn't name Radiance {rad}, which the plugins need")
            missing_kl = [r for r in rows if r["check"] == "kl" and r["state"] != "passed"]
            if missing_kl and not re.search(r"\bKL\b", text):
                warnings.append(f"{a.notes} doesn't say that {len(missing_kl)} pack(s) have no KL score")
    os.makedirs(os.path.join(a.build, "checks"), exist_ok=True)
    with open(os.path.join(a.build, "checks", "GATE.json"), "w") as f:
        json.dump(dict(fingerprint=fp, gated=now(), passed=not problems, checks=rows, problems=problems, warnings=warnings),
                  f, indent=1)
    for w in warnings:
        print(f"checks: warning: {w}", file=sys.stderr)
    for p in problems:
        print(f"checks: {p}", file=sys.stderr)
    if problems:
        sys.exit(f"checks: {len(problems)} required check(s) not passed on this build; nothing packaged")
    print(f"checks: every required check passed on build {fp[:16]}" + (f", {len(warnings)} warning(s)" if warnings else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("fingerprint", "adopt", "status", "gate"):
        p = sub.add_parser(n)
        p.add_argument("build")
        if n == "gate":
            p.add_argument("--notes")
    p = sub.add_parser("buildinfo", help="for tools/build.sh")
    p.add_argument("build")
    for k in ("sources", "commit", "radiance", "sdk-image"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--flags", nargs="*", default=[], help="DIR=FLAGS")
    for n in ("run", "record"):
        p = sub.add_parser(n)
        p.add_argument("name")
        p.add_argument("build")
        p.add_argument("--pack")
        if n == "run":
            p.add_argument("--modeldir")
            p.add_argument("--donor")
        else:
            p.add_argument("--log", required=True)
            p.add_argument("--passed", action="store_true")
            p.add_argument("--exit", type=int)
    a = ap.parse_args()
    if a.cmd == "fingerprint":
        print(fingerprint(a.build))
    else:
        globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
