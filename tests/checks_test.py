#!/usr/bin/env python3
"""Tests of the release gate (tools/checks.py) on a made-up build directory: it must refuse a missing, failed or stale result,
a changed binary and notes that don't name the Radiance version, and only warn on a missing KL score.

  python3 tests/checks_test.py        CPU, standard library, a second. Prints one line a case and `all passed`, or exits 1."""
import os
import subprocess
import sys
import tempfile
import tomllib
# from sources.toml: a version written here broke these cases at every Radiance move
V = tomllib.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sources.toml"), "rb"))["radiance"]["version"].lstrip("v")

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "checks.py")
TOML = """[release]
packs = ["pack-a", "pack-b"]
[checks.unit]
command = "echo all passed"
passed = "^all passed$"
gate = "required"
scope = "build"
[checks.breaks]
command = "echo nope; exit 3"
gate = "warn"
scope = "build"
[checks.served]
gate = "required"
scope = "build"
[checks.roundtrip]
passed = "^PASS: "
gate = "required"
scope = "pack"
[checks.kl]
gate = "warn"
scope = "pack"
"""


def sh(args, env, check=None):
    r = subprocess.run([sys.executable, "-I", TOOL] + args, env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def fresh(d):
    b = os.path.join(d, "build")
    for sub in ("release/radiance_home/kernels", "cmake/radiance_home/kernels", "stub_home"):
        os.makedirs(os.path.join(b, sub))
    for sub, data in (("release/radiance_home/kernels/libg4r_kernels.so", b"served"),
                      ("cmake/radiance_home/kernels/libg4r_kernels.so", b"exact"), ("stub_home/libstub.so", b"stub")):
        with open(os.path.join(b, sub), "wb") as f:
            f.write(data)
    return b


def main():
    bad = 0
    with tempfile.TemporaryDirectory() as d:
        toml = os.path.join(d, "checks.toml")
        with open(toml, "w") as f:
            f.write(TOML)
        env = dict(os.environ, CHECKS_TOML=toml)
        b = fresh(d)
        log = os.path.join(d, "log")
        notes = os.path.join(d, "notes.md")
        with open(notes, "w") as f:
            f.write(f"Needs Radiance {V}. No KL score for pack-b.\n")
        bi = ["buildinfo", b, "--sources", "s1", "--commit", "c1", "--radiance", f"{V} 45bdf76 52", "--sdk-image", "sha256:x",
              "--flags", "release=-DG4R_I8", "cmake="]

        def case(name, code, want, args):
            nonlocal bad
            got, out = sh(args, env)
            ok = got == code and want in out
            bad += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": exit {got}, wanted {code} and {want!r} in:\n{out}"))

        def record(name, text, extra):
            with open(log, "w") as f:
                f.write(text)
            return sh(["record", name, b, "--log", log] + extra, env)

        case("no fingerprint yet", 1, "has no BUILDINFO", ["gate", b])
        case("tools/build.sh's record", 0, "fingerprint ", bi)
        case("nothing recorded", 1, "unit: missing", ["gate", b, "--notes", notes])
        case("a check run", 0, "unit: passed", ["run", "unit", b])
        case("a failing check is kept", 1, "breaks: FAILED: exit status 3", ["run", "breaks", b])
        record("served", "served the five configs\n", ["--passed"])
        record("roundtrip", "PASS: 1000 source tensors\n", ["--pack", "pack-a", "--exit", "0"])
        case("one pack still missing", 1, "roundtrip@pack-b: missing", ["gate", b, "--notes", notes])
        record("roundtrip", "FAIL: blk.0.x: rebuilt row 3 differs\n", ["--pack", "pack-b", "--exit", "1"])
        case("a failed pack check", 1, "roundtrip@pack-b: failed", ["gate", b, "--notes", notes])
        record("roundtrip", "PASS: 1000 source tensors\n", ["--pack", "pack-b", "--exit", "0"])
        case("complete but KL missing: warns", 0, "kl@pack-a: missing", ["gate", b, "--notes", notes])
        case("a log without its pass line", 1, "no line of the log matches", ["record", "unit", b, "--log", notes, "--exit", "0"])
        sh(["run", "unit", b], env)
        with open(notes, "w") as f:
            f.write("Needs Radiance v2.10.1.\n")
        case("notes name another Radiance", 1, f"doesn't name Radiance {V}", ["gate", b, "--notes", notes])
        with open(notes, "w") as f:
            f.write(f"Needs Radiance {V}.\n")
        case("notes silent on missing KL: warns", 0, "doesn't say that 2 pack(s) have no KL score", ["gate", b, "--notes", notes])
        with open(notes, "w") as f:
            f.write(f"Needs Radiance {V}. KL not measured.\n")
        case("ready to package", 0, "every required check passed", ["gate", b, "--notes", notes])
        with open(os.path.join(b, "stub_home/libstub.so"), "ab") as f:
            f.write(b"!")
        case("a binary changed after the build", 1, "stub_home/libstub.so changed since the build", ["gate", b])
        case("rebuilt: every result is stale", 0, "fingerprint ", bi[:3] + ["s2"] + bi[4:])
        case("stale results refused", 1, "unit: stale", ["gate", b])
        case("pack checks only for the release's packs", 1, "not one of the release's packs",
             ["record", "kl", b, "--pack", "pack-z", "--log", notes, "--passed"])
        case("adopt refuses a build that has a fingerprint", 1, "BUILDINFO exists", ["adopt", b])
    if bad:
        sys.exit(f"{bad} cases failed")
    print("all passed")


if __name__ == "__main__":
    main()
