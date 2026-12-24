#!/usr/bin/env python3
"""tools/inject/ on made-up runs with a known answer (tools/inject/fake_runs.py), and budget.py's commands. CPU, a few seconds.
Run by tools/check.sh."""
import os
import re
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(here, "tools", "inject")
bad = 0


def run(*a):
    return subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=here, env=dict(os.environ, INJ_NBOOT="400"))


def check(ok, what):
    global bad
    print(("ok    " if ok else "FAIL  ") + what)
    bad += not ok


with tempfile.TemporaryDirectory() as d:
    r = run(os.path.join(T, "fake_runs.py"), d, "--texts", "24", "--steps", "100", "--forced")
    check(r.returncode == 0, "fake_runs.py writes a forced run")
    rep = run(os.path.join(T, "analyse.py"), "report", os.path.join(d, "plan.toml"), d)
    out = rep.stdout
    check(rep.returncode == 0, "analyse.py report runs")
    check("| again | yes: cost 0 |" in out, "an arm with the reference's bits reads as cost 0")
    m = re.search(r"\| expert_out \| rel \| 3 of 3 \| ([\d.]+) \| ([\d.]+) \|", out)
    check(bool(m) and abs(float(m.group(2)) - 1.6) < 0.3 and abs(float(m.group(1)) - 0.25) < 0.08,
          f"the dose fit finds A 0.25 and beta 1.6 (got {m.groups() if m else None})")
    m = re.search(r"\| real-0.7 \| 0.7 \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|", out)
    check(bool(m) and 0.6 < float(m.group(1)) < 1.6, "the real-rounding arm agrees with the noise's fit")
    m = re.search(r"\| set-ab \| [\d.]+ \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|", out)
    check(bool(m) and 0.8 < float(m.group(1)) < 1.2, "the set measures about the sum of its parts")
    idn = run(os.path.join(T, "analyse.py"), "identical", os.path.join(d, "w-exact.json"), os.path.join(d, "w-again.json"))
    check(idn.returncode == 0 and idn.stdout.startswith("identical"), "identical: two arms with the same bits")
    idn = run(os.path.join(T, "analyse.py"), "identical", os.path.join(d, "w-exact.json"), os.path.join(d, "w-floor1.json"))
    check(idn.returncode == 1, "identical: a floor arm is told apart")
    with open(os.path.join(d, "serve-rel-0.5-1.log"), "w") as f:
        f.write("g4r inject: rule 1 (site=moe.out,mode=rel,dose=0.005) reached: type=iq2_s N=1280 K=2560, first at 2 rows\n")
    with open(os.path.join(d, "plan2.toml"), "w") as f:
        f.write('reference = "exact"\nfloors = []\n[[arm]]\nname = "rel-0.5"\nrules = 1\n[[arm]]\nname = "rel-1.5"\nrules = 2\n')
    lg = run(os.path.join(T, "analyse.py"), "logs", os.path.join(d, "plan2.toml"), d)
    check(lg.returncode == 1 and "rel-0.5: ok" in lg.stdout and "rel-1.5: rules never reached: [1, 2]" in lg.stdout,
          "logs: a rule that never ran is named")
for c in ("brackets", "predict", "combine", "sensitivity"):
    r = run(os.path.join(T, "budget.py"), c, "--n", "300")
    check(r.returncode == 0 and "|" in r.stdout, f"budget.py {c}")
r = run(os.path.join(T, "budget.py"), "combine")
check(all(abs(float(z)) < 2 for z in re.findall(r"\| [\d.e+-]+, z ([+-][\d.]+) \|", r.stdout.split("\n")[2] + "|")),
      "the additive rule fits the first measured set")
print("inject_tools_test: " + ("all passed" if not bad else f"{bad} FAILED"))
sys.exit(1 if bad else 0)
