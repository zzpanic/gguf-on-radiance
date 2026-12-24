#!/usr/bin/env python3
"""tests/profile_test.py: tools/profile's ngram_wait.py and row_cost.py on a made-up trace whose answers are known. CPU only, a second;
it must end `all passed`."""
import csv, os, subprocess, sys, tempfile
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/tools/profile/"; bad = 0
def case(name, ok, why=""):
    global bad; bad += not ok; print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": {why}"))
T = tempfile.mkdtemp(); rows, log, t = [], [], 1_000_000
def k(name, us, gap=0):
    global t; t += gap * 1000; rows.append((name, t, t + us * 1000)); t += us * 1000
for reply, wait in ((0, 1000), (1, 0)):                     # the first reply's rows come from the drive, the second's from RAM
    for i in range(41):
        m = 4 if i % 2 else 2
        k("void ngram_ids_kernel<r4dchain>(int)", 10); ids = t
        k("void (anonymous namespace)::hc_write_kernel<r4dchain>(int)", 300)
        log.append(f"g4r: ngram at {ids + 20000} rows {16 * m} cold {8 if wait else 0}+4 ask_ns 50000 read_ns {(wait + 200) * 1000}")
        k("void r4dchain_copy2d16(int)", 5, wait)
        k(f"void hc_up_w_kernel<{m}, false>(int)", 100); k("void gg_i8_kernel<5, r4dchain, 520>(int)", 1000 * m)
        k("void gg_gemv_exact_kernel<10, 1, 2, unsigned short>(int)", 2000); k("void gg_gemv_exact_kernel<10, 1, 2, float>(int)", 800)
    t += 2_000_000_000
with open(T + "/t.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Kernel_Name", "Start_Timestamp", "End_Timestamp"]); w.writerows(rows)
open(T + "/log", "w").write("I something else\n" + "\n".join(log) + "\n")
def run(*a): r = subprocess.run([sys.executable, "-I", *a], capture_output=True, text=True); return r.stdout + r.stderr
o = run(P + "ngram_wait.py", T + "/t.csv", T + "/log"); l = [x.split() for x in o.splitlines() if x.startswith("reply")]
case("two replies, each without its first step", [x[2] for x in l[:2]] == ["40", "40"], o)
case("the wait: 1000 us from the drive, none from RAM", len(l) == 4 and [x[6] for x in l[:2]] == ["1000", "0"] and l[1][8] == "100", o)
case("split into arrival, asking, reading, upload", len(l) == 4 and l[2][2:8] == ["20", "50", "1200", "30", "8.0", "4.0"], o)
case("a log without the lines: says so", "G4R_NGRAM_LOG=1" in run(P + "ngram_wait.py", T + "/t.csv", "/dev/null"))
o = run(P + "row_cost.py", T + "/t.csv"); d = {x[:20].strip(): x[20:].split() for x in o.splitlines()}
case("steps sorted by token rows, experts 2 and 4 ms", d.get("experts") == ["2000", "4000"] and d.get("dense layers") == ["2000", "2000"], o)
case("the n-gram cache simulator on its own case", "self-test passed" in run(P + "ngram_cache_sim.py", "--self-test"))
print("all passed" if not bad else f"{bad} FAILED"); sys.exit(bool(bad))
