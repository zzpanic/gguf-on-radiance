#!/usr/bin/env python3
"""tests/profile_test.py: tools/profile's ngram_wait.py, row_cost.py, depth_table.py and sunk_sums.py on a made-up trace and A/B whose answers are known. CPU only, a second;
it must end `all passed`."""
import csv, json, os, subprocess, sys, tempfile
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
o = run(P + "depth_table.py", "--rows", "2:10,3:12", "--draft", "0", "--accept", "0.5,0.5")      # 1.5 / 10 against 1.75 / 12
l = {x.split()[0]: x.split() for x in o.splitlines() if x.split() and x.split()[0].isdigit()}
case("depth table: depth 1 pays, depth 2 ties at 11.67 ms", "best" in " ".join(l.get("1", [])) and l.get("2", [""] * 6)[4] == "11.67", o)
A = T + "/ab"; os.makedirs(A)
open(A + "/arms.txt", "w").write("# control first\nd1 H I G4R_X=1\nd2 H I yaml:num-speculative-tokens=2\nd0 H I yaml:num-speculative-tokens=0\n")
for arm, ms, tok, txt in (("d1", 15.0, 1.8, "a"), ("d2", 18.0, 2.4, "b"), ("d0", 13.0, 1.0, "a")):
    for b in (1, 2):
        open(f"{A}/ctx-{arm}-{b}.txt", "w").write(json.dumps(dict(depth_target=1000, ms_step=ms + b / 100, tok_step=tok, text=[txt])) + "\n")
open(A + "/ctx-w-d1-1.txt", "w").write(json.dumps(dict(depth_target=1000, ms_step=99, tok_step=1, text=["w"])) + "\n")
o = run(P + "depth_table.py", A)
case("depth table from an A/B: a2 = 0.6 / 0.8, warm-up boots left out", "a1 0.800, a2 0.750" in o and "99" not in o.replace(T, ""), o)   # T is a random name: some hold "99"
case("depth table: says which depth's text differs from depth 0", "depth 1: text the same" in o and "depth 2: text DIFFERS" in o, o)
open(T + "/k.dis", "w").write("""<good>:
\tv_permlanex16_b32 v1, v0, -1, -1
\tv_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
\tv_cmpx_eq_u32 0, v2
\tglobal_store_b16 v3, v1, s[0:1]
\ts_or_b32 exec_lo, exec_lo, s4
<bad>:
\tv_add_f32_dpp v1, v1, v1 row_xmask:8 row_mask:0xf bank_mask:0xf
\ts_and_saveexec_b32 s4, vcc_lo
\tv_permlanex16_b32 v5, v1, -1, -1
\tglobal_store_b16 v3, v5, s[0:1]
""")
o = run(P + "sunk_sums.py", T + "/k.dis")
case("sunk sums: the exchange after s_and_saveexec is found, the stored sum after v_cmpx isn't", "bad: 'v_permlanex16" in o and "good" not in o and o.count("after s_and_saveexec") == 1, o)
# The step-cutting tools on a trace whose prompt kernel runs longer than the output layer
# (the longest-median pick used to cut at the prompt kernel), with a rare float exact variant.
rows, t = [], 1_000_000_000
def k2(name, us):
    global t; rows.append((name, t, t + us * 1000)); t += us * 1000 + 1000
for _ in range(30):
    k2("gg_wm_kernel<1, 3, false, unsigned short>", 1500)
for i in range(110):
    if i % 22 == 0:
        k2("gg_gemv_exact_kernel<10, 2, 4, float, r4dchain, 0>", 1000)
    k2("ngram_ids", 10); k2("copy2d16", 10)
    k2("hc_up_w_kernel<2, false, r4dchain, 320, true>", 100)
    k2("gg_i8_lean_kernel<5, r4dchain, 0>", 300)
    k2("gg_gemv_kernel<0, 1, false, unsigned short, r4dchain, 12>", 200)
    k2("gg_gemv_kernel<10, 1, false, float, r4dchain, 12>", 46000 if i == 55 else 900)   # one chained stall, as on IQ3_S
with open(T + "/c.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Kernel_Name", "Start_Timestamp", "End_Timestamp"]); w.writerows(rows)
o = run(P + "trace_steps.py", T + "/c.csv", "20")
case("trace_steps cuts at the float output layer, not the prompt kernel", o.splitlines()[0].startswith("cut at: gg_gemv_kernel<10, 1, false, float"), o)
o = run(P + "trace_excl.py", T + "/c.csv", "20")
case("trace_excl cuts at the float output layer, not the prompt kernel", o.splitlines()[0].startswith("cut at: gg_gemv_kernel<10, 1, false, float"), o)
o = run(P + "step_spread.py", T + "/c.csv")
case("step_spread: 109 steps, slow against fast disjoint", "steps 109" in o and "slowest 54 against fastest 54" in o, o)
o = run(P + "pack_profile.py", f"synth={T}/c.csv")
case("pack_profile: a reply of 110 two-row steps", "Writing, reply 1" in o and "experts" in o, o)
rows, t = [], 1_000_000_000
for _ in range(25):                                            # a short Hy4.1 reply: 25 steps
    k2("gg_i8_kernel<1, r4dchain, 0>", 2000)
    k2("gg_gemv_kernel<3, 1, false, float, r4dchain, 0>", 1000)
with open(T + "/h.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["Kernel_Name", "Start_Timestamp", "End_Timestamp"]); w.writerows(rows)
o = run(P + "hy41_parts.py", T + "/h.csv")
case("hy41_parts reports a 25-step reply instead of printing nothing", "== first time" in o and "experts:" in o, o)
print("all passed" if not bad else f"{bad} FAILED"); sys.exit(bool(bad))
