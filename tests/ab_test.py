#!/usr/bin/env python3
"""tests/ab_test.py: tools/ab and tools/card.sh without a card. A made-up server checks the prompts, counters, hashes and summary;
tickets check the queue's order. A few seconds, CPU only; it must end `all passed`."""
import http.server, json, os, re, subprocess, sys, tempfile, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); AB = ROOT + "/tools/ab/"; bad = 0
def case(name, ok, why=""):
    global bad; bad += not ok; print(("ok   " if ok else "FAIL ") + name + ("" if ok else f": {why}"))
S = dict(steps=0, secs=0.0, seen=[]); LOCK = threading.Lock()
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, b):
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self.send(("".join(f"radiance:{n}{{r=\"0\"}} {v}\n" for n, v in (("engine_steps_decode_total", S["steps"]),
                   ("engine_step_seconds_decode_total", S["secs"]), ("draft_tokens_total", 0), ("draft_accepted_total", 0)))).encode())
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize": return self.send(json.dumps({"count": len(b["prompt"]) // 3}).encode())
        text = b["messages"][0]["content"]; codes = re.findall(r"access code number \d is ([a-z]+-\d+-[a-z]+)", text)
        with LOCK:
            S["seen"].append(text)
            if b["max_tokens"] == 500: S["steps"] += 250; S["secs"] += 5.0
        m = {"content": "\n".join(codes), "reasoning": "" if codes else "thinking about " + text[:12]}
        self.send(json.dumps({"choices": [{"message": m}], "usage": {"completion_tokens": b["max_tokens"], "prompt_tokens": 9}}).encode())
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
T = tempfile.mkdtemp(); C = T + "/corpus"; os.mkdir(C)
for i in range(12): open(f"{C}/f{i}.md", "w").write(f"file {i} line\n" * 400)
E = dict(os.environ, G4R_URL=f"http://127.0.0.1:{srv.server_port}", G4R_CORPUS=C)
def run(*a, env=E): return subprocess.run([sys.executable, *a], capture_output=True, text=True, env=env)
r = run(AB + "decode.py", "a-1", "1000", "5000"); rows = [json.loads(l) for l in r.stdout.splitlines()]
case("one request: 20 ms a step at both depths", [x["ms_step"] for x in rows] == [20.0, 20.0], r.stdout + r.stderr)
case("the question follows the same document", any(b.startswith(a[:-len("\n\nSay OK.")]) for a, b in zip(S["seen"], S["seen"][1:])))
r2 = run(AB + "decode.py", "a-2", "1000", "5000"); case("same prompts and text again", [json.loads(l)["text"] for l in r2.stdout.splitlines()] == [x["text"] for x in rows])
r = run(AB + "decode.py", "t", "--two", "1000"); x = json.loads(r.stdout or "{}")
case("two requests: both counted, reasoning-only replies hash apart", x.get("steps") == 500 and len(set(x["text"])) == 2, r.stdout + r.stderr)
r = run(AB + "needle.py", "5000", "7", "--restore"); case("needle found, and after a restore", r.returncode == 0 and "restored: " in r.stdout and "False" not in r.stdout, r.stdout + r.stderr)
r = run(AB + "decode.py", "a", "1000", env={k: v for k, v in E.items() if k != "G4R_CORPUS"}); case("no corpus: says so", r.returncode != 0 and "G4R_CORPUS" in r.stderr)
D = T + "/run"; os.mkdir(D); open(D + "/arms.txt", "w").write("off x y\n# c\non x y\n")
for arm, ms in (("off", (20.0, 20.1, 20.05)), ("on", (19.0, 19.1, 19.05))):
    for i, m in enumerate(ms, 1): open(f"{D}/ctx-{arm}-{i}.txt", "w").write(json.dumps(dict(rows[0], tag=arm, ms_step=m)) + "\n")
r = run(AB + "summary.py", D); case("summary: a 1 ms gain counts", "-1.00 ms BEYOND spread" in r.stdout, r.stdout + r.stderr)
# the queue: in a repository of its own, with a stand-in fuser, so the real queue and card aren't touched
G = T + "/g/tools"; os.makedirs(G); open(G + "/card.sh", "w").write(open(ROOT + "/tools/card.sh").read()); os.chmod(G + "/card.sh", 0o755)
os.mkdir(T + "/bin"); open(T + "/bin/fuser", "w").write(f"#!/bin/sh\n[ -e {T}/held ] && echo ' 123'\n"); os.chmod(T + "/bin/fuser", 0o755)
# Without git's own variables: in a commit hook they name the real repository, and this test once committed to it (22 Dec).
Q = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}; Q.update(PATH=T + "/bin:" + os.environ["PATH"], G4R_CARD_POLL="0.1"); Q.pop("G4R_CARD_HELD", None)
g = ["git", "-C", T + "/g", "-c", "user.name=t", "-c", "user.email=t@t"]
subprocess.run(["git", "init", "-q", T + "/g"], env=Q, check=True)
at = subprocess.run(g + ["rev-parse", "--absolute-git-dir"], env=Q, capture_output=True, text=True).stdout.strip()
if at != os.path.realpath(T) + "/g/.git": sys.exit(f"FAIL the test's repository isn't its own: {at}")
subprocess.run(g + ["commit", "-q", "--allow-empty", "-m", "x"], env=Q)
open(T + "/held", "w").close(); ps = []
for i in range(3):
    ps.append(subprocess.Popen([G + "/card.sh", "-n", f"j{i}", "sh", "-c", f"echo {i} >> {T}/order; exit {i}"], env=Q, stderr=subprocess.DEVNULL)); time.sleep(0.3)
case("a busy card: every job waits", not os.path.exists(T + "/order"))
os.kill(ps[1].pid, 15); os.remove(T + "/held"); rc = [p.wait(20) for p in ps]
case("in order, a stopped job skipped, exit codes kept", open(T + "/order").read().split() == ["0", "2"] and (rc[0], rc[2]) == (0, 2), str(rc))
r = subprocess.run([G + "/card.sh", "-n", "outer", G + "/card.sh", "echo", "inner"], env=Q, capture_output=True, text=True, timeout=20)
case("a job inside a job runs at once", r.stdout == "inner\n", r.stderr)
r2 = subprocess.run([G + "/card.sh", "pwd"], env=Q, cwd=C, capture_output=True, text=True, timeout=20)
case("a job runs in the folder it was started from", r2.stdout.strip() == os.path.realpath(C), r2.stdout + r2.stderr)
r = subprocess.run([G + "/card.sh", "status"], env=Q, capture_output=True, text=True); case("status: free, with the last jobs", "the card is free" in r.stdout and "j2" in r.stdout, r.stdout)
print("all passed" if not bad else f"{bad} failed"); sys.exit(bool(bad))
