#!/usr/bin/env python3
"""tools/wstream.py against a made-up repository on this machine: a small HTTP server that answers byte ranges (and can redirect,
drop connections and send wrong bytes), small GGUFs, and 1 MiB chunks so a few MB cover many of them.

  python3 tests/wstream_test.py            everything this machine can run; the FUSE parts need /dev/fuse and root or fusermount3

Checked: pinned small files, the mount read whole, through gguflib's mmap and through ggufimport's own reader (gguf_src.h, compiled
here), a window smaller than the file, dropped connections, a server whose bytes change, the in-order check and the manifests it
leaves, a manifest checking chunks as they arrive, and `build` keeping or refusing a pack."""
import concurrent.futures
import hashlib
import http.server
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(HERE, "tools")
sys.path.insert(0, TOOLS)
import gguflib  # noqa: E402

CHUNK = 1 << 20
REPO, REV = "maker/model-GGUF", "0123456789abcdef0123456789abcdef01234567"
FAILS = []


def check(cond, what):
    print(("ok    " if cond else "FAIL  ") + what, flush=True)
    if not cond:
        FAILS.append(what)


# ---------------------------------------------------------------- a made-up repository

class Repo(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, root):
        super().__init__(("127.0.0.1", 0), Handler)
        self.root, self.served, self.requests = root, 0, 0
        self.drop_every = 0          # drop the connection after 300 KB in every Nth answer
        self.corrupt = {}            # file -> set of byte offsets: the bytes there go out flipped
        self.redirect = True
        self.lock = threading.Lock()

    @property
    def base(self):
        return f"http://127.0.0.1:{self.server_address[1]}"


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        srv = self.server
        prefix = f"/{REPO}/resolve/{REV}/"
        if self.path.startswith(prefix) and srv.redirect:       # as huggingface.co does: to another place, the Range kept
            self.send_response(302)
            self.send_header("Location", "/cdn/" + self.path[len(prefix):])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        rel = self.path[len("/cdn/"):] if self.path.startswith("/cdn/") else self.path[len(prefix):] if self.path.startswith(prefix) else None
        path = os.path.join(srv.root, rel) if rel else None
        if not path or not os.path.isfile(path):
            self.send_error(404)
            return
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        with srv.lock:
            srv.requests += 1
            n_req = srv.requests
        if rng:
            a, b = rng.split("=")[1].split("-")
            a, b = int(a), min(int(b), size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        else:
            a, b = 0, size - 1
            self.send_response(200)
        self.send_header("Content-Length", str(b - a + 1))
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(a)
            data = bytearray(f.read(b - a + 1))
        for off in srv.corrupt.get(rel, ()):
            if a <= off <= b:
                data[off - a] ^= 0xFF
        if srv.drop_every and n_req % srv.drop_every == 0 and len(data) > 300_000:
            self.wfile.write(data[:300_000])
            self.wfile.flush()
            self.connection.shutdown(2)
            return
        self.wfile.write(data)
        with srv.lock:
            srv.served += len(data)


def make_gguf(path, rng, rows, experts=8, q=96):
    kv = [gguflib.kv_record("general.architecture", gguflib.STRING, "made_up"),
          gguflib.kv_record("made_up.vocab", gguflib.ARRAY, [f"tok{i}" for i in range(2000)], gguflib.STRING)]
    tensors = []
    for i in range(rows):
        tensors.append((f"blk.{i}.ffn_down_exps.weight", [256, 2048, experts], 16, rng.randbytes(2048 * experts * 66)))     # iq2_xxs
        tensors.append((f"blk.{i}.attn_norm.weight", [4096], 0, rng.randbytes(4096 * 4)))                 # f32
        tensors.append((f"blk.{i}.attn_q.weight", [1024, q], 8, rng.randbytes(q * 32 * 34)))            # q8_0
    gguflib.write(path, kv, tensors)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_oid(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def pins(path, files, small, cmd):
    lines = [f'[repos.m]\nurl = "https://huggingface.co/{REPO}"\nrevision = "{REV}"\n']
    for name, (rel, size, sha, oid) in files.items():
        lines.append(f'[files.{name}]\nrepo = "m"\npath = "{rel}"\nsize = {size}\n' + (f'sha256 = "{sha}"\n' if sha else f'git_oid = "{oid}"\n'))
    lines.append('[packs.t]\nout = "unused.rad"\ncommand = ' + json.dumps(cmd) + '\n[packs.t.stream]\ngguf = "big"\nother = "big2"\n'
                 '[packs.t.small]\nhf = ' + json.dumps(small) + "\n"
                 '[packs.t.prepare.donor]\npath = "' + os.path.join(os.path.dirname(path), "not", "there", "yet", "donor.bin") + '"\ncommand = '
                 + json.dumps([sys.executable, "-c", "import sys; open(sys.argv[1], 'w').write('d')", "{donor}"]) + "\n")
    with open(path, "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------- the runs

def wstream(tmp, *args, env=None, check_rc=None):
    e = dict(os.environ, WSTREAM_CHUNK=str(CHUNK), **(env or {}))
    p = subprocess.run([sys.executable, "-I", os.path.join(TOOLS, "wstream.py"), *args], capture_output=True, text=True, env=e, cwd=tmp)
    return p


def reader_script(tmp):
    """A stand-in for a pack script: reads both streamed files the ways the real ones do, writes a 'pack' of their digests."""
    p = os.path.join(tmp, "fake_pack.py")
    with open(p, "w") as f:
        f.write(f'''import hashlib, mmap, os, random, sys
sys.path.insert(0, {TOOLS!r})
import gguflib
gguf, other, hf, out, mnt, donor = sys.argv[1:7]
assert sorted(os.listdir(mnt)) == sorted([os.path.basename(gguf), os.path.basename(other)]), os.listdir(mnt)
assert open(donor).read() == "d"
g = gguflib.GGUF(gguf)
h = hashlib.sha256()
names = list(g.tensors)
random.Random(5).shuffle(names)                     # out of order, as a converter may read
for n in names:
    h.update(n.encode() + bytes(g.data(n)))
assert open(os.path.join(hf, "config.json")).read().startswith("{{")
with open(other, "rb") as f:
    o = hashlib.sha256(f.read()).hexdigest()
open(out, "w").write(h.hexdigest() + " " + o)
''')
    return p


WINDOW_TEST = r"""
import os, sys, threading, time
sys.path.insert(0, sys.argv[1])
import wstream as w
def fake(url, start, length, size, sink, timeout=60, stop=None): sink(bytes([start // w.CHUNK % 251]) * length)
w.get_range = fake
N = 400
c = w.Cache(sys.argv[2], 64 * w.CHUNK, 3)
s = w.Store(c, "f", "u", N * w.CHUNK, "0" * 64, None); c.add(s)
chk = w.InOrder(c, s, 16); chk.start()
for i in range(100, 400, 4): c.read(s, i * w.CHUNK, 10)          # every layer looked at once, as the converter's first pass does
for k in range(600):                                             # then one layer's three tensors, a slice of each in turn
    for t in (10, 22, 35): c.read(s, (t + k // 200) * w.CHUNK + k, 10)
    time.sleep(0.0005)
print(s.fetched // w.CHUNK)
c.shutdown()
"""


def window_test(tmp):
    """The reads of a conversion: a look at every layer, then one layer's tensors by turns. The pieces in use have to stay."""
    d = os.path.join(tmp, "window")
    p = subprocess.run([sys.executable, "-c", WINDOW_TEST, os.path.join(HERE, "tools"), d], env=dict(os.environ, WSTREAM_CHUNK="4096"),
                       capture_output=True, text=True, timeout=100)
    n = int(p.stdout.split()[-1]) if p.returncode == 0 and p.stdout.split() else -1
    check(0 < n < 700, f"window: pieces in use stay when old ones fill it ({n} fetched, 400 in the file)" + p.stderr[-600:])


STAGES = r"""import hashlib, os, sys
sys.path.insert(0, sys.argv[1])
import gguflib
step, gguf, other, out = sys.argv[2:6]
g = gguflib.GGUF(gguf)
small = [n for n, t in g.tensors.items() if t.type in gguflib.FLOAT_TYPES]
big = [n for n in g.tensors if n not in small]
values = hashlib.sha256(b"".join(bytes(g.data(n)) for n in small)).hexdigest()     # scattered through the file
if step == "pack":
    h = hashlib.sha256()
    for n in [n for n in big if "exps" in n] + [n for n in big if "exps" not in n]:     # rad-convert's two passes: the experts, then the rest
        h.update(bytes(g.data(n)))
    open(out, "w").write(values + " " + h.hexdigest() + " " + hashlib.sha256(open(other, "rb").read()).hexdigest())
else:                                  # the check after it: the small tensors again, the others by their published checksums
    sums = dict(reversed(l.split()) for l in open(os.environ["SUMS"]))
    want = dict(l.split() for l in open(sys.argv[6]))
    sys.exit(0 if open(out).read().split()[0] == values and all(sums[n] == want[n] for n in big) and os.environ["MODEL"] == "t" else 7)
"""


def once_tests(tmp, srv, files_dir, src, src2, sha):
    """A build as the real ones go: every small tensor, then the experts, then the other matrices, all through the file each time, then a
    check that reads the small tensors again. Each byte is to be downloaded once: before 30 December a Flash-Next pack fetched its files three times over."""
    if not (os.path.exists("/dev/fuse") and (os.geteuid() == 0 or shutil.which("fusermount3"))):
        return
    d = os.path.join(tmp, "once")
    os.makedirs(d)
    prog, want = os.path.join(d, "stages.py"), os.path.join(d, "want")
    with open(prog, "w") as f:
        f.write(STAGES)
    g = gguflib.GGUF(src)
    with open(want, "w") as f:
        f.writelines(f"{n} {hashlib.sha256(bytes(g.data(n))).hexdigest()}\n" for n in g.tensors)
    step = [sys.executable, "-I", prog, TOOLS]
    with open(os.path.join(tmp, "streams.toml")) as f:
        toml = f.read()
    toml += f'\n[files.big3]\nrepo = "m"\npath = "{os.path.relpath(src, files_dir)}"\nsize = {os.path.getsize(src)}\nsha256 = "{sha}"\n'
    at, end = toml.index("[packs.t]"), toml.index("[files.big3]")
    pins2 = os.path.join(d, "streams.toml")

    def write_pins(check_cmd):
        with open(pins2, "w") as f:
            f.write(toml[:at] + toml[end:] + '[packs.t]\nout = "unused.rad"\ncommand = ' + json.dumps([*step, "pack", "{gguf}", "{other}", "{out}"])
                    + ("\nverify = " + json.dumps(check_cmd) + '\nverify_env = { SUMS = "{sums}", MODEL = "t" }\n' if check_cmd else "\n")
                    + '[packs.t.stream]\ngguf = "big3"\nother = "big2"\n')
    write_pins([*step, "check", "{gguf}", "{other}", "{out}", want])
    size = os.path.getsize(src) + os.path.getsize(src2)

    def build(name, *more):
        srv.served = 0
        out = os.path.join(d, name + ".rad")
        p = wstream(tmp, "build", "t", "--out", out, "--cache", os.path.join(d, name), "--window", "0.02", "--jobs", "4", "--base-url", srv.base,
                    "--pins", pins2, *more)
        for line in p.stdout.splitlines():
            if " downloaded for " in line:
                print("      " + line.strip())
        return p, out, srv.served / size
    p, out, times = build("plain")
    check(p.returncode == 0 and os.path.exists(out), "once: built and checked, no manifest" + ("" if not p.returncode else p.stdout[-1500:] + p.stderr[-1500:]))
    check(times < 1.03, f"once: each byte is downloaded once ({times:.2f} times the files, a window of half of them)")
    man = ["--manifests", os.path.join(d, "plain", "manifests")]
    p, out, times = build("manifest", *man)
    check(p.returncode == 0 and os.path.exists(out) and times < 1.03, f"once: the same with a manifest ({times:.2f} times)")

    write_pins(None)
    for name, more in (("no-check", []), ("no-check-manifest", man)):
        p, out2, times = build(name, *more)
        check(p.returncode == 0 and os.path.exists(out2) and open(out2).read() == open(out).read() and times < 1.03,
              f"once: a pack without a check of its own lets its small tensors go, and is the same ({name}, {times:.2f} times)")
    write_pins([*step, "check", "{gguf}", "{other}", "{out}", want])

    norm = g.tensors["blk.3.attn_norm.weight"].offset
    rel = os.path.relpath(src, files_dir)
    for name, more in (("bad", []), ("bad-manifest", man)):
        srv.corrupt = {rel: {norm + 9}}
        p, out, _ = build(name, *more)
        srv.corrupt = {}
        check(p.returncode != 0 and not os.path.exists(out) and (more or os.path.exists(out + ".unverified")),
              f"once: a wrong byte in a small tensor, read before the rest of its chunk, refuses the pack ({name})")
    write_pins([sys.executable, "-c", "import sys; sys.exit(3)"])
    p, out, _ = build("refused")
    check(p.returncode == 1 and os.path.exists(out + ".unverified") and "own check failed (exit 3)" in p.stderr, "once: a pack that fails its own check is refused")


ORDER_TEST = r"""
import concurrent.futures, itertools, sys, threading, time
sys.path.insert(0, sys.argv[1])
import wstream as w
w.AROUND = 1                              # a block is 1 MiB at the real size, more than the kernel reads around
B, manifest, hy41 = w.BLOCK, sys.argv[3] == "manifest", sys.argv[5] == "Hy4.1-flash"
fetched = [0]
def fake(url, start, length, size, sink, timeout=60, stop=None):
    time.sleep(0.006 + 0.024 * length / w.CHUNK)            # Hugging Face: over a second to begin, then about 6 MB/s: 7 s a chunk, here 30 ms
    sink(bytes(length))
w.get_range = fake
c = w.Cache(sys.argv[2], int(sys.argv[4]) * w.CHUNK, 8)
zero = w.hashlib.sha256(bytes(w.CHUNK)).hexdigest()
def store(name, blocks):
    n = (blocks + 31) // 32
    last = w.hashlib.sha256(bytes((blocks - (n - 1) * 32) * B)).hexdigest()
    s = w.Store(c, name, "u", blocks * B, name * 64, {"chunks": [zero] * (n - 1) + [last]} if manifest else None)
    c.add(s)
    return s
# in MiB. Flash-Next Coder's first shard: 800 of tables, then 48 layers of small tensors, matrices and the experts' three tensors; and the
# second: the n-gram table. Hy4.1-flash IQ2_S: 41 layers, its lookup table (a sixth of it: it only has to go by), and the draft and the images, all small
first, count, n_small, n_other, n_experts, n_table, n_draft = (0, 41, 80, 68, (390, 397, 397), 20000, 2620) if hy41 else (800, 48, 31, 34, (204, 148, 148), 27466, 0)
at, small, other, layers = first, [], [(0, first)], []
for _ in range(count):
    small.append((at, at + n_small)); at += n_small
    other.append((at, at + n_other)); at += n_other
    t = []
    for n in n_experts:
        t.append((at, at + n)); at += n
    layers.append(t)
one, two = store("1", at), store("2", n_table)
three = store("3", n_draft) if hy41 else None
c.again, room = not hy41, c.window // 2 // B                # Hy4.1-flash has no check that reads the small tensors again
for s, ranges in ((one, small), (three, [(0, n_draft)])):
    for b in [b for lo, hi in ranges for b in range(lo, hi)][:room]: s.keep[b] = 1; room -= 1
with c.lock:
    for i in range(one.n): c._queue(2, one, i, whole=False)
checks = [] if manifest else [w.InOrder(c, s, 32) for s in c.stores]
for k in checks: k.start()
def read(s, lo, hi):
    for b in range(lo, hi, 8): c.read(s, b * B, (min(hi, b + 8) - b) * B)
for lo, hi in small: read(one, lo, hi)                      # the skeleton
if hy41: read(three, 0, n_draft)
def experts(k, part):                                       # rad-convert's first pass: four threads, an expert's three matrices each
    for lo, hi in layers[k]:
        n = hi - lo
        read(one, lo + n * part // 32, lo + n * (part + 1) // 32)
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(lambda x: experts(*x), itertools.product(range(count), range(32))))
read(two, 0, two.nb)                                        # its second: the table, then the other matrices
for lo, hi in other: read(one, lo, hi)
for k in checks: k.finishing.set()
with c.lock: c.cv.notify_all()
for k in checks: k.join()
c.prove()
if not hy41:
    for lo, hi in small: read(one, lo, hi)                  # the round trip's plan
size = sum(s.size for s in c.stores)
print(sum(s.refetched for s in c.stores) // B, round(time.time() - t0, 1), c.failure, round(size / w.CHUNK / 8 * 0.03, 1), round(sum(s.fetched for s in c.stores) / size, 3))
c.shutdown()
"""


def order_test(tmp):
    """The order and the size of real builds, with chunks of 4 KiB: what is fetched twice, and whether the downloads are kept busy."""
    def run(shape, kind, window):
        d = os.path.join(tmp, "order-" + shape[:2] + kind[:2])
        return subprocess.run([sys.executable, "-c", ORDER_TEST, os.path.join(HERE, "tools"), d, kind, str(window), shape],
                              env=dict(os.environ, WSTREAM_CHUNK="4096"), capture_output=True, text=True, timeout=100)
    # Flash-Next at two thirds of the usual window, where a busy machine alone costs up to 0.2 GiB; Hy4.1-flash at the usual one, where v0.1.9 fetched
    # 0.6 GiB twice. Two at a time: with more, the four cores' own delays are measured
    cases = [(shape, kind, window, most) for kind in ("manifest", "no manifest") for shape, window, most in (("Flash-Next", 170, 1024), ("Hy4.1-flash", 256, 256))]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        for (shape, kind, _, most), p in zip(cases, pool.map(lambda x: run(*x[:3]), cases)):
            out = p.stdout.split()
            again, times = (int(out[0]), float(out[4])) if p.returncode == 0 and out else (-1, 99.0)
            check(0 <= again <= most and times < 1.02, f"order: a {shape} build from Hugging Face, {kind}: {again} MiB fetched twice, {times:.2f} times the files" + p.stderr[-600:])
            if out:
                print(f"      {out[1]} s, {out[3]} at the least")


def mount_tests(tmp, srv, files_dir, src, src2):
    fuse_ok = os.path.exists("/dev/fuse") and (os.geteuid() == 0 or shutil.which("fusermount3"))
    if not fuse_ok:
        print("skip  the FUSE parts: no /dev/fuse, or neither root nor fusermount3")
        return
    want_pack = None

    def expected():
        g = gguflib.GGUF(src)
        h = hashlib.sha256()
        names = list(g.tensors)
        random.Random(5).shuffle(names)
        for n in names:
            h.update(n.encode() + bytes(g.data(n)))
        return h.hexdigest() + " " + sha256(src2)
    want_pack = expected()
    base = ["--base-url", srv.base, "--pins", os.path.join(tmp, "streams.toml")]

    # 1. build, no manifest: the in-order check and a manifest left behind
    out = os.path.join(tmp, "a.rad")
    cache = os.path.join(tmp, "cache1")
    p = wstream(tmp, "build", "t", "--out", out, "--cache", cache, "--window", "0.012", "--jobs", "3", *base)
    check(p.returncode == 0 and open(out).read() == want_pack, "build: the pack script reads the streamed files right (no manifest, a window under half the file)")
    if p.returncode:
        print(p.stdout[-3000:], p.stderr[-3000:])
    check(os.path.exists(os.path.join(tmp, "not", "there", "yet", "donor.bin")),
          "build: the folder of a file made first is made too (v0.1.9 failed in a fresh clone: no build/stream)")
    check("whole file matches its pinned sha256" in p.stdout, "build: the in-order check proves the whole file")
    man = os.path.join(cache, "manifests", sha256(src) + ".json")
    m = json.load(open(man)) if os.path.exists(man) else {}
    g = gguflib.GGUF(src)
    want_t = {n: hashlib.sha256(bytes(g.data(n))).hexdigest() for n in g.tensors}
    check(m.get("tensors") == want_t and len(m.get("chunks", [])) == (os.path.getsize(src) + CHUNK - 1) // CHUNK,
          "build: the manifest left has every chunk and every tensor's sha256")
    used = sum(os.stat(os.path.join(cache, f)).st_blocks * 512 for f in os.listdir(cache) if f.endswith(".data"))
    check(used <= 0.012 * 2**30 + 4 * CHUNK, f"build: the cache stayed within its window ({used / 2**20:.1f} MiB on the disk)")

    for line in p.stdout.splitlines():
        if "downloaded for" in line:
            print("      " + line.strip())

    # 1b. the same through fusermount3, as an ordinary user mounts it
    if shutil.which("fusermount3"):
        out = os.path.join(tmp, "a2.rad")
        p = wstream(tmp, "build", "t", "--out", out, "--cache", os.path.join(tmp, "cache1b"), "--window", "0.012", "--jobs", "4", *base,
                    env={"WSTREAM_FUSERMOUNT": "1"})
        check(p.returncode == 0 and open(out).read() == want_pack, "build: mounted by fusermount3")
        if p.returncode:
            print(p.stdout[-2000:], p.stderr[-2000:])

    # 2. the same with a manifest: chunks checked on arrival, no in-order pass
    out = os.path.join(tmp, "b.rad")
    p = wstream(tmp, "build", "t", "--out", out, "--cache", os.path.join(tmp, "cache2"), "--manifests", os.path.join(cache, "manifests"),
                "--window", "0.012", "--jobs", "4", *base)
    check(p.returncode == 0 and open(out).read() == want_pack and "checked against its manifest" in p.stdout,
          "build with a manifest: chunks checked as they arrive")

    # 3. dropped connections: every third answer stops after 300 KB
    srv.drop_every = 3
    out = os.path.join(tmp, "c.rad")
    p = wstream(tmp, "build", "t", "--out", out, "--cache", os.path.join(tmp, "cache3"), "--window", "0.012", "--jobs", "4", *base,
                env={"WSTREAM_RETRY_WAIT": "0"})
    srv.drop_every = 0
    check(p.returncode == 0 and open(out).read() == want_pack, "dropped connections go on from the byte reached")

    # 4. wrong bytes, no manifest: the pack is refused, renamed .unverified
    rel = os.path.relpath(src, files_dir)
    srv.corrupt = {rel: {os.path.getsize(src) - 5000}}
    out = os.path.join(tmp, "d.rad")
    p = wstream(tmp, "build", "t", "--out", out, "--cache", os.path.join(tmp, "cache4"), "--window", "0.012", "--jobs", "4", *base)
    check(p.returncode == 1 and not os.path.exists(out) and os.path.exists(out + ".unverified") and "the pin says" in p.stdout,
          "wrong bytes and no manifest: the whole file's sha256 refuses the pack")

    # 5. wrong bytes once, with a manifest: refetched until right
    wrong = CHUNK * 3 - 40000                 # inside a large tensor, away from what is fetched by itself
    srv.corrupt = {rel: {wrong}}
    hits = [0]
    orig = Handler.do_GET

    def once(self):
        r = self.headers.get("Range", "bytes=0-0")[6:].split("-")
        if "/cdn/" in self.path and "IQ9" in self.path and int(r[0]) <= wrong <= int(r[1]):
            hits[0] += 1
            if hits[0] > 1:
                self.server.corrupt = {}
        orig(self)
    Handler.do_GET = once
    out = os.path.join(tmp, "e.rad")
    p = wstream(tmp, "build", "t", "--out", out, "--cache", os.path.join(tmp, "cache5"), "--manifests", os.path.join(cache, "manifests"),
                "--window", "0.012", "--jobs", "4", *base)
    Handler.do_GET = orig
    srv.corrupt = {}
    check(p.returncode == 0 and open(out).read() == want_pack and hits[0] >= 2, "a chunk that arrives wrong is fetched again, checked by its manifest")
    if p.returncode or hits[0] < 2:
        print(hits, p.stdout[-2000:], p.stderr[-2000:])

    # 6. mount by hand: read through ggufimport's own reader (C++, mmap) and with plain reads, random places
    mnt = os.path.join(tmp, "mnt")
    proc = subprocess.Popen([sys.executable, "-I", os.path.join(TOOLS, "wstream.py"), "mount", "t", mnt, "--cache", os.path.join(tmp, "cache6"),
                             "--window", "0.012", "--jobs", "4", *base], env=dict(os.environ, WSTREAM_CHUNK=str(CHUNK)), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for _ in range(100):
        if os.path.exists(os.path.join(mnt, os.path.basename(src))):
            break
        time.sleep(0.1)
    on = os.path.join(mnt, os.path.basename(src))
    ok = os.path.exists(on) and os.path.getsize(on) == os.path.getsize(src) and sorted(os.listdir(mnt)) == sorted(
        [os.path.basename(src), os.path.basename(src2)])
    check(ok, "mount: the folder lists both files at their full sizes")
    if ok:
        r = random.Random(3)
        good = True
        with open(src, "rb") as a, open(on, "rb") as b:
            for _ in range(200):
                off, n = r.randrange(os.path.getsize(src)), r.randrange(1, 3 * CHUNK)
                a.seek(off); b.seek(off)
                good &= a.read(n) == b.read(n)
        check(good, "mount: 200 reads at random places give the file's bytes")
        drv = os.path.join(tmp, "src_reader")
        cc = subprocess.run(["g++", "-std=c++20", "-O1", "-I", os.path.join(HERE, "plugins", "ggufimport"), "-x", "c++", "-", "-o", drv],
                            input=SRC_READER, text=True, capture_output=True)
        if cc.returncode:
            print("skip  ggufimport's reader: it doesn't compile here:", cc.stderr[-500:])
        else:
            names = list(gguflib.GGUF(src).tensors)
            a = subprocess.run([drv, src, *names], capture_output=True, text=True)
            b = subprocess.run([drv, on, *names], capture_output=True, text=True)
            check(a.returncode == 0 and a.stdout == b.stdout and len(a.stdout.splitlines()) == len(names),
                  "mount: ggufimport's own reader (mmap, gguf_src.h) sees the same tensors")
        p = subprocess.run(["sh", "-c", f"echo x > {on}"], capture_output=True)
        check(p.returncode != 0, "mount: the files can't be written")
    subprocess.run(["fusermount3", "-u", mnt] if shutil.which("fusermount3") else ["umount", mnt], capture_output=True)
    try:
        o, e = proc.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        o, e = proc.communicate()
    check(proc.returncode == 0 and "whole file matches" in o, "mount: unmounted, it completes the in-order check")
    if proc.returncode:
        print(o[-2000:], e[-2000:])


SRC_READER = r'''
#include "gguf_src.h"
#include <cstdio>
int main(int argc, char** argv) {
    try {
        ggufimp::Source s(argv[1]);
        for (int i = 2; i < argc; ++i) {
            const ggufimp::Tensor* t = s.find(argv[i]);
            if (!t || !t->data) { std::printf("%s missing\n", argv[i]); return 1; }
            const ggufimp::TypeInfo* ti = ggufimp::type_info(t->type);
            const uint64_t n = (uint64_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]) / ti->block * ti->bytes;
            uint64_t h = 1469598103934665603ull;
            for (uint64_t k = 0; k < n; ++k) h = (h ^ t->data[k]) * 1099511628211ull;
            std::printf("%s %llu %016llx\n", argv[i], (unsigned long long)n, (unsigned long long)h);
        }
    } catch (const std::exception& e) { std::printf("%s\n", e.what()); return 1; }
}
'''


def main():
    tmp = tempfile.mkdtemp(prefix="wstream-")
    try:
        files_dir = os.path.join(tmp, "files")
        os.makedirs(os.path.join(files_dir, "BUILD"))
        rng = random.Random(1)
        src = os.path.join(files_dir, "BUILD", "model-IQ9.gguf")
        make_gguf(src, rng, 24)                    # about 28 MB: 27 chunks, more than the window
        src2 = os.path.join(files_dir, "other.bin")
        with open(src2, "wb") as f:
            f.write(rng.randbytes(3 * CHUNK + 1234))  # not a GGUF: the whole file is still checked
        cfg = b'{"made_up": true}\n'
        with open(os.path.join(files_dir, "config.json"), "wb") as f:
            f.write(cfg)
        files = {"big": (os.path.relpath(src, files_dir), os.path.getsize(src), sha256(src), None),
                 "big2": ("other.bin", os.path.getsize(src2), sha256(src2), None),
                 "cfg": ("config.json", len(cfg), None, git_oid(cfg))}
        cmd = [sys.executable, "-I", reader_script(tmp), "{gguf}", "{other}", "{hf}", "{out}", "{mnt}", "{donor}"]
        pins(os.path.join(tmp, "streams.toml"), files, ["cfg"], cmd)
        srv = Repo(files_dir)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = ["--base-url", srv.base, "--pins", os.path.join(tmp, "streams.toml")]

        p = wstream(tmp, "fetch", "t", os.path.join(tmp, "hf"), *base)
        check(p.returncode == 0 and open(os.path.join(tmp, "hf", "config.json"), "rb").read() == cfg, "fetch: a small file, checked by its git checksum")
        bad = os.path.join(tmp, "bad.toml")
        pins(bad, {**files, "cfg": ("config.json", len(cfg), None, "0" * 40)}, ["cfg"], cmd)
        p = wstream(tmp, "fetch", "t", os.path.join(tmp, "hf2"), "--base-url", srv.base, "--pins", bad)
        check(p.returncode == 1 and "isn't the pinned file" in p.stderr, "fetch: a file that isn't the pinned one is refused")
        p = wstream(tmp, "plan", "t", "--pins", os.path.join(tmp, "streams.toml"))
        check(p.returncode == 0 and "downloads" in p.stdout, "plan: says what a pack downloads")
        p = wstream(tmp, "manifest", src, os.path.join(tmp, "m.json"), "--sha256", sha256(src))
        g = gguflib.GGUF(src)
        m = json.load(open(os.path.join(tmp, "m.json"))) if p.returncode == 0 else {}
        check(m.get("tensors") == {n: hashlib.sha256(bytes(g.data(n))).hexdigest() for n in g.tensors}, "manifest: a local copy's tensor checksums")
        order_test(tmp)
        window_test(tmp)
        # large tensors with a small one now and then, as a model's: what is kept has to fit in half the window
        src3 = os.path.join(files_dir, "BUILD", "model-IQ8.gguf")
        make_gguf(src3, rng, 7, experts=36, q=704)
        once_tests(tmp, srv, files_dir, src3, src2, sha256(src3))
        mount_tests(tmp, srv, files_dir, src, src2)
        srv.shutdown()
    finally:
        for line in open("/proc/mounts").read().splitlines():
            mp = line.split()[1]
            if mp.startswith(tmp):
                subprocess.run(["umount", "-l", mp], capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)
    print("FAILED: " + "; ".join(FAILS) if FAILS else "all passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
