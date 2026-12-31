#!/usr/bin/env python3
"""Build a pack straight from its publisher's files: they are downloaded while the converter reads them, so neither a whole GGUF
nor a second copy of it is ever on the disk (docs/PACK.md, Streamed packs).

  tools/wstream.py build PACK [--out OUT.rad]  fetch the small files, show the large ones as files (below), run the pack's own script
                                               on them, check every byte, and keep OUT.rad only if all is right
  tools/wstream.py mount PACK MOUNTPOINT       only show the pack's large files at MOUNTPOINT until it is unmounted (any tool may read them)
  tools/wstream.py fetch PACK DIR              only the small files (config, tokenizer), checked
  tools/wstream.py plan [PACK]                 what each pack downloads, and the disk it needs
  tools/wstream.py check [PACK]                the pins in streams.toml against the repository itself (needs Hugging Face)
  tools/wstream.py manifest FILE OUT.json      the checksums of a local copy, a chunk at a time and a tensor at a time

Common options (build and mount): --cache DIR (build/stream), --window GIB (8: the most kept on the disk at once), --jobs N (8
downloads at once), --allow-other (for a converter in a container run by another user, such as root podman), --base-url URL (a
mirror laid out as REPO/resolve/REVISION/PATH). HF_TOKEN is sent to huggingface.co only, never to the servers it redirects to.

How it works. The large files appear at the mount point at their full size, through FUSE (the kernel's own interface, spoken here
directly: no library to install; fusermount3, from the fuse3 package, mounts it for an ordinary user). A read waits until its
32 MiB chunk is here, fetched with an HTTP range request at the pinned revision, then a few chunks after it are fetched ahead. At
most --window GiB of chunks stay on the disk, the least recently read go first; a chunk read again after it went is fetched again.
Each byte is to be fetched once. A GGUF's header and its small unquantised tensors, which the skeleton reads all through the file and
the pack's check reads again at the end, are fetched by themselves at the start and kept (up to half the window). And the pack's check
(`verify` in streams.toml) runs last, against the checksums of the published tensors, so it needs none of the large ones again. A pack
without one (Hy4.1-flash) reads the small ones once: they go like the rest, and their room holds what is still to be read.

What is checked. With a manifest (the checksum of every chunk, from `manifest` on a copy, kept in streams/, or left by an earlier streamed build
in build/stream/manifests/), every chunk is checked as it arrives, before anything reads it; only what was fetched by itself is
checked later, once the rest of its chunk is here, and stops the build if it was wrong. Without one, every chunk's checksum is
noted as it arrives and a second reader goes through the file in order, hashing it (on a fast connection the downloads wait for it):
the whole file's sha256 must equal the pin in streams.toml, and a chunk fetched twice must arrive the same both times. A pack built from bytes that fail either is renamed
OUT.rad.unverified and the build fails. Then a manifest is left for the next build."""
import argparse
import collections
import ctypes
import errno
import hashlib
import heapq
import http.client
import itertools
import json
import os
import queue
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also under python -I
import gguflib  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK = int(os.environ.get("WSTREAM_CHUNK", 32 << 20))     # the tests use smaller chunks; a manifest records its own
BLOCK = CHUNK // 32        # what is fetched of a chunk when only its small tensors are read
SMALL = 8 * CHUNK          # an unquantised tensor up to this size is fetched by itself and kept
AROUND = 256 << 10         # kept with it on either side: the kernel reads that far around what a program asks for
UA = "gguf-on-radiance"
RETRIES = 12
WAIT = float(os.environ.get("WSTREAM_RETRY_WAIT", 1))   # the tests set 0


class Fail(Exception):
    """A reason to stop, said in words."""


def gib(n):
    return f"{n / 2**30:.1f} GiB" if n >= 2**30 or not n else f"{n / 2**20:.1f} MiB"


# ---------------------------------------------------------------- the pins

class Pins:
    """streams.toml: repositories at a revision, files in them, and packs made of files."""

    def __init__(self, path=None):
        self.path = path or os.path.join(HERE, "streams.toml")
        with open(self.path, "rb") as f:
            d = tomllib.load(f)
        self.repos, self.files, self.packs = d.get("repos", {}), d.get("files", {}), d.get("packs", {})
        for name, f in self.files.items():
            r = self.repos.get(f.get("repo"))
            if not r or "path" not in f or "size" not in f or not (f.get("sha256") or f.get("git_oid")):
                raise Fail(f"streams.toml: file '{name}' needs a known repo, path, size and sha256 or git_oid")
            if len(r.get("revision", "")) != 40:
                raise Fail(f"streams.toml: repo '{f['repo']}' needs its full 40-character revision")
        for name, p in self.packs.items():
            for role, fn in itertools.chain(p.get("stream", {}).items(), ((k, x) for k, v in p.get("small", {}).items() for x in v)):
                if fn not in self.files:
                    raise Fail(f"streams.toml: pack '{name}' names file '{fn}' ({role}), which isn't listed")

    def pack(self, name):
        if name not in self.packs:
            raise Fail(f"no pack '{name}' in streams.toml; there are: {', '.join(self.packs)}")
        return self.packs[name]

    def url(self, fname, base=None):
        f = self.files[fname]
        r = self.repos[f["repo"]]
        root = (base.rstrip("/") + "/" + r["url"].split("huggingface.co/", 1)[-1]) if base else r["url"]
        return f"{root}/resolve/{r['revision']}/{urllib.parse.quote(f['path'])}"

    def mount_name(self, fname):
        f = self.files[fname]
        return f.get("as", os.path.basename(f["path"]))


# ---------------------------------------------------------------- HTTP

def _request(url, headers):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **headers})
    token = os.environ.get("HF_TOKEN")
    if token and urllib.parse.urlsplit(url).hostname == "huggingface.co":
        req.add_unredirected_header("Authorization", f"Bearer {token}")   # never passed on to the server a redirect names
    return req


def get_range(url, start, length, size, sink, timeout=60, stop=None):
    """sink(bytes) for bytes [start, start + length) of a file of `size` bytes. A dropped connection goes on from the byte reached."""
    done, tries = 0, 0
    while done < length:
        if stop is not None and stop.is_set():
            raise Fail("stopped")
        a, b = start + done, start + length - 1
        try:
            with urllib.request.urlopen(_request(url, {"Range": f"bytes={a}-{b}"}), timeout=timeout) as r:
                cr = r.headers.get("Content-Range", "")
                if r.status != 206 or not cr.startswith(f"bytes {a}-"):
                    raise Fail(f"{url}: the server didn't send bytes {a}-{b} (HTTP {r.status}, '{cr}')")
                if cr.rpartition("/")[2] != str(size):
                    raise Fail(f"{url}: the file is {cr.rpartition('/')[2]} bytes, not {size} as pinned")
                while done < length:
                    data = r.read(min(1 << 20, length - done))
                    if not data:
                        break
                    sink(data)
                    done += len(data)
                    tries = 0
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429) and e.code < 500:
                raise Fail(f"{url}: HTTP {e.code} for bytes {a}-{b}") from None
            tries += 1
            if tries > RETRIES:
                raise Fail(f"{url}: HTTP {e.code}, {RETRIES} times") from None
            time.sleep(min(60, 2 ** tries) * WAIT)
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            tries += 1
            if tries > RETRIES:
                raise Fail(f"{url}: {e}, {RETRIES} times") from None
            time.sleep(min(60, 2 ** tries) * WAIT)


def get_whole(url, timeout=120):
    with urllib.request.urlopen(_request(url, {}), timeout=timeout) as r:
        return r.read()


def git_oid(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


# ---------------------------------------------------------------- the chunk store

PUNCH = None


def punch(fd, off, n):
    """Give a range of the cache file back to the disk (a hole reads as zeros). False where the filesystem can't."""
    global PUNCH
    if PUNCH is None:
        libc = ctypes.CDLL(None, use_errno=True)
        PUNCH = libc.fallocate
        PUNCH.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]
    return PUNCH(fd, 0x01 | 0x02, off, n) == 0      # FALLOC_FL_KEEP_SIZE | FALLOC_FL_PUNCH_HOLE


class Chunk:
    __slots__ = ("present", "inflight", "started", "whole", "prio", "pins", "used", "seen", "checked", "proved", "error")

    def __init__(self):
        self.present = self.inflight = self.started = self.whole = self.checked = self.proved = False
        self.pins, self.prio, self.used, self.seen, self.error = 0, 9, 0.0, None, None


class Store:
    """One large file: a sparse copy in the cache holding the blocks that are here, and what is known of each chunk (32 blocks).

    A chunk is `present` when all of it is here and its checksum is right. The blocks of the header and of the small unquantised
    tensors are fetched by themselves and `keep`t to the end: the skeleton reads them before the conversion and the round trip after
    it, scattered through the whole file, and fetching whole chunks for them downloaded the file twice more."""

    def __init__(self, cache, name, url, size, sha256, manifest):
        self.cache, self.name, self.url, self.size, self.sha256 = cache, name, url, size, sha256
        self.n = (size + CHUNK - 1) // CHUNK
        self.nb = (size + BLOCK - 1) // BLOCK
        self.chunks = [Chunk() for _ in range(self.n)]
        self.have, self.keep = bytearray(self.nb), bytearray(self.nb)
        self.head = 0                                              # the blocks of a GGUF's header, always kept: every program opens it anew
        self.read, self.parts = bytearray(self.nb), {}             # read by the pack's script; {block: the ranges read of it so far}
        self.got = bytearray(self.nb)                              # ever fetched, to count what is fetched again
        self.want = manifest["chunks"] if manifest else None       # pinned chunk checksums
        self.data = os.path.join(cache.dir, sha256 + ".data")
        self.state = os.path.join(cache.dir, sha256 + ".json")
        self.fd = os.open(self.data, os.O_RDWR | os.O_CREAT, 0o644)
        if os.fstat(self.fd).st_size != size:
            os.ftruncate(self.fd, size)
        self.fetched = self.refetched = 0
        self.saving = threading.Lock()
        self.last_demand = -1
        self.at = None            # the chunk the in-order check is at, while there is one
        self.whole = None         # the in-order check's result: None (not done), True, or the reason it failed
        self.tensors = manifest.get("tensors", {}) if manifest else {}
        try:
            with open(self.state) as f:
                old = json.load(f)
            for i, h in old.get("seen", {}).items():
                c = self.chunks[int(i)]
                c.seen, c.present = h, True            # checked again on first use (checked stays False)
                for b in self.blocks(int(i)):
                    self.have[b] = 1
        except (OSError, ValueError, KeyError, IndexError):
            pass

    def span(self, i):
        a = i * CHUNK
        return a, min(CHUNK, self.size - a)

    def blocks(self, i):
        return range(i * (CHUNK // BLOCK), min((i + 1) * (CHUNK // BLOCK), self.nb))

    def bytes_of(self, bs):
        return sum(min(BLOCK, self.size - b * BLOCK) for b in bs)

    def mark_read(self, b, lo, hi):
        """Under the lock: bytes [lo, hi) of block b were read. It counts as read once all of it was: two tensors may share it, read far apart."""
        if self.read[b]:
            return
        new = []
        for x, y in self.parts.get(b, ()):
            if y < lo or x > hi:
                new.append((x, y))
            else:
                lo, hi = min(lo, x), max(hi, y)
        new.append((lo, hi))
        if (0, min(BLOCK, self.size - b * BLOCK)) in new:
            self.read[b] = 1
            self.parts.pop(b, None)
        else:
            self.parts[b] = new

    def done(self, b):
        """Block b was read, and so was all the kernel may read it with (AROUND on either side)."""
        m = (AROUND + BLOCK - 1) // BLOCK
        return self.read.find(0, max(0, b - m), b + m + 1) < 0

    def save(self):
        with self.saving:
            self._save()

    def _save(self):
        tmp = self.state + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"name": self.name, "size": self.size, "sha256": self.sha256, "chunk": CHUNK,
                       "seen": {str(i): c.seen for i, c in enumerate(self.chunks) if c.present and c.seen}}, f)
        os.replace(tmp, self.state)

    def close(self):
        os.close(self.fd)


def runs(blocks):
    """[(first, end)] of consecutive numbers."""
    out = []
    for b in blocks:
        if out and out[-1][1] == b:
            out[-1][1] = b + 1
        else:
            out.append([b, b + 1])
    return out


class Cache:
    """Every file's chunks, the window they share, and the downloads."""

    def __init__(self, path, window, jobs):
        self.dir, self.window, self.ahead = path, window, 2 * jobs    # chunks fetched after the one read: enough to keep every download busy
        os.makedirs(path, exist_ok=True)
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.stores = []
        self.jobs = []                     # (priority, seq, store, index)
        self.seq = itertools.count()
        self.stop = threading.Event()
        self.failure = None
        self.reserved = 0
        self.recent = collections.OrderedDict()        # (store, index) of the chunks read last: an eighth of the window
        self.again = True                  # small tensors are read again at the end, by the pack's check: they stay until then
        self.workers = [threading.Thread(target=self._worker, daemon=True) for _ in range(jobs)]
        for w in self.workers:
            w.start()

    def add(self, store):
        self.stores.append(store)

    def used(self):
        return sum(s.have.count(1) for s in self.stores) * BLOCK

    def kept(self):
        return sum(s.keep.count(1) for s in self.stores) * BLOCK

    def learn(self, s):
        """Read a GGUF's header, mark what is to be kept (up to half the window) and start fetching it. Any other file: nothing."""
        k, small = 1, None
        while small is None:
            for b in range(min(k, s.nb)):
                s.keep[b] = 1
            small = small_ranges(self.read(s, 0, k * BLOCK))
            if k >= s.nb:
                break
            k *= 4
        s.head = min(k, s.nb)
        with self.lock:
            room = self.window // 2 - self.kept()
            for lo, hi in small or []:
                bs = [b for b in range(max(0, lo - AROUND) // BLOCK, (min(s.size, hi + AROUND) - 1) // BLOCK + 1) if not s.keep[b]]
                room -= len(bs) * BLOCK
                if room < 0:
                    break
                for b in bs:
                    s.keep[b] = 1
            for i in range(s.n):
                self._queue(2, s, i, whole=False)

    # -- room

    def _evict_for(self, need, keep):
        """Under the lock: punch out blocks, least recently read chunk first, until `need` more bytes fit. False if they can't. Kept blocks stay,
        to the end if something reads them again (`again`), else until they and all of their chunk were read and checked (_spent).
        What has been read goes before what hasn't: rad-convert goes through the file twice, the experts and then the other
        matrices, and what came with the first and waits for the second would be fetched again. The chunks read last go after both.
        Preferring chunks already through the in-order check threw out the ones in use: on 29 December that fetched 230 GiB for the
        first 6 of a pack. But a chunk dropped before that check reached it is fetched once more for it, so those it comes to soon
        stay too: half a window of them at most (_hold)."""
        free = self.window - self.used() - self.reserved
        if free >= need:
            return True
        soon = self._backlog()
        cands = [(c.used, k, s, i) for k, s in enumerate(self.stores) for i, c in enumerate(s.chunks)
                 if not c.pins and not c.inflight and (s, i) != keep]
        cands.sort()
        for turn in ("read", "old", "any"):
            for _, _, s, i in cands:
                if free >= need:
                    return True
                bs = s.blocks(i)
                if turn != "any" and ((s, i) in self.recent or (s, i) in soon) or s.have.find(1, bs.start, bs.stop) < 0:
                    continue
                spent = self._spent(s, i)
                for lo, hi in runs(b for b in bs if s.have[b] and (spent and b >= s.head and s.done(b) if s.keep[b] else turn != "read" or s.done(b))):
                    if punch(s.fd, lo * BLOCK, min(hi * BLOCK, s.size) - lo * BLOCK):
                        for b in range(lo, hi):
                            s.have[b] = 0
                        s.chunks[i].present = s.chunks[i].checked = False
                        free += (hi - lo) * BLOCK
        return free >= need

    def _spent(self, s, i):
        """Under the lock: chunk i's kept blocks may go once read: nothing reads them again, the whole chunk was here and checked, and the
        in-order check, if there is one, is past it. Hy4.1-flash has no check of its own at the end, and its small tensors held half
        the window to no use while the lookup table went by: the matrices waiting behind it were pushed out and fetched again."""
        return not self.again and s.chunks[i].proved and (s.at is None or i < s.at)

    def _backlog(self, stores=None):
        """Under the lock: the chunks here that an in-order check comes to within a window's length."""
        far = self.window // CHUNK
        return {(s, i) for s in stores or self.stores if s.at is not None
                for i in range(s.at, min(s.n, s.at + far)) if s.chunks[i].present}

    def _hold(self, s, i):
        """Under the lock: chunk i has to wait for the file's in-order check: half a window is here that it has yet to read, and more would push
        some of it out, to be fetched twice. What the check itself needs next never waits."""
        return s.at is not None and self.ahead < i - s.at <= self.window // CHUNK and \
            len(self._backlog([s])) * CHUNK > self.window // 2

    # -- downloads

    def _queue(self, prio, s, i, whole=True):
        """Under the lock: ask for chunk i, or (whole=False) for its kept blocks only. Asked again sooner, or for all of it, it moves up."""
        c = s.chunks[i]
        if c.present or c.started or c.error or (c.inflight and c.prio <= prio and c.whole >= whole):
            return
        if not whole and all(s.have[b] for b in s.blocks(i) if s.keep[b]):
            return
        c.inflight, c.prio, c.whole = True, min(prio, c.prio), c.whole or whole
        heapq.heappush(self.jobs, (c.prio, next(self.seq), s, i))
        self.cv.notify_all()

    def _worker(self):
        while True:
            with self.lock:
                while not self.jobs and not self.stop.is_set():
                    self.cv.wait()
                if self.stop.is_set():
                    return
                prio, _, s, i = heapq.heappop(self.jobs)
                c = s.chunks[i]
                if c.started or c.present or not c.inflight or prio != c.prio:
                    continue                           # an older ask for a chunk asked for again sooner, or dropped
                c.started = True
                whole = c.whole
                todo = [b for b in s.blocks(i) if not s.have[b] and (whole or s.keep[b])]
                n = s.bytes_of(todo)
                if not self._evict_for(n, (s, i)) and prio > 0 and whole:
                    c.inflight = c.started = c.whole = False          # a fetch ahead that doesn't fit: dropped, fetched when read
                    c.prio = 9
                    self.cv.notify_all()
                    continue
                self.reserved += n
                before = [b for b in s.blocks(i) if s.have[b]]
            err, h, extra = None, None, 0
            try:
                for lo, hi in runs(todo):
                    pos = [lo * BLOCK]

                    def sink(data):
                        os.pwrite(s.fd, data, pos[0])
                        pos[0] += len(data)
                    get_range(s.url, pos[0], min(hi * BLOCK, s.size) - pos[0], s.size, sink, stop=self.stop)
                if whole:
                    h, extra = self._check(s, i, before)
            except (Fail, OSError) as e:
                err = str(e)
            with self.lock:
                self.reserved -= n
                c.inflight = c.started = c.whole = False
                c.prio = 9
                if err:
                    c.error = err
                    self.failure = self.failure or err
                else:
                    s.fetched += n + extra
                    s.refetched += s.bytes_of(b for b in todo if s.got[b]) + extra
                    for b in todo:
                        s.have[b] = s.got[b] = 1
                    c.used = time.monotonic()
                    if whole:
                        c.present, c.checked, c.proved, c.seen = True, True, True, h
                    else:
                        c.proved = False               # its small tensors are read now, and checked when the rest is here
                self.cv.notify_all()
            if whole and not err:
                s.save()

    def _check(self, s, i, before):
        """The sha256 of chunk i, now all in the cache file, and the bytes fetched again to get it right. It must be the manifest's, or what
        the chunk was when it came before. Wrong bytes are fetched again, twice at most; if some of them were `before` blocks,
        something has read them already and the build can't go on."""
        a, n = s.span(i)
        want = s.want[i] if s.want else s.chunks[i].seen
        data = os.pread(s.fd, n, a)
        for attempt in range(3):
            if attempt:
                fresh = bytearray()
                get_range(s.url, a, n, s.size, fresh.extend, stop=self.stop)
                data = bytes(fresh)
            h = hashlib.sha256(data).hexdigest()
            if want is None or h == want:
                break
        else:
            raise Fail(f"{s.name}: chunk {i} (bytes {a}-{a + n - 1}) arrived as {h[:16]}, three times, where "
                       f"{'the manifest says' if s.want else 'it arrived before as'} {want[:16]}")
        if attempt:
            for lo, hi in runs(before):
                x, y = lo * BLOCK, min(hi * BLOCK, s.size)
                if os.pread(s.fd, y - x, x) != data[x - a:y - a]:
                    raise Fail(f"{s.name}: bytes {x}-{y - 1} arrived wrong the first time and were read: build again")
            os.pwrite(s.fd, data, a)
        return h, attempt * n

    def _rehash(self, s, i):
        """A chunk left in the cache by an earlier run: checked against what it was before it is used."""
        a, n = s.span(i)
        h = hashlib.sha256(os.pread(s.fd, n, a)).hexdigest()
        want = s.want[i] if s.want else s.chunks[i].seen
        return h == want

    def pin(self, s, i, prio=1):
        """Wait until all of chunk i is here, checked, and keep it: for the in-order check and prove()."""
        with self.lock:
            while True:
                c = s.chunks[i]
                if c.error:
                    raise Fail(c.error)
                if self.stop.is_set():
                    raise Fail("stopped")
                if c.present and not c.inflight:
                    c.pins += 1
                    c.used = time.monotonic()
                    break
                self._queue(prio, s, i)
                self.cv.wait()
        if not c.checked:
            ok = self._rehash(s, i)
            with self.lock:
                if ok:
                    c.checked = c.proved = True
                else:          # changed on the disk since: fetch again, and it must arrive as it did before
                    c.pins -= 1
                    c.present = c.checked = False
                    for b in s.blocks(i):
                        s.have[b] = 0
            if not ok:
                return self.pin(s, i, prio)

    def unpin(self, s, i):
        with self.lock:
            s.chunks[i].pins -= 1
            self.cv.notify_all()

    def _get(self, s, i, lo, hi):
        """Bytes [lo, hi) of chunk i, for the pack's script. Kept ones (the header's, small tensors') are fetched by themselves. Any others
        wait for the whole chunk and its check, and have the next few fetched too, but not what was read before: at the end of
        a tensor what follows may be one that the script is done with."""
        bs = range(lo // BLOCK, (hi - 1) // BLOCK + 1)
        c = s.chunks[i]
        small = all(s.keep[b] for b in bs)
        if c.present and not c.checked:                # left by an earlier run
            self.pin(s, i)
            self.unpin(s, i)
        with self.lock:
            if not small:
                new = (s, i) not in self.recent
                self.recent[s, i] = True
                self.recent.move_to_end((s, i))
                while len(self.recent) > max(4, self.window // CHUNK // 8):
                    self.recent.popitem(last=False)
                s.last_demand = i
            while not (all(s.have[b] for b in bs) and (small or c.proved)):
                if c.error:
                    raise Fail(c.error)
                if self.stop.is_set():
                    raise Fail("stopped")
                if small or not self._hold(s, i):
                    self._queue(0, s, i, whole=not small)
                self.cv.wait()
            c.pins += 1
            if not small:
                c.used = time.monotonic()
                for j in range(i + 1, min(s.n, i + 1 + self.ahead)) if new else ():
                    if any(not s.have[b] and not s.read[b] for b in s.blocks(j)) and not self._hold(s, j):
                        self._queue(2, s, j)
        try:
            return os.pread(s.fd, hi - lo, lo)
        finally:
            with self.lock:
                c.pins -= 1
                for b in bs:
                    s.mark_read(b, max(0, lo - b * BLOCK), min(BLOCK, hi - b * BLOCK))

    def read(self, s, off, size):
        out, end = [], min(off + size, s.size)
        while off < end:
            i = off // CHUNK
            hi = min(end, (i + 1) * CHUNK)
            out.append(self._get(s, i, off, hi))
            off = hi
        return b"".join(out)

    def prove(self):
        """Every kept block that was read before the rest of its chunk was here: fetch the rest and check it."""
        for s in self.stores:
            for i, c in enumerate(s.chunks):
                if not c.proved and any(s.have[b] for b in s.blocks(i)):
                    self.pin(s, i, prio=1)
                    self.unpin(s, i)

    def shutdown(self):
        with self.lock:
            self.stop.set()
            self.cv.notify_all()


# ---------------------------------------------------------------- the in-order check

def header_spans(head):
    """[(first byte, end, tensor name)] once `head` holds the whole GGUF header; None while it is still short; [] for a file
    that isn't a GGUF (or whose header is beyond 512 MiB): then only the whole file is hashed."""
    try:
        hd = gguflib.Header(head)
    except gguflib.Truncated:
        return [] if len(head) > (512 << 20) else None
    except (ValueError, KeyError, UnicodeDecodeError, struct.error):
        return []
    return sorted((hd.data_start + t.offset, hd.data_start + t.offset + t.nbytes, name)
                  for name, t in hd.tensors.items() if t.type in gguflib.TYPES)


def small_ranges(head):
    """[(first byte, end)] of a GGUF's header and its unquantised tensors up to SMALL bytes, in file order; None while `head` is too short
    to tell; [] for any other file."""
    spans = header_spans(head)
    if not spans:
        return spans
    hd = gguflib.Header(head)
    floats = {n for n, t in hd.tensors.items() if t.type in gguflib.TYPES and gguflib.TYPES[t.type][1] == 1 and 0 < t.nbytes <= SMALL}
    return [(0, hd.data_start)] + [(lo, hi) for lo, hi, name in spans if name in floats]


def tensor_hashes(spans, tens, a, data):
    """Feed bytes [a, a + len(data)) of the file to the hashes of the tensors they belong to."""
    b = a + len(data)
    for lo, hi, name in spans:          # a few thousand tensors: a scan a chunk costs little
        if hi > a and lo < b:
            tens[name].update(memoryview(data)[max(lo, a) - a:min(hi, b) - a])


class InOrder(threading.Thread):
    """Without a manifest: goes through a file in order, hashing the whole and each tensor, fetching a chunk itself only within
    `lead` chunks of the last one read, or once `finishing` is set."""

    def __init__(self, cache, s, lead):
        super().__init__(daemon=True)
        self.cache, self.s, self.lead = cache, s, lead
        self.finishing = threading.Event()

    def run(self):
        s, cache = self.s, self.cache
        whole, head, spans = hashlib.sha256(), bytearray(), None
        tens = {}
        try:
            for i in range(s.n):
                with cache.lock:
                    s.at = i
                    cache.cv.notify_all()
                    while True:
                        c = s.chunks[i]
                        if cache.stop.is_set():
                            return
                        if c.error:
                            raise Fail(c.error)
                        if c.present and not c.inflight:
                            break
                        for j in range(i, min(s.n, i + cache.ahead)):       # several at once, or a slow server leaves it behind the readers
                            if self.finishing.is_set() or 0 <= s.last_demand and j <= s.last_demand + self.lead:
                                cache._queue(1, s, j)
                        cache.cv.wait(timeout=1.0)
                cache.pin(s, i, prio=1)
                try:
                    a, n = s.span(i)
                    data = os.pread(s.fd, n, a)
                finally:
                    cache.unpin(s, i)
                whole.update(data)
                if spans is None:                       # the header first: then which bytes belong to which tensor
                    head += data
                    spans = header_spans(head)
                    if spans is not None:
                        tens = {name: hashlib.sha256() for _, _, name in spans}
                        tensor_hashes(spans, tens, 0, head)
                        head = None
                else:
                    tensor_hashes(spans, tens, a, data)
            got = whole.hexdigest()
            s.whole = True if got == s.sha256 else f"{s.name}: the whole file's sha256 is {got}, the pin says {s.sha256}"
            s.tensors = {k: v.hexdigest() for k, v in tens.items()}
        except Fail as e:
            s.whole = str(e)
        finally:
            with cache.lock:
                s.at = None
                cache.cv.notify_all()


# ---------------------------------------------------------------- FUSE, spoken directly

LOOKUP, FORGET, GETATTR, OPEN, READ, STATFS, RELEASE, GETXATTR, LISTXATTR, FLUSH, INIT, OPENDIR, READDIR, RELEASEDIR, ACCESS, \
    INTERRUPT, DESTROY, BATCH_FORGET = 1, 2, 3, 14, 15, 17, 18, 22, 23, 25, 26, 27, 28, 29, 34, 36, 38, 42
IN_HEADER = struct.Struct("<IIQQIIIHH")       # len, opcode, unique, nodeid, uid, gid, pid, total_extlen, padding
OUT_HEADER = struct.Struct("<IiQ")
ATTR = struct.Struct("<QQQQQQIIIIIIIIII")     # ino size blocks atime mtime ctime (ns x3) mode nlink uid gid rdev blksize flags
FUSE_ASYNC_READ, FUSE_MAX_PAGES = 1 << 0, 1 << 22
FOPEN_KEEP_CACHE = 1 << 1


def _mount_root(mnt, opts):
    fd = os.open("/dev/fuse", os.O_RDWR | os.O_CLOEXEC)
    libc = ctypes.CDLL(None, use_errno=True)
    data = f"fd={fd},rootmode=40000,user_id={os.getuid()},group_id={os.getgid()}" + ("," + opts if opts else "")
    if libc.mount(b"wstream", mnt.encode(), b"fuse.wstream", ctypes.c_ulong(1 | 2 | 4), data.encode()) != 0:   # ro, nosuid, nodev
        e = ctypes.get_errno()
        os.close(fd)
        raise OSError(e, f"mount {mnt}: {os.strerror(e)}")
    return fd, None


def _mount_user(mnt, opts):
    tool = shutil.which("fusermount3") or shutil.which("fusermount")
    if not tool:
        raise Fail("no fusermount3: install the fuse3 package (or build as root)")
    ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    o = "ro,nosuid,nodev,fsname=wstream,subtype=wstream" + ("," + opts if opts else "")
    if os.path.basename(tool) == "fusermount3":
        o += ",auto_unmount"             # fusermount3 stays and unmounts if this program dies
    p = subprocess.Popen([tool, "-o", o, "--", mnt], env={**os.environ, "_FUSE_COMMFD": str(theirs.fileno())},
                         pass_fds=(theirs.fileno(),))
    theirs.close()
    msg, fds, _, _ = socket.recv_fds(ours, 16, 1)
    if not fds:
        p.wait()
        raise Fail(f"{tool} didn't mount {mnt} (exit {p.returncode})")
    if "auto_unmount" not in o:
        p.wait()
    return fds[0], (ours, p)


def clear_stale(mnt):
    """A folder left mounted by a run that died: unmount it before mounting again."""
    mnt = os.path.abspath(mnt)
    with open("/proc/mounts") as f:
        if any(l.split()[1] == mnt and "wstream" in l.split()[2] for l in f.read().splitlines() if len(l.split()) > 2):
            unmount(mnt)


def unmount(mnt):
    for cmd in (["fusermount3", "-u", "-z", mnt], ["fusermount", "-u", "-z", mnt], ["umount", "-l", mnt]):
        if shutil.which(cmd[0]) and subprocess.run(cmd, stderr=subprocess.DEVNULL).returncode == 0:
            return True
    return False


class Fuse:
    """A read-only folder of the stores, at the mount point."""

    def __init__(self, cache, files, mnt, allow_other=False, threads=8):
        self.cache, self.mnt = cache, os.path.abspath(mnt)
        self.files = list(files.items())                  # [(name, store)]
        self.ino = {name: k + 2 for k, (name, _) in enumerate(self.files)}
        self.opts = "allow_other" if allow_other else ""
        self.pool = queue.Queue()
        self.threads = [threading.Thread(target=self._reader, daemon=True) for _ in range(threads)]
        self.wlock = threading.Lock()
        self.fd = self.keep = None
        self.uid, self.gid, self.t0 = os.getuid(), os.getgid(), int(time.time())

    def mount(self):
        if os.geteuid() == 0 and not os.environ.get("WSTREAM_FUSERMOUNT"):
            self.fd, self.keep = _mount_root(self.mnt, self.opts)
        else:
            self.fd, self.keep = _mount_user(self.mnt, self.opts)
        for t in self.threads:
            t.start()

    def _attr(self, ino):
        if ino == 1:
            return ATTR.pack(1, 0, 0, self.t0, self.t0, self.t0, 0, 0, 0, stat.S_IFDIR | 0o555, 2, self.uid, self.gid, 0, 4096, 0)
        s = self.files[ino - 2][1]
        return ATTR.pack(ino, s.size, (s.size + 511) // 512, self.t0, self.t0, self.t0, 0, 0, 0, stat.S_IFREG | 0o444, 1,
                         self.uid, self.gid, 0, 4096, 0)

    def _reply(self, unique, err=0, *parts):
        n = OUT_HEADER.size + sum(len(p) for p in parts)
        try:
            with self.wlock:
                os.writev(self.fd, [OUT_HEADER.pack(n, -err, unique), *parts])
        except OSError as e:
            if e.errno not in (errno.ENOENT, errno.ENODEV):       # the request was interrupted, or the mount is gone
                raise

    def _reader(self):
        while True:
            job = self.pool.get()
            if job is None:
                return
            unique, ino, off, size = job
            try:
                data = self.cache.read(self.files[ino - 2][1], off, size)
                self._reply(unique, 0, data)
            except Exception as e:      # noqa: BLE001  a reader gets EIO and the reason goes to the log
                print(f"wstream: read of {self.files[ino - 2][0]} at {off}: {e}", file=sys.stderr)
                self._reply(unique, errno.EIO)

    def serve(self):
        """Answer the kernel until the folder is unmounted."""
        buf = 1 << 20 | 1 << 13
        entry = struct.Struct("<QQQQII")
        while True:
            try:
                req = os.read(self.fd, buf)
            except OSError as e:
                if e.errno in (errno.EINTR, errno.EAGAIN, errno.ENOENT):
                    continue
                if e.errno == errno.ENODEV:
                    break
                raise
            _, op, unique, node, *_ = IN_HEADER.unpack_from(req)
            body = memoryview(req)[IN_HEADER.size:]
            if op == INIT:
                major, minor, ra, flags = struct.unpack_from("<IIII", body)
                if major != 7:
                    self._reply(unique, errno.EPROTO)
                    continue
                out = struct.pack("<IIIIHHIIHHII", 7, min(minor, 31), ra, flags & (FUSE_ASYNC_READ | FUSE_MAX_PAGES), 16, 12,
                                  1 << 17, 1, 256, 0, 0, 0) + bytes(24)
                self._reply(unique, 0, out)
            elif op == LOOKUP:
                name = bytes(body).split(b"\0", 1)[0].decode("utf-8", "replace")
                if node != 1 or name not in self.ino:
                    self._reply(unique, errno.ENOENT)
                else:
                    self._reply(unique, 0, entry.pack(self.ino[name], 0, 3600, 3600, 0, 0) + self._attr(self.ino[name]))
            elif op == GETATTR:
                if node != 1 and not 2 <= node < 2 + len(self.files):
                    self._reply(unique, errno.ENOENT)
                else:
                    self._reply(unique, 0, struct.pack("<QII", 3600, 0, 0) + self._attr(node))
            elif op in (OPEN, OPENDIR):
                flags = struct.unpack_from("<I", body)[0]
                if op == OPEN and flags & os.O_ACCMODE != os.O_RDONLY:
                    self._reply(unique, errno.EROFS)
                else:
                    self._reply(unique, 0, struct.pack("<QII", 0, FOPEN_KEEP_CACHE if op == OPEN else 0, 0))
            elif op == READ:
                _, off, size = struct.unpack_from("<QQI", body)
                if 2 <= node < 2 + len(self.files):
                    self.pool.put((unique, node, off, size))
                else:
                    self._reply(unique, errno.EISDIR)
            elif op == READDIR:
                _, off, size = struct.unpack_from("<QQI", body)
                ents = [(1, ".", 4), (1, "..", 4)] + [(self.ino[n], n, 8) for n, _ in self.files]
                out = b""
                for k in range(off, len(ents)):
                    ino, name, typ = ents[k]
                    nb = name.encode()
                    d = struct.pack("<QQII", ino, k + 1, len(nb), typ) + nb
                    d += bytes(-len(d) % 8)
                    if len(out) + len(d) > size:
                        break
                    out += d
                self._reply(unique, 0, out)
            elif op == STATFS:
                total = sum(s.size for _, s in self.files) // 4096
                self._reply(unique, 0, struct.pack("<QQQQQIIII", total, 0, 0, len(self.files), 0, 4096, 255, 4096, 0) + bytes(24))
            elif op in (RELEASE, RELEASEDIR, FLUSH):
                self._reply(unique, 0)
            elif op in (FORGET, BATCH_FORGET, INTERRUPT):
                pass
            elif op == DESTROY:
                self._reply(unique, 0)
                break
            else:
                self._reply(unique, errno.ENOSYS)
        for _ in self.threads:
            self.pool.put(None)

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        if self.keep:
            self.keep[0].close()
            try:
                self.keep[1].wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass


# ---------------------------------------------------------------- manifests

def manifest_path(cache_dir, sha256):
    return os.path.join(cache_dir, "manifests", sha256 + ".json")


def load_manifest(dirs, f):
    for d in dirs:
        p = os.path.join(d, f["sha256"] + ".json")
        if os.path.exists(p):
            with open(p) as h:
                m = json.load(h)
            if m.get("size") == f["size"] and m.get("sha256") == f["sha256"] and m.get("chunk") == CHUNK and \
                    len(m.get("chunks", [])) == (f["size"] + CHUNK - 1) // CHUNK:
                return m
            print(f"wstream: {p} is for another file or chunk size: not used", file=sys.stderr)
    return None


def write_manifest(path, name, size, sha256, chunks, tensors):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as h:
        json.dump({"file": name, "size": size, "sha256": sha256, "chunk": CHUNK, "chunks": chunks, "tensors": tensors}, h, indent=0)
    os.replace(tmp, path)


def cmd_manifest(a):
    size = os.path.getsize(a.file)
    whole, chunks, tens, spans, head = hashlib.sha256(), [], {}, None, bytearray()
    with open(a.file, "rb") as f:
        for i in range((size + CHUNK - 1) // CHUNK):
            data = f.read(CHUNK)
            whole.update(data)
            chunks.append(hashlib.sha256(data).hexdigest())
            if spans is None:
                head += data
                spans = header_spans(head)
                if spans is not None:
                    tens = {n: hashlib.sha256() for _, _, n in spans}
                    tensor_hashes(spans, tens, 0, head)
                    head = None
            else:
                tensor_hashes(spans, tens, i * CHUNK, data)
            print(f"\r  {min(size, (i + 1) * CHUNK) / 1e9:.1f} of {size / 1e9:.1f} GB", end="", file=sys.stderr)
    print(file=sys.stderr)
    sha = whole.hexdigest()
    if a.sha256 and a.sha256 != sha:
        raise Fail(f"{a.file}: sha256 {sha}, not {a.sha256}")
    write_manifest(a.out, os.path.basename(a.file), size, sha, chunks, {k: v.hexdigest() for k, v in tens.items()})
    print(f"{a.out}: {len(chunks)} chunks, {len(tens)} tensors, sha256 {sha}")


# ---------------------------------------------------------------- the commands

def fetch_small(pins, names, out, base=None):
    os.makedirs(out, exist_ok=True)
    for fn in names:
        f = pins.files[fn]
        dest = os.path.join(out, pins.mount_name(fn))

        def good(data):
            return len(data) == f["size"] and (hashlib.sha256(data).hexdigest() == f["sha256"] if f.get("sha256") else git_oid(data) == f["git_oid"])
        if os.path.exists(dest):
            with open(dest, "rb") as h:
                if good(h.read()):
                    continue
        data = get_whole(pins.url(fn, base))
        if not good(data):
            raise Fail(f"{fn}: {pins.url(fn, base)} isn't the pinned file ({len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()[:16]}, "
                       f"git {git_oid(data)[:12]})")
        with open(dest + ".part", "wb") as h:
            h.write(data)
        os.replace(dest + ".part", dest)
        print(f"fetched {pins.mount_name(fn)} ({len(data)} bytes, checked)")


class Session:
    """The stores of one pack, mounted, with the in-order checks."""

    def __init__(self, pins, names, mnt, a):
        if a.window * 2**30 < (a.jobs + 8) * CHUNK:
            raise Fail(f"--window must hold at least {(a.jobs + 8) * CHUNK / 2**30:g} GiB with --jobs {a.jobs}")
        self.cache = Cache(a.cache, int(a.window * 2**30), a.jobs)
        self.mdirs = [os.path.join(a.cache, "manifests")] + ([a.manifests] if a.manifests else []) + [os.path.join(HERE, "streams")]
        self.stores, self.checks = {}, []
        seen = {}
        for fn in names:
            f = pins.files[fn]
            if f.get("git_oid") and not f.get("sha256"):
                raise Fail(f"{fn} is pinned by its git checksum only: fetch it as a small file")
            if f["sha256"] in seen:                     # the same file under two names (Flash-Next's n-gram shard): one store
                self.stores[pins.mount_name(fn)] = seen[f["sha256"]]
                continue
            m = load_manifest(self.mdirs, f)
            s = Store(self.cache, pins.mount_name(fn), pins.url(fn, a.base_url), f["size"], f["sha256"], m)
            self.cache.add(s)
            self.stores[pins.mount_name(fn)] = seen[f["sha256"]] = s
            if m is None:
                self.checks.append(InOrder(self.cache, s, max(2, int(a.window * 2**30) // CHUNK // 8)))
        self.fuse = Fuse(self.cache, self.stores, mnt, a.allow_other)

    def start(self):
        clear_stale(self.fuse.mnt)
        os.makedirs(self.fuse.mnt, exist_ok=True)
        for s in self.cache.stores:
            self.cache.learn(s)
        self.fuse.mount()
        self.server = threading.Thread(target=self.fuse.serve, daemon=True)
        self.server.start()
        for c in self.checks:
            c.start()

    def settle(self):
        """After the work: complete the checks, downloading what they still need. True if every byte that was read is proved."""
        for c in self.checks:
            c.finishing.set()
        with self.cache.lock:
            self.cache.cv.notify_all()
        for c in self.checks:
            c.join()
        try:
            self.cache.prove()
        except Fail:
            return False                  # finish() says why
        return self.cache.failure is None and all(s.want is not None or s.whole is True for s in self.cache.stores)

    def write_sums(self, path):
        """The published files' tensor checksums, a line each: `sha256  tensor`."""
        with open(path, "w") as f:
            for s in self.cache.stores:
                f.writelines(f"{h}  {name}\n" for name, h in s.tensors.items())

    def finish(self):
        """After the folder is unmounted: write manifests, and say what was proved."""
        self.server.join(timeout=30)
        self.fuse.close()
        self.cache.shutdown()
        for c in self.checks:
            c.join(timeout=10)
        lines, ok = [], self.cache.failure is None
        for s in {id(s): s for s in self.stores.values()}.values():
            if s.want is not None:
                bad = [c.error for c in s.chunks if c.error]
                status = "every chunk read was checked against its manifest" if not bad else bad[0]
                ok &= not bad
            else:
                status = "whole file matches its pinned sha256" if s.whole is True else (s.whole or "not checked")
                if s.whole is True:
                    write_manifest(manifest_path(self.cache.dir, s.sha256), s.name, s.size, s.sha256,
                                   [c.seen for c in s.chunks], s.tensors)
                ok &= s.whole is True
            lines.append(f"  {s.name}: {gib(s.fetched)} downloaded for {gib(s.size)} ({gib(s.refetched)} of it again): {status}")
            s.close()
        if self.cache.failure:
            lines.append(f"  first failure: {self.cache.failure}")
        return ok, lines


def common(ap):
    ap.add_argument("--cache", default=os.path.join(HERE, "build", "stream"))
    ap.add_argument("--window", type=float, default=8.0, help="GiB of chunks kept on the disk at most (default 8)")
    ap.add_argument("--jobs", type=int, default=8, help="downloads at once (default 8: Hugging Face takes a second to start each)")
    ap.add_argument("--allow-other", action="store_true")
    ap.add_argument("--base-url")
    ap.add_argument("--manifests", help="another folder of manifests")
    ap.add_argument("--pins", help="another streams.toml")


def progress(session, every=30.0, stop=None):
    while not stop.wait(every):
        stores = {id(s): s for s in session.stores.values()}.values()
        got, size = sum(s.fetched for s in stores), sum(s.size for s in stores)
        print(f"wstream: {gib(got)} downloaded of files of {gib(size)}, {gib(session.cache.used())} in the cache", file=sys.stderr, flush=True)


def run_mounted(pins, names, mnt, a, body, complete=lambda rc: not rc, verify=None, again=True):
    """Mount, run body(), complete the checks (downloading what they still need only if complete(rc)), run verify(session) while the
    folder is still there, unmount. `again`: the small tensors are read more than once, so they are kept to the end.
    (body's result, True if every byte that was read is proved, verify's result or None if it didn't run)."""
    sess = Session(pins, names, mnt, a)
    sess.cache.again = again
    sess.start()
    stop = threading.Event()
    threading.Thread(target=progress, args=(sess, 30.0, stop), daemon=True).start()
    rc = checked = None
    try:
        rc = body()
        if complete(rc) and sess.settle() and verify:
            checked = verify(sess)
    finally:
        stop.set()
        unmount(sess.fuse.mnt)
        ok, lines = sess.finish()
        print("wstream: what was read, and how it was checked:")
        print("\n".join(lines))
    return rc, ok, checked


def cmd_mount(a):
    pins = Pins(a.pins)
    names = list(pins.pack(a.pack).get("stream", {}).values())
    done = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: done.set())

    def body():
        print(f"wstream: {', '.join(pins.mount_name(n) for n in names)} at {a.mountpoint}; stop with Ctrl-C or fusermount3 -u", flush=True)
        while not done.wait(1.0) and os.path.ismount(a.mountpoint):
            pass
        return 1 if done.is_set() else None      # stopped by hand: nothing more is downloaded to finish the checks
    _, ok, _ = run_mounted(pins, names, a.mountpoint, a, body)
    return 0 if ok else 1


def fill(arg, values):
    for k, v in values.items():
        arg = arg.replace("{" + k + "}", v)
    return arg


def cmd_build(a):
    pins = Pins(a.pins)
    p = pins.pack(a.pack)
    out = os.path.abspath(a.out or os.path.join(HERE, p["out"]))
    if os.path.exists(out):
        raise Fail(f"{out} exists; move it aside first (nothing is overwritten)")
    work = os.path.join(a.cache, "work", a.pack)
    mnt = os.path.join(work, "mnt")
    values = {"out": out, "mnt": mnt, "here": HERE, "sums": os.path.join(work, "tensors.sha256")}
    for role, names in p.get("small", {}).items():
        d = os.path.join(work, role)
        print(f"== small files: {role}")
        fetch_small(pins, names, d, a.base_url)
        values[role] = d
    for role, fn in p.get("stream", {}).items():
        values[role] = os.path.join(mnt, pins.mount_name(fn))
    for role, prep in p.get("prepare", {}).items():
        path = os.path.join(HERE, prep["path"]) if not os.path.isabs(prep["path"]) else prep["path"]
        values[role] = path
        if not os.path.exists(path):
            print(f"== {role}")
            os.makedirs(os.path.dirname(path), exist_ok=True)          # build/stream isn't there yet in a fresh clone
            subprocess.run([fill(x, values) for x in prep["command"]], cwd=HERE, check=True)
    cmd = [fill(x, values) for x in p["command"]]
    env = dict(os.environ, **{k: fill(str(v), values) for k, v in p.get("env", {}).items()})
    names = list(p.get("stream", {}).values())
    print(f"== streaming {', '.join(pins.mount_name(n) for n in names)}: {gib(sum(pins.files[n]['size'] for n in names))}, "
          f"at most {a.window:g} GiB of it on the disk at once")
    print("== " + " ".join(cmd))

    def verify(sess):
        """The pack's own check, with the published tensors' checksums, so that it downloads nothing again."""
        sess.write_sums(values["sums"])
        venv = dict(os.environ, **{k: fill(str(v), values) for k, v in p.get("verify_env", {}).items()})
        return subprocess.run([fill(x, values) for x in p["verify"]], cwd=HERE, env=venv).returncode

    rc, ok, checked = run_mounted(pins, names, mnt, a, lambda: subprocess.run(cmd, cwd=HERE, env=env).returncode,
                                  complete=lambda rc: rc == 0 and os.path.exists(out), verify=verify if p.get("verify") else None,
                                  again=bool(p.get("verify")))
    if rc == 0 and not os.path.exists(out):
        print("wstream: the script wrote no pack (a plan only?), so the files weren't checked to their end")
        return 0
    if rc != 0:
        print(f"wstream: the pack's script failed (exit {rc})", file=sys.stderr)
        return rc or 1
    if not ok or checked:
        if os.path.exists(out):
            os.replace(out, out + ".unverified")
        why = "the downloaded bytes didn't check out" if not ok else f"the pack's own check failed (exit {checked})"
        print(f"wstream: {why}: {out} was renamed {os.path.basename(out)}.unverified; don't use it",
              file=sys.stderr)
        return 1
    print(f"wstream: {out} is built from bytes that match the pins")
    return 0


def cmd_fetch(a):
    pins = Pins(a.pins)
    for role, names in pins.pack(a.pack).get("small", {}).items():
        fetch_small(pins, names, a.dir, a.base_url)
    return 0


def cmd_plan(a):
    pins = Pins(a.pins)
    for name in [a.pack] if a.pack else pins.packs:
        p = pins.pack(name)
        big = list(p.get("stream", {}).values())
        n = sum({pins.files[f]["sha256"]: pins.files[f]["size"] for f in big}.values())   # a file named twice is read once
        print(f"{name}: downloads {n / 1e9:.1f} GB from {len(big)} large files, at least once; the pack itself about "
              f"{p.get('pack_gb', '?')} GB; disk: the pack, the --window (8 GiB) and the work folder ({p.get('work_gb', '?')} GB). "
              f"{p.get('note', '')}".rstrip())
    return 0


def cmd_check(a):
    """The pins against Hugging Face's API: the revision exists, and each file there has the pinned size and checksum."""
    pins = Pins(a.pins)
    names = None
    if a.pack:
        p = pins.pack(a.pack)
        names = set(p.get("stream", {}).values()) | {x for v in p.get("small", {}).values() for x in v}
    bad = 0
    for rid, r in pins.repos.items():
        files = {n: f for n, f in pins.files.items() if f["repo"] == rid and (names is None or n in names)}
        if not files:
            continue
        api = r["url"].replace("https://huggingface.co/", "https://huggingface.co/api/models/", 1) + f"/paths-info/{r['revision']}"
        body = urllib.parse.urlencode([("paths", f["path"]) for f in files.values()]).encode()
        req = _request(api, {"Content-Type": "application/x-www-form-urlencoded"})
        req.data = body
        with urllib.request.urlopen(req, timeout=60) as h:
            got = {e["path"]: e for e in json.load(h)}
        for n, f in files.items():
            e = got.get(f["path"])
            ok = e is not None and e.get("size") == f["size"] and (
                (e.get("lfs") or {}).get("oid") == f["sha256"] if f.get("sha256") else e.get("oid") == f["git_oid"])
            bad += not ok
            print(f"{'ok  ' if ok else 'DIFF'} {rid} {f['path']}" + ("" if ok else f": the repository has {json.dumps(e)}"))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("pack"); b.add_argument("--out"); common(b)
    m = sub.add_parser("mount"); m.add_argument("pack"); m.add_argument("mountpoint"); common(m)
    f = sub.add_parser("fetch"); f.add_argument("pack"); f.add_argument("dir"); f.add_argument("--base-url"); f.add_argument("--pins")
    p = sub.add_parser("plan"); p.add_argument("pack", nargs="?"); p.add_argument("--pins")
    c = sub.add_parser("check"); c.add_argument("pack", nargs="?"); c.add_argument("--pins")
    mf = sub.add_parser("manifest"); mf.add_argument("file"); mf.add_argument("out"); mf.add_argument("--sha256")
    a = ap.parse_args()
    try:
        return {"build": cmd_build, "mount": cmd_mount, "fetch": cmd_fetch, "plan": cmd_plan, "check": cmd_check,
                "manifest": cmd_manifest}[a.cmd](a) or 0
    except Fail as e:
        print(f"wstream: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("wstream: stopped", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
