#!/usr/bin/env python3
"""Turn a published set of raw BF16 logits into a recording Radiance's --kld-ref reads (docs/KL.md).

    kld_import.py OUTDIR [--url BASE | --dir FOLDER] [--cases ID,ID] [--top 512]

For the layout of huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits (the default): corpus/all-cases.json holds the token ids,
reference/CASE.f32 one row of f32 logits for each token, vocab.json the ids that are real tokens, manifest.json the checksums. Each file is
read as a stream, checked against its SHA-256 and not kept: 32 GB in, about 4 KB a position out. The wiki2_* cases start with a 55-token
template that is not scored. The last row of a case predicts nothing in the text and is dropped. Don't run it beside a timed test."""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

import numpy as np

BASE = "https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits/resolve/main"
PREFIX = 55


class Stream:
    """A URL read from start to end; a dropped or stalled connection is taken up again where it stopped."""

    def __init__(self, url):
        self.url, self.at, self.end, self.r = url, 0, None, None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.r:
            self.r.close()

    def read(self, n=None):
        for wait in (2, 5, 15, 30, 60, 120, None):
            if self.end is not None and self.at >= self.end:
                return b""
            try:
                if not self.r:
                    q = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-"})
                    self.r = urllib.request.urlopen(q, timeout=60)
                    if self.at and self.r.status != 206:
                        raise SystemExit("the server can't continue a file")
                    if self.r.headers.get("Content-Length"):
                        self.end = self.at + int(self.r.headers["Content-Length"])
                b = self.r.read(min(n, 1 << 22)) if n else self.r.read()
                if not b and self.end is not None and self.at < self.end:
                    raise OSError("ended early")
                self.at += len(b)
                return b
            except OSError as e:                       # URLError and timeouts are OSErrors
                self.r = None
                if wait is None:
                    raise
                print(f"{self.url.rsplit('/', 1)[1]}: {e} at byte {self.at}; again in {wait} s", flush=True)
                time.sleep(wait)


def rows_of(stream, n, width, block=32):
    """Yields the n rows in blocks, and returns the digest of every byte read."""
    h, size = hashlib.sha256(), width * 4
    for at in range(0, n, block):
        want = min(block, n - at) * size
        buf = bytearray()
        while len(buf) < want:
            part = stream.read(want - len(buf))
            if not part:
                raise SystemExit(f"the file ends {want - len(buf)} bytes early")
            buf += part
        h.update(buf)
        yield at, np.frombuffer(bytes(buf), "<f4").reshape(-1, width)
    assert not stream.read(1), "the file is longer than its shape"
    yield h.hexdigest(), None


def reduce_rows(x, valid, nxt, top):
    """Rows of raw logits -> (ids, log p, [nll of the next token, entropy, mass outside the top])."""
    v = x[:, valid].astype(np.float64)
    assert np.isfinite(v).all(), "a logit isn't finite"
    v -= v.max(1, keepdims=True)
    v -= np.log(np.exp(v).sum(1, keepdims=True))
    r = np.arange(len(v))[:, None]
    i = np.argpartition(-v, top, axis=1)[:, :top]
    i = i[r, np.argsort(-v[r, i], axis=1, kind="stable")]
    p = np.exp(v)
    inside = np.zeros_like(v, bool)
    inside[r, i] = True
    at = np.searchsorted(valid, nxt)
    assert (valid[np.minimum(at, len(valid) - 1)] == nxt).all(), "the text holds an id outside the vocabulary"
    return valid[i], v[r, i], np.stack([-v[r[:, 0], at], -(p * v).sum(1), np.where(inside, 0, p).sum(1)], 1)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("out")
    a.add_argument("--url", default=BASE)
    a.add_argument("--dir")
    a.add_argument("--cases")
    a.add_argument("--top", type=int, default=512)
    a = a.parse_args()

    def get(name):
        return open(os.path.join(a.dir, name), "rb") if a.dir else Stream(f"{a.url}/{name}")

    cases = json.load(get("corpus/all-cases.json"))["cases"]
    shapes = {c["id"]: c for c in json.load(get("reference/manifest.json"))["cases"]}
    valid = np.array(json.load(get("vocab.json"))["valid_token_ids"], np.int64)
    sums = json.dumps(json.load(get("manifest.json")))
    if a.cases:
        cases = [c for c in cases if c["id"] in a.cases.split(",")]
    assert cases, "no such case"
    os.makedirs(a.out, exist_ok=True)
    assert not os.path.exists(a.out + "/kld.json"), f"{a.out} holds a finished recording"
    docs, row0, width = [], 0, shapes[cases[0]["id"]]["shape"][1]
    with open(a.out + "/tokens.i32", "wb") as ft, open(a.out + "/top.bin", "wb") as fb, open(a.out + "/rows.f32", "wb") as fr:
        for c in cases:
            ids, (n, w) = np.array(c["token_ids"], np.int64), shapes[c["id"]]["shape"]
            assert n == len(ids) and w == width, f"{c['id']}: {n} rows for {len(ids)} tokens"
            first, nll, hit = PREFIX if c["id"].startswith("wiki2_") else 0, 0.0, 0
            with get(f"reference/{c['id']}.f32") as s:
                for at, x in rows_of(s, n, width):
                    if x is None:
                        assert at in sums, f"{c['id']}: its SHA-256 isn't in the publisher's list"
                        break
                    lo, hi = max(first - at, 0), min(len(x), n - 1 - at)
                    if hi <= lo:
                        continue
                    nxt = ids[at + lo + 1:at + hi + 1]
                    i, lp, r = reduce_rows(x[lo:hi], valid, nxt, a.top)
                    e = np.empty(i.shape, [("id", "<i4"), ("lp", "<f4")])
                    e["id"], e["lp"] = i, lp
                    fb.write(e.tobytes())
                    fr.write(r.astype("<f4").tobytes())
                    nll += r[:, 0].sum()
                    hit += (i[:, 0] == nxt).sum()
            ids.astype("<i4").tofile(ft)
            rows = n - 1 - first
            docs.append({"source": c["id"], "tokens": n, "score_from": first, "row0": row0})
            row0 += rows
            print(f"{c['id']}: {rows} rows, checksum right; next token guessed {100 * hit / rows:.1f} %, mean loss {nll / rows:.3f}", flush=True)
    m = {"format": "radiance-kld-top-1", "model": "Qwen/Qwen3.8-Flash-Next (BF16, exllamav3)", "corpus": "jyohukuchan/qwen38-flash-next-bf16-logits",
         "corpus_fnv1a64": "0", "n_vocab": width, "top": a.top, "rows": row0, "docs": docs}
    json.dump(m, open(a.out + "/kld.json", "w"))
    print(f"{a.out}: {len(docs)} documents, {row0} rows")


if __name__ == "__main__":
    sys.exit(main())
