#!/usr/bin/env python3
"""The inputs of a NemoChonk-Nano pack with GGUF experts: Mistral's release without the trunk's routed experts, and the recipe.

  python3 tools/nemochonk.py fetch DIR            fetch the release, the trunk's experts left as holes (DIR/*.safetensors are sparse
                                                  files of their full length, so every offset in their headers still holds)
  python3 tools/nemochonk.py fetch DIR --headers  only the headers: enough for a plan (rad-convert --plan-only)
  python3 tools/nemochonk.py recipe DIR BASE.recipe GGUF_PATH > OUT
                                                  BASE.recipe's rules, after one rule a routed-expert layer that reads it from the GGUF

The GGUF numbers blocks (a mixer and the FFN behind it, 40); the engine names a block's tensors by its mixer's place in Mistral's
hybrid_layer_pattern (72 places). The recipe states both."""
import argparse
import json
import os
import re
import struct
import sys
import time
import urllib.request

REPO = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/"
REVISION = "main"
SMALL = ("params.json", "tekken.json", "consolidated.safetensors.index.json", "LICENSE.md")
EXPERT = re.compile(r"layers\.\d+\.experts\.\d+\.")
CHUNK, JOIN = 4 << 20, 1 << 20


def get(url, start=None, length=None):
    headers = {"User-Agent": "gguf-on-radiance"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start + length - 1}"
    reply = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
    if start is not None and reply.status != 206:
        sys.exit(f"nemochonk: {url}: the server ignored the byte range")
    return reply


def copy(url, out, start, length, pace):
    done, tries = 0, 0
    while done < length:
        try:
            with get(url, start + done, length - done) as reply:
                out.seek(start + done)
                while done < length:
                    t = time.time()
                    data = reply.read(min(CHUNK, length - done))
                    if not data:
                        break
                    out.write(data)
                    done += len(data)
                    tries = 0
                    if pace:
                        time.sleep(max(0.0, len(data) / (pace * 1e6) - (time.time() - t)))
        except OSError as e:
            tries += 1
            if tries > 20:
                raise
            print(f"  {e}; again from {start + done}", file=sys.stderr)
            time.sleep(5)


def fetch(args):
    os.makedirs(args.dir, exist_ok=True)
    base = REPO + args.revision + "/"
    for name in SMALL:
        with get(base + name) as reply, open(os.path.join(args.dir, name), "wb") as out:
            out.write(reply.read())
    with open(os.path.join(args.dir, SMALL[2])) as f:
        shards = sorted(set(json.load(f)["weight_map"].values()))
    total = 0
    for shard in shards:
        path = os.path.join(args.dir, shard)
        if os.path.exists(path):
            print(f"{shard}: already here")
            continue
        with get(base + shard, 0, 8) as reply:
            n = struct.unpack("<Q", reply.read())[0]
        with get(base + shard, 8, n) as reply:
            raw = reply.read()
        head = json.loads(raw)
        tensors = {k: v["data_offsets"] for k, v in head.items() if k != "__metadata__"}
        size = 8 + n + max(b for _, b in tensors.values())
        runs = []
        for a, b in sorted(o for k, o in tensors.items() if not EXPERT.match(k)):
            if runs and a - runs[-1][1] <= JOIN:
                runs[-1][1] = max(b, runs[-1][1])
            else:
                runs.append([a, b])
        want = sum(b - a for a, b in runs)
        total += want
        with open(path + ".part", "wb") as out:
            out.truncate(size)
            out.write(struct.pack("<Q", n) + raw)
            if not args.headers:
                print(f"{shard}: {want / 1e9:.2f} of {size / 1e9:.2f} GB in {len(runs)} pieces", flush=True)
                for a, b in runs:
                    copy(base + shard, out, 8 + n + a, b - a, args.mbps)
        os.rename(path + ".part", path)
    print(f"done: {total / 1e9:.2f} GB {'to fetch without --headers' if args.headers else 'fetched'}")


def recipe(args):
    with open(os.path.join(args.dir, "params.json")) as f:
        pattern = json.load(f)["hybrid_layer_pattern"]
    print("# NemoChonk-Nano: the trunk's routed experts from a GGUF (blk = its block number), the rest as in the recipe below.")
    block = -1
    for i, c in enumerate(pattern):
        if c in "M*":
            block += 1
        elif c == "E":
            for part in ("gate_up", "down"):
                print(f"blk.{i - 1}.ffn_{part}_exps.*.weight ggufimport src={args.gguf} blk={block}")
    print()
    with open(args.base) as f:
        sys.stdout.write(f.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("fetch")
    p.add_argument("dir")
    p.add_argument("--headers", action="store_true")
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--mbps", type=float, default=0, help="at most this many MB a second")
    p.set_defaults(run=fetch)
    p = sub.add_parser("recipe")
    p.add_argument("dir")
    p.add_argument("base")
    p.add_argument("gguf")
    p.set_defaults(run=recipe)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
