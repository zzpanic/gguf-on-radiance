#!/usr/bin/env python3
"""The maintainer's permissions to store a GGUF tensor in another format (rewrites.toml).

Weights are served as published (AGENTS.md): the expected path for a type with no kernel is a kernel that reads its GGUF
encoding. Storing a tensor in another format is the exception, and only where rewrites.toml names the model, the tensors
and both formats, entered with the maintainer's explicit permission for that model and tensor type. Two kinds:

- exact: a format of the same width in which every value decodes to the same number (+0 and -0 equal; a NaN or an
  infinity anywhere fails).
- lossy: a small loss of precision for a format the R9700 runs faster. The entry names where its KL score against the
  original, with and without the conversion, and its served speed gain are recorded; it is its own commit, apart from
  other speed changes (docs/OPTIMISING.md, rule 4). Any value that is finite in the GGUF must stay finite.

tools/skeleton.py applies a permitted float conversion; the pack round trip (tools/pack_roundtrip.py) checks each converted
tensor against its entry, and fails every tensor stored in another type or format that no entry names.

  python3 tools/rewrites.py check [rewrites.toml]     # validate the file; exit 1 on a bad entry"""
import fnmatch
import math
import os
import struct
import sys
import tomllib

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(HERE, "rewrites.toml")

# Bits a value. Block formats are named by their GGUF type and added when a permitted case needs them, with a decode of both
# sides in the round trip: until then a block format in an entry is refused here.
WIDTH = {"f32": 32, "f16": 16, "bf16": 16}
FIELDS = ("model", "tensor", "kind", "from", "to", "approved", "note")
LOSSY = ("kl", "speed")      # where the KL scores and the served gain are recorded


class Bad(Exception):
    pass


def load(path=DEFAULT):
    """The entries of rewrites.toml, each checked; [] when the file has none. Raises Bad on a malformed entry."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    extra = set(doc) - {"rewrite"}
    if extra:
        raise Bad(f"{path}: unknown keys {sorted(extra)}; entries go under [[rewrite]]")
    out = []
    for i, e in enumerate(doc.get("rewrite", [])):
        where = f"{path}: rewrite {i + 1}"
        need = FIELDS + (LOSSY if e.get("kind") == "lossy" else ())
        missing = [k for k in need if not str(e.get(k, "")).strip()]
        if missing:
            raise Bad(f"{where}: missing {', '.join(missing)}")
        if set(e) - set(need):
            raise Bad(f"{where}: unknown fields {sorted(set(e) - set(need))}")
        if e["kind"] not in ("exact", "lossy"):
            raise Bad(f"{where}: kind is 'exact' or 'lossy', not '{e['kind']}'")
        a, b = e["from"], e["to"]
        if a not in WIDTH or b not in WIDTH:
            raise Bad(f"{where}: '{a}' to '{b}': only {', '.join(WIDTH)} are known; a block format needs the round trip "
                      "to decode it first")
        if a == b:
            raise Bad(f"{where}: '{a}' to itself is no rewrite")
        if e["kind"] == "exact" and WIDTH[a] != WIDTH[b]:
            raise Bad(f"{where}: '{a}' ({WIDTH[a]} bits) to '{b}' ({WIDTH[b]} bits): an exact rewrite keeps the width")
        out.append(dict(e))
    return out


def find(entries, model, tensor, frm, to):
    """The entry that permits storing GGUF tensor TENSOR of MODEL as TO in place of FRM, or None."""
    for e in entries:
        if e["model"] == model and fnmatch.fnmatchcase(tensor, e["tensor"]) and e["from"] == frm and e["to"] == to:
            return e
    return None


def entry_for(entries, model, tensor, frm):
    """The entry that converts GGUF tensor TENSOR of MODEL from FRM, whatever its target, or None."""
    for e in entries:
        if e["model"] == model and fnmatch.fnmatchcase(tensor, e["tensor"]) and e["from"] == frm:
            return e
    return None


def for_model(entries, model):
    return [e for e in entries if e["model"] == model]


def values(data, dtype):
    n = len(data) // (WIDTH[dtype] // 8)
    if dtype == "f32":
        return struct.unpack(f"<{n}f", data)
    if dtype == "f16":
        return struct.unpack(f"<{n}e", data)
    if dtype == "bf16":
        wide = bytearray(n * 4)
        wide[2::4], wide[3::4] = data[0::2], data[1::2]
        return struct.unpack(f"<{n}f", bytes(wide))
    raise ValueError(dtype)


def encode(vals, dtype, kind):
    """VALS in DTYPE, rounded to nearest even. exact: raise Bad at the first value that changes; lossy: at the first value
    that is finite in VALS and not in DTYPE. A NaN or infinity in VALS fails an exact rewrite."""
    if dtype == "f32":
        out = struct.pack(f"<{len(vals)}f", *vals)
    elif dtype == "f16":
        try:
            out = struct.pack(f"<{len(vals)}e", *vals)
        except OverflowError as e:
            raise Bad(f"a value is beyond f16's range: {e}") from None
    else:
        out = bytearray()
        for (w,) in struct.iter_unpack("<I", struct.pack(f"<{len(vals)}f", *vals)):
            if (w & 0x7F800000) != 0x7F800000:
                w += 0x7FFF + ((w >> 16) & 1)
            out += struct.pack("<H", (w >> 16) & 0xFFFF)
        out = bytes(out)
    got = values(out, dtype)
    why = same(vals, got) if kind == "exact" else finite(vals, got)
    if why:
        raise Bad(why)
    return out


def finite(want, got):
    """'' when every value that is finite in WANT is finite in GOT, else the reason."""
    if len(want) != len(got):
        return f"{len(got)} values, the source {len(want)}"
    for i, (w, g) in enumerate(zip(want, got)):
        if math.isfinite(w) and not math.isfinite(g):
            return f"value {i} is {w!r} in the source and {g} converted"
    return ""


def same(want, got):
    """'' when every value of GOT is the same number as WANT's (+0 equal to -0), else the reason. NaN and infinities fail."""
    if len(want) != len(got):
        return f"{len(got)} values, the source {len(want)}"
    for i, (w, g) in enumerate(zip(want, got)):
        if not (math.isfinite(w) and math.isfinite(g)):
            return f"value {i} is {w} in the source and {g} rewritten: a NaN or infinity fails a rewrite"
        if w != g:
            return f"value {i} is {w!r} in the source and {g!r} rewritten: not the same number"
    return ""


def main():
    if len(sys.argv) < 2 or sys.argv[1] != "check":
        sys.exit(__doc__.splitlines()[-1].strip())
    path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT
    try:
        n = len(load(path))
    except (Bad, tomllib.TOMLDecodeError) as e:
        sys.exit(f"rewrites: {e}")
    print(f"rewrites: {n} permitted")


if __name__ == "__main__":
    main()
