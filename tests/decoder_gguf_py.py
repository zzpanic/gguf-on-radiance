#!/usr/bin/env python3
"""The device decoders of g4r_kernels.hip against gguf-py's dequantisers (llama.cpp's own Python package, `pip install gguf numpy`),
bit for bit, where no llama.cpp library is at hand (a cloud container). tests/decoder_check.sh, against libggml-base.so, stays the
check that counts; this one is its stand-in. gguf-py is numpy in f32 with no fused multiply-add, as our build (-ffp-contract=off).

    python3 -I tests/decoder_check.py build
    g++ -DG4R_I8 -std=c++17 -O1 -ffp-contract=off -shared -fPIC -o build/dec/dec.so build/dec/dec.cpp
    VENV/bin/python tests/decoder_gguf_py.py [TYPE ...]      default: every type both know

Random blocks with a finite positive d (and dmin), as decoder_check.py makes them."""
import ctypes as C, os, random, struct, sys
import numpy as np
from gguf import quants, GGMLQuantizationType as Q

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(root, "tests"))
import decoder_check  # noqa: E402

SCALES = {"q2_K": (80, 82), "q3_K": (108, None), "q4_K": (0, 2), "q5_K": (0, 2), "q6_K": (208, None)}


def main(want):
    dec = C.CDLL(f"{root}/build/dec/dec.so")
    dec.g4r_decode.argtypes = [C.c_int, C.c_char_p, C.c_long, C.c_void_p]
    random.seed(1)
    bad = 0
    for name, (ours, gt, qk, bb) in decoder_check.TYPES.items():
        if want and name not in want:
            continue
        try:
            qt = Q(gt)
            quants.dequantize(np.zeros(bb, np.uint8), qt)
        except (ValueError, NotImplementedError, KeyError):
            print(f"{name:8} no gguf-py dequantiser, NOT CHECKED")
            continue
        n = 4096
        b = bytearray(random.randbytes(n * bb))
        at, at2 = SCALES.get(name, (0, None))
        for i in range(n):
            if name == "iq1_m":
                continue                       # its d is spread over four scale words; random ones are finite already
            b[i * bb + at:i * bb + at + 2] = struct.pack("<e", random.uniform(0.001, 2.0))
            if at2 is not None:
                b[i * bb + at2:i * bb + at2 + 2] = struct.pack("<e", random.uniform(0.001, 2.0))
        raw = bytes(b)
        got = (C.c_float * (n * qk))()
        dec.g4r_decode(ours, raw, n, got)
        ref = quants.dequantize(np.frombuffer(raw, np.uint8), qt).astype(np.float32).reshape(-1)
        a = np.frombuffer(bytes(got), np.float32)
        same = a.tobytes() == ref.tobytes()
        diff = int(np.sum(a.view(np.uint32) != ref.view(np.uint32)))
        bad += not same
        print(f"{name:8} {n} random blocks: {'bit-exact' if same else f'MISMATCH in {diff} of {a.size} values'}")
    print("FAILED" if bad else "all checked types bit-exact")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(set(sys.argv[1:])) else 0)
