"""A q6_K tensor to floats and floats to bf16, in numpy, for tests/rerank_ref_test.py."""
import numpy


def bf16(a):
    u = a.astype("<f4").view("<u4")
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16                          # round to nearest even
    return u.astype("<u2").tobytes()


def dequant_q6k(raw):
    b = numpy.frombuffer(raw, numpy.uint8).reshape(-1, 210)
    ql, qh, sc = b[:, :128], b[:, 128:192], b[:, 192:208].view(numpy.int8)
    d = b[:, 208:210].copy().view("<f2").astype("f4")                      # [n,1]
    out = numpy.empty((b.shape[0], 256), "f4")
    for h in range(2):                                                    # two halves of 128 values
        l, hh, s = ql[:, 64*h:64*h+64], qh[:, 32*h:32*h+32], sc[:, 8*h:8*h+8]
        parts = [(l[:, :32] & 15) | (((hh >> 0) & 3) << 4), (l[:, 32:] & 15) | (((hh >> 2) & 3) << 4),
                 (l[:, :32] >> 4) | (((hh >> 4) & 3) << 4), (l[:, 32:] >> 4) | (((hh >> 6) & 3) << 4)]
        for k, q in enumerate(parts):                                     # 32 values each, scales per 16
            q = q.astype("i4") - 32
            for half in range(2):
                sl = slice(16 * half, 16 * half + 16)
                out[:, 128*h + 32*k + 16*half: 128*h + 32*k + 16*half + 16] = q[:, sl] * s[:, 2*k + half, None] * d
    return out.reshape(-1)
