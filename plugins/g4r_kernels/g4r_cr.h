/* g4r_cr.h -- correctly rounded sums for G4R_CR: every output is the bf16 (or f32) nearest to the exact sum of its products.
 *
 * What "exact" means here: the products x[k] * w[k] of the engine's bf16 activations, widened to f32 (exact), and the
 * GGUF's weights as ggml's reference dequantization gives them in f32 (our decoders give the same bits). Their sum in
 * real numbers, rounded once to the output format, round to nearest even. No other result is allowed, so the bits don't
 * depend on the order of the sum: not on how many token rows a pass has, the K chunking, the waves a block, or which
 * kernel form runs. A kernel's own error is then the one rounding of its output and nothing else.
 *
 * How: each lane keeps Dot2 (Ogita, Rump and Oishi, "Accurate sum and dot product", SIAM J. Sci. Comput. 26, 2005):
 * the product split exactly by an FMA (p + pl = x w), the running sum s kept error-free by TwoSum (s + e = s' + p), the
 * pieces lost (e + pl) summed in f32 as c. So the exact sum is X = s + T with T the exact sum of the pieces, and c is T
 * computed in f32. The wave adds its lanes the same way (merge, symmetric in its two inputs, so every lane of an xor
 * butterfly ends with the same bits). Alongside, `a` sums |e| + |pl|, from which a bound on |c - T| follows:
 *   each piece's f32 add errs by at most u |t| (u = 2^-24), and any order of summing n pieces by gamma_n sum |t|, so
 *   |c - T| <= gamma_n (1 + u) A, with A = sum (|e| + |pl|) and the computed a >= A (1 - gamma_n). For n u < 2^-10
 *   that is below 1.004 n u a; we use E = (n + 8) 2^-23 a, twice that, plus n 2^-124 for products that underflow
 *   (their FMA residual is not exact there).
 * The output is certain when both ends of [s + c - E, s + c + E] round to the same value (checked in f64, with the f64
 * rounding added to E). Otherwise -- about one output in ten million for bf16, more for f32 logits -- the caller sums
 * that output again in f64 (products exact in 53 bits, double TwoSum), which leaves an error of about n^2 2^-106 of the
 * sum of |products|, and rounds it through round-to-odd, so that one is correctly rounded too unless the exact sum lies
 * within that of a rounding boundary.
 *
 * Built for the host as well, for tests/cr_check.cpp, which holds every function here against an exact (integer)
 * sum. Nothing here may be contracted or reassociated: the kernels build with -ffp-contract=off, and the pragma below
 * keeps it so even under -DG4R_FMA. */
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(__HIP__)
#define G4R_CR_HD __host__ __device__ __forceinline__
#else
#define G4R_CR_HD inline
#endif

namespace g4r_cr {

#ifdef __clang__
#pragma clang fp contract(off)
#endif

G4R_CR_HD uint32_t f2u(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
G4R_CR_HD float u2f(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
G4R_CR_HD uint64_t d2u(double d) { uint64_t u; __builtin_memcpy(&u, &d, 8); return u; }
G4R_CR_HD double u2d(uint64_t u) { double d; __builtin_memcpy(&d, &u, 8); return d; }

/* Knuth's TwoSum: s = fl(a + b), e = (a + b) - s exactly, for any order of |a| and |b|. */
G4R_CR_HD void two_sum(float a, float b, float& s, float& e) {
    s = a + b;
    const float bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}
G4R_CR_HD void two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    const double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

/* A lane's (or a wave's) running sum: X = s + c, within bound(a). */
struct Acc {
    float s, c, a;
};
G4R_CR_HD Acc zero() { return Acc{ 0.0f, 0.0f, 0.0f }; }

/* z += x w. */
G4R_CR_HD void add_prod(Acc& z, float x, float w) {
    const float p = x * w;
    const float pl = __builtin_fmaf(x, w, -p);
    float s, e;
    two_sum(z.s, p, s, e);
    z.s = s;
    z.c = z.c + (e + pl);
    z.a = z.a + (__builtin_fabsf(e) + __builtin_fabsf(pl));
}

/* z += o; merge(a, b) and merge(b, a) give the same bits. */
G4R_CR_HD Acc merge(const Acc& z, const Acc& o) {
    float s, e;
    two_sum(z.s, o.s, s, e);
    return Acc{ s, (z.c + o.c) + e, (z.a + o.a) + __builtin_fabsf(e) };
}

/* For f32 outputs (the output layer): f32's own rounding step is 2^16 times finer than bf16's, so the pieces c sums are
 * summed error-free as well (two_sum into c), and only what that loses is summed in f32 (cc), within bound(a). Then
 * X = s + c + T' with |cc - T'| <= bound(a), and a is about n u^2 of the sum of |products|, not n u. */
struct Acc3 {
    float s, c, cc, a;
};
G4R_CR_HD Acc3 zero3() { return Acc3{ 0.0f, 0.0f, 0.0f, 0.0f }; }
G4R_CR_HD void add_prod(Acc3& z, float x, float w) {
    const float p = x * w;
    const float pl = __builtin_fmaf(x, w, -p);
    float s, e, t, te, c, e2;
    two_sum(z.s, p, s, e);
    two_sum(e, pl, t, te);
    two_sum(z.c, t, c, e2);
    z.s = s;
    z.c = c;
    z.cc = z.cc + (te + e2);
    z.a = z.a + (__builtin_fabsf(te) + __builtin_fabsf(e2));
}
G4R_CR_HD Acc3 merge(const Acc3& z, const Acc3& o) {
    float s, e, c1, e1, c, e2;
    two_sum(z.s, o.s, s, e);
    two_sum(z.c, o.c, c1, e1);
    two_sum(c1, e, c, e2);
    return Acc3{ s, c, (z.cc + o.cc) + (e1 + e2), (z.a + o.a) + (__builtin_fabsf(e1) + __builtin_fabsf(e2)) };
}

/* f64 for the outputs the f32 sum can't decide. */
struct Acc64 {
    double s, c;
};
G4R_CR_HD Acc64 zero64() { return Acc64{ 0.0, 0.0 }; }
G4R_CR_HD void add_prod(Acc64& z, float x, float w) {
    const double p = (double)x * (double)w;              /* 24 + 24 bits: exact */
    double s, e;
    two_sum(z.s, p, s, e);
    z.s = s;
    z.c = z.c + e;
}
G4R_CR_HD Acc64 merge(const Acc64& z, const Acc64& o) {
    double s, e;
    two_sum(z.s, o.s, s, e);
    return Acc64{ s, (z.c + o.c) + e };
}

/* The nearest bf16, ties to even, of a finite double, as bf16 bits; the f32 exponent range (|v| below 2^-126 rounds as
 * a float first: those outputs are not certain, see cert_bf16). */
G4R_CR_HD uint16_t rne_bf16(double v) {
    if (v != v) return 0x7fc0u;
    const double a = __builtin_fabs(v);
    if (a < 0x1p-126) {
        const uint32_t u = f2u((float)v);
        return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    uint64_t b = d2u(v);
    b += 0x00000fffffffffffull + ((b >> 45) & 1ull);     /* 52 - 7 = 45 bits go: half of 2^45, less one, then the even bit */
    b &= ~0x00001fffffffffffull;
    return (uint16_t)(f2u((float)u2d(b)) >> 16);          /* 8 significant bits: the float is exact (or inf) */
}
G4R_CR_HD float rne_f32(double v) { return (float)v; }

/* s + r rounded to odd in a double: the nearest double, or, when s + r isn't one, the odd one of the two around it.
 * Rounding that once more, to a format of at most 51 bits, gives the nearest value of the exact s + r. */
G4R_CR_HD double round_odd(double s, double r) {
    double v, e;
    two_sum(s, r, v, e);
    if (e == 0.0 || (d2u(v) & 1ull)) return v;
    const uint64_t b = d2u(v);
    /* one step toward e: up in magnitude when e has v's sign */
    const bool away = (e > 0.0) == (v > 0.0);
    return u2d(away ? b + 1 : b - 1);
}

/* The bound E on |X - (s + c)| after n products and the merges of a wave. */
G4R_CR_HD double bound(const Acc& z, int n) {
    return (double)(n + 8) * 0x1p-23 * (double)z.a + (double)n * 0x1p-124;
}

/* The output of a finished sum, and whether it is certain. f64 rounding of the endpoints is folded into E. */
G4R_CR_HD bool cert_bf16(const Acc& z, int n, uint16_t& out) {
    if (!__builtin_isfinite(z.s) || !__builtin_isfinite(z.c)) {           /* an inf or a NaN among the products: as the plain sum */
        const float v = z.s + z.c;
        const uint32_t u = f2u(v);
        out = v != v ? (uint16_t)((u | 0x400000u) >> 16) : (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        return true;
    }
    const double X = (double)z.s + (double)z.c;
    const double E = bound(z, n) + __builtin_fabs(X) * 0x1p-50;
    out = rne_bf16(X);
    if (z.a == 0.0f) return true;                                /* every product and sum exact: X is the sum */
    if (__builtin_fabs(X) - E < 0x1p-120 && X != 0.0) return false;   /* near f32's denormals */
    return rne_bf16(X - E) == out && rne_bf16(X + E) == out;
}
G4R_CR_HD bool cert_f32(const Acc& z, int n, float& out) {
    if (!__builtin_isfinite(z.s) || !__builtin_isfinite(z.c)) {
        out = z.s + z.c;
        return true;
    }
    const double X = (double)z.s + (double)z.c;
    const double E = bound(z, n) + __builtin_fabs(X) * 0x1p-50;
    out = rne_f32(X);
    if (z.a == 0.0f) return true;
    if (__builtin_fabs(X) - E < 0x1p-120 && X != 0.0) return false;
    return rne_f32(X - E) == out && rne_f32(X + E) == out;
}
G4R_CR_HD bool cert_f32(const Acc3& z, int n, float& out) {
    if (!__builtin_isfinite(z.s) || !__builtin_isfinite(z.c) || !__builtin_isfinite(z.cc)) {
        out = (z.s + z.c) + z.cc;
        return true;
    }
    double X, r;
    two_sum((double)z.s, (double)z.c, X, r);                   /* exact: X + r = s + c */
    r = r + (double)z.cc;
    X = X + r;
    const double E = ((double)(n + 8) * 0x1p-23 * (double)z.a + (double)n * 0x1p-124) + __builtin_fabs(X) * 0x1p-50;
    out = rne_f32(X);
    if (z.a == 0.0f) return true;
    if (__builtin_fabs(X) - E < 0x1p-120 && X != 0.0) return false;
    return rne_f32(X - E) == out && rne_f32(X + E) == out;
}
G4R_CR_HD uint16_t final_bf16(const Acc64& z) {
    if (!__builtin_isfinite(z.s)) return rne_bf16(z.s);
    return rne_bf16(round_odd(z.s, z.c));
}
G4R_CR_HD float final_f32(const Acc64& z) {
    if (!__builtin_isfinite(z.s)) return (float)z.s;
    return (float)round_odd(z.s, z.c);
}


}  /* namespace g4r_cr */
