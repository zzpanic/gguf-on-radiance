/* tests/exact_sum.h -- a sum of doubles with no rounding at all, rounded once at the end: the reference for G4R_CR's checks
 * (tests/cr_check.cpp on the CPU, tests/cr_gpu_check.cpp on the card). Every product of a bf16 and an f32 is exact in a double,
 * so the exact sum of a row's products is an integer multiple of 2^-352, held in 704 bits. */
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

struct Exact {
    static constexpr int kLimbs = 22, kBias = 352;           /* 704 bits, LSB 2^-352 */
    uint64_t pos[kLimbs] = {}, neg[kLimbs] = {};
    static void add_mag(uint64_t* a, uint64_t m, int bit) {  /* a += m 2^bit, limbs of 32 bits held in 64 */
        int li = bit / 32, sh = bit % 32;
        unsigned __int128 v = (unsigned __int128)m << sh;
        while (v) {
            a[li] += (uint64_t)(v & 0xffffffffu);
            v >>= 32;
            ++li;
        }
        for (int i = 0; i + 1 < kLimbs; ++i) {               /* carries */
            a[i + 1] += a[i] >> 32;
            a[i] &= 0xffffffffu;
        }
    }
    void add(double d) {
        if (d == 0.0) return;
        int e;
        const double f = std::frexp(std::fabs(d), &e);       /* |d| = f 2^e, f in [0.5, 1) */
        const uint64_t m = (uint64_t)std::ldexp(f, 53);      /* exact */
        const int bit = e - 53 + kBias;
        if (bit < 0 || bit > kLimbs * 32 - 100) { std::fprintf(stderr, "exact: out of range\n"); std::exit(2); }
        add_mag(d > 0 ? pos : neg, m, bit);
    }
    /* The sum rounded once, to nearest even, to a significand of p bits (normal range only). */
    double round(int p) const {
        uint64_t mag[kLimbs];
        int cmp = 0;
        for (int i = kLimbs - 1; i >= 0 && !cmp; --i) cmp = pos[i] > neg[i] ? 1 : pos[i] < neg[i] ? -1 : 0;
        if (!cmp) return 0.0;
        const uint64_t* a = cmp > 0 ? pos : neg;
        const uint64_t* b = cmp > 0 ? neg : pos;
        int64_t br = 0;
        for (int i = 0; i < kLimbs; ++i) {
            int64_t v = (int64_t)a[i] - (int64_t)b[i] - br;
            br = v < 0;
            if (v < 0) v += (int64_t)1 << 32;
            mag[i] = (uint64_t)v;
        }
        auto bitat = [&](int k) -> int { return k < 0 ? 0 : (int)((mag[k / 32] >> (k % 32)) & 1u); };
        int top = kLimbs * 32 - 1;
        while (!bitat(top)) --top;
        uint64_t sig = 0;
        for (int k = top; k > top - p; --k) sig = (sig << 1) | (uint64_t)bitat(k);
        const int g = bitat(top - p);
        bool sticky = false;
        for (int k = top - p - 1; k >= 0 && !sticky; --k) sticky = bitat(k);
        if (g && (sticky || (sig & 1u))) ++sig;
        const double v = std::ldexp((double)sig, top - p + 1 - kBias);
        return cmp > 0 ? v : -v;
    }
};
/* The bits of a value with at most 8 significant bits (Exact::round(8)) as a bf16. */
inline uint16_t exact_bf16_bits(double v) {
    const float f = (float)v;
    uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}
