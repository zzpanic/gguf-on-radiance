/* tests/cr_check.cpp -- G4R_CR's sums (plugins/g4r_kernels/g4r_cr.h) against an exact one, on the CPU.
 *
 *   g++ -O2 -std=c++17 -ffp-contract=off -I plugins/g4r_kernels tests/cr_check.cpp -o build/cr_check && build/cr_check
 *   (tests/cr_check.sh does this, with clang++ as well)
 *
 * The exact sum is an integer: every product of a bf16 and an f32 is exact in a double, and the doubles are added into a
 * fixed-point number 640 bits wide (2^-320 to 2^320) with no rounding at all, then rounded once to bf16 or f32. Each row
 * is summed the way the kernel sums it -- 32 lanes, each lane's own products in order, the lanes merged by an xor
 * butterfly -- and also in other orders: other lane counts, units handed out in other strides, K in chunks, the products
 * shuffled. Every order must give the exact result's bits, and every lane of the butterfly the same bits. Rows include
 * heavy cancellation and sums placed on, and a hair away from, a rounding boundary, so the f64 second pass runs too.
 * It also counts how often a plain f32 sum (the exact kernel's, in the same lane order) rounds to another bf16: the
 * differences G4R_CR removes. Exit status 0 when every check passes. */
#include "g4r_cr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

using namespace g4r_cr;

#include "exact_sum.h"

static uint16_t bf16_of(double v) {                          /* v has at most 8 significant bits */
    uint32_t u;
    const float f = (float)v;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}
static float bf16f(uint16_t h) { return u2f((uint32_t)h << 16); }

/* ---------------------------------------------------------------- rows */
struct Row {
    std::vector<float> x, w;
};
static float rbf16(std::mt19937_64& g, double sigma, double tiny_frac) {
    std::normal_distribution<double> nd(0.0, sigma);
    double v = nd(g);
    if (std::uniform_real_distribution<double>(0, 1)(g) < tiny_frac) v *= std::ldexp(1.0, -(int)(g() % 40));
    const uint32_t u = f2u((float)v);
    return u2f((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
}
/* Weights as the GGUF block types decode: an f16 scale times a small grid integer, less a min, in f32. */
static float rweight(std::mt19937_64& g, float d, float m) {
    const int q = (int)(g() % 64) - 32;
    return d * (float)q - m;
}
static Row make_row(std::mt19937_64& g, int K, int kind) {
    Row r;
    r.x.resize(K);
    r.w.resize(K);
    const double xs = kind == 3 ? 40.0 : 1.0;                /* kind 3: activations with large outliers */
    for (int k = 0; k < K; k += 32) {
        const float d = (float)std::ldexp(1.0 + (double)(g() % 1024) / 1024.0, -12 - (int)(g() % 6));
        const float m = (g() % 2) ? d * (float)(g() % 64) / 4.0f : 0.0f;
        for (int i = k; i < k + 32 && i < K; ++i) {
            r.x[i] = rbf16(g, (kind == 3 && g() % 64 == 0) ? xs : 1.0, 0.05);
            r.w[i] = rweight(g, d, m);
        }
    }
    if (kind == 1) {                                         /* heavy cancellation: the second half cancels the first */
        for (int k = 0; k < K / 2; ++k) {
            r.x[K / 2 + k] = -r.x[k];
            r.w[K / 2 + k] = r.w[k];
        }
        r.x[0] = rbf16(g, 1e-3, 0.0);                        /* ... all but a little */
    }
    if (kind == 2 || kind == 4) {                            /* pairs that cancel exactly, plus a bf16 midpoint */
        for (int k = 0; k + 1 < K; k += 2) {
            r.x[k + 1] = -r.x[k];
            r.w[k + 1] = r.w[k];
        }
        const uint16_t b = (uint16_t)(0x3f80u + (g() % 128));   /* in [1, 2) */
        const float mid = bf16f(b) + std::ldexp(1.0f, -8);   /* halfway to the next bf16: 9 bits, exact in f32 */
        r.x[K - 2] = 1.0f;
        r.w[K - 2] = mid;
        r.x[K - 1] = 0.0f;
        r.w[K - 1] = 0.0f;
        if (kind == 4) {                                     /* a hair to one side of it */
            r.x[K - 1] = (g() % 2) ? 1.0f : -1.0f;
            r.w[K - 1] = std::ldexp(1.0f, -40 - (int)(g() % 20));
        }
    }
    return r;
}

/* ---------------------------------------------------------------- the kernel's sums, in a given order */
struct Order {
    int lanes;          /* lanes the products are dealt to (32 in the kernel) */
    int unit;           /* products a unit (8 in the kernel's groups) */
    int chunk;          /* K chunk the lanes restart at (0: none) */
    bool shuffle;       /* each lane's products in a shuffled order */
    bool seq_merge;     /* lanes merged one after another, not by the butterfly */
};
static int g_fallbacks = 0, g_outputs = 0, g_fb16 = 0, g_out16 = 0;

template <bool F32>
static bool sum_row(const Row& r, const Order& o, std::mt19937_64& g, uint16_t& out16, float& out32, bool& lanes_agree) {
    const int K = (int)r.x.size();
    using A = typename std::conditional<F32, Acc3, Acc>::type;
    std::vector<A> lane(o.lanes, A{});
    std::vector<std::vector<int>> idx(o.lanes);
    const int ch = o.chunk ? o.chunk : K;
    for (int k0 = 0; k0 < K; k0 += ch)
        for (int u = 0; u * o.unit < std::min(ch, K - k0); ++u)
            for (int t = 0; t < o.unit && k0 + u * o.unit + t < K; ++t) idx[u % o.lanes].push_back(k0 + u * o.unit + t);
    for (int l = 0; l < o.lanes; ++l) {
        if (o.shuffle) std::shuffle(idx[l].begin(), idx[l].end(), g);
        for (int k : idx[l]) add_prod(lane[l], r.x[k], r.w[k]);
    }
    A z;
    lanes_agree = true;
    if (o.seq_merge || (o.lanes & (o.lanes - 1))) {
        z = lane[0];
        for (int l = 1; l < o.lanes; ++l) z = merge(z, lane[l]);
    } else {
        for (int m = o.lanes / 2; m >= 1; m >>= 1) {
            std::vector<A> nx(o.lanes);
            for (int l = 0; l < o.lanes; ++l) nx[l] = merge(lane[l], lane[l ^ m]);
            lane = nx;
        }
        for (int l = 1; l < o.lanes; ++l)
            lanes_agree &= std::memcmp(&lane[l], &lane[0], sizeof(A)) == 0;
        z = lane[0];
    }
    ++(F32 ? g_outputs : g_out16);
    const int n = K + 64;
    bool cert;
    if constexpr (F32) cert = cert_f32(z, n, out32);
    else cert = cert_bf16(z, n, out16);
    if (!cert) {
        ++(F32 ? g_fallbacks : g_fb16);
        std::vector<Acc64> l64(o.lanes, zero64());
        for (int l = 0; l < o.lanes; ++l)
            for (int k : idx[l]) add_prod(l64[l], r.x[k], r.w[k]);
        Acc64 zz = l64[0];
        for (int l = 1; l < o.lanes; ++l) zz = merge(zz, l64[l]);
        if (F32) out32 = final_f32(zz);
        else out16 = final_bf16(zz);
    }
    return cert;
}
/* The exact kernel's plain f32 sum in the kernel's order, for the count of differences. */
static float plain_sum(const Row& r) {
    float lane[32] = {};
    const int K = (int)r.x.size();
    for (int u = 0; u * 8 < K; ++u)
        for (int t = 0; t < 8; ++t) lane[u % 32] += r.x[u * 8 + t] * r.w[u * 8 + t];
    for (int m = 16; m >= 1; m >>= 1) {
        float nx[32];
        for (int l = 0; l < 32; ++l) nx[l] = lane[l] + lane[l ^ m];
        std::copy(nx, nx + 32, lane);
    }
    return lane[0];
}

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 3000;
    std::mt19937_64 g(20261225);
    const Order orders[] = {
        { 32, 8, 0, false, false },     /* the kernel, K staged whole */
        { 32, 8, 1024, false, false },  /* the kernel, K in chunks */
        { 32, 16, 0, false, false },    /* two groups a unit */
        { 64, 8, 0, false, false },     /* a wider "wave" */
        { 16, 32, 512, true, false },   /* shuffled within lanes */
        { 7, 8, 0, true, true },        /* odd lanes, merged one after another */
        { 1, 1, 0, false, true },       /* one lane: a plain left-to-right Dot2 */
    };
    const char* kinds[] = { "normal", "cancelling", "on a midpoint", "outliers", "beside a midpoint" };
    int bad = 0, disagree = 0, plain_diff = 0, plain_n = 0;
    for (int kind = 0; kind < 5; ++kind) {
        int kbad = 0, kfb = 0, kout = 0;
        const int fb0 = g_fallbacks, out0 = g_outputs, fb160 = g_fb16, out160 = g_out16;
        for (int i = 0; i < rows; ++i) {
            const int K = 256 << (g() % 6);                  /* 256 to 8192 */
            const Row r = make_row(g, K, kind);
            Exact ex;
            for (int k = 0; k < K; ++k) ex.add((double)r.x[k] * (double)r.w[k]);
            const double xb = ex.round(8), xf = ex.round(24);
            if (std::fabs(xf) < 0x1p-110 && xf != 0.0) continue;   /* the reference rounds in the normal range only */
            const uint16_t want16 = bf16_of(xb);
            const float want32 = (float)xf;
            for (const Order& o : orders) {
                uint16_t o16 = 0;
                float o32 = 0.0f;
                bool agree = true;
                sum_row<false>(r, o, g, o16, o32, agree);
                disagree += !agree;
                if (o16 != want16 && !(xb == 0.0 && (o16 & 0x7fffu) == 0)) {
                    if (kbad < 5) std::printf("  bf16 %s K=%d lanes=%d: got %04x want %04x\n", kinds[kind], K, o.lanes, o16, want16);
                    ++kbad;
                }
                sum_row<true>(r, o, g, o16, o32, agree);
                if (f2u(o32) != f2u(want32) && !(xf == 0.0 && o32 == 0.0f)) {
                    if (kbad < 5) std::printf("  f32 %s K=%d lanes=%d: got %a want %a\n", kinds[kind], K, o.lanes, o32, want32);
                    ++kbad;
                }
            }
            if (kind == 0 || kind == 3) {
                const float p = plain_sum(r);
                const uint32_t u = f2u(p);
                plain_diff += (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) != want16;
                ++plain_n;
            }
        }
        kfb = g_fallbacks - fb0;
        kout = g_outputs - out0;
        const int kfb16 = g_fb16 - fb160, kout16 = g_out16 - out160;
        std::printf("%-18s %6d sums each to bf16 and f32, %d wrong; the f64 pass: %d bf16 (%.3f %%), %d f32 (%.3f %%)\n", kinds[kind],
                    kout, kbad, kfb16, 100.0 * kfb16 / std::max(1, kout16), kfb, 100.0 * kfb / std::max(1, kout));
        bad += kbad;
    }
    std::printf("plain f32 sums (the exact kernel's order) rounding to another bf16 than the exact sum: %d of %d (%.2f %%)\n",
                plain_diff, plain_n, 100.0 * plain_diff / std::max(1, plain_n));
    std::printf("butterfly lanes that disagreed: %d\n", disagree);
    const bool ok = bad == 0 && disagree == 0;
    std::printf("%s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
