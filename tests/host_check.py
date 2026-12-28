#!/usr/bin/env python3
"""The parts of the kernels tests/decoder_check.py does not reach, compiled for the CPU from the kernel source and checked on
random blocks. No GPU. `tests/host_check.py` writes build/dec/host.cpp; tests/host_check.sh compiles and runs it.

  i8    I8U<T>::dot, the int8 expert dot: against the sum of Gg<T>'s values times the same int8 activations, in double
  wm    Wq<T>, the matrix-core prompt fragments: value times scale (plus min) against Gg<T>'s value, position by position
  pack  vendor/libquant's pack_of(type) after its unpack: the same bytes back
  exact gg_row_exact (G4R_GV_TIGHT, both codebook forms) against gg_row's pair form, lane by lane: the same bits
  rr    g4r_rerank.h's elem<T> against Gg<T>'s value
Gg<T> itself is checked bit for bit against llama.cpp by tests/decoder_check.sh."""
import os, re
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = f"{root}/plugins/g4r_kernels/"
rd = lambda p: open(p).read()
def cut(s, a, b):
    i = s.index(a)
    return s[i:s.index(b, i)]
dev, ker, wm = rd(K + "g4r_dev.h"), rd(K + "g4r_kernels.hip"), rd(K + "g4r_wmma.hip")
dev = dev.replace('#include "g4r_grids.h"', rd(K + "g4r_grids.h")).replace("#pragma once", "")
dev = dev[:dev.index("/* Expert e's rows of the sorted order")]
src = r'''#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>
#include "lq_ggml_planes.h"
#include "lq_ggml_port.h"
#include "g4r_rerank.h"
#define __device__
#define __forceinline__ inline
#define __constant__ static const
#define G4R_I8 1
typedef unsigned r4d_u32x4 __attribute__((ext_vector_type(4)));
typedef const uint16_t* r4d_gu16;
static inline uint32_t ldg_u16(const uint16_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline uint32_t bf16_hi_rne_nan(float v) { return __float_as_uint(v); }
static struct { unsigned x; } threadIdx, blockDim = { 256 };
/* v_perm_b32 (selectors 0..7 only, as the kernels use) and v_dot4_i32_i8. */
static inline uint32_t h_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
    const uint64_t v = (uint64_t)hi << 32 | lo;
    uint32_t o = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (8 * i)) & 0xff;
        if (s > 7) { std::puts("v_perm selector past 7"); std::exit(2); }
        o |= (uint32_t)((v >> (8 * s)) & 0xff) << (8 * i);
    }
    return o;
}
static inline int h_sudot4(bool, int a, bool, int b, int c, bool) {
    for (int i = 0; i < 4; ++i) c += (int)(int8_t)(a >> (8 * i)) * (int)(int8_t)(b >> (8 * i));
    return c;
}
/* v_dot2_f32_bf16 as two fused steps. Its own rounding may differ; both forms compared here go through this one. */
typedef __bf16 h_b2 __attribute__((ext_vector_type(2)));
static inline float h_dot2(h_b2 a, h_b2 b, float c, bool) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4);
    return std::fmaf(__uint_as_float(x & 0xffff0000u), __uint_as_float(y & 0xffff0000u),
                     std::fmaf(__uint_as_float(x << 16), __uint_as_float(y << 16), c));
}
struct float4 { float x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }
static inline float bf16w_lo(uint32_t w) { return __uint_as_float(w << 16); }
static inline float bf16w_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
using std::min;
#define __host__
#define __builtin_amdgcn_fdot2_f32_bf16 h_dot2
#define __builtin_amdgcn_perm h_perm
#define __builtin_amdgcn_sched_barrier(x) ((void)(x))      /* an order for the compiler, no arithmetic */
#define __builtin_amdgcn_sudot4 h_sudot4
namespace dev {
''' + dev + "template <int T> struct Gg;\n" + r'''template <bool NT = false>
static inline uint32_t gg_u8(const uint8_t* p) { return *p; }
''' + cut(ker, "/* Q4_K: d, dmin", "/* The float logical form: 32 values") \
  + "__device__ __forceinline__ float gg_h2f_hw(uint32_t h);\n" \
  + cut(ker, "__device__ __forceinline__ int gg_sd4(", "/* OPT: the forms behind") \
  + "static int gg_moe_tok(const int32_t*, int i, int, int, int) { return i; }\n" \
  + cut(ker, "/* Eight bf16 activations widened", "/* CH `r4dchain`: the chained form (r4d_chain.h); no block") \
  + cut(ker, "constexpr int kGvExactUF", "/* One row group a block") \
  + cut(wm, "__device__ __forceinline__ float gg_wm_fin", "template <int T, int MT, bool MOE, typename OT, bool PF = true>") + r'''
}
using namespace dev;
static std::mt19937 rng(7);
static uint32_t rnd(uint32_t n) { return rng() % n; }
/* A half in [0.001, 2) so no scale is infinite or NaN. */
static uint16_t half_() { return (uint16_t)(0x1500 + rnd(0x2a00)); }
static const void* tab_of(int t) {
    switch (t) {
    case GG_IQ2_S: return kGgIq2sGrid; case GG_IQ3_S: return kGgIq3sGrid; case GG_IQ3_XXS: return kQgIq3xxsGrid;
    case GG_IQ2_XXS: return kQgIq2xxsGrid; case GG_IQ2_XS: return kQgIq2xsGrid; case GG_IQ1_M: return kQgIq1GridP1;
    default: return kGgIq4nlValues;
    }
}
template <int T> static std::vector<uint8_t> blocks(int n) {
    constexpr int BB = Gg<T>::BB;
    std::vector<uint8_t> b((size_t)n * BB + 16);
    for (auto& v : b) v = (uint8_t)rng();
    for (int i = 0; i < n; ++i) {
        uint8_t* p = b.data() + i * BB;
        const uint16_t d = half_(), d2 = half_();
        if (T == GG_IQ1_M) { for (int k = 0; k < 4; ++k) p[49 + 2 * k] = (uint8_t)((p[49 + 2 * k] & 15) | ((d >> (4 * k)) & 15) << 4); continue; }
        std::memcpy(p + (T == GG_Q3_K ? 108 : T == GG_Q6_K ? 208 : T == GG_Q2_K ? 80 : 0), &d, 2);
        if (T == GG_Q4_K || T == GG_Q5_K) std::memcpy(p + 2, &d2, 2);
        if (T == GG_Q2_K) std::memcpy(p + 82, &d2, 2);
    }
    return b;
}
template <int T> static std::vector<float> values(const std::vector<uint8_t>& b, int n) {
    using Q = Gg<T>;
    std::vector<float> y((size_t)n * Q::QK);
    for (int i = 0; i < n; ++i)
        for (int u = 0; u < Q::UPB; ++u) {
            uint32_t r[Q::NR];
            Q::template load<false>(b.data() + i * Q::BB, u, r);
            float* o = y.data() + i * Q::QK;
            Q::template dec<0>(r, u, tab_of(T), o + Q::goff(u, 0)); Q::template dec<1>(r, u, tab_of(T), o + Q::goff(u, 1));
            Q::template dec<2>(r, u, tab_of(T), o + Q::goff(u, 2)); Q::template dec<3>(r, u, tab_of(T), o + Q::goff(u, 3));
        }
    return y;
}
static int bad = 0;
static void say(const char* what, const char* ty, long n, long wrong, double worst = -1) {
    std::printf("%-5s %-8s %8ld checked: %s", what, ty, n, wrong ? "WRONG" : "ok");
    if (wrong) std::printf(" (%ld)", wrong);
    if (worst >= 0) std::printf("   worst relative error %.1e", worst);
    std::puts("");
    bad += wrong != 0;
}
template <int T> static void i8(const char* ty) {
    using Q = Gg<T>;
    const int n = 2048;
    const auto b = blocks<T>(n);
    const auto y = values<T>(b, n);
    long wrong = 0, cnt = 0;
    double worst = 0;
    for (int i = 0; i < n; ++i)
        for (int u = 0; u < Q::UPB; ++u) {
            int8_t x[4][32];
            uint32_t q[4][8];
            int isum[4] = {};
            const uint32_t* xp[4];
            for (int m = 0; m < 4; ++m) {
                for (int k = 0; k < 32; ++k) { x[m][k] = (int8_t)((int)rnd(255) - 127); if (i % 8 == 0) x[m][k] = x[m][k] < 0 ? -127 : 127; isum[m] += x[m][k]; }
                for (int c = 0; c < 8; ++c) {               /* g4r_i8_body.inc's staging order */
                    uint32_t w = 0;
                    for (int t = 0; t < 4; ++t) w |= (uint32_t)(uint8_t)x[m][gg_i8_src<I8U<T>::PERM>(c, t)] << (8 * t);
                    q[m][c] = w;
                }
                xp[m] = q[m];
            }
            uint32_t r[Q::NR > 4 ? Q::NR : 4];
            Q::template load<false>(b.data() + i * Q::BB, u, r);
            float out[4] = {};
            I8U<T>::template dot<4>(r, u, (const uint32_t*)tab_of(T), xp, isum, 4, out);
            for (int m = 0; m < 4; ++m) {
                double e = 0, a = 0;
                for (int k = 0; k < 32; ++k) { const double p = (double)y[(size_t)i * Q::QK + 32 * u + k] * x[m][k]; e += p; a += std::fabs(p); }
                const double err = std::fabs(out[m] - e) / (a > 0 ? a : 1);
                worst = std::max(worst, err);
                wrong += err > 1e-6;
                ++cnt;
            }
        }
    say("i8", ty, cnt, wrong, worst);
}
static float bf(uint32_t h) { return __uint_as_float(h << 16); }
template <int T, int J> static void wmj(const uint8_t* row, int s, const float* y, const uint8_t* lds, long& cnt, long& wrong) {
    using W = Wq<T>;
    for (int h = 0; h < 2; ++h) {
        uint32_t r[W::RAW];
        W::load(row, s, h, r);
        typename W::Pf pf;
        W::template pre<J>(r, h, lds, pf);
        const r4d_u32x4 f = W::template bfrag<J>(r, h, pf, s);
        const float sc = W::scale(r, J / W::SPG, s), mn = W::MINS ? W::mins(r, J / W::SPG, s) : 0.0f;
        for (int e = 0; e < 8; ++e) {
            const float g = bf((f[e / 2] >> (16 * (e & 1))) & 0xffffu), v = sc * g + mn;
            ++cnt;
            wrong += !(v == y[s * 128 + W::xoff(J, h) + e]);
        }
    }
    if constexpr (J < 7) wmj<T, J + 1>(row, s, y, lds, cnt, wrong);
}
template <int T> static void wmq(const char* ty) {
    std::vector<uint8_t> lds(Wq<T>::TB + 64);
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) Wq<T>::table(lds.data());
    const int n = 1024 * (256 / Gg<T>::QK);
    const auto b = blocks<T>(n);
    const auto y = values<T>(b, n);
    long cnt = 0, wrong = 0;
    for (int s = 0; s < n * Gg<T>::QK / 128; ++s) wmj<T, 0>(b.data(), s, y.data(), lds.data(), cnt, wrong);
    say("wm", ty, cnt, wrong);
}
template <int T> static void packs(const char* ty, uint32_t gt) {
    const auto* k = lq::ggml::plane_kind(gt);
    const auto pk = lq::ggml::pack_of(gt);
    const int n = 4096;
    auto b = blocks<T>(n);
    if (!k || !pk) { say("pack", ty, 0, 1); return; }
    const RadEncoding e = lq::ggml::encoding_of((lq::ggml::ggml_type)gt);
    std::vector<std::vector<uint8_t>> pl((size_t)e.n_planes, std::vector<uint8_t>((size_t)n * 300 + 64));
    std::vector<uint8_t*> row;
    std::vector<const uint8_t*> crow;
    for (auto& p : pl) { row.push_back(p.data()); crow.push_back(p.data()); }
    k->unpack(b.data(), n, row.data());
    std::vector<uint8_t> o(b.size(), 0xA5);
    pk(crow.data(), n, o.data());
    long wrong = 0;
    for (long i = 0; i < (long)n * Gg<T>::BB; ++i) wrong += o[(size_t)i] != b[(size_t)i];
    say("pack", ty, (long)n * Gg<T>::BB, wrong);
}
template <int T, int R> static void rr(const char* ty) {
    const int n = 2048;
    const auto b = blocks<T>(n);
    const auto y = values<T>(b, n);
    long wrong = 0;
    for (long j = 0; j < (long)n * Gg<T>::QK; ++j) wrong += !(g4r_rr::row_elem<R>(b.data(), (int)j) == y[(size_t)j]);
    say("rr", ty, (long)n * Gg<T>::QK, wrong);
}
/* One weight row of K values, MR token rows, the row whole or in chunks of KC: every lane's sums. */
template <int T, int MR> static void exact1(int K, int KC, long& cnt, long& wrong) {
    using Q = Gg<T>;
    const auto b = blocks<T>(K / Q::QK);
    std::vector<uint16_t> x((size_t)MR * K + 8);
    for (auto& v : x) v = (uint16_t)((rnd(2) << 15) | (0x3c00 + rnd(0x480)));
    const int xr = gg_xr16(KC);
    std::vector<uint32_t> xs((size_t)MR * xr + 8), tab(256);
    for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) gg_load_iq4_pairs((uint8_t*)tab.data());
    const void* tb = gg_iq4_type<T>() ? (const void*)tab.data() : tab_of(T);
    GgGemvArgs A{};
    A.x = x.data(); A.x_ld = K; A.N = 1; A.K = K;
    const uint8_t* wr[1] = { b.data() };
    for (int lane = 0; lane < 32; ++lane) {
        float p[1][kGgXM] = {}, q[1][MR] = {};
        for (int k0 = 0; k0 < K; k0 += KC) {
            const int k1 = min(k0 + KC, K), U0 = k0 / Q::QK * Q::UPB, U1 = k1 / Q::QK * Q::UPB;
            for (threadIdx.x = 0; threadIdx.x < 256; ++threadIdx.x) gg_stage16<256>(A, (float*)xs.data(), 0, MR, k0, k1, xr);
            gg_row<T, 1, kGvFact | kGvDot>(A, b.data(), (const float*)xs.data(), xr, k0, U0, U1, 0, MR, lane, tb, p);
            uint32_t raw[kGvExactUF][1][Q::NR];
            gg_row_exact<T, 1, MR>(wr, (const float*)xs.data(), xr, k0, U0, U1, lane, tb, raw, q);
        }
        for (int m = 0; m < MR; ++m) { ++cnt; wrong += std::memcmp(&p[0][m], &q[0][m], 4) != 0; }
    }
}
template <int T> static void exact(const char* ty) {
    long cnt = 0, wrong = 0;
    for (int i = 0; i < 12; ++i)
        for (int K : { 256, 512, 768, 2560, 6144, 10240 }) {
            exact1<T, 1>(K, K, cnt, wrong); exact1<T, 2>(K, K, cnt, wrong);
            if (K > 4096) exact1<T, 2>(K, 4096, cnt, wrong);
        }
    say("exact", ty, cnt, wrong);
}
int main() {
    exact<GG_Q4_K>("q4_K"); exact<GG_Q5_K>("q5_K"); exact<GG_Q6_K>("q6_K"); exact<GG_Q3_K>("q3_K"); exact<GG_IQ3_S>("iq3_s");
    exact<GG_Q2_0>("q2_0"); exact<GG_Q4_0>("q4_0"); exact<GG_Q5_0>("q5_0"); exact<GG_IQ4_XS>("iq4_xs"); exact<GG_IQ4_NL>("iq4_nl");
    i8<GG_IQ2_S>("iq2_s"); i8<GG_IQ3_S>("iq3_s"); i8<GG_IQ3_XXS>("iq3_xxs"); i8<GG_IQ4_NL>("iq4_nl"); i8<GG_Q2_0>("q2_0");
    i8<GG_Q2_0U>("q2_0 up"); i8<GG_IQ2_XXS>("iq2_xxs"); i8<GG_IQ2_XS>("iq2_xs"); i8<GG_IQ1_M>("iq1_m"); i8<GG_Q1_0>("q1_0");
    wmq<GG_IQ2_S>("iq2_s"); wmq<GG_IQ3_S>("iq3_s"); wmq<GG_IQ4_NL>("iq4_nl"); wmq<GG_IQ4_XS>("iq4_xs"); wmq<GG_Q2_0>("q2_0");
    wmq<GG_Q4_K>("q4_K"); wmq<GG_IQ2_XS>("iq2_xs"); wmq<GG_IQ1_M>("iq1_m"); wmq<GG_Q3_K>("q3_K"); wmq<GG_Q4_0>("q4_0");
    wmq<GG_Q5_0>("q5_0"); wmq<GG_Q1_0>("q1_0"); wmq<GG_Q2_K>("q2_K");
    packs<GG_IQ2_XXS>("iq2_xxs", 16); packs<GG_IQ2_XS>("iq2_xs", 17); packs<GG_IQ1_M>("iq1_m", 29); packs<GG_Q3_K>("q3_K", 11);
    packs<GG_Q4_0>("q4_0", 2); packs<GG_Q5_0>("q5_0", 6); packs<GG_Q2_0>("q2_0", 42); packs<GG_Q1_0>("q1_0", 41); packs<GG_Q2_K>("q2_K", 10); packs<GG_IQ2_S>("iq2_s", 22);
    rr<GG_Q5_K, g4r_rr::Q5_K>("q5_K"); rr<GG_IQ4_XS, g4r_rr::IQ4_XS>("iq4_xs"); rr<GG_Q6_K, g4r_rr::Q6_K>("q6_K");
    std::puts(bad ? "FAILED" : "all passed");
    return bad != 0;
}
'''
src = src.replace("__attribute__((address_space(1))) ", "").replace("__attribute__((address_space(1)))", "")
# The card tests launch the matrix cores by number, so block_scales.h's numbers must be g4r_dev.h's (they were one low from q5_K on until 28 Dec 2026).
names = re.findall(r"GG_\w+", re.search(r"enum : int \{ (GG_Q4_K = 0.*?)\};", rd(K + "g4r_dev.h"), re.S)[1])
for name, num in re.findall(r'\{ "(\w+)", (\d+), \d+, \d+ \}', rd(f"{root}/tests/block_scales.h")):
    assert names.index("GG_" + name.upper()) == int(num), f"tests/block_scales.h: {name} is {names.index('GG_' + name.upper())} in g4r_dev.h, not {num}"
os.makedirs(f"{root}/build/dec", exist_ok=True)
open(f"{root}/build/dec/host.cpp", "w").write(src)
