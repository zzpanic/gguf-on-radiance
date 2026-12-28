#!/usr/bin/env python3
"""Whole decode kernels run on the CPU, one fibre a thread, from the kernel source: a new form against the one it stands in for,
output bit for bit. No GPU, no timing. `tests/emu_check.py` writes build/dec/emu.cpp; tests/emu_check.sh compiles and runs it.

  dense   gg_gemv_exact_kernel (G4R_GV_TIGHT, 8 and 16 waves; 1 to 4 token rows; one or two weight rows a wave) against
          gg_gemv_kernel's pair form, and each token row of a 2-4 row step against the same row alone
  launch  gg_launch_exact with the grid gg_gemm gives it (rows a wave, block size) against gg_gemv_kernel as served
  expert  gg_i8_lean_kernel (G4R_I8_LEAN) against gg_i8_kernel: shared and split experts, dropped slots, short last blocks

LDS starts each block as noise, and outputs start as a mark, so a value read before it is written or a row never stored shows.
What it can't show: registers, waits, chaining, the card's own rounding of v_dot2_f32_bf16 (both sides use one stand-in here).
Wave operations need all 32 lanes, as the kernels' own do; a lane missing one stops the run ("stuck")."""
import os, re
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = f"{root}/plugins/g4r_kernels/"
rd = lambda p: open(p).read()
def cut(s, a, b):
    i = s.index(a)
    return s[i:s.index(b, i)]
dev = rd(K + "g4r_dev.h").replace('#include "g4r_grids.h"', rd(K + "g4r_grids.h")).replace("#pragma once", "")
ker = rd(K + "g4r_kernels.hip")
for f in ("g4r_gemv_body.inc", "g4r_i8_body.inc", "g4r_i8_lean.inc"):
    ker = ker.replace(f'#include "{f}"', rd(K + f))
body = cut(ker, "template <int T> struct Gg;", "/* The review's dense-row forms (") \
     + cut(ker, "__device__ __forceinline__ int gg_sd4(", "/* ================================================================== tiled")
if body.count("#endif") > len(re.findall(r"^#if", body, re.M)):   # the cut starts inside `#ifdef G4R_I8`
    i = body.rindex("#endif")
    body = body[:i] + body[i + 6:]
launch = cut(ker, "/* gg_gemv_exact_kernel for M = 1 to 4 token rows", "#undef GG_CALL_EXACT") + "#undef GG_CALL_EXACT\n}\n"
body = re.sub(r"extern __shared__ [^;]*gg_smem\[\];", "uint8_t* const gg_smem = emu_lds.data();", body)
body = body.replace("__shared__ int s_nlive;", "int& s_nlive = emu_nlive;")
body = re.sub(r"__global__ __launch_bounds__\([^\n]*?\) void", "static void", body)
src = r'''#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <type_traits>
#include <vector>
#define __device__
#define __host__
#define __forceinline__ inline
#define __constant__ static const
#define G4R_I8 1
typedef unsigned r4d_u32x4 __attribute__((ext_vector_type(4)));
typedef const uint16_t* r4d_gu16;
static inline uint32_t ldg_u16(const uint16_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline uint32_t bf16_hi_rne_nan(float v) { const uint32_t u = __float_as_uint(v); return u + 0x7fffu + ((u >> 16) & 1u); }
static inline float bf16w_lo(uint32_t w) { return __uint_as_float(w << 16); }
static inline float bf16w_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
struct float4 { float x, y, z, w; };
static inline float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }
using std::min;
struct r4dchain { static constexpr bool on = true; };
struct R4dUnchained { static constexpr bool on = false; };
static inline void r4d_chain_wait() {}
static inline void r4d_chain_done() {}
/* ---- threads: one fibre each, run in turn; a barrier or a wave operation passes the turn on until everyone is there */
static struct { unsigned x; } threadIdx, blockDim, blockIdx, gridDim;
static std::vector<uint8_t> emu_lds;
static int emu_nlive;
static ucontext_t emu_main, emu_ctx[512];
static std::vector<std::vector<char>> emu_stack(512, std::vector<char>(256 << 10));
static bool emu_done[512];
static long emu_moves;                                    /* progress, to catch a stuck block */
static const std::function<void()>* emu_fn;
static void emu_yield() { const unsigned t = threadIdx.x; swapcontext(&emu_ctx[t], &emu_main); threadIdx.x = t; }
struct Meet { long gen[512]; uint32_t v[2][512]; };
static Meet emu_wave, emu_block;
static const uint32_t* emu_meet(Meet& M, int size, uint32_t v) {
    const int t = (int)threadIdx.x, b = t / size * size;
    const long g = M.gen[t];
    M.v[g & 1][t] = v;
    ++M.gen[t];
    ++emu_moves;
    for (;;) {
        bool all = true;
        for (int i = 0; i < size; ++i) all &= M.gen[b + i] > g;
        if (all) return &M.v[g & 1][b];
        emu_yield();
    }
}
static void lds_barrier() { emu_meet(emu_block, (int)blockDim.x, 0); }
static void __syncthreads() { lds_barrier(); }
static uint32_t e_ballot(bool p) { const uint32_t* v = emu_meet(emu_wave, 32, p); uint32_t r = 0; for (int i = 0; i < 32; ++i) r |= v[i] << i; return r; }
static int e_lane(int x, int l) { return (int)emu_meet(emu_wave, 32, (uint32_t)x)[l]; }
static uint32_t gg_ballot32(int, bool p) { return e_ballot(p); }
static uint32_t r4d_wave_prefix_u32(uint32_t x, int lane) { const uint32_t* v = emu_meet(emu_wave, 32, x); uint32_t s = 0; for (int i = 0; i <= lane; ++i) s += v[i]; return s; }
static float r4d_wave_sum(float v) {
    const uint32_t* p = emu_meet(emu_wave, 32, __float_as_uint(v));
    float a[32], b[32];
    for (int i = 0; i < 32; ++i) a[i] = __uint_as_float(p[i]);
    for (int s = 16; s; s >>= 1) { for (int i = 0; i < 32; ++i) b[i] = a[i] + a[i ^ s]; std::memcpy(a, b, sizeof a); }
    return a[threadIdx.x & 31];
}
static float g4r_wave_sum(float v) { return r4d_wave_sum(v); }      /* g4r_wave.h: the same value, pinned for the device compiler */
static void gg_scalar_flush() {}                                       /* a cache flush on the card; nothing to flush here */
static const int g4r_gv_fence = 0, g4r_gv_xs12 = 0;                    /* the dispatch test's switches, at their defaults */
#define __builtin_amdgcn_readfirstlane(x) e_lane((int)(x), 0)
#define __builtin_amdgcn_readlane(x, l) e_lane((int)(x), (int)(l))
static inline uint32_t e_perm(uint32_t hi, uint32_t lo, uint32_t sel) {
    const uint64_t v = (uint64_t)hi << 32 | lo;
    uint32_t o = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (8 * i)) & 0xff;
        if (s > 7) { std::puts("v_perm selector past 7"); std::exit(2); }
        o |= (uint32_t)((v >> (8 * s)) & 0xff) << (8 * i);
    }
    return o;
}
static inline int e_sudot4(bool, int a, bool, int b, int c, bool) {
    for (int i = 0; i < 4; ++i) c += (int)(int8_t)(a >> (8 * i)) * (int)(int8_t)(b >> (8 * i));
    return c;
}
typedef __bf16 e_b2 __attribute__((ext_vector_type(2)));
static inline float e_dot2(e_b2 a, e_b2 b, float c, bool) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4);
    return std::fmaf(__uint_as_float(x & 0xffff0000u), __uint_as_float(y & 0xffff0000u),
                     std::fmaf(__uint_as_float(x << 16), __uint_as_float(y << 16), c));
}
#define __builtin_amdgcn_perm e_perm
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define __builtin_amdgcn_sudot4 e_sudot4
#define __builtin_amdgcn_fdot2_f32_bf16 e_dot2
static void emu_entry() { (*emu_fn)(); emu_done[threadIdx.x] = true; ++emu_moves; swapcontext(&emu_ctx[threadIdx.x], &emu_main); }
static void emu_launch(unsigned grid, unsigned threads, size_t lds, const std::function<void()>& fn) {
    emu_fn = &fn; gridDim.x = grid; blockDim.x = threads;
    for (blockIdx.x = 0; blockIdx.x < grid; ++blockIdx.x) {
        emu_lds.assign(lds + 64, 0xA7);                    /* 64: a guard, checked below */
        emu_nlive = -12345;
        std::memset(&emu_wave, 0, sizeof emu_wave); std::memset(&emu_block, 0, sizeof emu_block);
        for (unsigned t = 0; t < threads; ++t) {
            emu_done[t] = false;
            getcontext(&emu_ctx[t]);
            emu_ctx[t].uc_stack.ss_sp = emu_stack[t].data(); emu_ctx[t].uc_stack.ss_size = emu_stack[t].size(); emu_ctx[t].uc_link = &emu_main;
            makecontext(&emu_ctx[t], emu_entry, 0);
        }
        for (;;) {
            const long before = emu_moves;
            bool any = false;
            for (unsigned t = 0; t < threads; ++t) if (!emu_done[t]) { any = true; threadIdx.x = t; swapcontext(&emu_main, &emu_ctx[t]); }
            if (!any) break;
            if (emu_moves == before) { std::printf("stuck: block %u\n", blockIdx.x); std::exit(3); }
        }
        for (size_t i = lds; i < lds + 64; ++i) if (emu_lds[i] != 0xA7) { std::puts("LDS written past its end"); std::exit(4); }
    }
}
struct dim3 { unsigned x; dim3(unsigned v) : x(v) {} };
typedef void* RadStream;
enum { RAD_E_DTYPE = 7 };
#define R4D_NO(code) (code)
#define R4D_EMIT(s, K, g, b, l, A) (emu_launch(dim3(g).x, dim3(b).x, (l), [=] { K(A); }), 0)
namespace k {
''' + dev + body + launch + r'''
}
using namespace k;
static std::mt19937 rng(7);
static uint32_t rnd(uint32_t n) { return rng() % n; }
static uint16_t half_() { return (uint16_t)(0x1500 + rnd(0x2a00)); }
static uint16_t bf() { return (uint16_t)((rnd(2) << 15) | (0x3c00 + rnd(0x480))); }
template <int T> static void fill(std::vector<uint8_t>& b) {      /* random blocks with sane f16 scales */
    constexpr int BB = Gg<T>::BB;
    for (auto& v : b) v = (uint8_t)rng();
    for (size_t i = 0; i + BB <= b.size(); i += BB) {
        uint8_t* p = b.data() + i;
        const uint16_t d = half_(), d2 = half_();
        if (T == GG_IQ1_M) { for (int j = 0; j < 4; ++j) p[49 + 2 * j] = (uint8_t)((p[49 + 2 * j] & 15) | ((d >> (4 * j)) & 15) << 4); continue; }
        std::memcpy(p + (T == GG_Q3_K ? 108 : T == GG_Q6_K ? 208 : 0), &d, 2);
        if (T == GG_Q4_K || T == GG_Q5_K) std::memcpy(p + 2, &d2, 2);
    }
}
static int bad = 0;
static void say(const char* what, const char* ty, long n, long wrong, long unset) {
    std::printf("%-10s %-8s %8ld outputs: %s", what, ty, n, wrong || unset || !n ? "WRONG" : "ok");
    if (wrong || unset) std::printf(" (%ld differ, %ld never written)", wrong, unset);
    std::puts("");
    std::fflush(stdout);
    bad += wrong || unset || !n;
}
/* gg_gemv_exact_kernel at M token rows, GW waves and RP weight rows a wave, against gg_gemv_kernel's pair form at RR rows a
 * wave (the served kernel uses 2 from three token rows on wide weights); with ALONE, each token row of it against that row
 * launched alone in the 1-row kernel, which is what keeps a deeper draft's text the same as depth 0's in these rows. */
template <int T, int M, int GW, int RP = 1, int RR = 1, bool ALONE = false> static void dense1(int N, int K, long& n, long& wrong, long& unset) {
    using Q = Gg<T>;
    std::vector<uint8_t> w((size_t)N * (K / Q::QK) * Q::BB);
    fill<T>(w);
    std::vector<r4d_u32x4> xa((size_t)M * K / 8);                  /* 16-byte aligned */
    uint16_t* x = (uint16_t*)(void*)xa.data();
    for (int i = 0; i < M * K; ++i) x[i] = bf();
    std::vector<uint16_t> y[2];
    auto args = [&](int Mi, const uint16_t* xi, uint16_t* yo, int gw, int rp, int& nrg, int& lds) {   /* as gg_gemm fills it */
        GgGemvArgs A{};
        A.x = xi; A.x_ld = K; A.w = w.data(); A.w_ld = (long long)(K / Q::QK) * Q::BB; A.y = yo; A.y_ld = N;
        A.M = Mi; A.N = N; A.K = K; A.XM = Mi; A.XR = gg_xr16(K); A.XLM = min(Mi, 9216 / A.XR); A.x_al = 1;
        A.KC = min(1024 * std::max(1, 9216 / (Mi * gg_xr16(1024))), (K + 1023) / 1024 * 1024);
        const int whole = A.XLM * A.XR, xbuf = A.XLM >= Mi ? whole : std::max(whole, Mi * gg_xr16(A.KC));
        const int tb = gg_iq4_type<T>() ? kGgIq4PairBytes : Q::TB;
        nrg = (N + gw * rp - 1) / (gw * rp);
        A.rgpi = 1; A.ipe = nrg; A.live_off = tb; A.x_off = tb;
        lds = tb + 4 * xbuf;
        return A;
    };
    for (int f = 0; f < 2; ++f) {
        y[f].assign((size_t)M * N, 0x7fc1);
        int nrg, lds;
        if (f == 1) {
            const GgGemvArgs A = args(M, x, y[f].data(), GW, RP, nrg, lds);
            emu_launch(nrg, 32 * GW, lds, [=] { gg_gemv_exact_kernel<T, RP, M, uint16_t, r4dchain, GW == 16 ? kGvW16 : 0>(A); });
        } else if (!ALONE) {
            const GgGemvArgs A = args(M, x, y[f].data(), 8, RR, nrg, lds);
            emu_launch(nrg, 256, lds, [=] { gg_gemv_kernel<T, RR, false, uint16_t, R4dUnchained, kGvFact | kGvDot>(A); });
        } else {
            for (int m = 0; m < M; ++m) {                          /* each row alone, as a 1-row step computes it */
                const GgGemvArgs A = args(1, x + (size_t)m * K, y[f].data() + (size_t)m * N, 8, 1, nrg, lds);
                emu_launch(nrg, 256, lds, [=] { gg_gemv_exact_kernel<T, 1, 1, uint16_t, r4dchain, 0>(A); });
            }
        }
    }
    for (size_t i = 0; i < y[0].size(); ++i) { ++n; wrong += y[0][i] != y[1][i]; unset += y[1][i] == 0x7fc1; }
}
template <int T> static void dense(const char* ty) {
    long n = 0, wrong = 0, unset = 0;
    for (int K : { 256, 768, 2560, 10240 }) {
        dense1<T, 1, 8>(21, K, n, wrong, unset);
        dense1<T, 2, 8>(21, K, n, wrong, unset);
        dense1<T, 2, 16>(37, K, n, wrong, unset);
    }
    say("dense", ty, n, wrong, unset);
    n = wrong = unset = 0;                                         /* G4R_GV_TIGHT=2 and G4R_GV_TIGHT_RPW=1 */
    for (int K : { 256, 2560, 10240 }) {
        dense1<T, 3, 8, 1, 2>(37, K, n, wrong, unset);
        dense1<T, 4, 8, 1, 2>(37, K, n, wrong, unset);
        dense1<T, 3, 16, 1, 2>(37, K, n, wrong, unset);
        dense1<T, 4, 16, 1, 1>(21, K, n, wrong, unset);
        dense1<T, 3, 8, 2, 2>(37, K, n, wrong, unset);
        dense1<T, 4, 8, 2, 2>(37, K, n, wrong, unset);
        dense1<T, 4, 8, 2, 1>(21, K, n, wrong, unset);
    }
    say("dense 3-4", ty, n, wrong, unset);
    n = wrong = unset = 0;                                         /* a row of a 2-4 row step against the row alone */
    for (int K : { 256, 2560, 10240 }) {
        dense1<T, 2, 16, 1, 1, true>(37, K, n, wrong, unset);
        dense1<T, 3, 16, 1, 1, true>(37, K, n, wrong, unset);
        dense1<T, 4, 8, 2, 1, true>(37, K, n, wrong, unset);
    }
    say("dense row", ty, n, wrong, unset);
}
/* gg_launch_exact as gg_gemm calls it at M token rows (its grid, block size and rows a wave), against gg_gemv_kernel as served
 * at M (two rows a wave from three token rows on wide weights): a grid sized for the wrong rows a wave leaves rows unwritten. */
template <int T> static void dispatch1(int M, int N, int K, bool w16, int rpw, long& n, long& wrong, long& unset) {
    using Q = Gg<T>;
    std::vector<uint8_t> w((size_t)N * (K / Q::QK) * Q::BB);
    fill<T>(w);
    std::vector<r4d_u32x4> xa((size_t)M * K / 8);
    uint16_t* x = (uint16_t*)(void*)xa.data();
    for (int i = 0; i < M * K; ++i) x[i] = bf();
    std::vector<uint16_t> y[2];
    for (int f = 0; f < 2; ++f) {
        y[f].assign((size_t)M * N, 0x7fc1);
        GgGemvArgs A{};
        A.x = x; A.x_ld = K; A.w = w.data(); A.w_ld = (long long)(K / Q::QK) * Q::BB; A.y = y[f].data(); A.y_ld = N;
        A.M = M; A.N = N; A.K = K; A.XM = M; A.XR = gg_xr16(K); A.XLM = min(M, 9216 / A.XR); A.x_al = 1;
        A.KC = min(1024 * std::max(1, 9216 / (M * gg_xr16(1024))), (K + 1023) / 1024 * 1024);
        const int whole = A.XLM * A.XR, xbuf = A.XLM >= M ? whole : std::max(whole, M * gg_xr16(A.KC));
        const int tb = gg_iq4_type<T>() ? kGgIq4PairBytes : Q::TB;
        const int rr = M >= 3 && (N + 15) / 16 >= 128 ? 2 : 1;
        const int gw = f ? (w16 ? 16 : 8) : 8, rp = f ? rpw : rr, nrg = (N + gw * rp - 1) / (gw * rp);
        A.rgpi = 1; A.ipe = nrg; A.live_off = tb; A.x_off = tb;
        if (f == 0) {
            if (rr == 2) emu_launch(nrg, 256, tb + 4 * xbuf, [=] { gg_gemv_kernel<T, 2, false, uint16_t, R4dUnchained, kGvFact | kGvDot>(A); });
            else emu_launch(nrg, 256, tb + 4 * xbuf, [=] { gg_gemv_kernel<T, 1, false, uint16_t, R4dUnchained, kGvFact | kGvDot>(A); });
        } else if (gg_launch_exact(nullptr, T, false, A, (unsigned)nrg, (unsigned)(tb + 4 * xbuf), true, w16, false, rpw)) {
            std::puts("gg_launch_exact refused"); ++bad;
        }
    }
    for (size_t i = 0; i < y[0].size(); ++i) { ++n; wrong += y[0][i] != y[1][i]; unset += y[1][i] == 0x7fc1; }
}
template <int T> static void dispatch(const char* ty) {
    long n = 0, wrong = 0, unset = 0;
    for (int M : { 1, 2, 3, 4 })
        for (int rpw : { 1, 2 }) {
            if (rpw == 2 && M < 3) continue;
            dispatch1<T>(M, 2053, 512, M >= 2 && rpw == 1, rpw, n, wrong, unset);       /* wide: 2053 rows, a short last block */
            dispatch1<T>(M, 45, 2560, false, rpw, n, wrong, unset);
        }
    say("launch", ty, n, wrong, unset);
}
/* E experts, tok token rows with top_k slots each; `share`: how likely a slot takes an expert the row before took. */
template <int TY, int OLD, int NU> static void expert1(int N, int K, int E, int tok, int top_k, int share, bool table, long& n, long& wrong, long& unset) {
    using Q = Gg<TY>;
    const int T = tok * top_k;
    const long long rb = (long long)(K / Q::QK) * Q::BB;
    std::vector<uint8_t> w((size_t)(E * N * rb));
    fill<TY>(w);
    std::vector<r4d_u32x4> xa((size_t)tok * K / 8);
    uint16_t* x = (uint16_t*)(void*)xa.data();
    for (int i = 0; i < tok * K; ++i) x[i] = i % 97 < 32 ? 0 : bf();
    std::vector<std::vector<int>> pick(tok);
    std::vector<std::vector<int>> rows(E);
    for (int t = 0; t < tok; ++t)
        while ((int)pick[t].size() < top_k) {
            const int s = (int)pick[t].size(), e = t && (int)rnd(100) < share ? pick[t - 1][s] : (int)rnd(E);
            if (std::find(pick[t].begin(), pick[t].end(), e) != pick[t].end()) { if (E <= top_k) { pick[t].push_back(e); } continue; }
            pick[t].push_back(e);
            rows[e].push_back(t * top_k + s);
        }
    std::vector<int32_t> off(E + 1), srt;
    for (int e = 0; e < E; ++e) { off[e] = (int)srt.size(); for (int r : rows[e]) srt.push_back(rnd(9) == 0 ? -1 : r); }
    off[E] = (int)srt.size();
    std::vector<const uint8_t*> tab(E);
    for (int e = 0; e < E; ++e) tab[e] = w.data() + (size_t)(e * N * rb);
    std::vector<uint16_t> y[2];
    for (int f = 0; f < 2; ++f) {
        y[f].assign((size_t)T * N, 0x7fc1);
        GgGemvArgs A{};                                            /* as gg_moe fills it */
        A.x = x; A.x_ld = K; A.w = table ? nullptr : w.data(); A.wtab = table ? tab.data() : nullptr; A.w_ld = rb; A.w_es = N * rb;
        A.y = y[f].data(); A.y_ld = N; A.sorted = srt.data(); A.off = off.data(); A.M = T; A.N = N; A.K = K; A.XM = tok;
        const int L = min(E, T), nrg = (N + 7) / 8;
        A.rgpi = std::max(1, (L * nrg + 31) / 32); A.ipe = (nrg + A.rgpi - 1) / A.rgpi;          /* 32 blocks here, not 256 */
        A.n_expert = E; A.top_k = top_k; A.AR = tok; A.x_al = 1;
        A.live_off = (Q::TB + 15) / 16 * 16; A.x_off = A.live_off + (E * 4 + 15) / 16 * 16;
        const int lds = A.x_off + 2 * K + 4 * (K / 32) * 4, items = L * A.ipe;
        if (f == 0) emu_launch(min(items, 32), 256, lds, [=] { gg_i8_kernel<TY, R4dUnchained, OLD>(A); });
        else emu_launch(min(items, 32), 256, lds, [=] { gg_i8_lean_kernel<TY, r4dchain, 0, NU>(A); });
    }
    for (size_t i = 0; i < y[0].size(); ++i) { ++n; wrong += y[0][i] != y[1][i]; unset += y[1][i] == 0x7fc1; }
}
template <int TY, int OLD, int NU = 3> static void expert(const char* ty, std::initializer_list<int> Ks) {
    long n = 0, wrong = 0, unset = 0;
    for (int K : Ks) {
        expert1<TY, OLD, NU>(77, K, 40, 2, 3, 50, false, n, wrong, unset);
        expert1<TY, OLD, NU>(64, K, 33, 1, 5, 0, true, n, wrong, unset);
        expert1<TY, OLD, NU>(24, K, 300, 5, 4, 60, true, n, wrong, unset);       /* two rounds of the scan; passes of 2, 2, 1 */
    }
    say("expert", ty, n, wrong, unset);
}
int main() {
    dense<GG_Q4_K>("q4_K"); dense<GG_Q5_K>("q5_K"); dense<GG_Q6_K>("q6_K"); dense<GG_Q3_K>("q3_K"); dense<GG_IQ3_S>("iq3_s");
    dense<GG_Q2_0>("q2_0"); dense<GG_Q4_0>("q4_0"); dense<GG_Q5_0>("q5_0"); dense<GG_IQ4_XS>("iq4_xs"); dense<GG_IQ4_NL>("iq4_nl");
    dispatch<GG_Q6_K>("q6_K"); dispatch<GG_IQ4_XS>("iq4_xs");
    constexpr int UP = 196 | kI8Uni, DN = kI8Tri | kI8Uni;
    expert<GG_IQ2_S, UP>("iq2_s", { 256, 2560, 3072 }); expert<GG_IQ3_S, UP>("iq3_s", { 256, 2560 }); expert<GG_IQ3_XXS, UP>("iq3_xxs", { 256, 2560 });
    expert<GG_IQ2_XXS, UP>("iq2_xxs", { 2560 }); expert<GG_IQ2_XS, UP>("iq2_xs", { 2560 }); expert<GG_IQ1_M, UP>("iq1_m", { 2560 });
    expert<GG_Q2_0U, UP>("q2_0 up", { 1280, 2560 }); expert<GG_Q1_0, UP>("q1_0", { 256, 1536, 2560 });
    /* Two units a lane (G4R_I8_U2), K up to 2048. */
    expert<GG_Q1_0, UP, 2>("q1_0 u2", { 256, 1536, 2048 }); expert<GG_IQ2_XXS, UP, 2>("iq2_xxs2", { 1536, 2048 }); expert<GG_IQ2_XS, UP, 2>("iq2_xs2", { 1536 });
    expert<GG_IQ2_S, UP, 2>("iq2_s u2", { 1536 }); expert<GG_IQ3_XXS, UP, 2>("iq3_xxs2", { 1536 }); expert<GG_Q2_0U, UP, 2>("q2_0 u2", { 1536 });
    expert<GG_Q2_0, DN>("q2_0", { 640, 1024 }); expert<GG_IQ4_NL, DN>("iq4_nl", { 96, 640, 1024 });
    std::puts(bad ? "FAILED" : "all passed");
    return bad != 0;
}
'''
src = src.replace("__attribute__((address_space(1))) ", "").replace("__attribute__((address_space(1)))", "")
os.makedirs(f"{root}/build/dec", exist_ok=True)
open(f"{root}/build/dec/emu.cpp", "w").write(src)
