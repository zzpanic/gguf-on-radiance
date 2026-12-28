// MODIFIED from Radiance 2.9.0 libr4d/r4d_ds41_ggml.hip (Apache-2.0, see third_party/NOTICE.radiance). Changes: see third_party/THIRD_PARTY.md.
/* g4r_kernels.hip -- gemm_nt_ggml, moe_gemm_ggml and embed_lookup_ggml over the GGUF block types
 * Radiance (2.9.0 to 2.11.0) has no kernel for: q4_K, iq4_xs, iq2_s, iq3_s, iq2_xs, iq1_m, q3_K, q4_0, q5_0 and Q2_0;
 * and logits_gemm_ggml over them.
 *
 * A cut-down copy of Radiance 2.9.0's libr4d/r4d_ds41_ggml.hip (Apache-2.0, LICENSES/Apache-2.0.txt). Kept:
 * its weight-streaming (gemv) and tiled kernels, embedding gather and launch code. Changed: the
 * block types and their decoders. Left out: the grouped decode kernel, the WMMA and multi-row forms.
 * New in this project, not from Radiance: the int8 expert decode kernels (gg_i8_kernel, with g4r_i8_body.inc),
 * g4r_rerank_kernel (logit_rerank over a q6_K / q8_0 head, g4r_rerank.h), g4r_ssm_regroup at the end, and with -DG4R_CR the
 * correctly rounded decode rows (gg_gemv_cr_kernel, g4r_cr_kernel.inc and g4r_cr.h).
 * g4r_gemv_body.inc is gg_gemv_kernel's body, moved out of this file. The forms tried behind switches and dropped
 * are recorded in docs/attempts/README.md; their code is in git history (removed 21 Dec 2026). */
#include "../g4r_env.h"
/* q4_K at two token rows: the tight decode rows are compiled for 10 waves a SIMD, 7-15 % faster on the wide layers (N >= 6144, K 2560),
 * the same bits; other types and row counts lose or gain nothing. 0, 0 leaves the compiler's own choice. It ignores a range such as (1, 10). */
/* iq4_xs at two rows for 12 waves: a kernel of its own (kGvW12, G4R_GV_XS12=1) */
#define G4R_WN(T, MR, PF) (((T) == GG_Q4_K && (MR) == 2) ? 10 : ((PF) & 128) ? 12 : 0)
#define G4R_WAVES_2ROW(T, MR, PF) __attribute__((amdgpu_waves_per_eu(G4R_WN(T, MR, PF), G4R_WN(T, MR, PF))))
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "g4r_grid.h"
#include "r4d_common.h"
#include "g4r_wave.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"
#include "g4r_wmma.h"
#include "g4r_rerank.h"
#include "g4r_rows.h"
#ifdef G4R_CR
#include "g4r_cr.h"
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <type_traits>

/* r4d_emit.h's dispatch log, which libr4d defines in its row table; never set here. */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

namespace {
__device__ __forceinline__ uint32_t gg_ballot32(int, bool p) { return (uint32_t)__builtin_amdgcn_ballot_w32(p); }

#include "g4r_dev.h"

/* ================================================================== the types
 *
 * Per type: QK values and BB bytes a block, UPB 32-value units a block, NR raw dwords a unit,
 * TB bytes of LDS table. load() reads unit u of the block at `b` into raw dwords; goff(u, G) is
 * where group G (8 consecutive values) of the unit starts in the block; dec<G>() turns the raw
 * dwords into the group's eight f32 values, each by llama.cpp's formula. */
template <int T> struct Gg;

template <bool NT = false>
__device__ __forceinline__ uint32_t gg_u8(const uint8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load((const __attribute__((address_space(1))) uint8_t*)(const void*)p);
    else return *(const __attribute__((address_space(1))) uint8_t*)(const void*)p;
}

/* Q4_K: d, dmin, scales[12], qs[128]. Chunk j of 64: values 0..31 are the low nibbles with scale
 * 2j, values 32..63 the high nibbles with scale 2j + 1; y = d * sc * nibble - dmin * m. A unit is
 * one l-range of 8 (l0 = 8 (u & 3)) over the chunk pair jp = u >> 2, as stock Q5_K's. */
template <> struct Gg<GG_Q4_K> {
    static constexpr int QK = 256, BB = 144, UPB = 8, NR = 8, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int jp = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b);
        r[1] = gg_d32a2<NT>(b + 4);
        r[2] = gg_d32a2<NT>(b + 8);
        r[3] = gg_d32a2<NT>(b + 12);
        r[4] = gg_d32a2<NT>(b + 16 + 64 * jp + l0);
        r[5] = gg_d32a2<NT>(b + 20 + 64 * jp + l0);
        r[6] = gg_d32a2<NT>(b + 48 + 64 * jp + l0);
        r[7] = gg_d32a2<NT>(b + 52 + 64 * jp + l0);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 64 * (g >> 1) + 32 * (g & 1) + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        constexpr int JL = G >> 1, HI = G & 1;
        const int jp = u >> 2;
        const float d = gg_h2f(r[0] & 0xffffu), dmin = gg_h2f(r[0] >> 16);
        const uint32_t qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint32_t sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint32_t mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[4 + 2 * JL + t / 4], t % 4);
            w[t] = d1 * (float)(int)(HI ? (qlb >> 4) : (qlb & 0xFu)) - m1;
        }
    }
    /* Group G for the factored form (gg_unit_fs): its eight codes as bytes, and a, o with value = a * code + o. */
    template <int G>
    __device__ static __forceinline__ void fs(const uint32_t* r, int u, uint32_t* c, float& a, float& o) {
        constexpr int JL = G >> 1, HI = G & 1;
        const int jp = u >> 2;
        const uint32_t qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint32_t sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint32_t mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        a = gg_h2f(r[0] & 0xffffu) * (float)sc;
        o = -(gg_h2f(r[0] >> 16) * (float)mn);
#pragma unroll
        for (int i = 0; i < 2; ++i)
            c[i] = (HI ? (r[4 + 2 * JL + i] >> 4) : r[4 + 2 * JL + i]) & 0x0F0F0F0Fu;
    }
};

/* IQ4_XS: d, scales_h (u16), scales_l[4], qs[128]. Sub-block ib of 32: ls = its nibble of scales_l
 * | its two bits of scales_h << 4; y[j] = d (ls - 32) kv[qs[j] & 15], y[j + 16] with qs[j] >> 4. */
template <> struct Gg<GG_IQ4_XS> {
    static constexpr int QK = 256, BB = 136, UPB = 8, NR = 6, TB = 64;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_d32a2<NT>(b);
        r[1] = gg_d32a2<NT>(b + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[2 + i] = gg_d32a2<NT>(b + 8 + 16 * u + 4 * i);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void* tab, float* w) {
        const float* kv = (const float*)tab;
        const uint32_t lo = (gg_byte(r[1], u >> 1) >> (4 * (u & 1))) & 0xFu;
        const uint32_t hi = ((r[0] >> 16) >> (2 * u)) & 3u;
        const float dl = gg_h2f(r[0] & 0xffffu) * (float)((int)(lo | (hi << 4)) - 32);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[2 + 2 * (G & 1) + t / 4], t % 4);
            w[t] = dl * kv[G >= 2 ? (by >> 4) : (by & 0xFu)];
        }
    }
    /* As Gg<GG_Q4_K>::fs, value = a * codebook[code]: gg_unit_dot's lookup (G4R_GV_IQ4DOT). */
    template <int G>
    __device__ static __forceinline__ void fs(const uint32_t* r, int u, uint32_t* c, float& a, float& o) {
        const uint32_t lo = (gg_byte(r[1], u >> 1) >> (4 * (u & 1))) & 0xFu, hi = ((r[0] >> 16) >> (2 * u)) & 3u;
        a = gg_h2f(r[0] & 0xffffu) * (float)((int)(lo | (hi << 4)) - 32);
        o = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) c[i] = (G >= 2 ? (r[2 + 2 * (G & 1) + i] >> 4) : r[2 + 2 * (G & 1) + i]) & 0x0F0F0F0Fu;
    }
};

/* IQ2_S: d, qs[64] (32 index bytes, then 32 sign bytes), qh[8], scales[8]. Sub-block ib, group l:
 * grid index qs[4 ib + l] | bits 2l..2l+1 of qh[ib] << 8; signs qs[32 + 4 ib + l], bit t for value
 * t; db = d (0.5 + n) 0.25 with n the low nibble of scales[ib] for l 0..1, the high for 2..3. */
template <> struct Gg<GG_IQ2_S> {
    static constexpr int QK = 256, BB = 82, UPB = 8, NR = 4, TB = 8192;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 4 * u);
        r[2] = gg_d32a2<NT>(b + 34 + 4 * u);
        r[3] = gg_u8<NT>(b + 66 + u) | (gg_u8<NT>(b + 74 + u) << 8);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t qh = r[3] & 0xffu, sc = r[3] >> 8;
        const float db = gg_h2f(r[0]) * (0.5f + (float)(G < 2 ? (sc & 0xFu) : (sc >> 4))) * 0.25f;
        const uint32_t gi = gg_byte(r[1], G) | (((qh >> (2 * G)) & 3u) << 8);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
        const uint32_t sg = gg_byte(r[2], G);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? lo : hi, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* IQ3_S: d, qs[64], qh[8], signs[32], scales[4]. Sub-block ib, group l (8 values): two grid indices
 * qs[8 ib + 2l], qs[8 ib + 2l + 1], ninth bits 2l and 2l+1 of qh[ib]; signs[4 ib + l], bit t for
 * value t; db = d (1 + 2 n) with n sub-block ib's nibble of scales[ib / 2]. */
template <> struct Gg<GG_IQ3_S> {
    static constexpr int QK = 256, BB = 110, UPB = 8, NR = 4, TB = 2048;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b) | (gg_u8<NT>(b + 66 + u) << 16) | (gg_u8<NT>(b + 106 + (u >> 1)) << 24);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
        r[3] = gg_d32a2<NT>(b + 74 + 4 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t qh = (r[0] >> 16) & 0xffu;
        const uint32_t n = ((r[0] >> 24) >> (4 * (u & 1))) & 0xFu;
        const float db = gg_h2f(r[0] & 0xffffu) * (float)(int)(1 + 2 * n);
        const uint32_t cw = r[1 + (G >> 1)];
        const uint32_t g0 = grid[gg_byte(cw, 2 * (G & 1)) | (((qh >> (2 * G)) & 1u) << 8)];
        const uint32_t g1 = grid[gg_byte(cw, 2 * (G & 1) + 1) | (((qh >> (2 * G + 1)) & 1u) << 8)];
        const uint32_t sg = gg_byte(r[3], G);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? g0 : g1, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
    /* For gg_unit_dot (G4R_GV_DOTX): the eight magnitudes as bytes, their signs (bit t set: negative), value = a * +-magnitude. */
    template <int G>
    __device__ static __forceinline__ void fsg(const uint32_t* r, int u, const void* tab, uint32_t* c, uint32_t& sg, float& a) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t qh = (r[0] >> 16) & 0xffu, cw = r[1 + (G >> 1)];
        a = gg_h2f(r[0] & 0xffffu) * (float)(int)(1 + 2 * (((r[0] >> 24) >> (4 * (u & 1))) & 0xFu));
        c[0] = grid[gg_byte(cw, 2 * (G & 1)) | (((qh >> (2 * G)) & 1u) << 8)];
        c[1] = grid[gg_byte(cw, 2 * (G & 1) + 1) | (((qh >> (2 * G + 1)) & 1u) << 8)];
        sg = gg_byte(r[3], G);
    }
};

/* Q2_0: d, qs[16]; 64 values, value j in bits 2 (j % 4) of qs[j / 4]; y = (code - 1) d. */
template <> struct Gg<GG_Q2_0> {
    static constexpr int QK = 64, BB = 18, UPB = 2, NR = 3, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
        const uint32_t cw = r[1 + (G >> 1)] >> (16 * (G & 1));
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = (float)((int)((cw >> (2 * t)) & 3u) - 1) * d;
    }
    /* As Gg<GG_Q4_K>::fs (G4R_GV_DOTX): the codes as bytes, value = a * code + o. */
    template <int G>
    __device__ static __forceinline__ void fs(const uint32_t* r, int, uint32_t* c, float& a, float& o) {
        a = gg_h2f(r[0]);
        o = -a;
        const uint32_t cw = r[1 + (G >> 1)] >> (16 * (G & 1));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t v = (cw >> (8 * i)) & 0xffu;              /* four 2-bit codes, spread to bytes */
            c[i] = (v | (v << 6) | (v << 12) | (v << 18)) & 0x03030303u;
        }
    }
};

/* IQ4_NL: d, qs[16]. y[j] = d * kvalues[qs[j] & 15], y[j + 16] = d * kvalues[qs[j] >> 4]. */
template <> struct Gg<GG_IQ4_NL> {
    static constexpr int QK = 32, BB = 18, UPB = 1, NR = 5, TB = 64;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[1 + i] = gg_d32a2<NT>(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const float* kv = (const float*)tab;
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[1 + 2 * (G & 1) + t / 4], t % 4);
            w[t] = d * kv[G >= 2 ? (by >> 4) : (by & 0xFu)];
        }
    }
    template <int G>
    __device__ static __forceinline__ void fs(const uint32_t* r, int, uint32_t* c, float& a, float& o) {
        a = gg_h2f(r[0]);
        o = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) c[i] = (G >= 2 ? (r[1 + 2 * (G & 1) + i] >> 4) : r[1 + 2 * (G & 1) + i]) & 0x0F0F0F0Fu;
    }
};

#ifdef G4R_I8
/* IQ3_XXS (experimental, with the G4R_I8 kernels): d, qs[96]. Eight 32-value sub-blocks: codes[8] (a grid index for each
 * four values), then scales_and_signs (aux32 = four scale bits << 28 and four seven-bit sign masks; db = d (0.5 + scale) 0.5).
 * Group G (8 values) is grid[code 2G], grid[code 2G + 1], negated by bit t of ksigns(aux >> 7 G). As llama.cpp's
 * dequantize_row_iq3_xxs. */
template <> struct Gg<GG_IQ3_XXS> {
    static constexpr int QK = 256, BB = 98, UPB = 8, NR = 4, TB = 1024;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
        r[3] = gg_d32a2<NT>(b + 66 + 4 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const uint32_t aux = r[3];
        const float db = gg_h2f(r[0]) * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t cw = r[1 + (G >> 1)];
        const uint32_t g0 = grid[gg_byte(cw, 2 * (G & 1))], g1 = grid[gg_byte(cw, 2 * (G & 1) + 1)];
        const uint32_t sx = (aux >> (7 * G)) & 127u;
        const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? g0 : g1, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};
#endif

/* q5_K and q6_K exactly as libr4d/r4d_ds41_ggml.hip decodes them (Radiance 2.10.1, Apache-2.0, LICENSES/Apache-2.0.txt): the
 * same loads into the same raw dwords and the same per-value formula. The plugin's own q5_K and q6_K decode rows (K56)
 * lost on 18 Dec (docs/attempts) and are served only with G4R_GV_K56=1 (21 Dec step 3, for G4R_GV_W16's forms); they
 * are also the reference the rescoring rows' host check (tests/host_check.py) compares g4r_rerank.h's reads with.
 *
 * Q5_K: d, dmin, scales[12], qh[32], qs[128]. Chunk j of 64: d1 = d * sc, m1 = dmin * m from
 * scale_min_k4(2j + hi); y = d1 * (nibble + 16 * qh bit (2j + hi)) - m1. A unit is one l-range of
 * 8 (l0 = 8 (u & 3)) over the chunk pair jp = u >> 2: groups (j = 2jp + G/2, hi = G & 1). */
template <> struct Gg<GG_Q5_K> {
    static constexpr int QK = 256, BB = 176, UPB = 8, NR = 10, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int jp = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32<NT>(b);
        r[1] = gg_d32<NT>(b + 4);
        r[2] = gg_d32<NT>(b + 8);
        r[3] = gg_d32<NT>(b + 12);
        r[4] = gg_d32<NT>(b + 16 + l0);
        r[5] = gg_d32<NT>(b + 20 + l0);
        r[6] = gg_d32<NT>(b + 48 + 64 * jp + l0);
        r[7] = gg_d32<NT>(b + 52 + 64 * jp + l0);
        r[8] = gg_d32<NT>(b + 80 + 64 * jp + l0);
        r[9] = gg_d32<NT>(b + 84 + 64 * jp + l0);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 64 * (g >> 1) + 32 * (g & 1) + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        constexpr int JL = G >> 1, HI = G & 1;
        const int jp = u >> 2;
        const float d = gg_h2f(r[0] & 0xffffu), dmin = gg_h2f(r[0] >> 16);
        const uint32_t qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint32_t sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint32_t mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
        const int hs = 4 * jp + G;            /* the qh bit: 2j + hi */
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[6 + 2 * JL + t / 4], t % 4);
            const uint32_t q = HI ? (qlb >> 4) : (qlb & 0xFu);
            const uint32_t hb = (gg_byte(r[4 + t / 4], t % 4) >> hs) & 1u;
            w[t] = d1 * (float)(int)(q + (hb << 4)) - m1;
        }
    }
    /* Group G for the factored form (gg_unit_fs): its eight codes as bytes, and a, o with value = a * code + o. */
    template <int G>
    __device__ static __forceinline__ void fs(const uint32_t* r, int u, uint32_t* c, float& a, float& o) {
        constexpr int JL = G >> 1, HI = G & 1;
        const int jp = u >> 2;
        const uint32_t qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint32_t sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint32_t mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        a = gg_h2f(r[0] & 0xffffu) * (float)sc;
        o = -(gg_h2f(r[0] >> 16) * (float)mn);
#pragma unroll
        for (int i = 0; i < 2; ++i)
            c[i] = ((HI ? (r[6 + 2 * JL + i] >> 4) : r[6 + 2 * JL + i]) & 0x0F0F0F0Fu)
                 | (((r[4 + i] >> (4 * jp + G)) & 0x01010101u) << 4);
    }
};

/* Q6_K (as above): ql[128], qh[64], scales[16] (int8), d. Half h of 128: y[l + 32q] =
 * d * sc[is + 2q] * (q6 - 32), q6 = ql nibble | 2 qh bits << 4. A unit is one l-range of 8
 * (l0 = 8 (u & 3)) of half h = u >> 2 over the four quarters q (the groups). */
template <> struct Gg<GG_Q6_K> {
    static constexpr int QK = 256, BB = 210, UPB = 8, NR = 9, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int h = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b + 64 * h + l0);
        r[1] = gg_d32a2<NT>(b + 64 * h + l0 + 4);
        r[2] = gg_d32a2<NT>(b + 64 * h + 32 + l0);
        r[3] = gg_d32a2<NT>(b + 64 * h + 36 + l0);
        r[4] = gg_d32a2<NT>(b + 128 + 32 * h + l0);
        r[5] = gg_d32a2<NT>(b + 132 + 32 * h + l0);
        r[6] = gg_d32a2<NT>(b + 192 + 8 * h);
        r[7] = gg_d32a2<NT>(b + 196 + 8 * h);
        r[8] = gg_u16<NT>(b + 208);
    }
    __device__ static __forceinline__ int goff(int u, int g) {
        return 128 * (u >> 2) + 32 * g + 8 * (u & 3);
    }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        const int is = (u & 3) >> 1;
        const int sc = gg_sbyte(G < 2 ? r[6] : r[7], 2 * (G & 1) + is);
        const float ds = gg_h2f(r[8]) * (float)sc;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t qlb = gg_byte(r[(G & 1) * 2 + t / 4], t % 4);
            const uint32_t nib = G >= 2 ? (qlb >> 4) : (qlb & 0xFu);
            const uint32_t hb = (gg_byte(r[4 + t / 4], t % 4) >> (2 * G)) & 3u;
            w[t] = ds * (float)((int)(nib | (hb << 4)) - 32);
        }
    }
    /* Group G for the factored form (gg_unit_fs): its eight codes as bytes, and a, o with value = a * code + o. */
    template <int G>
    __device__ static __forceinline__ void fs(const uint32_t* r, int u, uint32_t* c, float& a, float& o) {
        const int is = (u & 3) >> 1;
        a = gg_h2f(r[8]) * (float)gg_sbyte(G < 2 ? r[6] : r[7], 2 * (G & 1) + is);
        o = -32.0f * a;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            c[i] = ((G >= 2 ? (r[(G & 1) * 2 + i] >> 4) : r[(G & 1) * 2 + i]) & 0x0F0F0F0Fu)
                 | (((r[4 + i] >> (2 * G)) & 0x03030303u) << 4);
    }
};

/* The types ISTA-DASLab's Q2_0, IQ2_XS and IQ3_XXS builds add to the two first served (Dec 2026).
 *
 * IQ2_XXS: d, qs[32] u16. Sub-block ib: aux0 = four grid indices, aux1 = 4 x 7 sign bits and the scale; db = d (0.5 +
 * (aux1 >> 28)) 0.25. Radiance's own Gg<GG_IQ2_XXS> (libr4d/r4d_ds41_ggml.hip, Apache-2.0): its rows serve the prompt and
 * the steps past the int8 kernel's; this copy is the int8 kernel's loads and the checks' exact form. */
template <> struct Gg<GG_IQ2_XXS> {
    static constexpr int QK = 256, BB = 66, UPB = 8, NR = 3, TB = 2048;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const float db = gg_h2f(r[0]) * (0.5f + (float)(r[2] >> 28)) * 0.25f;
        const uint32_t gi = gg_byte(r[1], G);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
        const uint32_t sx = (r[2] >> (7 * G)) & 127u;
        const uint32_t sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? lo : hi, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* IQ2_XS: d, qs[32] u16, scales[8]. Group l of sub-block ib is qs[4 ib + l]: nine bits of grid index, seven of signs
 * (the eighth their parity); db = d (0.5 + n) 0.25, n the low nibble of scales[ib] for l 0..1, the high for 2..3. */
template <> struct Gg<GG_IQ2_XS> {
    static constexpr int QK = 256, BB = 74, UPB = 8, NR = 3, TB = 4096;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b) | (gg_u8<NT>(b + 66 + u) << 16);
        r[1] = gg_d32a2<NT>(b + 2 + 8 * u);
        r[2] = gg_d32a2<NT>(b + 6 + 8 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const float db = gg_h2f(r[0] & 0xffffu) * (0.5f + (float)((r[0] >> (G < 2 ? 16 : 20)) & 0xFu)) * 0.25f;
        const uint32_t q = (r[1 + (G >> 1)] >> (16 * (G & 1))) & 0xffffu;
        const uint32_t lo = grid[2 * (q & 511u)], hi = grid[2 * (q & 511u) + 1];
        const uint32_t sx = q >> 9, sg = sx | ((__builtin_popcount(sx) & 1u) << 7);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float m = db * (float)gg_byte(t < 4 ? lo : hi, t % 4);
            w[t] = ((sg >> t) & 1u) ? -m : m;
        }
    }
};

/* IQ1_M: qs[32], qh[16], four u16 of scales. Group l of sub-block ib: grid index qs[4 ib + l] | three bits of its qh
 * nibble << 8, the nibble's fourth bit the sign of delta = +-0.125; dl = d (2 s + 1), s three bits of the scale word
 * ib / 2 for each 16 values; y = dl (grid + delta). d is spread over the four scale words' top nibbles. The table holds
 * grid + 1 (0, 1, 2), so grid + delta = byte + (delta - 1), exact either way. */
template <> struct Gg<GG_IQ1_M> {
    static constexpr int QK = 256, BB = 56, UPB = 8, NR = 4, TB = 16384;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_d32a2<NT>(b + 48);
        r[1] = gg_d32a2<NT>(b + 52);
        r[2] = gg_d32a2<NT>(b + 4 * u);
        r[3] = gg_u16<NT>(b + 32 + 2 * u);
    }
    __device__ static __forceinline__ uint32_t d16(uint32_t s01, uint32_t s23) {
        return ((s01 >> 12) & 0xFu) | ((s01 >> 24) & 0xF0u) | ((s23 >> 4) & 0xF00u) | ((s23 >> 16) & 0xF000u);
    }
    /* The six scale bits of sub-block u: s of its first 16 values, then of its last. */
    __device__ static __forceinline__ uint32_t sc6(const uint32_t* r, int u) {
        return ((u < 4 ? r[0] : r[1]) >> (16 * ((u >> 1) & 1) + 6 * (u & 1))) & 63u;
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void* tab, float* w) {
        const uint32_t* grid = (const uint32_t*)tab;
        const float dl = gg_h2f(d16(r[0], r[1])) * (float)(int)(2 * ((sc6(r, u) >> (G < 2 ? 0 : 3)) & 7u) + 1);
        const uint32_t h = (r[3] >> (4 * G)) & 15u;
        const float c = (h & 8u) ? -1.125f : -0.875f;
        const uint32_t gi = gg_byte(r[2], G) | ((h & 7u) << 8);
        const uint32_t lo = grid[2 * gi], hi = grid[2 * gi + 1];
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = dl * ((float)gg_byte(t < 4 ? lo : hi, t % 4) + c);
    }
};

/* Q3_K: hmask[32], qs[64], scales[12], d. Value l of 32-value run s (of 4) of half j: two bits of qs[32 j + l] at 2 s, the
 * third bit 4 j + s of hmask[l]; y = d (sc - 32) (q - 4), a six-bit sc each 16 values. A unit is one l-range of 8
 * (l0 = 8 (u & 3)) over the four runs of half j = u >> 2, as the other K-quants' units here. */
template <> struct Gg<GG_Q3_K> {
    static constexpr int QK = 256, BB = 110, UPB = 8, NR = 8, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int j = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b + l0);
        r[1] = gg_d32a2<NT>(b + l0 + 4);
        r[2] = gg_d32a2<NT>(b + 32 + 32 * j + l0);
        r[3] = gg_d32a2<NT>(b + 36 + 32 * j + l0);
        r[4] = gg_d32a2<NT>(b + 96);
        r[5] = gg_d32a2<NT>(b + 100);
        r[6] = gg_d32a2<NT>(b + 104);
        r[7] = gg_u16<NT>(b + 108);
    }
    /* The scale of run G's l-half `lh`, half j: s = 8 j + 2 G + lh of sixteen; words r[0..2] are scales[12]. */
    __device__ static __forceinline__ int sc(const uint32_t* r, int j, int k) {
        const uint32_t lo = (gg_byte(r[k >> 2], k & 3) >> (4 * j)) & 15u;
        const uint32_t hi = (gg_byte(r[2], k & 3) >> (4 * j + 2 * (k >> 2))) & 3u;
        return (int)(lo | (hi << 4)) - 32;
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 128 * (u >> 2) + 32 * g + 8 * (u & 3); }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        const int j = u >> 2;
        const float dl = gg_h2f(r[7]) * (float)sc(r + 4, j, 2 * G + ((u & 3) >> 1));
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t q = (gg_byte(r[2 + t / 4], t % 4) >> (2 * G)) & 3u;
            const uint32_t h = (gg_byte(r[t / 4], t % 4) >> (4 * j + G)) & 1u;
            w[t] = dl * (float)((int)(q + 4u * h) - 4);
        }
    }
    /* As Gg<GG_Q4_K>::fs (G4R_GV_DOTX): the codes as bytes, value = a * code + o. */
    template <int G>
    __device__ static __forceinline__ void fs(const uint32_t* r, int u, uint32_t* c, float& a, float& o) {
        const int j = u >> 2;
        a = gg_h2f(r[7]) * (float)sc(r + 4, j, 2 * G + ((u & 3) >> 1));
        o = -4.0f * a;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            c[i] = ((r[2 + i] >> (2 * G)) & 0x03030303u) | (((r[i] >> (4 * j + G)) & 0x01010101u) << 2);
    }
};

/* Q4_0: d, qs[16]: IQ4_NL's layout with the plain levels, y = (q - 8) d. */
template <> struct Gg<GG_Q4_0> {
    static constexpr int QK = 32, BB = 18, UPB = 1, NR = 5, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
#pragma unroll
        for (int i = 0; i < 4; ++i) r[1 + i] = gg_d32a2<NT>(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[1 + 2 * (G & 1) + t / 4], t % 4);
            w[t] = (float)((int)(G >= 2 ? (by >> 4) : (by & 0xFu)) - 8) * d;
        }
    }
    /* As Gg<GG_Q4_K>::fs (G4R_GV_DOTX): the codes as bytes, value = a * code + o. */
    template <int G>
    __device__ static __forceinline__ void fs(const uint32_t* r, int, uint32_t* c, float& a, float& o) {
        a = gg_h2f(r[0]);
        o = -8.0f * a;
#pragma unroll
        for (int i = 0; i < 2; ++i) c[i] = (G >= 2 ? (r[1 + 2 * (G & 1) + i] >> 4) : r[1 + 2 * (G & 1) + i]) & 0x0F0F0F0Fu;
    }
};

/* Q5_0: d, qh[4], qs[16]: Q4_0's nibbles with a fifth bit, bit k of qh for value k; y = (q - 16) d. */
template <> struct Gg<GG_Q5_0> {
    static constexpr int QK = 32, BB = 22, UPB = 1, NR = 6, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
#pragma unroll
        for (int i = 0; i < 5; ++i) r[1 + i] = gg_d32a2<NT>(b + 2 + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const float d = gg_h2f(r[0]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t by = gg_byte(r[2 + 2 * (G & 1) + t / 4], t % 4);
            const uint32_t q = (G >= 2 ? (by >> 4) : (by & 0xFu)) | (((r[1] >> (8 * G + t)) & 1u) << 4);
            w[t] = (float)((int)q - 16) * d;
        }
    }
    /* As Gg<GG_Q4_K>::fs (G4R_GV_DOTX): the codes as bytes, value = a * code + o. */
    template <int G>
    __device__ static __forceinline__ void fs(const uint32_t* r, int, uint32_t* c, float& a, float& o) {
        a = gg_h2f(r[0]);
        o = -16.0f * a;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t hb = (r[1] >> (8 * G + 4 * i)) & 15u;     /* four fifth bits, spread to bytes */
            c[i] = ((G >= 2 ? (r[2 + 2 * (G & 1) + i] >> 4) : r[2 + 2 * (G & 1) + i]) & 0x0F0F0F0Fu)
                 | (((hb * 0x00204081u) & 0x01010101u) << 4);
        }
    }
};
template <> struct Gg<GG_Q2_0U> : Gg<GG_Q2_0> {};

/* Q1_0 (GGUF type 41): d, qs[16]; 128 values, value j in bit j % 8 of qs[j / 8]; y = the bit set ? d : -d. The clear bit goes
 * straight into d's sign: no product, so no rounding. */
template <> struct Gg<GG_Q1_0> {
    static constexpr int QK = 128, BB = 18, UPB = 4, NR = 2, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        r[0] = gg_u16<NT>(b);
        r[1] = gg_d32a2<NT>(b + 2 + 4 * u);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 32 * u + 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
        const uint32_t d = __float_as_uint(gg_h2f(r[0])), neg = ~r[1];
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = __uint_as_float(d ^ (((neg >> (8 * G + t)) & 1u) << 31));
    }
};

/* Q2_K (GGUF type 10): scales[16], qs[64], d, dmin. Value v of the block: code (qs[32 (v / 128) + v % 32] >> 2 ((v % 128) / 32)) & 3,
 * scale byte scales[v / 16] (low nibble the scale, high nibble the min); y = d * sc * code - dmin * m (llama.cpp's
 * dequantize_row_q2_K: dl = d * sc and ml = dmin * m once a sixteen, then dl * q - ml). A unit is Q3_K's: half j = u >> 2,
 * l-range l0 = 8 (u & 3), group G the two-bit shift; its scale is scales[8 j + 2 G + (l0 >= 16)]. */
template <> struct Gg<GG_Q2_K> {
    static constexpr int QK = 256, BB = 84, UPB = 8, NR = 5, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int u, uint32_t* r) {
        const int j = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_d32a2<NT>(b + 16 + 32 * j + l0);
        r[1] = gg_d32a2<NT>(b + 20 + 32 * j + l0);
        r[2] = gg_d32a2<NT>(b + 8 * j);
        r[3] = gg_d32a2<NT>(b + 8 * j + 4);
        r[4] = gg_d32a2<NT>(b + 80);
    }
    __device__ static __forceinline__ int goff(int u, int g) { return 128 * (u >> 2) + 32 * g + 8 * (u & 3); }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int u, const void*, float* w) {
        const int k = 2 * G + ((u & 3) >> 1);
        const uint32_t sc = gg_byte(r[2 + (k >> 2)], k & 3);
        const float d1 = gg_h2f(r[4] & 0xffffu) * (float)(sc & 15u), m1 = gg_h2f(r[4] >> 16) * (float)(sc >> 4);
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = d1 * (float)(int)((gg_byte(r[t / 4], t % 4) >> (2 * G)) & 3u) - m1;
    }
    /* As Gg<GG_Q4_K>::fs: the codes as bytes, value = a * code + o. */
    template <int G>
    __device__ static __forceinline__ void fs(const uint32_t* r, int u, uint32_t* c, float& a, float& o) {
        const int k = 2 * G + ((u & 3) >> 1);
        const uint32_t sc = gg_byte(r[2 + (k >> 2)], k & 3);
        a = gg_h2f(r[4] & 0xffffu) * (float)(sc & 15u);
        o = -(gg_h2f(r[4] >> 16) * (float)(sc >> 4));
#pragma unroll
        for (int i = 0; i < 2; ++i) c[i] = (r[i] >> (2 * G)) & 0x03030303u;
    }
};

/* The float logical form: 32 values a unit, read as they are. */
template <> struct Gg<GG_F32> {
    static constexpr int QK = 32, BB = 128, UPB = 1, NR = 32, TB = 0;
    template <bool NT = false>
    __device__ static __forceinline__ void load(const uint8_t* b, int, uint32_t* r) {
#pragma unroll
        for (int i = 0; i < 32; ++i) r[i] = gg_d32<NT>(b + 4 * i);
    }
    __device__ static __forceinline__ int goff(int, int g) { return 8 * g; }
    template <int G>
    __device__ static __forceinline__ void dec(const uint32_t* r, int, const void*, float* w) {
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = __uint_as_float(r[8 * G + t]);
    }
};

/* The type's table into LDS at `lds`, by the whole block; the caller barriers. */
template <int T>
__device__ __forceinline__ void gg_load_table(uint8_t* lds) {
    constexpr int TB = Gg<T>::TB;
    if constexpr (TB > 0) {
        const r4d_u32x4* src = (T == GG_IQ2_S)   ? (const r4d_u32x4*)(const void*)kGgIq2sGrid
                             : (T == GG_IQ3_S)   ? (const r4d_u32x4*)(const void*)kGgIq3sGrid
                             : (T == GG_IQ2_XXS) ? (const r4d_u32x4*)(const void*)kQgIq2xxsGrid
                             : (T == GG_IQ2_XS)  ? (const r4d_u32x4*)(const void*)kQgIq2xsGrid
                             : (T == GG_IQ1_M)   ? (const r4d_u32x4*)(const void*)kQgIq1GridP1
#ifdef G4R_I8
                             : (T == GG_IQ3_XXS) ? (const r4d_u32x4*)(const void*)kQgIq3xxsGrid
#endif
                                                 : (const r4d_u32x4*)(const void*)kGgIq4nlValues;
        r4d_u32x4* dst = (r4d_u32x4*)lds;
        for (int i = (int)threadIdx.x; i < TB / 16; i += (int)blockDim.x) dst[i] = src[i];
    }
}

/* Eight bf16 activations widened to f32 (exact). `al`: the address is 16-byte aligned. */
__device__ __forceinline__ void gg_x8(const uint16_t* p, bool al, float* v) {
    uint32_t q[4];
    if (al) {
        const r4d_u32x4 t = *(gg_gu128)(const void*)p;
        q[0] = t[0]; q[1] = t[1]; q[2] = t[2]; q[3] = t[3];
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = ldg_u16(p + 2 * i) | (ldg_u16(p + 2 * i + 1) << 16);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) { v[2 * i] = bf16w_lo(q[i]); v[2 * i + 1] = bf16w_hi(q[i]); }
}

/* The same eight bf16 as four bf16-pair dwords, unconverted. */
__device__ __forceinline__ void gg_x8raw(const uint16_t* p, bool al, uint32_t* q) {
    if (al) {
        const r4d_u32x4 t = *(gg_gu128)(const void*)p;
        q[0] = t[0]; q[1] = t[1]; q[2] = t[2]; q[3] = t[3];
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = ldg_u16(p + 2 * i) | (ldg_u16(p + 2 * i + 1) << 16);
    }
}

/* ================================================================== gemv (decode) */
constexpr int kGgWaves = 8;
constexpr int kGgThreads = 256;
constexpr int kGgXM = 8;                 /* activation rows a pass */
constexpr int kGgDecodeRows = 48;        /* gemm_nt_ggml / logits_gemm_ggml: rows the decode kernel takes */
constexpr int kGgMaxExpert = 1024;

struct GgGemvArgs {
    const uint16_t* x;
    long long x_ld;                      /* elements */
    const uint8_t* w;                    /* plain weight, or stacked experts */
    const uint8_t* const* wtab;          /* expert table (device pointers), or null */
    long long w_ld;                      /* bytes a weight row */
    long long w_es;                      /* bytes an expert (stacked) */
    void* y;
    long long y_ld;
    const int32_t* sorted;
    const int32_t* off;
    int M;                               /* GEMM: activation rows; MoE: output rows T */
    int N, K;
    int XM;                              /* activation rows a pass, <= kGgXM */
    int XLM;                             /* rows whose whole K fits the LDS buffer (0..XM) */
    int XR;                              /* floats a whole staged row (K plus its pad) */
    int KC;                              /* values a chunk when the pass's rows do not fit whole */
    int rgpi;                            /* row groups a work item */
    int ipe;                             /* work items an expert (GEMM: in all) */
    int n_expert, top_k, a_sorted, AR, x_al;
    int live_off, x_off;                 /* LDS byte offsets of the live list and the rows */
};

/* A staged row: its values with 4 floats of pad after every 32, so the eight lanes of a block's
 * sub-blocks read different banks. */
__device__ __forceinline__ int gg_xphys(int kk) { return kk + ((kk >> 5) << 2); }

/* Where the sum of the eight values from kk on sits: the pad behind their 32 (gg_stage's SUM). */
__device__ __forceinline__ int gg_xsum(int kk) { return (kk >> 5) * 36 + 32 + ((kk >> 3) & 3); }

/* The activation row a pass row reads (null: a dropped slot, a row of zeros). */
template <bool MOE>
__device__ __forceinline__ const uint16_t* gg_xrow(const GgGemvArgs& A, int i) {
    int row;
    if constexpr (MOE) row = gg_moe_tok(A.sorted, i, A.top_k, A.a_sorted, A.AR);
    else row = i;
    return row >= 0 ? A.x + (long long)row * A.x_ld : nullptr;
}

/* Values [k0, k1) of rows p0 .. p0 + mc - 1 widened into LDS by the block, `xr` floats a row. */
/* SUM: also each group of eight's f32 sum, in the four floats of pad behind its 32 values (gg_unit_fs reads it). */
template <bool MOE, int NTH = kGgThreads, bool SUM = false>
__device__ __forceinline__ void gg_stage(const GgGemvArgs& A, float* xs, int p0, int mc, int k0,
                                         int k1, int xr) {
    const int c8n = (k1 - k0) >> 3;
    for (int idx = (int)threadIdx.x; idx < mc * c8n; idx += NTH) {
        const int m = idx / c8n, kk = (idx - m * c8n) << 3;
        const uint16_t* xrow = gg_xrow<MOE>(A, p0 + m);
        float v[8];
        if (xrow) {
            gg_x8(xrow + k0 + kk, A.x_al != 0, v);
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) v[t] = 0.0f;
        }
        float* d = xs + m * xr + gg_xphys(kk);
        *(float4*)d = make_float4(v[0], v[1], v[2], v[3]);
        *(float4*)(d + 4) = make_float4(v[4], v[5], v[6], v[7]);
        if constexpr (SUM)
            xs[m * xr + gg_xsum(kk)] = ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
    }
}

/* One unit of RPW rows into the sums; the staged rows hold values from kb on, xr floats a row. */
template <int T, int RPW>
__device__ __forceinline__ void gg_unit(const uint32_t (&raw)[RPW][Gg<T>::NR], int U,
                                        const float* xs, int xr, int kb, int mc, const void* tab,
                                        const bool (&ok)[RPW], float (&acc)[RPW][kGgXM]) {
    using Q = Gg<T>;
    const int b = U / Q::UPB, u = U - b * Q::UPB;
    gg_for<4>([&](auto gi) {
        constexpr int G = decltype(gi)::value;
        const int kk = b * Q::QK + Q::goff(u, G) - kb;
        float w[RPW][8];
#pragma unroll
        for (int r = 0; r < RPW; ++r)
            if (ok[r]) Q::template dec<G>(raw[r], u, tab, w[r]);
#pragma unroll
        for (int m = 0; m < kGgXM; ++m) {
            if (m < mc) {
                const float* xp = xs + m * xr + gg_xphys(kk);
                const float4 a = *(const float4*)xp;
                const float4 c = *(const float4*)(xp + 4);
                const float xv[8] = { a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w };
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    if (ok[r]) {
#pragma unroll
                        for (int t = 0; t < 8; ++t) acc[r][m] += xv[t] * w[r][t];
                    }
            }
        }
    });
}

/* gg_unit in the factored form (G4R_GV_FACT; q4_K, q5_K, q6_K): a group's scale and offset are applied once to its
 * sums, sum(x (a q + o)) = a sum(x q) + o sum(x), so a value costs a conversion and one FMA a token row, where dec()
 * and the f32 sum cost it about nine operations at one row. The weights are the same values; the rounding order isn't,
 * so the last bits differ from the served kernel's. A row's bits don't depend on the other rows or on M.
 * The idea is llama.cpp's (vec_dot_q4_K_q8_1, vec_dot_q6_K_q8_1; MIT), on f32 activations as in ErikBAndersen's
 * radiance-gguf-pack 53412ee (vendor/libr4d/r4d_ggml_k1.hip, Apache-2.0: one token row); no code is copied. */
template <int T> constexpr bool gg_fs_type() { return T == GG_Q4_K || T == GG_Q5_K || T == GG_Q6_K; }
template <int T, int RPW>
__device__ __forceinline__ void gg_unit_fs(const uint32_t (&raw)[RPW][Gg<T>::NR], int U, const float* xs, int xr,
                                           int kb, int mc, const bool (&ok)[RPW], float (&acc)[RPW][kGgXM]) {
    using Q = Gg<T>;
    const int b = U / Q::UPB, u = U - b * Q::UPB;
    gg_for<4>([&](auto gi) {
        constexpr int G = decltype(gi)::value;
        const int kk = b * Q::QK + Q::goff(u, G) - kb;
        float q[RPW][8], a[RPW], o[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r)
            if (ok[r]) {
                uint32_t c[2];
                Q::template fs<G>(raw[r], u, c, a[r], o[r]);
#pragma unroll
                for (int t = 0; t < 8; ++t) q[r][t] = (float)((c[t >> 2] >> (8 * (t & 3))) & 0xffu);
            }
#pragma unroll
        for (int m = 0; m < kGgXM; ++m) {
            if (m < mc) {
                const float* xp = xs + m * xr + gg_xphys(kk);
                const float4 e = *(const float4*)xp;
                const float4 f = *(const float4*)(xp + 4);
                const float xv[8] = { e.x, e.y, e.z, e.w, f.x, f.y, f.z, f.w };
                const float X = xs[m * xr + gg_xsum(kk)];
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    if (ok[r]) {
                        float s = xv[0] * q[r][0];
#pragma unroll
                        for (int t = 1; t < 8; ++t) s = __builtin_fmaf(xv[t], q[r][t], s);
                        acc[r][m] = __builtin_fmaf(o[r], X, __builtin_fmaf(a[r], s, acc[r][m]));
                    }
            }
        }
    });
}

/* The factored form on bf16 pairs (kGvDot, G4R_GV_FACT=2). The token rows stay bf16 in LDS, so a value costs half the LDS
 * bytes (a CU reads 64 bytes of LDS a clock, and every weight row reads every token row), and v_dot2_f32_bf16 takes two
 * values an instruction. The codes (0..63) and their products with a bf16 value are exact. 32 values take 80 bytes: 64 of
 * bf16, then their four groups' f32 sums. Stock uses the same instruction for iq1_s and iq2_xxs (mdd_unit). */
typedef __bf16 gg_bf16x2 __attribute__((ext_vector_type(2)));
/* iq4_xs and iq4_nl: the codes index a codebook of 16 small integers (-127..113, exact in bf16). The table holds all 256
 * pairs of them as bf16 pairs, so one LDS read gives two values and there is nothing to convert. */
template <int T> constexpr bool gg_iq4_type() { return T == GG_IQ4_XS || T == GG_IQ4_NL; }
/* The other dense types of the Flash-Next packs (G4R_GV_DOTX): q3_K, q4_0, q5_0 and q2_0 as the K-quants, iq3_s with signs. */
template <int T> constexpr bool gg_dotx_type() { return T == GG_Q3_K || T == GG_Q4_0 || T == GG_Q5_0 || T == GG_Q2_0 || T == GG_IQ3_S; }
template <int T> constexpr bool gg_dot_type() { return gg_fs_type<T>() || gg_iq4_type<T>() || gg_dotx_type<T>(); }
template <int T> constexpr bool gg_dot_offset() { return !gg_iq4_type<T>() && T != GG_IQ3_S; }       /* value = a code + o */
constexpr int kGgIq4PairBytes = 1024;
__device__ __forceinline__ void gg_load_iq4_pairs(uint8_t* lds) {
    const float* kv = (const float*)(const void*)kGgIq4nlValues;
    for (int i = (int)threadIdx.x; i < 256; i += (int)blockDim.x)
        ((uint32_t*)lds)[i] = (__float_as_uint(kv[i & 15]) >> 16) | (__float_as_uint(kv[i >> 4]) & 0xffff0000u);
}
__device__ __forceinline__ float gg_dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(gg_bf16x2, a), __builtin_bit_cast(gg_bf16x2, b), c, false);
}
__host__ __device__ __forceinline__ int gg_xr16(int k) { return k / 8 * 5; }     /* floats k staged values take */
template <int NTH>
__device__ __forceinline__ void gg_stage16(const GgGemvArgs& A, float* xs, int p0, int mc, int k0, int k1, int xr) {
    const int c8n = (k1 - k0) >> 3;
    for (int idx = (int)threadIdx.x; idx < mc * c8n; idx += NTH) {
        const int m = idx / c8n, kk = (idx - m * c8n) << 3;
        uint32_t q[4];
        gg_x8raw(A.x + (long long)(p0 + m) * A.x_ld + k0 + kk, A.x_al != 0, q);
        float* d = xs + m * xr + (kk >> 5) * 20;
        *(r4d_u32x4*)(void*)(d + ((kk & 31) >> 1)) = r4d_u32x4{ q[0], q[1], q[2], q[3] };
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            s += __uint_as_float(q[i] << 16) + __uint_as_float(q[i] & 0xffff0000u);
        d[16 + ((kk >> 3) & 3)] = s;
    }
}
template <int T, int RPW>
__device__ __forceinline__ void gg_unit_dot(const uint32_t (&raw)[RPW][Gg<T>::NR], int U, const float* xs, int xr,
                                            int kb, int mc, const void* tab, const bool (&ok)[RPW],
                                            float (&acc)[RPW][kGgXM]) {
    using Q = Gg<T>;
    const int b = U / Q::UPB, u = U - b * Q::UPB;
    gg_for<4>([&](auto gi) {
        constexpr int G = decltype(gi)::value;
        const int kk = b * Q::QK + Q::goff(u, G) - kb;
        uint32_t q[RPW][4];                              /* the codes as bf16 pairs: a small integer's f32 has a zero low half */
        float a[RPW], o[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r)
            if (ok[r]) {
                uint32_t c[2], sg = 0;
                if constexpr (T == GG_IQ3_S) Q::template fsg<G>(raw[r], u, tab, c, sg, a[r]);
                else Q::template fs<G>(raw[r], u, c, a[r], o[r]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (gg_iq4_type<T>()) {
                        const uint32_t p = c[i >> 1] | (c[i >> 1] >> 4);      /* bytes 0 and 2: two codes each */
                        q[r][i] = ((const uint32_t*)tab)[(p >> (16 * (i & 1))) & 0xffu];
                        continue;
                    }
                    const uint32_t w = c[i >> 1] >> (16 * (i & 1));
                    q[r][i] = (__float_as_uint((float)(w & 0xffu)) >> 16) | __float_as_uint((float)((w >> 8) & 0xffu));
                    if constexpr (T == GG_IQ3_S)
                        q[r][i] ^= ((sg << (15 - 2 * i)) & 0x8000u) | ((sg << (30 - 2 * i)) & 0x80000000u);
                }
            }
#pragma unroll
        for (int m = 0; m < kGgXM; ++m) {
            if (m < mc) {
                const float* xp = xs + m * xr + (kk >> 5) * 20;
                const r4d_u32x4 xv = *(const r4d_u32x4*)(const void*)(xp + ((kk & 31) >> 1));
                float X = 0.0f;
                if constexpr (gg_dot_offset<T>()) X = xp[16 + ((kk >> 3) & 3)];
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    if (ok[r]) {
                        float s = 0.0f;
#pragma unroll
                        for (int i = 0; i < 4; ++i) s = gg_dot2(xv[i], q[r][i], s);
                        acc[r][m] = __builtin_fmaf(a[r], s, acc[r][m]);
                        if constexpr (gg_dot_offset<T>()) acc[r][m] = __builtin_fmaf(o[r], X, acc[r][m]);
                    }
            }
        }
    });
}

/* gg_gemv_kernel's PF bits (see there), needed by gg_row. */
constexpr int kGvW16 = 2, kGvFact = 4, kGvDot = 8, kGvI8 = 16, kGvUni = 32, kGvFence = 64, kGvW12 = 128;

/* Units [U0, U1) of rows n0.. into the sums: lane = unit mod 32 (U0 a multiple of 32), UF units
 * a lane in flight (eight for the three-word I-quant units, two for the K-quants' and q8_0's). A
 * lane's units and their order are the same whether K is staged whole or in chunks of a multiple
 * of 32 units, so the bits do not depend on M or on the path. */
template <int T, int RPW, int PF = 0>
__device__ __forceinline__ void gg_row(const GgGemvArgs& A, const uint8_t* wb, const float* xs,
                                       int xr, int kb, int U0, int U1, int n0, int mc, int lane,
                                       const void* tab, float (&acc)[RPW][kGgXM]) {
    using Q = Gg<T>;
    constexpr int UF = Q::NR <= 4 ? (RPW == 1 ? 8 : 4) : 2;
    bool ok[RPW];
    const uint8_t* wr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        ok[r] = n0 + r < A.N;
        wr[r] = wb + (long long)(ok[r] ? n0 + r : 0) * A.w_ld;
    }
    for (int U = U0 + lane; U < U1; U += 32 * UF) {
        uint32_t raw[UF][RPW][Q::NR];
        gg_for<UF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            const int V = U + 32 * F;
            if (V < U1) {
                const int b = V / Q::UPB;
#pragma unroll
                for (int r = 0; r < RPW; ++r)
                    if (ok[r]) Q::template load<false>(wr[r] + (long long)b * Q::BB, V - b * Q::UPB, raw[F][r]);
            }
        });
        gg_for<UF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            const int V = U + 32 * F;
            if (V < U1) {
                if constexpr (PF & kGvDot) gg_unit_dot<T, RPW>(raw[F], V, xs, xr, kb, mc, tab, ok, acc);
                else if constexpr (PF & kGvFact) gg_unit_fs<T, RPW>(raw[F], V, xs, xr, kb, mc, ok, acc);
                else gg_unit<T, RPW>(raw[F], V, xs, xr, kb, mc, tab, ok, acc);
            }
        });
    }
}

/* CH `r4dchain`: the chained form (r4d_chain.h); no block returns before its add.
 * PF named B6's load placements (docs/attempts, dropped); 0 is the served kernel, and keeps its name. Its bits now name
 * the review's dense-row forms (docs/attempts/history/REVIEW-2026-12-21-coder.md), dense rows only, each on its own switch:
 *   kGvW16 (2)  G4R_GV_W16: 16 waves a block, so one staged copy of the token rows serves 16 weight rows. At two or more
 *               token rows the staged rows cap an 8-wave block at 10 waves a SIMD (23 KB at K 2560); 16-wave blocks
 *               reach 16. Each wave computes its rows exactly as before: the same bits.
 *   kGvFact (4) G4R_GV_FACT=1: q4_K, q5_K and q6_K with each group's scale applied once to its sums (gg_unit_fs): not
 *               the served kernel's bits.
 *   kGvDot (8)  G4R_GV_FACT=2: kGvFact on bf16 token rows, two values an instruction (gg_unit_dot): kGvFact's bits.
 *               G4R_GV_IQ4DOT=1: the same for iq4_xs and iq4_nl. G4R_GV_DOTX=1: for q3_K, q4_0, q5_0, q2_0 and iq3_s.
 *               G4R_GV_LOGITS=1: also in the output layer (f32 outputs), for the types whose dense rows have it on. */
template <int T, int RPW, bool MOE, typename OT, class CH = R4dUnchained, int PF = 0>
__global__ __launch_bounds__((PF & kGvW16) ? 2 * kGgThreads : kGgThreads) void gg_gemv_kernel(GgGemvArgs A) {
    if constexpr (g4r_built(T)) {
    static_assert(PF == 0 || (!MOE && (PF & ~(kGvW16 | kGvFact | kGvDot | kGvUni)) == 0), "PF: dense-row forms only");
    static_assert(!(PF & (kGvFact | kGvDot)) ||
                      ((PF & kGvFact) && (gg_fs_type<T>() || (gg_dot_type<T>() && (PF & kGvDot)))),
                  "the factored form: q4_K, q5_K, q6_K, and the other dense types on bf16 pairs");
    constexpr int GW = (PF & kGvW16) ? 2 * kGgWaves : kGgWaves;   /* waves a block */
#include "g4r_gemv_body.inc"
    }
}

/* ================================================================== gemv for an exact number of token rows (G4R_GV_TIGHT)
 *
 * The pair form (kGvDot) with its token-row count MR a template argument, for decode steps of 1, 2 or 4 rows. gg_gemv_kernel is built for
 * up to kGgXM = 8 rows and finds the count at run time: at 2 rows each group of eight weights still walks eight scalar tests and
 * branches, waits for each row's LDS reads in turn, and turns the K-quants' two scale layouts into exec-mask regions. Here:
 *   - no test or branch on the token rows, so a unit's LDS reads issue together, ahead of the weights' wait;
 *   - three units a lane in flight in place of two: K = 2560 is 80 units, 2.5 a lane, so a row's
 *     weights go out in one go in place of two dependent trips to memory;
 *   - every load unconditional (a lane past the row's end rereads the last unit and drops the result);
 *   - the table and the token rows staged behind one barrier, not three.
 * A lane's units, their order and every operation on a value are gg_unit_dot's: the same bits as the kGvDot form it stands
 * in for, for any row count. */
constexpr int kGvExactUF = 3;
/* (m ? b : a) on bits, without a branch. */
__device__ __forceinline__ uint32_t gg_bsel(uint32_t m, uint32_t b, uint32_t a) { return (b & m) | (a & ~m); }
/* f16 to f32 by the instruction: exact, denormals included (HIP kernels keep f16 denormals), as gg_h2f; a NaN stays one. */
__device__ __forceinline__ float gg_h2f_hw(uint32_t h) { return (float)__builtin_bit_cast(_Float16, (uint16_t)h); }
/* Gg<T>::fs, with the 4- and 5-bit K-quants' two layouts of six-bit scales chosen by a mask in place of a branch. */
template <int T, int G>
__device__ __forceinline__ void gg_fs_flat(const uint32_t* r, int u, uint32_t* c, float& a, float& o) {
    if constexpr (T == GG_Q4_K || T == GG_Q5_K) {
        constexpr int JL = G >> 1, HI = G & 1, QL = T == GG_Q4_K ? 4 : 6;
        const uint32_t jm = 0u - (uint32_t)(u >> 2);             /* u >> 2 is 0 or 1 */
        const uint32_t qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint32_t sc = gg_bsel(jm, (qc & 0xFu) | ((qa >> 6) << 4), qa & 63u);
        const uint32_t mn = gg_bsel(jm, (qc >> 4) | ((qb >> 6) << 4), qb & 63u);
        a = gg_h2f_hw(r[0]) * (float)sc;
        o = -(gg_h2f_hw(r[0] >> 16) * (float)mn);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            c[i] = (HI ? (r[QL + 2 * JL + i] >> 4) : r[QL + 2 * JL + i]) & 0x0F0F0F0Fu;
            if constexpr (T == GG_Q5_K) c[i] |= ((r[4 + i] >> (4 * (u >> 2) + G)) & 0x01010101u) << 4;
        }
    } else {
        Gg<T>::template fs<G>(r, u, c, a, o);
    }
}
/* gg_unit_exact's arithmetic, on the unit's token values xv (its four groups of eight, bf16 pairs) and their group sums X, wherever
 * they came from: LDS (gg_unit_exact) or registers (G4R_GV_HOLD). */
template <int T, int RPW, int MR>
__device__ __forceinline__ void gg_unit_exact_x(const uint32_t (&raw)[RPW][Gg<T>::NR], int U, const r4d_u32x4 (&xv)[4][MR],
                                                const float (&X)[4][MR], const void* tab, float (&acc)[RPW][MR]) {
    using Q = Gg<T>;
    const int b = U / Q::UPB, u = U - b * Q::UPB;
    (void)b;
    gg_for<4>([&](auto gi) {
        constexpr int G = decltype(gi)::value;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            uint32_t c[2], sg = 0, q[4];
            float a, o = 0.0f;
            if constexpr (T == GG_IQ3_S) Q::template fsg<G>(raw[r], u, tab, c, sg, a);
            else gg_fs_flat<T, G>(raw[r], u, c, a, o);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (gg_iq4_type<T>()) {
                    const uint32_t p = c[i >> 1] | (c[i >> 1] >> 4);
                    q[i] = ((const uint32_t*)tab)[(p >> (16 * (i & 1))) & 0xffu];
                } else {
                    const uint32_t w = c[i >> 1] >> (16 * (i & 1));
                    q[i] = (__float_as_uint((float)(w & 0xffu)) >> 16) | __float_as_uint((float)((w >> 8) & 0xffu));
                    if constexpr (T == GG_IQ3_S)
                        q[i] ^= ((sg << (15 - 2 * i)) & 0x8000u) | ((sg << (30 - 2 * i)) & 0x80000000u);
                }
            }
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) s = gg_dot2(xv[G][m][i], q[i], s);
                acc[r][m] = __builtin_fmaf(a, s, acc[r][m]);
                if constexpr (gg_dot_offset<T>()) acc[r][m] = __builtin_fmaf(o, X[G][m], acc[r][m]);
            }
        }
    });
}
/* gg_unit_dot for MR token rows and RPW weight rows, all of them live. U is a unit of the row. */
template <int T, int RPW, int MR>
__device__ __forceinline__ void gg_unit_exact(const uint32_t (&raw)[RPW][Gg<T>::NR], int U, const float* xs, int xr, int kb,
                                              const void* tab, float (&acc)[RPW][MR]) {
    using Q = Gg<T>;
    const int b = U / Q::UPB, u = U - b * Q::UPB;
    r4d_u32x4 xv[4][MR];
    float X[4][MR] = {};
    gg_for<4>([&](auto gi) {                                     /* the unit's token values, before anything waits for weights */
        constexpr int G = decltype(gi)::value;
        const int kk = b * Q::QK + Q::goff(u, G) - kb;
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            const float* xp = xs + m * xr + (kk >> 5) * 20;
            xv[G][m] = *(const r4d_u32x4*)(const void*)(xp + ((kk & 31) >> 1));
            if constexpr (gg_dot_offset<T>()) X[G][m] = xp[16 + ((kk >> 3) & 3)];
        }
    });
    gg_unit_exact_x<T, RPW, MR>(raw, U, xv, X, tab, acc);
}
/* G4R_GV_I8: the token rows as int8, one scale per 32 values (symmetric, largest / 127, to nearest), as the int8 experts' (g4r_i8_body.inc).
 * Eight values take 16 bytes of LDS, one read: their codes, the scale, and the scaled sum of the codes for the weights' offset. */
template <int NTH>
__device__ __forceinline__ void gg_stage_i8(const GgGemvArgs& A, float* xs, int mc, int k0, int k1, int xr) {
    const int c32n = (k1 - k0) >> 5;
    for (int idx = (int)threadIdx.x; idx < mc * c32n; idx += NTH) {
        const int m = idx / c32n, kk = (idx - m * c32n) << 5;
        float v[4][8], am = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            gg_x8(A.x + (long long)m * A.x_ld + k0 + kk + 8 * g, A.x_al != 0, v[g]);
#pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[g][i]));
        }
        const float inv = am >= 0x1p-121f ? 127.0f / am : 0.0f, sc = am / 127.0f;     /* see g4r_i8_body.inc */
        float* d = xs + m * xr + (kk >> 1);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t c[2] = { 0u, 0u };
            int s = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q = (int)rintf(v[g][i] * inv);
                s += q;
                c[i >> 2] |= ((uint32_t)q & 0xffu) << (8 * (i & 3));
            }
            *(r4d_u32x4*)(void*)(d + 4 * g) = r4d_u32x4{ c[0], c[1], __float_as_uint(sc), __float_as_uint(sc * (float)s) };
        }
    }
}
template <int T> constexpr bool gg_gvi8_type() { return T == GG_Q4_K || T == GG_Q5_K || T == GG_Q6_K; }
template <int T, int RPW, int MR>
__device__ __forceinline__ void gg_unit_exact_i8(const uint32_t (&raw)[RPW][Gg<T>::NR], int U, const float* xs, int xr, int kb,
                                                 float (&acc)[RPW][MR]) {
    using Q = Gg<T>;
    const int b = U / Q::UPB, u = U - b * Q::UPB;
    r4d_u32x4 xv[4][MR];
    gg_for<4>([&](auto gi) {
        constexpr int G = decltype(gi)::value;
        const int kk = b * Q::QK + Q::goff(u, G) - kb;
#pragma unroll
        for (int m = 0; m < MR; ++m) xv[G][m] = *(const r4d_u32x4*)(const void*)(xs + m * xr + (kk >> 1));
    });
    gg_for<4>([&](auto gi) {
        constexpr int G = decltype(gi)::value;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            uint32_t c[2];
            float a, o = 0.0f;
            gg_fs_flat<T, G>(raw[r], u, c, a, o);
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                const int s = __builtin_amdgcn_sudot4(true, (int)c[1], true, (int)xv[G][m][1],
                                                      __builtin_amdgcn_sudot4(true, (int)c[0], true, (int)xv[G][m][0], 0, false), false);
                acc[r][m] = __builtin_fmaf(a * __uint_as_float(xv[G][m][2]), (float)s, acc[r][m]);
                acc[r][m] = __builtin_fmaf(o, __uint_as_float(xv[G][m][3]), acc[r][m]);
            }
        }
    });
}
/* The weights of the kGvExactUF units a lane from unit B on, every load unconditional. */
template <int T, int RPW>
__device__ __forceinline__ void gg_loads_exact(const uint8_t* const (&wr)[RPW], int B, int U1, int lane,
                                               uint32_t (&raw)[kGvExactUF][RPW][Gg<T>::NR]) {
    using Q = Gg<T>;
    gg_for<kGvExactUF>([&](auto fi) {
        constexpr int F = decltype(fi)::value;
        if (F > 0 && B + 32 * F >= U1) return;                   /* block-uniform */
        const int V = min(B + 32 * F + lane, U1 - 1), b = V / Q::UPB;
#pragma unroll
        for (int r = 0; r < RPW; ++r) Q::template load<false>(wr[r] + (long long)b * Q::BB, V - b * Q::UPB, raw[F][r]);
    });
}
/* gg_row's units [U0, U1). */
template <int T, int RPW, int MR, bool I8 = false, bool FENCE = false>
__device__ __forceinline__ void gg_row_exact(const uint8_t* const (&wr)[RPW], const float* xs, int xr, int kb, int U0, int U1, int lane,
                                             const void* tab, uint32_t (&raw)[kGvExactUF][RPW][Gg<T>::NR],
                                             float (&acc)[RPW][MR]) {
    for (int B = U0; B < U1; B += 32 * kGvExactUF) {
        gg_loads_exact<T, RPW>(wr, B, U1, lane, raw);
        if constexpr (FENCE) __builtin_amdgcn_sched_barrier(0);   /* no arithmetic is scheduled among the loads */
        gg_for<kGvExactUF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            if (F > 0 && B + 32 * F >= U1) return;
            const int V0 = B + 32 * F + lane;
            const bool in = V0 < U1;
            float t[RPW][MR];
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int m = 0; m < MR; ++m) t[r][m] = acc[r][m];
            if constexpr (I8) gg_unit_exact_i8<T, RPW, MR>(raw[F], in ? V0 : U1 - 1, xs, xr, kb, t);
            else gg_unit_exact<T, RPW, MR>(raw[F], in ? V0 : U1 - 1, xs, xr, kb, tab, t);
#pragma unroll
            for (int r = 0; r < RPW; ++r)
#pragma unroll
                for (int m = 0; m < MR; ++m) acc[r][m] = in ? t[r][m] : acc[r][m];
        });
    }
}
/* One row group a block (the launch's grid is nrg, rgpi 1); A.M == MR. PF: kGvW16 or 0. */
template <int T, int RPW, int MR, typename OT, class CH, int PF>
__global__ __launch_bounds__((PF & kGvW16) ? 2 * kGgThreads : kGgThreads) G4R_WAVES_2ROW(T, MR, PF) void gg_gemv_exact_kernel(GgGemvArgs A) {
    if constexpr (g4r_built(T)) {
    static_assert(gg_dot_type<T>() && (PF & ~(kGvW16 | kGvI8 | kGvFence | kGvW12)) == 0 && MR <= kGgXM, "the pair form's types, 8- or 16-wave blocks");
    constexpr bool I8 = (PF & kGvI8) != 0;
    constexpr int GW = (PF & kGvW16) ? 2 * kGgWaves : kGgWaves;
    using Q = Gg<T>;
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    if (CH::on) r4d_chain_wait();
    /* G4R_GV_PAD: a block past the last row group (the launch padded) ends at once, before any load. Block-uniform. */
    if ((int)blockIdx.x * GW * RPW >= A.N) { if (CH::on) r4d_chain_done(); return; }
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const bool whole = A.XLM >= MR;
    const int n0 = ((int)blockIdx.x * GW + wave) * RPW, KC = whole ? A.K : A.KC, xr = whole ? A.XR : I8 ? A.KC / 2 : gg_xr16(A.KC);
    const uint8_t* wr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) wr[r] = A.w + (long long)min(n0 + r, A.N - 1) * A.w_ld;   /* past N: the last row, not stored */
    uint32_t raw[kGvExactUF][RPW][Q::NR];
    if constexpr (gg_iq4_type<T>()) gg_load_iq4_pairs(gg_smem);
    else gg_load_table<T>(gg_smem);
    float* xs = (float*)(gg_smem + A.x_off);
    float acc[RPW][MR];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int m = 0; m < MR; ++m) acc[r][m] = 0.0f;
    for (int k0 = 0; k0 < A.K; k0 += KC) {
        const int k1 = min(k0 + KC, A.K);
        if (k0 > 0) lds_barrier();                               /* the chunk before is read */
        if constexpr (I8) gg_stage_i8<GW * 32>(A, xs, MR, k0, k1, xr);
        else gg_stage16<GW * 32>(A, xs, 0, MR, k0, k1, xr);
        lds_barrier();
        gg_row_exact<T, RPW, MR, I8, (PF & kGvFence) != 0>(wr, xs, xr, k0, k0 / Q::QK * Q::UPB, k1 / Q::QK * Q::UPB, lane, gg_smem, raw, acc);
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (n0 + r >= A.N) continue;
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            const float v = g4r_wave_sum(acc[r][m]);
            if (lane == 0) gg_put((OT*)A.y + (long long)m * A.y_ld + n0 + r, v);
        }
    }
    if (CH::on) r4d_chain_done();
    }
}

/* ================================================================== the token rows held in registers (G4R_GV_HOLD=R)
 *
 * gg_gemv_exact_kernel reads every unit's token values from LDS once for each weight row: at two token rows and K 2560 a wave reads about
 * 12.8 KB of LDS for a row of 1.8 KB of weights, and each block first stages the rows behind a barrier. Here a wave reads its lanes'
 * token values from memory once (the units it will meet: lane, lane + 32, lane + 64), sums each group of eight exactly as gg_stage16
 * does, keeps both in registers, and then runs R weight rows in turn, with no LDS for the token rows and no barrier. A lane's units,
 * their order and every operation on a value are gg_row_exact's (gg_unit_exact_x is the same arithmetic), and the wave sum is the same:
 * the same bits as the pair form, for any R (tests/form_bench.sh says so or the form is wrong). K up to 3072 (three units a lane), one or
 * two token rows. hipfire's LDS-free gate and up made the same move, bit-identical (22.7 to 21.6 us, R9700); the cost here is
 * registers: 60 for the token values at one row, 120 at two. */
constexpr int kGvHoldUF = 3;
template <int T, int MR, int R, typename OT, class CH>
__global__ __launch_bounds__(kGgThreads) G4R_WAVES_2ROW(T, MR, 0) void gg_gemv_hold_kernel(GgGemvArgs A) {
    if constexpr (g4r_built(T)) {
    static_assert(gg_dot_type<T>() && MR >= 1 && MR <= 2 && R >= 1, "the pair form's types, one or two token rows");
    using Q = Gg<T>;
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    if (CH::on) r4d_chain_wait();
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    if constexpr (gg_iq4_type<T>()) gg_load_iq4_pairs(gg_smem);
    else gg_load_table<T>(gg_smem);
    const int UK = A.K / Q::QK * Q::UPB;
    /* This lane's units' token values and group sums, as gg_stage16 stages them (the same words, the same sum of each eight). */
    r4d_u32x4 xv[kGvHoldUF][4][MR];
    float X[kGvHoldUF][4][MR];
    gg_for<kGvHoldUF>([&](auto fi) {
        constexpr int F = decltype(fi)::value;
        if (F > 0 && 32 * F >= UK) return;                       /* block-uniform */
        const int V = min(32 * F + lane, UK - 1), b = V / Q::UPB, u = V - b * Q::UPB;
        gg_for<4>([&](auto gi) {
            constexpr int G = decltype(gi)::value;
            const int kk = b * Q::QK + Q::goff(u, G);
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                uint32_t q[4];
                gg_x8raw(A.x + (long long)m * A.x_ld + kk, A.x_al != 0, q);
                xv[F][G][m] = r4d_u32x4{ q[0], q[1], q[2], q[3] };
                float sx = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) sx += __uint_as_float(q[i] << 16) + __uint_as_float(q[i] & 0xffff0000u);
                X[F][G][m] = sx;
            }
        });
    });
    lds_barrier();                                               /* the table, if the type has one */
    const int nb = ((int)blockIdx.x * kGgWaves + wave) * R;      /* past N (G4R_GV_PAD's empty blocks): no row, nothing stored */
    for (int j = 0; j < R; ++j) {
        const int n = nb + j;
        if (n >= A.N) break;                                     /* wave-uniform */
        const uint8_t* wr[1] = { A.w + (long long)n * A.w_ld };
        uint32_t raw[kGvExactUF][1][Q::NR];
        gg_loads_exact<T, 1>(wr, 0, UK, lane, raw);
        float acc[1][MR];
#pragma unroll
        for (int m = 0; m < MR; ++m) acc[0][m] = 0.0f;
        gg_for<kGvHoldUF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            if (F > 0 && 32 * F >= UK) return;
            const int V0 = 32 * F + lane;
            const bool in = V0 < UK;
            float t[1][MR];
#pragma unroll
            for (int m = 0; m < MR; ++m) t[0][m] = acc[0][m];
            gg_unit_exact_x<T, 1, MR>(raw[F], in ? V0 : UK - 1, xv[F], X[F], gg_smem, t);
#pragma unroll
            for (int m = 0; m < MR; ++m) acc[0][m] = in ? t[0][m] : acc[0][m];
        });
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            const float v = g4r_wave_sum(acc[0][m]);
            if (lane == 0) gg_put((OT*)A.y + (long long)m * A.y_ld + n, v);
        }
    }
    if (CH::on) r4d_chain_done();
    }
}
static_assert(kGvHoldUF == kGvExactUF, "the hold form keeps gg_row_exact's units a lane");

/* The review's dense-row forms (docs/attempts/history/REVIEW-2026-12-21-coder.md, docs/attempts/history/WORKLIST-2026-12-21-coder.md),
 * each off unless its variable is 1, read at load. Dense rows of q4_K, iq4_xs, iq4_nl, iq2_s, q5_K and q6_K
 * (the last two only with G4R_GV_K56=1, docs/attempts, 21 Dec step 3), bf16 outputs.
 * G4R_GV_W16: 16-wave blocks (kGvW16) at two or more token rows, or with 2 at three or more, so that a single request's steps keep
 * the blocks that are faster for them (docs/attempts, 23 Dec); the same bits as the served kernel. */
static int g4r_env1_note(const char* n, const char* what) {
    const char* e = g4r_getenv(n);
    const int v = e && std::atoi(e) == 1 ? 1 : 0;
    if (v) std::fprintf(stderr, "g4r: %s=1: %s\n", n, what);
    return v;
}
static const int g4r_gv_w16 = [] {                             /* the fewest token rows it takes; 0 is off */
    const char* e = g4r_getenv("G4R_GV_W16");
    const int v = e ? std::atoi(e) : 0;
    if (v != 1 && v != 2) return 0;
    std::fprintf(stderr, "g4r: G4R_GV_W16=%d: dense decode rows in 16-wave blocks at %d+ token rows\n", v, v + 1);
    return v + 1;
}();
/* G4R_GV_FACT: dense q4_K, q5_K and q6_K decode rows apply a group's scale once to its sums (kGvFact); 2 does it
 * on bf16 pairs (kGvDot). Not the served kernel's bits: off unless the maintainer accepts its KL. */
static const int g4r_gv_fact = [] {
    const char* e = g4r_getenv("G4R_GV_FACT");
    const int v = e ? std::atoi(e) : 0;
    if (v == 1 || v == 2)
        std::fprintf(stderr, "g4r: G4R_GV_FACT=%d: dense q4_K, q5_K and q6_K decode rows in the factored form%s (other last bits)\n",
                     v, v == 2 ? ", bf16 pairs" : "");
    return v == 1 || v == 2 ? v : 0;
}();
static const int g4r_gv_iq4dot = g4r_env1_note("G4R_GV_IQ4DOT", "dense iq4_xs and iq4_nl decode rows on bf16 pairs (other last bits)");
static const int g4r_gv_dotx = g4r_env1_note("G4R_GV_DOTX", "dense q3_K, q4_0, q5_0, q2_0 and iq3_s decode rows on bf16 pairs (other last bits)");
static const int g4r_gv_logits = g4r_env1_note("G4R_GV_LOGITS", "output layer decode rows on bf16 pairs where the type's dense rows are (other last bits)");
/* G4R_GV_TIGHT: where the pair forms above are on, steps of one or two token rows take the kernel built for that count
 * (gg_gemv_exact_kernel). The pair form's bits. 2 also takes steps of three and four rows (MTP depth 2 and 3, or two
 * requests at depth 1), which otherwise run gg_gemv_kernel built for up to kGgXM = 8 rows and testing each at run time.
 * The returned value is the most token rows it takes. */
static const int g4r_gv_tight = [] {
    const char* e = g4r_getenv("G4R_GV_TIGHT");
    const int v = e ? std::atoi(e) : 0;
    if (v != 1 && v != 2) return 0;
    std::fprintf(stderr, "g4r: G4R_GV_TIGHT=%d: bf16-pair decode rows built for 1 to %d token rows (the same bits)\n", v, v == 1 ? 2 : 4);
    return v == 1 ? 2 : 4;
}();
/* G4R_GV_TIGHT_RPW=2: with G4R_GV_TIGHT=2, steps of three or four rows on wide weights (N / 16 >= 128, as gg_gemv_kernel's
 * rule) give each wave two weight rows in 8-wave blocks, so a unit's token values, read from LDS once, serve both rows: half
 * the LDS reads a weight row. Each row's sum is the same as with one row a wave: the same bits. */
static const int g4r_gv_tight_rpw = g4r_env1_note("G4R_GV_TIGHT_RPW", "two weight rows a wave in the 3- and 4-row tight decode rows (the same bits)") ? 2 : 1;
/* G4R_GV_HOLD=R (2 or 4; 1 is 2): where the bf16-pair forms serve one or two token rows of q4_K, q5_K, q6_K, iq4_xs or iq4_nl at K up to 3072, a
 * wave keeps its token values in registers and runs R weight rows (gg_gemv_hold_kernel): no LDS for the token rows, no barrier. The same
 * bits. Off (0) by default: a candidate of the kernel push (docs/attempts/2026-12-24-kernel-push.md). */
static const int g4r_gv_hold = [] {
    const char* e = g4r_getenv("G4R_GV_HOLD");
    int v = e && *e ? std::atoi(e) : 0;
    if (v == 1) v = 2;                                           /* 1 (as tests/form_bench.sh sets a switch): two rows a wave */
    if (v != 0 && v != 2 && v != 4) { std::fprintf(stderr, "g4r: G4R_GV_HOLD=%s ignored: 2 or 4 rows a wave (1 is 2), or 0\n", e); return 0; }
    if (v) std::fprintf(stderr, "g4r: G4R_GV_HOLD=%d: dense decode rows at one or two token rows with the token values in registers, %d rows a wave (the same bits)\n", v, v);
    return v;
}();
/* G4R_GV_PAD=B (1 to 4096): every dense decode launch (gg_gemv_kernel, its pair forms, the tight and hold rows; not the experts, not
 * G4R_CR) gets B empty blocks after its last row group, so its wave count moves off a multiple of 2,048 (64 CUs x 32 waves). The wide
 * dense rows of the Coder launch 6,144, 10,240 and 12,288 waves; boosts #78 saw a launch in the last 32 waves before such a multiple
 * run about 5x slower. An empty block computes nothing and writes nothing (gg_gemv_kernel's loop skips it, the tight kernel ends it at
 * entry, the hold kernel's waves find no row after reading their token values): every output is the same bits. Off (0) by default
 * (docs/attempts/2026-12-27-fast-set.md). A named function, not a lambda
 * (tests/lambda_scope_check.py). */
static int g4r_gv_pad_read() {
    const char* e = g4r_getenv("G4R_GV_PAD");
    const int v = e && *e ? std::atoi(e) : 0;
    if (v < 0 || v > 4096) { std::fprintf(stderr, "g4r: G4R_GV_PAD=%s ignored: 0 to 4096 empty blocks\n", e); return 0; }
    if (v) std::fprintf(stderr, "g4r: G4R_GV_PAD=%d: dense decode launches padded with %d empty blocks (the same bits)\n", v, v);
    return v;
}
static const int g4r_gv_pad = g4r_gv_pad_read();
/* G4R_GV_I8: q4_K, q5_K and q6_K dense decode rows (not the output layer) on int8 activations: 1 at one or two token rows, 4 at up to four.
 * Rounds: see docs/KL.md. */
static const int g4r_gv_i8 = [] {                              /* the most token rows it takes; 0 is off */
    const char* e = g4r_getenv("G4R_GV_I8");
    const int v = e ? std::atoi(e) : 0;
    if (v != 1 && v != 4) return 0;
    std::fprintf(stderr, "g4r: G4R_GV_I8=%d: dense q4_K, q5_K and q6_K decode rows on int8 activations at up to %d token rows (rounds)\n", v, v == 1 ? 2 : 4);
    return v == 1 ? 2 : 4;
}();
/* G4R_GV_I8_WIDE=1: those int8 inputs only at layers with more outputs than inputs (qkv, q and gate). The narrow ones (the attentions' outputs, K and V,
 * the shared expert) keep the pair sums: they made 84 % of the form's error for little of its time (docs/attempts, 27 Dec). */
static const int g4r_gv_i8_wide = g4r_env1_note("G4R_GV_I8_WIDE", "int8 dense inputs only at layers with more outputs than inputs");
/* G4R_MOE_SPLIT: the expert decode grids (exact and int8) split rows so live experts x items never pass the grid's 256
 * blocks (gg_moe). The same bits. */
static const int g4r_moe_split = g4r_env1_note("G4R_MOE_SPLIT", "expert decode grids split with no second round");
static bool gg_gv_pf_type(int ty) { return ty == GG_Q4_K || ty == GG_IQ4_XS || ty == GG_IQ4_NL || ty == GG_IQ2_S
                                           || ty == GG_Q5_K || ty == GG_Q6_K; }
/* The PF form for a dense decode launch of type ty at M token rows: 0 is the served kernel. */
/* G4R_GV_UNI=1: the bf16-pair dense rows of gg_gemv_kernel (kGvDot) with the wave's number made uniform (readfirstlane). As `tid >> 5`
 * it sits in a vector register, so every test on it (`n0 < A.N`, a row past N) is compiled as an exec-mask region with its own branch,
 * and the compiler waits for every load before one (vLLM #67341, gfx1201): 13 such regions in q4_K's and q5_K's inner loop at two token
 * rows, 25 in q6_K's (tools/devcc.sh with isa_rules.py), against none in the exact kernel, which already does this. The same values, so
 * the same bits. Off by default (kGvUni). */
/* G4R_DOWN_RGPI=P: see where it is used, in gg_moe. */
static int g4r_down_rgpi_read() {   /* a named function: startup lambdas can be merged */
    const char* e = g4r_getenv("G4R_DOWN_RGPI"); const int v = e && *e ? std::atoi(e) : 100;
    if (v < 10 || v > 100) { std::fprintf(stderr, "g4r: G4R_DOWN_RGPI=%s ignored: 10 to 100\n", e); return 100; }
    if (v != 100) std::fprintf(stderr, "g4r: G4R_DOWN_RGPI=%d: int8 downs with fewer row groups a block (the same bits)\n", v);
    return v;
}
static const int g4r_down_rgpi = g4r_down_rgpi_read();
/* G4R_GV_FENCE=1: the int8 dense rows at three and four token rows with a scheduling fence between a step's weight loads and its
 * arithmetic (26 Dec bench: 1 to 7 % faster at 3 and 4 rows, nothing at 2; the same bits). */
static const int g4r_gv_fence = g4r_env1_note("G4R_GV_FENCE", "int8 dense decode rows at three and four token rows with a fence after their loads (the same bits)");
static const int g4r_gv_xs12 = g4r_env1_note("G4R_GV_XS12", "iq4_xs dense decode rows at two token rows compiled for 12 waves a SIMD (the same bits)");
static const int g4r_gv_uni = g4r_env1_note("G4R_GV_UNI", "dense pair-form decode rows with a uniform wave number (the same bits)");
static int gg_gv_pf(int ty, long long M, bool logits) {
    if (logits) {
        const bool on = g4r_gv_logits && ((g4r_gv_fact == 2 && (ty == GG_Q4_K || ty == GG_Q5_K || ty == GG_Q6_K)) || (g4r_gv_iq4dot && ty == GG_IQ4_XS));
        return on ? kGvFact | kGvDot | (g4r_gv_w16 && M >= g4r_gv_w16 ? kGvW16 : 0) : 0;
    }
    if (ty == GG_Q3_K || ty == GG_Q4_0 || ty == GG_Q5_0 || ty == GG_Q2_0 || ty == GG_IQ3_S)
        return g4r_gv_dotx ? kGvFact | kGvDot | (g4r_gv_w16 && M >= g4r_gv_w16 ? kGvW16 : 0) : 0;
    if (!gg_gv_pf_type(ty)) return 0;
    int pf = 0;
    if (g4r_gv_w16 && M >= g4r_gv_w16) pf |= kGvW16;
    if (g4r_gv_fact && (ty == GG_Q4_K || ty == GG_Q5_K || ty == GG_Q6_K)) pf |= g4r_gv_fact == 2 ? kGvFact | kGvDot : kGvFact;
    if (g4r_gv_iq4dot && (ty == GG_IQ4_XS || ty == GG_IQ4_NL)) pf |= kGvFact | kGvDot;
    if (g4r_gv_uni && (pf & kGvDot)) pf |= kGvUni;
    return pf;
}


#ifdef G4R_I8
/* ===== PROTOTYPE (not served): iq2_s experts, decode band (one or two tokens), int8 x int8. Weights stay exact:
 * the grid's int8 magnitudes get their signs by byte arithmetic and go through v_dot4_i32_iu8 against the
 * activations, quantised per 32 values (symmetric, amax / 127, round to nearest) when staged; one f32 scale a
 * sub-block half. The activations are the only approximation. */
}  /* namespace */
int g4r_proto_i8 = [] {
    const char* e = g4r_getenv("G4R_I8");
    const int v = e ? std::atoi(e) : 0;
    if (v) std::fprintf(stderr, "g4r: G4R_I8=%d: expert decode rows on int8 activations\n", v);
    return v;
}();
/* G4R_FORCE_DECODE=1 (test only): iq2_s experts take the decode band at any token count, so a prompt goes through
 * the same kernel as decoding (the exact one, or the int8 one with G4R_I8=1), for the output test. */
/* G4R_I8_TYPES=iq2_s,iq4_nl,iq3_s,q2_0,iq3_xxs,iq2_xxs,iq2_xs,iq1_m,q1_0 (default all): which types take the int8 kernel when G4R_I8=1. */
static bool g4r_i8_type(int ty) {
    static const char* const e = g4r_getenv("G4R_I8_TYPES");
    if (!e) return true;
    const char* name = ty == GG_IQ2_S ? "iq2_s" : ty == GG_IQ3_S ? "iq3_s" : ty == GG_Q2_0 ? "q2_0" : ty == GG_IQ3_XXS ? "iq3_xxs"
                     : ty == GG_IQ2_XXS ? "iq2_xxs" : ty == GG_IQ2_XS ? "iq2_xs" : ty == GG_IQ1_M ? "iq1_m"
                     : ty == GG_IQ4_XS ? "iq4_xs" : ty == GG_Q1_0 ? "q1_0" : "iq4_nl";
    return std::strstr(e, name) != nullptr;
}
/* G4R_I8_MAXM (g4r_rows.h): the most token rows of an expert step the int8 kernels are built for (default 8: four
 * requests' decode and depth-1 verify). G4R_I8_ROWS picks the cap at run time, up to it (default: it): with S sequences at MTP depth 1
 * a step has 2 S rows. Each row's staging, dot, multiply-add order and wave sum are its own, so a row's bits are the
 * same whatever else is in the step; only a row past the cap changes, to the exact kernel's bits. */
static const int g4r_i8_rows = [] {
    const int v = g4r_i8_rows_cap();
    if (v != G4R_I8_MAXM && g4r_getenv("G4R_I8"))
        std::fprintf(stderr, "g4r: G4R_I8_ROWS=%d: int8 expert kernels on steps of up to %d token rows (build cap %d)\n",
                     v, v, G4R_I8_MAXM);
    return v;
}();
/* iq4_xs experts stay on the exact kernel: on int8 activations one layer of them cost the Coder 0.055 KL (docs/attempts). */
/* The block types gg_i8_kernel has a dot for. */
static bool g4r_i8_has(int ty) {
    return ty == GG_IQ2_S || ty == GG_IQ4_NL || ty == GG_IQ3_S || ty == GG_Q2_0 || ty == GG_IQ3_XXS || ty == GG_IQ2_XXS ||
           ty == GG_IQ2_XS || ty == GG_IQ1_M || ty == GG_Q1_0;
}
/* G4R_I8_U2=0: the lean gate_up kernels keep three units a lane at K up to 2048 too, where two do (the same bits). */
static const bool g4r_i8_u2 = g4r_env_rows("G4R_I8_U2", 1, 0, 1) != 0;
/* G4R_I8_UPQ2 (default 1, read once at load): q2_0 experts wider than 1024 values (a gate or up) take the int8 kernel's
 * gate_up forms (GG_Q2_0U: rows issued together, activations held); 0 keeps the down form. The same bits. */
int g4r_i8_upq2 = g4r_getenv("G4R_I8_UPQ2") ? std::atoi(g4r_getenv("G4R_I8_UPQ2")) : 1;
static const bool g4r_force_decode = g4r_getenv("G4R_FORCE_DECODE") != nullptr;
/* The int8 kernel's load forms (gg_i8_kernel's OPT), each off unless its variable is 1; read at load, as G4R_I8 is.
 * Not static, so a test (moe_bench) can set them. */
static int g4r_env1(const char* n) { const char* e = g4r_getenv(n); return e && std::atoi(e) == 1 ? 1 : 0; }
int g4r_i8_wide = g4r_env1("G4R_I8_WIDE");     /* gate_up row loads issued together */
int g4r_i8_tri = g4r_env1("G4R_I8_TRI");       /* B1: down types at K <= 1024, three rows a wave */
/* B19: G4R_I8_HOLD=3, gate_up types, all three units' activations and their scales held in registers; 0 or unset is
 * the kernel as it was. Forms 1 and 2 (the scales, and the first unit's activations) lost (docs/attempts): any other
 * value is 0. Rows wider than 3072 values (kI8K4) keep form 1 when 3 isn't asked for. */
static int g4r_env_hold() {
    const char* e = g4r_getenv("G4R_I8_HOLD");
    const int v = e ? std::atoi(e) : 0;
    if (v != 3) return 0;
    std::fprintf(stderr, "g4r: G4R_I8_HOLD=%d: int8 gate_up rows hold their activations in registers\n", v);
    return v;
}
int g4r_i8_hold = g4r_env_hold();
/* See kI8Uni. On by default (the same text over 6 boots, 18.60 against 18.70 ms a step, never more VGPRs); G4R_I8_UNI=0 turns it off. */
static int g4r_env_uni() {
    const char* e = g4r_getenv("G4R_I8_UNI");
    if (e && std::atoi(e) == 0 && e[0] == '0') return 0;
    return 1;
}
int g4r_i8_uni = g4r_env_uni();
/* G4R_I8_LEAN=1: the int8 kernel with fewer waits before its weights and none on the token rows (g4r_i8_lean.inc), in place of
 * whichever form WIDE, TRI, HOLD and UNI ask for. The same bits. Not static, so a test can set it. */
int g4r_i8_lean = g4r_env1_note("G4R_I8_LEAN", "int8 expert kernel with fewer waits before its weights (the same bits)");
/* G4R_I8_BITS=1: that kernel's weights signed by a byte permute and their f16 scales converted by the instruction. */
int g4r_i8_bits = g4r_env1_note("G4R_I8_BITS", "int8 expert weights signed by a byte permute (the same bits)");
/* G4R_I8_NLP=1: that kernel's iq4_nl values looked up by two byte permutes and an AND, with no 32-bit multiply (I8U<GG_IQ4_NL>::cvp). */
int g4r_i8_nlp = g4r_env1_note("G4R_I8_NLP", "int8 iq4_nl expert values looked up with no multiply (the same bits)");
namespace {
__device__ __forceinline__ int gg_sd4(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, (int)a, true, (int)b, c, false);
}
/* grid magnitudes (4 bytes) with the sign bits s4 (bit t = value t negative) applied: two's complement a byte at a
 * time; the magnitudes are at most 43, so no byte carries into the next. */
__device__ __forceinline__ uint32_t gg_signw(uint32_t g, uint32_t s4) {
    const uint32_t b1 = (s4 * 0x00204081u) & 0x01010101u;
    return (g ^ (b1 * 0xFFu)) + b1;
}
/* The forms of G4R_I8_BITS (BT = 1). gg_signw multiplies twice, one of them a full 32-bit multiply; these pick each byte from g or -g.
 * A constant in a scalar register: an instruction takes one literal only. */
__device__ __forceinline__ uint32_t gg_sconst(uint32_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    __asm__("" : "+s"(c));
#endif
    return c;
}
/* sel4: the sign of byte t at bit 8 t + 2. Every magnitude is at least 1, so 0x01010100 - g is -g in each byte. */
__device__ __forceinline__ uint32_t gg_signp(uint32_t g, uint32_t sel4) {
    return __builtin_amdgcn_perm(0x01010100u - g, g, (sel4 & gg_sconst(0x04040404u)) | 0x03020100u);
}
/* BT bit 0 is G4R_I8_BITS, bit 1 G4R_I8_NLP (iq4_nl only). */
template <int BT> __device__ __forceinline__ float gg_i8_h2f(uint32_t h) {
    if constexpr ((BT & 1) == 0) return gg_h2f(h);
    else return gg_h2f_hw(h);
}
/* Eight grid bytes with a stored sign byte (iq2_s, iq3_s). */
template <int BT> __device__ __forceinline__ void gg_sign8(uint32_t g0, uint32_t g1, uint32_t sg, uint32_t& wl, uint32_t& wh) {
    if constexpr ((BT & 1) == 0) { wl = gg_signw(g0, sg & 0xFu); wh = gg_signw(g1, sg >> 4); }
    else { wl = gg_signp(g0, (sg & 0xFu) * 0x00810204u); wh = gg_signp(g1, (sg >> 4) * 0x00810204u); }
}
/* Seven stored signs, the eighth their parity (iq2_xxs, iq2_xs, iq3_xxs). In p, bits 8 t + 2 sign values 0-3 and 8 t + 6 values 4-7. */
template <int BT> __device__ __forceinline__ void gg_sign7(uint32_t g0, uint32_t g1, uint32_t sx, uint32_t& wl, uint32_t& wh) {
    if constexpr ((BT & 1) == 0) gg_sign8<0>(g0, g1, sx | ((__builtin_popcount(sx) & 1u) << 7), wl, wh);
    else {
        const uint32_t p = (sx * 0x00810204u) | ((uint32_t)__builtin_popcount(sx) << 30);
        wl = gg_signp(g0, p);
        wh = gg_signp(g1, p >> 4);
    }
}
/* One 32-value unit of a weight row against up to two quantised activation rows: out[m] = the unit's dot product in
 * f32 with the weight's own scales folded in (the activation scale is applied by the caller). */
template <int TY> struct I8U;
/* The types served as an expert's gate and up (K = 2560), which take the gate_up forms below. */
/* Which of a unit's 32 values the staged dword c holds in byte t: in order, or in the weight's plane order (I8U<T>::PERM). */
template <int PERM> __device__ __forceinline__ constexpr int gg_i8_src(int c, int t) {
    return PERM == 1 ? (c >> 2) * 16 + 4 * t + (c & 3) : PERM == 2 ? 8 * t + c : 4 * c + t;
}
constexpr bool gg_i8_up(int ty) {
    return ty == GG_IQ2_S || ty == GG_IQ3_S || ty == GG_IQ3_XXS || ty == GG_IQ2_XXS || ty == GG_IQ2_XS ||
           ty == GG_IQ1_M || ty == GG_Q2_0U || ty == GG_Q1_0;
}
template <> struct I8U<GG_IQ2_S> {
    static constexpr int PERM = 0;
    template <int RM = 2, int BT = 0>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        const float d = gg_i8_h2f<BT>(r[0]);
        const uint32_t qh = r[3] & 0xffu, sc = r[3] >> 8;
        const float db0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f, db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        int i01[RM] = {}, i23[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t gi = gg_byte(r[1], G) | (((qh >> (2 * G)) & 3u) << 8);
            const uint32_t sg = gg_byte(r[2], G);
            uint32_t wl, wh;
            gg_sign8<BT>(grid[2 * gi], grid[2 * gi + 1], sg, wl, wh);
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                if (m < mc) {
                    const int sdot = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], 0));
                    if (G < 2) i01[m] += sdot; else i23[m] += sdot;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = db0 * (float)i01[m] + db1 * (float)i23[m];
    }
};
/* iq4_nl: the 16 int8 values sit in four registers; a byte of 4-bit indices becomes int8 by two byte permutes and a select. */
template <> struct I8U<GG_IQ4_NL> {
    static constexpr int PERM = 0;
    /* kvalues_iq4nl = -127 -104 -83 -65 -49 -35 -22 -10 | 1 13 25 38 53 69 89 113 as little-endian dwords: */
    static constexpr uint32_t T0L = 0xBFAD9881u, T0H = 0xF6EADDCFu, T1L = 0x26190D01u, T1H = 0x71594535u;
    __device__ static __forceinline__ uint32_t cv(uint32_t idx4) {
        const uint32_t sel = idx4 & 0x07070707u;
        const uint32_t a = __builtin_amdgcn_perm(T0H, T0L, sel), b = __builtin_amdgcn_perm(T1H, T1L, sel);
        const uint32_t m = ((idx4 >> 3) & 0x01010101u) * 0xFFu;
        return (b & m) | (a & ~m);
    }
    /* G4R_I8_NLP=1: the same bytes with no multiply. v_perm_b32 gives 0xFF for a selector byte of 13 or more, so index n < 8 picks
     * byte n of T0 and FF of T1, n >= 8 FF of T0 and byte n - 8 of T1, and an AND keeps the one wanted. Every input checked:
     * tests/shortcut_check.cpp. */
    __device__ static __forceinline__ uint32_t cvp(uint32_t idx4) {
        const uint32_t s0 = idx4 + (idx4 & 0x08080808u);                         /* n, or n + 8 = 16..23 */
        return __builtin_amdgcn_perm(T0H, T0L, s0) & __builtin_amdgcn_perm(T1H, T1L, s0 ^ 0x10101010u);
    }
    template <int BT> __device__ static __forceinline__ uint32_t cvb(uint32_t idx4) {
        if constexpr ((BT & 2) != 0) return cvp(idx4);
        else return cv(idx4);
    }
    template <int RM = 2, int BT = 0>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t*, const uint32_t* const* xp, const int*, int mc, float* out) {
        const float d = gg_i8_h2f<BT>(r[0]);
        int acc[RM] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = r[1 + i];
            const uint32_t wl = cvb<BT>(w & 0x0F0F0F0Fu), wh = cvb<BT>((w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int m = 0; m < RM; ++m)
                if (m < mc) acc[m] = gg_sd4(wh, xp[m][4 + i], gg_sd4(wl, xp[m][i], acc[m]));
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = d * (float)acc[m];
    }
};
template <> struct I8U<GG_IQ3_S> {
    static constexpr int PERM = 0;
    template <int RM = 2, int BT = 0>
    __device__ static __forceinline__ void dot(const uint32_t* r, int u, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        const uint32_t qh = (r[0] >> 16) & 0xffu;
        const uint32_t n = ((r[0] >> 24) >> (4 * (u & 1))) & 0xFu;
        const float db = gg_i8_h2f<BT>(r[0] & 0xffffu) * (float)(int)(1 + 2 * n);
        const uint32_t sgw = r[3];
        int acc[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t cw = r[1 + (G >> 1)];
            const uint32_t g0 = grid[gg_byte(cw, 2 * (G & 1)) | (((qh >> (2 * G)) & 1u) << 8)];
            const uint32_t g1 = grid[gg_byte(cw, 2 * (G & 1) + 1) | (((qh >> (2 * G + 1)) & 1u) << 8)];
            const uint32_t sg = gg_byte(sgw, G);
            uint32_t wl, wh;
            gg_sign8<BT>(g0, g1, sg, wl, wh);
#pragma unroll
            for (int m = 0; m < RM; ++m)
                if (m < mc) acc[m] = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], acc[m]));
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = db * (float)acc[m];
    }
};
/* q2_0: codes 0..3 (weight = code - 1). The activation is staged in plane order (PERM): dword 4 h + t holds values
 * 16 h + 4 k + t, k = 0..3, so a plane of the weight word, (w >> 2t) & 0x03030303, meets it byte for byte. The "-1" is
 * the activation's sum, taken once at staging. */
template <> struct I8U<GG_Q2_0> {
    static constexpr int PERM = 1;
    template <int RM = 2, int BT = 0>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t*, const uint32_t* const* xp, const int* isum, int mc, float* out) {
        const float d = gg_i8_h2f<BT>(r[0]);
        int acc[RM] = {};
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t pl = (r[1 + h] >> (2 * t)) & 0x03030303u;
#pragma unroll
                for (int m = 0; m < RM; ++m)
                    if (m < mc) acc[m] = gg_sd4(pl, xp[m][4 * h + t], acc[m]);
            }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = d * (float)(acc[m] - isum[m]);
    }
};
/* q1_0: a bit a value, weight = 2 bit - 1. As q2_0's planes: the staged dword t holds values t, 8 + t, 16 + t and 24 + t, so
 * (w >> t) & 0x01010101 meets it byte for byte; twice the dot less the activation's sum. Exact in integers. */
template <> struct I8U<GG_Q1_0> {
    static constexpr int PERM = 2;
    template <int RM = 2, int BT = 0>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t*, const uint32_t* const* xp, const int* isum, int mc, float* out) {
        const float d = gg_i8_h2f<BT>(r[0]);
        int acc[RM] = {};
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t pl = (r[1] >> t) & 0x01010101u;
#pragma unroll
            for (int m = 0; m < RM; ++m)
                if (m < mc) acc[m] = gg_sd4(pl, xp[m][t], acc[m]);
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = d * (float)(2 * acc[m] - isum[m]);
    }
};
#ifdef G4R_I8
template <> struct I8U<GG_IQ3_XXS> {
    static constexpr int PERM = 0;
    template <int RM = 2, int BT = 0>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        const uint32_t aux = r[3];
        const float db = gg_i8_h2f<BT>(r[0]) * (0.5f + (float)(aux >> 28)) * 0.5f;
        int acc[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t cw = r[1 + (G >> 1)];
            const uint32_t g0 = grid[gg_byte(cw, 2 * (G & 1))], g1 = grid[gg_byte(cw, 2 * (G & 1) + 1)];
            const uint32_t sx = (aux >> (7 * G)) & 127u;
            uint32_t wl, wh;
            gg_sign7<BT>(g0, g1, sx, wl, wh);
#pragma unroll
            for (int m = 0; m < RM; ++m)
                if (m < mc) acc[m] = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], acc[m]));
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = db * (float)acc[m];
    }
};
#endif
/* iq2_xxs: one scale a sub-block, the signs and their parity as iq3_xxs', iq2's grid bytes (8, 25, 43). */
template <> struct I8U<GG_IQ2_XXS> {
    static constexpr int PERM = 0;
    template <int RM = 2, int BT = 0>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        const float db = gg_i8_h2f<BT>(r[0]) * (0.5f + (float)(r[2] >> 28)) * 0.25f;
        int acc[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t gi = gg_byte(r[1], G), sx = (r[2] >> (7 * G)) & 127u;
            uint32_t wl, wh;
            gg_sign7<BT>(grid[2 * gi], grid[2 * gi + 1], sx, wl, wh);
#pragma unroll
            for (int m = 0; m < RM; ++m)
                if (m < mc) acc[m] = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], acc[m]));
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = db * (float)acc[m];
    }
};
/* iq2_xs: iq2_s' two scales a sub-block. */
template <> struct I8U<GG_IQ2_XS> {
    static constexpr int PERM = 0;
    template <int RM = 2, int BT = 0>
    __device__ static __forceinline__ void dot(const uint32_t* r, int, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        const float d = gg_i8_h2f<BT>(r[0] & 0xffffu);
        const float db0 = d * (0.5f + (float)((r[0] >> 16) & 0xFu)) * 0.25f, db1 = d * (0.5f + (float)((r[0] >> 20) & 0xFu)) * 0.25f;
        int i01[RM] = {}, i23[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t q = (r[1 + (G >> 1)] >> (16 * (G & 1))) & 0xffffu, gi = q & 511u, sx = q >> 9;
            uint32_t wl, wh;
            gg_sign7<BT>(grid[2 * gi], grid[2 * gi + 1], sx, wl, wh);
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                if (m < mc) {
                    const int sdot = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], 0));
                    if (G < 2) i01[m] += sdot; else i23[m] += sdot;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = db0 * (float)i01[m] + db1 * (float)i23[m];
    }
};
/* iq1_m: eight times a weight's grid + delta is the odd integer 8 g +- 1, so the weights stay exact as int8 (-9 .. 9) and the
 * eighth joins the scale. From the table's byte b = g + 1: 8 b - 7 or 8 b - 9 a byte at a time; adding the constant's low
 * seven bits and flipping the top one is that sum with no carry between bytes (8 b + 0x79 <= 0x89). */
template <> struct I8U<GG_IQ1_M> {
    static constexpr int PERM = 0;
    template <int RM = 2, int BT = 0>
    __device__ static __forceinline__ void dot(const uint32_t* r, int u, const uint32_t* grid, const uint32_t* const* xp, const int*, int mc, float* out) {
        using Q = Gg<GG_IQ1_M>;
        const float d = gg_i8_h2f<BT>(Q::d16(r[0], r[1])) * 0.125f;
        const uint32_t s6 = Q::sc6(r, u);
        const float dl0 = d * (float)(int)(2 * (s6 & 7u) + 1), dl1 = d * (float)(int)(2 * (s6 >> 3) + 1);
        int i01[RM] = {}, i23[RM] = {};
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            const uint32_t h = (r[3] >> (4 * G)) & 15u, gi = gg_byte(r[2], G) | ((h & 7u) << 8);
            const uint32_t k7 = (h & 8u) ? 0x77777777u : 0x79797979u;
            const uint32_t wl = ((grid[2 * gi] << 3) + k7) ^ 0x80808080u, wh = ((grid[2 * gi + 1] << 3) + k7) ^ 0x80808080u;
#pragma unroll
            for (int m = 0; m < RM; ++m) {
                if (m < mc) {
                    const int sdot = gg_sd4(wh, xp[m][2 * G + 1], gg_sd4(wl, xp[m][2 * G], 0));
                    if (G < 2) i01[m] += sdot; else i23[m] += sdot;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < RM; ++m) if (m < mc) out[m] = dl0 * (float)i01[m] + dl1 * (float)i23[m];
    }
};
template <> struct I8U<GG_Q2_0U> : I8U<GG_Q2_0> {};
/* OPT: the forms behind the runtime switches (read at load, as G4R_I8 is; all off is the kernel as it was). Each acts
 * only on the types it names and changes only when weight loads are issued: the same bytes reach the same registers,
 * and the arithmetic, its order and r4d_wave_sum are as before, so every output is the same. The other bits named
 * forms that lost (EARLY 1, PIPE 2, the silu fold 16, NT 32, QUAD 256, UNIP 2048, pinned waves 4096 and up; see
 * docs/attempts); their values stay unused, so the kernels kept have the names they had.
 *   kI8Wide   G4R_I8_WIDE=1   gate_up types: the row loop issues a row's three units unconditionally (a lane past
 *                             the row's end loads the row's last unit and does not use it), so they go out together.
 *   kI8Tri    G4R_I8_TRI=1    down types (q2_0, iq4_nl) at K <= 1024 (K = 640: 20 units, lanes 20-31 idle): three
 *                             rows a wave, one in each F slot (rows rg, rg + 1, rg + 2 of the item's row groups),
 *                             loaded together (an idle lane loads the row's last unit and does not use it). Each row
 *                             keeps lane = unit, its one F term (0 + scale x unit dot) and the same r4d_wave_sum. */
constexpr int kI8Wide = 4, kI8Tri = 8;
/* G10 (G4R_I8_UNI): the wave-uniform values (the wave's row, the expert, its row range) go through readfirstlane, so the
 * row address and loop bounds live in SGPRs. The same arithmetic on the same values: the same bits. With OPT 0, WIDE,
 * TRI and hold 3. */
constexpr int kI8Uni = 512;
/* B19 (G4R_I8_HOLD): bits 6-7 = the hold form, gate_up types only. After the staging barrier each lane loads, once a
 * pass of token rows, the values the row loop re-reads from LDS for every weight row of the item: form 1 the six
 * activation scales sx[m * ng + V] (3 units x 2 rows), form 3 also all three units' int8 activations (2 x 3 x 8
 * words). They come from the same LDS addresses after the same barrier and nothing writes those addresses until the
 * next pass's barrier, so the dot and the multiply-add see the same values in the same order: the output is the same
 * bits. Form 3 is served; form 1 only on the rows below. */
constexpr int kI8HoldShift = 6;
/* Rows wider than 3072 values, up to 4096 (NemoChonk's down experts): four units a lane in place of three. Emitted for the
 * gate_up types such a pack has (GG_I8_EMIT_K4), in forms of its own, so every narrower kernel compiles as before. */
constexpr int kI8K4 = 1 << 16;
/* CH `r4dchain`: the chained form (r4d_chain.h); every block reaches the add. */
template <int TY, class CH = R4dUnchained, int OPT = 0>
__global__ __launch_bounds__(kGgThreads) void gg_i8_kernel(GgGemvArgs A) {
    if constexpr (g4r_built(TY)) {
#include "g4r_i8_body.inc"
    }
}
#include "g4r_i8_lean.inc"
#endif

/* ================================================================== tiled (prefill) */
constexpr int kTN = 128, kTP = 132;   /* tile columns (weight rows), LDS row floats of Ws */


/* BM activation rows x 128 weight rows a block. BM 128: 8 x 8 outputs a thread; BM 32: 4 x 4. Each
 * output is the same chain at either height (slabs in order, the slab's 32 values in order), so
 * the bits do not depend on BM. */
template <int T, int BM, bool MOE, typename OT>
__global__ __launch_bounds__(kGgThreads) void gg_tiled_kernel(GgTiledArgs A) {
    if constexpr (g4r_built(T)) {
    using Q = Gg<T>;
    static_assert(BM == 32 || BM == 128, "a tile is 32 or 128 rows");
    constexpr int TM = BM == 128 ? 8 : 4, TN = BM == 128 ? 8 : 4;
    constexpr int TXN = kTN / TN;                   /* threads across the columns */
    constexpr int XP = BM + 4;                      /* LDS row floats of Xs */
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    __shared__ int s_e, s_r0, s_r1;
    __shared__ int s_tok[BM];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    gg_load_table<T>(gg_smem);
    const void* tab = gg_smem;
    float* Ws = (float*)(gg_smem + A.tab_bytes);  /* [32][kTP]: slab value, weight row */
    float* Xs = Ws + 32 * kTP;                      /* [32][XP]: slab value, activation row */
    int e = 0, r0, r1;
    if constexpr (MOE) {
        /* Slot blockIdx.x -> (expert, its tile): the experts' tile counts scanned a wave of 32 at
         * a time. */
        if (wave == 0) {
            if (lane == 0) s_e = -1;
            const uint32_t slot = blockIdx.x;
            uint32_t base = 0;
            for (int e0 = 0; e0 < A.n_expert; e0 += 32) {
                const int ee = e0 + lane;
                int s = 0, t = 0;
                if (ee < A.n_expert) gg_range(A.off, ee, A.n_expert, A.M, &s, &t);
                const uint32_t tiles = (uint32_t)((t - s + BM - 1) / BM);
                const uint32_t inc = r4d_wave_prefix_u32(tiles, lane);
                const uint32_t tot = (uint32_t)__builtin_amdgcn_readlane((int)inc, 31);
                if (slot < base + tot) {
                    if (slot >= base + inc - tiles && slot < base + inc) {
                        s_e = ee;
                        s_r0 = s + (int)(slot - (base + inc - tiles)) * BM;
                        s_r1 = min(s_r0 + BM, t);
                    }
                    break;
                }
                base += tot;
            }
        }
        __syncthreads();
        e = s_e;
        if (e < 0) return;
        r0 = s_r0;
        r1 = s_r1;
    } else {
        r0 = (int)blockIdx.x * BM;
        r1 = min(r0 + BM, A.M);
    }
    if (tid < BM) {
        const int i = r0 + tid;
        int tk = -1;
        if (i < r1) {
            if constexpr (MOE) tk = gg_moe_tok(A.sorted, i, A.top_k, A.a_sorted, A.AR);
            else tk = i;
        }
        s_tok[tid] = tk;
    }
    __syncthreads();

    const int n0 = (int)g4r_block_y() * kTN;
    const uint8_t* wb = A.w;
    if constexpr (MOE) wb = A.wtab ? A.wtab[e] : A.w + (long long)e * A.w_es;
    const int S = A.K / Q::QK * Q::UPB;
    /* Waves 0..3 decode a weight row each a slab, the next BM threads widen an activation row
     * each. */
    const bool wrole = tid < kTN;
    const bool xrole = tid >= kTN && tid < kTN + BM;
    const int ri = wrole ? tid : (xrole ? tid - kTN : 0);
    const bool nok = n0 + ri < A.N;
    const uint8_t* wrow = wb + (long long)(nok ? n0 + ri : 0) * A.w_ld;
    const int tokr = xrole ? s_tok[ri] : -1;
    const uint16_t* xrow = A.x + (long long)(tokr >= 0 ? tokr : 0) * A.x_ld;
    /* One prefetch register set for both roles: a unit's raw words, or four groups of eight bf16
     * (four dwords each), so the live set across the slab's multiply-adds is the larger, not the
     * sum. */
    constexpr int PF = Q::NR > 16 ? Q::NR : 16;
    uint32_t pf[PF];
    auto prefetch = [&](int s) {
        const int b = s / Q::UPB, u = s - b * Q::UPB;
        if (wrole) {
            if (nok) Q::load(wrow + (long long)b * Q::BB, u, pf);
        } else if (tokr >= 0) {
            gg_for<4>([&](auto gi) {
                constexpr int G = decltype(gi)::value;
                gg_x8raw(xrow + b * Q::QK + Q::goff(u, G), A.x_al != 0, pf + 4 * G);
            });
        }
    };
    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
    const int ty = tid / TXN, tx = tid % TXN;
    prefetch(0);
    for (int s = 0; s < S; ++s) {
        const int u = s - (s / Q::UPB) * Q::UPB;
        if (wrole) {
            gg_for<4>([&](auto gi) {
                constexpr int G = decltype(gi)::value;
                float w[8];
                if (nok) {
                    Q::template dec<G>(pf, u, tab, w);
                } else {
#pragma unroll
                    for (int t = 0; t < 8; ++t) w[t] = 0.0f;
                }
#pragma unroll
                for (int t = 0; t < 8; ++t) Ws[(8 * G + t) * kTP + ri] = w[t];
            });
        } else if (xrole) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint32_t q = tokr >= 0 ? pf[i] : 0u;
                Xs[(2 * i) * XP + ri] = bf16w_lo(q);
                Xs[(2 * i + 1) * XP + ri] = bf16w_hi(q);
            }
        }
        lds_barrier();
        if (s + 1 < S) prefetch(s + 1);
#pragma unroll 2
        for (int kk = 0; kk < 32; ++kk) {
            float av[TM], bv[TN];
#pragma unroll
            for (int i = 0; i < TM; i += 4) {
                const float4 v = *(const float4*)(Xs + kk * XP + ty * TM + i);
                av[i] = v.x; av[i + 1] = v.y; av[i + 2] = v.z; av[i + 3] = v.w;
            }
#pragma unroll
            for (int j = 0; j < TN; j += 4) {
                const float4 v = *(const float4*)(Ws + kk * kTP + tx * TN + j);
                bv[j] = v.x; bv[j + 1] = v.y; bv[j + 2] = v.z; bv[j + 3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += av[i] * bv[j];
        }
        lds_barrier();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int lr = ty * TM + i, row = r0 + lr;
        if (row >= r1) continue;
        const bool live_row = s_tok[lr] >= 0;
        OT* yr = (OT*)A.y + (long long)row * A.y_ld;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + tx * TN + j;
            if (n < A.N) gg_put(yr + n, live_row ? acc[i][j] : 0.0f);
        }
    }
    }
}

/* ================================================================== embed_lookup */
template <int T, class CH>
__global__ __launch_bounds__(kGgThreads) void gg_embed_kernel(const int32_t* tok, const uint8_t* w,
                                                              long long w_ld, uint16_t* x,
                                                              long long x_ld, int M, int E, int V,
                                                              long long voff, float mult) {
    if constexpr (g4r_built(T)) {
    using Q = Gg<T>;
    if (CH::on) r4d_chain_wait();
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    gg_load_table<T>(gg_smem);
    __syncthreads();
    const void* tab = gg_smem;
    const int nU = E / Q::QK * Q::UPB;
    for (int m = (int)blockIdx.x; m < M; m += (int)gridDim.x) {
        const long long id = (long long)tok[m] - voff;
        uint16_t* xr = x + (long long)m * x_ld;
        if (id < 0 || id >= V) {
            for (int k = (int)threadIdx.x; k < E; k += kGgThreads) xr[k] = 0;
            continue;
        }
        const uint8_t* wr = w + id * w_ld;
        for (int U = (int)threadIdx.x; U < nU; U += kGgThreads) {
            const int b = U / Q::UPB, u = U - b * Q::UPB;
            uint32_t raw[Q::NR];
            Q::load(wr + (long long)b * Q::BB, u, raw);
            gg_for<4>([&](auto gi) {
                constexpr int G = decltype(gi)::value;
                float v[8];
                Q::template dec<G>(raw, u, tab, v);
                uint16_t* d = xr + b * Q::QK + Q::goff(u, G);
#pragma unroll
                for (int t = 0; t < 8; ++t) gg_put(d + t, v[t] * mult);
            });
        }
    }
    if (CH::on) r4d_chain_done();
    }
}

/* ================================================================== host side */
struct GgType {
    const char* name;
    int t, qk, bb, tb;
};
constexpr GgType kGgTypes[] = {
    { "q4_K", GG_Q4_K, 256, 144, 0 },    { "q5_K", GG_Q5_K, 256, 176, 0 },
    { "q6_K", GG_Q6_K, 256, 210, 0 },    { "iq4_xs", GG_IQ4_XS, 256, 136, 64 },
    { "iq2_s", GG_IQ2_S, 256, 82, 8192 }, { "iq3_s", GG_IQ3_S, 256, 110, 2048 },
    { "q2_0", GG_Q2_0, 64, 18, 0 },      { "q1_0", GG_Q1_0, 128, 18, 0 },      { "iq4_nl", GG_IQ4_NL, 32, 18, 64 },
#ifdef G4R_I8
    { "iq3_xxs", GG_IQ3_XXS, 256, 98, 1024 },
#endif
    { "iq2_xxs", GG_IQ2_XXS, 256, 66, 2048 }, { "iq2_xs", GG_IQ2_XS, 256, 74, 4096 },
    { "iq1_m", GG_IQ1_M, 256, 56, 16384 },    { "q3_K", GG_Q3_K, 256, 110, 0 },
    { "q4_0", GG_Q4_0, 32, 18, 0 },      { "q5_0", GG_Q5_0, 32, 22, 0 },
    { "q2_K", GG_Q2_K, 256, 84, 0 },
};
const GgType* gg_type(const char* s) {
    if (!s) return nullptr;
    for (const GgType& t : kGgTypes)
        if (!std::strcmp(t.name, s)) return g4r_built(t.t) ? &t : nullptr;
    return nullptr;
}
int gg_tab_bytes(int t) {
    switch (t) {
    case GG_Q5_K: return Gg<GG_Q5_K>::TB;
    case GG_Q6_K: return Gg<GG_Q6_K>::TB;
    case GG_IQ4_XS: return Gg<GG_IQ4_XS>::TB;
    case GG_IQ2_S: return Gg<GG_IQ2_S>::TB;
    case GG_IQ3_S: return Gg<GG_IQ3_S>::TB;
    case GG_IQ4_NL: return Gg<GG_IQ4_NL>::TB;
    case GG_IQ2_XXS: return Gg<GG_IQ2_XXS>::TB;
    case GG_IQ2_XS: return Gg<GG_IQ2_XS>::TB;
    case GG_IQ1_M: return Gg<GG_IQ1_M>::TB;
#ifdef G4R_I8
    case GG_IQ3_XXS: return Gg<GG_IQ3_XXS>::TB;
#endif
    default: return 0;
    }
}
long long gg_r16(long long v) { return (v + 15) / 16 * 16; }

/* The activation rows staged whole in LDS: a row is K floats plus a pad of 4 every 32 (XR), and
 * as many rows as fit 36 KiB, at most `xm` (0 when one row does not fit). Past that a pass's rows
 * are staged in chunks of KC values, a multiple of 1024 (32 units of 32), as many as fit the same
 * 36 KiB for `xm` rows. Returns the buffer's floats. */
long long gg_xbuf(int xm, long long K, int* xlm, int* xr, int* kc) {
    *xr = (int)(K + K / 8);
    const long long f = 9216 / (K + K / 8);
    *xlm = (int)(f < xm ? f : xm);
    long long c = 9216 / ((long long)xm * 1152);
    if (c < 1) c = 1;
    const long long kr = (K + 1023) / 1024 * 1024;
    *kc = (int)(1024LL * c < kr ? 1024LL * c : kr);
    const long long whole = (long long)*xlm * *xr, chunk = (long long)xm * (*kc + *kc / 8);
    return *xlm >= xm ? whole : (whole > chunk ? whole : chunk);
}

bool gg_inner1(const RadTensor* t) { return t->rank < 2 || t->shape[t->rank - 1] == 1 || t->stride[t->rank - 1] == 1; }
bool gg_al16(const void* p, long long ld) { return ((uintptr_t)p & 15u) == 0 && ld % 8 == 0; }

template <int T, class CH>
int gg_launch_gemv_t(RadStream s, int rpw, bool moe, bool f32out, const GgGemvArgs& A, unsigned grid,
                     unsigned lds) {
    if (moe) {
        if (rpw == 2 && T != GG_F32)
            return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 2), true, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
        return R4D_EMIT(s, (gg_gemv_kernel<T, 1, true, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    }
    if (f32out) {
        if (rpw == 2 && T != GG_F32)
            return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 2), false, float, CH>), dim3(grid), dim3(kGgThreads), lds, A);
        return R4D_EMIT(s, (gg_gemv_kernel<T, 1, false, float, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    }
    if (rpw == 2 && T != GG_F32)
        return R4D_EMIT(s, (gg_gemv_kernel<T, (T == GG_F32 ? 1 : 2), false, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    return R4D_EMIT(s, (gg_gemv_kernel<T, 1, false, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
}

template <int T>
int gg_launch_tiled_t(RadStream s, int bm, bool moe, bool f32out, const GgTiledArgs& A, dim3 grid,
                      unsigned lds) {
    if (bm == 32) {
        if (moe) return R4D_EMIT(s, (gg_tiled_kernel<T, 32, true, uint16_t>), grid, dim3(kGgThreads), lds, A);
        if (f32out) return R4D_EMIT(s, (gg_tiled_kernel<T, 32, false, float>), grid, dim3(kGgThreads), lds, A);
        return R4D_EMIT(s, (gg_tiled_kernel<T, 32, false, uint16_t>), grid, dim3(kGgThreads), lds, A);
    }
    if (moe) return R4D_EMIT(s, (gg_tiled_kernel<T, 128, true, uint16_t>), grid, dim3(kGgThreads), lds, A);
    if (f32out) return R4D_EMIT(s, (gg_tiled_kernel<T, 128, false, float>), grid, dim3(kGgThreads), lds, A);
    return R4D_EMIT(s, (gg_tiled_kernel<T, 128, false, uint16_t>), grid, dim3(kGgThreads), lds, A);
}

/* The review's dense-row forms (gg_gemv_kernel's PF); OT float: the output layer. */
template <int T, class CH, int PF, typename OT = uint16_t>
int gg_launch_gemv_pf_t(RadStream s, int rpw, const GgGemvArgs& A, unsigned grid, unsigned lds) {
    constexpr unsigned thr = (PF & kGvW16) ? 2 * kGgThreads : kGgThreads;
    if (rpw == 2) return R4D_EMIT(s, (gg_gemv_kernel<T, 2, false, OT, CH, PF>), dim3(grid), dim3(thr), lds, A);
    return R4D_EMIT(s, (gg_gemv_kernel<T, 1, false, OT, CH, PF>), dim3(grid), dim3(thr), lds, A);
}
template <int T, class CH>
int gg_launch_gemv_pf_c(RadStream s, int rpw, const GgGemvArgs& A, unsigned grid, unsigned lds, int pf) {
    if constexpr (gg_iq4_type<T>() || gg_dotx_type<T>()) switch (pf) {
    case kGvFact | kGvDot: return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvDot>(s, rpw, A, grid, lds);
    case kGvFact | kGvDot | kGvW16: return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvDot | kGvW16>(s, rpw, A, grid, lds);
    case kGvFact | kGvDot | kGvUni: return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvDot | kGvUni>(s, rpw, A, grid, lds);
    case kGvFact | kGvDot | kGvW16 | kGvUni: return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvDot | kGvW16 | kGvUni>(s, rpw, A, grid, lds);
    default: break;
    }
    if constexpr (gg_fs_type<T>()) switch (pf) {
    case kGvFact: return gg_launch_gemv_pf_t<T, CH, kGvFact>(s, rpw, A, grid, lds);
    case kGvFact | kGvW16: return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvW16>(s, rpw, A, grid, lds);
    case kGvFact | kGvDot: return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvDot>(s, rpw, A, grid, lds);
    case kGvFact | kGvDot | kGvW16: return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvDot | kGvW16>(s, rpw, A, grid, lds);
    case kGvFact | kGvDot | kGvUni: return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvDot | kGvUni>(s, rpw, A, grid, lds);
    case kGvFact | kGvDot | kGvW16 | kGvUni: return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvDot | kGvW16 | kGvUni>(s, rpw, A, grid, lds);
    default: break;
    }
    switch (pf) {
    case kGvW16: return gg_launch_gemv_pf_t<T, CH, kGvW16>(s, rpw, A, grid, lds);
    default: return R4D_NO(RAD_E_UNSUPPORTED);
    }
}
template <int T, class CH>
int gg_launch_logits_pf_c(RadStream s, int rpw, const GgGemvArgs& A, unsigned grid, unsigned lds, int pf) {
    if (pf == (kGvFact | kGvDot)) return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvDot, float>(s, rpw, A, grid, lds);
    if (pf == (kGvFact | kGvDot | kGvW16)) return gg_launch_gemv_pf_t<T, CH, kGvFact | kGvDot | kGvW16, float>(s, rpw, A, grid, lds);
    return R4D_NO(RAD_E_UNSUPPORTED);
}
/* Only the dense types the Flash-Next Coder is known to run through these rows; gg_gv_pf() names them. */
int gg_launch_gemv_pf(RadStream s, int ty, int rpw, bool f32out, const GgGemvArgs& A, unsigned grid, unsigned lds, bool chain,
                      int pf) {
#define GG_CALL_GEMV_PF(T) (chain ? gg_launch_gemv_pf_c<T, r4dchain>(s, rpw, A, grid, lds, pf) \
                                  : gg_launch_gemv_pf_c<T, R4dUnchained>(s, rpw, A, grid, lds, pf))
#define GG_CALL_LOGITS_PF(T) (chain ? gg_launch_logits_pf_c<T, r4dchain>(s, rpw, A, grid, lds, pf) \
                                    : gg_launch_logits_pf_c<T, R4dUnchained>(s, rpw, A, grid, lds, pf))
    if (f32out) switch (ty) {
    case GG_Q4_K: return GG_CALL_LOGITS_PF(GG_Q4_K);
    case GG_IQ4_XS: return GG_CALL_LOGITS_PF(GG_IQ4_XS);
    case GG_Q5_K: return GG_CALL_LOGITS_PF(GG_Q5_K);
    case GG_Q6_K: return GG_CALL_LOGITS_PF(GG_Q6_K);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_LOGITS_PF
    switch (ty) {
    case GG_Q4_K: return GG_CALL_GEMV_PF(GG_Q4_K);
    case GG_Q3_K: return GG_CALL_GEMV_PF(GG_Q3_K);
    case GG_Q4_0: return GG_CALL_GEMV_PF(GG_Q4_0);
    case GG_Q5_0: return GG_CALL_GEMV_PF(GG_Q5_0);
    case GG_Q2_0: return GG_CALL_GEMV_PF(GG_Q2_0);
    case GG_IQ3_S: return GG_CALL_GEMV_PF(GG_IQ3_S);
    case GG_IQ4_XS: return GG_CALL_GEMV_PF(GG_IQ4_XS);
    case GG_IQ4_NL: return GG_CALL_GEMV_PF(GG_IQ4_NL);
    case GG_IQ2_S: return GG_CALL_GEMV_PF(GG_IQ2_S);
    case GG_Q5_K: return GG_CALL_GEMV_PF(GG_Q5_K);
    case GG_Q6_K: return GG_CALL_GEMV_PF(GG_Q6_K);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_GEMV_PF
}

/* gg_gemv_exact_kernel for M = 1 to 4 token rows (G4R_GV_TIGHT, or G4R_GV_I8=4 at three and four); 16-wave blocks from two.
 * rpw 2 (G4R_GV_TIGHT_RPW, three and four rows, 8-wave blocks only): two weight rows a wave; the grid is sized for it. */
template <int T, class CH, typename OT, int I8 = 0>
int gg_launch_exact_t(RadStream s, const GgGemvArgs& A, unsigned grid, unsigned lds, bool w16, int rpw) {
    if (A.M == 3 || A.M == 4) {                                  /* G4R_GV_I8=4, or G4R_GV_TIGHT=2 */
        if constexpr (I8 == 0)
            if (rpw == 2 && !w16)
                return A.M == 3 ? R4D_EMIT(s, (gg_gemv_exact_kernel<T, 2, 3, OT, CH, 0>), dim3(grid), dim3(kGgThreads), lds, A)
                                : R4D_EMIT(s, (gg_gemv_exact_kernel<T, 2, 4, OT, CH, 0>), dim3(grid), dim3(kGgThreads), lds, A);
        if constexpr (I8 != 0)
            if (g4r_gv_fence && w16)   /* K >= 2560 always has 16-wave blocks here (more than 16 KB of staged rows) */
                return A.M == 3 ? R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 3, OT, CH, kGvW16 | I8 | kGvFence>), dim3(grid), dim3(2 * kGgThreads), lds, A)
                                : R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 4, OT, CH, kGvW16 | I8 | kGvFence>), dim3(grid), dim3(2 * kGgThreads), lds, A);
        if (A.M == 3) return w16 ? R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 3, OT, CH, kGvW16 | I8>), dim3(grid), dim3(2 * kGgThreads), lds, A)
                                 : R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 3, OT, CH, I8>), dim3(grid), dim3(kGgThreads), lds, A);
        return w16 ? R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 4, OT, CH, kGvW16 | I8>), dim3(grid), dim3(2 * kGgThreads), lds, A)
                   : R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 4, OT, CH, I8>), dim3(grid), dim3(kGgThreads), lds, A);
    }
    if (A.M == 1) return R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 1, OT, CH, I8>), dim3(grid), dim3(kGgThreads), lds, A);
    if constexpr (T == GG_IQ4_XS && I8 == 0)
        if (g4r_gv_xs12)
            return w16 ? R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 2, OT, CH, kGvW16 | kGvW12>), dim3(grid), dim3(2 * kGgThreads), lds, A)
                       : R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 2, OT, CH, kGvW12>), dim3(grid), dim3(kGgThreads), lds, A);
    if (w16) return R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 2, OT, CH, kGvW16 | I8>), dim3(grid), dim3(2 * kGgThreads), lds, A);
    return R4D_EMIT(s, (gg_gemv_exact_kernel<T, 1, 2, OT, CH, I8>), dim3(grid), dim3(kGgThreads), lds, A);
}
template <int T, class CH>
int gg_launch_exact_c(RadStream s, bool f32out, const GgGemvArgs& A, unsigned grid, unsigned lds, bool w16, bool i8, int rpw) {
    if constexpr (gg_gvi8_type<T>())
        if (i8) return gg_launch_exact_t<T, CH, uint16_t, kGvI8>(s, A, grid, lds, w16, 1);
    if constexpr (gg_fs_type<T>() || T == GG_IQ4_XS)             /* the output layer's types (gg_gv_pf) */
        if (f32out) return gg_launch_exact_t<T, CH, float>(s, A, grid, lds, w16, rpw);
    return gg_launch_exact_t<T, CH, uint16_t>(s, A, grid, lds, w16, rpw);
}
int gg_launch_exact(RadStream s, int ty, bool f32out, const GgGemvArgs& A, unsigned grid, unsigned lds, bool chain, bool w16,
                    bool i8 = false, int rpw = 1) {
#define GG_CALL_EXACT(T) case T: return chain ? gg_launch_exact_c<T, r4dchain>(s, f32out, A, grid, lds, w16, i8, rpw) \
                                              : gg_launch_exact_c<T, R4dUnchained>(s, f32out, A, grid, lds, w16, i8, rpw);
    switch (ty) {
    GG_CALL_EXACT(GG_Q4_K) GG_CALL_EXACT(GG_Q5_K) GG_CALL_EXACT(GG_Q6_K) GG_CALL_EXACT(GG_IQ4_XS) GG_CALL_EXACT(GG_IQ4_NL)
    GG_CALL_EXACT(GG_Q3_K) GG_CALL_EXACT(GG_Q4_0) GG_CALL_EXACT(GG_Q5_0) GG_CALL_EXACT(GG_Q2_0) GG_CALL_EXACT(GG_IQ3_S)
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_EXACT
}

/* gg_gemv_hold_kernel (G4R_GV_HOLD): M is 1 or 2, R is 2 or 4. */
template <int T, int R, class CH, typename OT>
int gg_launch_hold_r(RadStream s, const GgGemvArgs& A, unsigned grid, unsigned lds) {
    if (A.M == 1) return R4D_EMIT(s, (gg_gemv_hold_kernel<T, 1, R, OT, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    return R4D_EMIT(s, (gg_gemv_hold_kernel<T, 2, R, OT, CH>), dim3(grid), dim3(kGgThreads), lds, A);
}
template <int T, class CH>
int gg_launch_hold_c(RadStream s, bool f32out, const GgGemvArgs& A, unsigned grid, unsigned lds, int r) {
    if (f32out) return r == 4 ? gg_launch_hold_r<T, 4, CH, float>(s, A, grid, lds) : gg_launch_hold_r<T, 2, CH, float>(s, A, grid, lds);
    return r == 4 ? gg_launch_hold_r<T, 4, CH, uint16_t>(s, A, grid, lds) : gg_launch_hold_r<T, 2, CH, uint16_t>(s, A, grid, lds);
}
constexpr bool gg_hold_type(int ty) { return ty == GG_Q4_K || ty == GG_Q5_K || ty == GG_Q6_K || ty == GG_IQ4_XS || ty == GG_IQ4_NL; }
int gg_launch_hold(RadStream s, int ty, bool f32out, const GgGemvArgs& A, unsigned lds, bool chain, int r, unsigned pad) {
    const unsigned grid = (unsigned)((A.N + kGgWaves * r - 1) / (kGgWaves * r)) + pad;   /* pad: G4R_GV_PAD's empty blocks */
#define GG_CALL_HOLD(T) case T: return chain ? gg_launch_hold_c<T, r4dchain>(s, f32out, A, grid, lds, r) \
                                             : gg_launch_hold_c<T, R4dUnchained>(s, f32out, A, grid, lds, r);
    switch (ty) {
    GG_CALL_HOLD(GG_Q4_K) GG_CALL_HOLD(GG_Q5_K) GG_CALL_HOLD(GG_Q6_K) GG_CALL_HOLD(GG_IQ4_XS) GG_CALL_HOLD(GG_IQ4_NL)
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_HOLD
}

/* `chain` here and in the launches below: the chained forms (r4d_chain.h). */
int gg_launch_gemv(RadStream s, int ty, int rpw, bool moe, bool f32out, const GgGemvArgs& A,
                   unsigned grid, unsigned lds, bool chain) {
#define GG_CALL_GEMV(T) (chain ? gg_launch_gemv_t<T, r4dchain>(s, rpw, moe, f32out, A, grid, lds) \
                               : gg_launch_gemv_t<T, R4dUnchained>(s, rpw, moe, f32out, A, grid, lds))
    switch (ty) {
    case GG_Q4_K: return GG_CALL_GEMV(GG_Q4_K);
    case GG_IQ4_XS: return GG_CALL_GEMV(GG_IQ4_XS);
    case GG_IQ2_S: return GG_CALL_GEMV(GG_IQ2_S);
    case GG_IQ3_S: return GG_CALL_GEMV(GG_IQ3_S);
    case GG_Q2_0: return GG_CALL_GEMV(GG_Q2_0);
    case GG_Q1_0: return GG_CALL_GEMV(GG_Q1_0);
    case GG_Q2_K: return GG_CALL_GEMV(GG_Q2_K);
    case GG_IQ4_NL: return GG_CALL_GEMV(GG_IQ4_NL);
    case GG_IQ2_XXS: return GG_CALL_GEMV(GG_IQ2_XXS);
    case GG_IQ2_XS: return GG_CALL_GEMV(GG_IQ2_XS);
    case GG_IQ1_M: return GG_CALL_GEMV(GG_IQ1_M);
    case GG_Q3_K: return GG_CALL_GEMV(GG_Q3_K);
    case GG_Q4_0: return GG_CALL_GEMV(GG_Q4_0);
    case GG_Q5_0: return GG_CALL_GEMV(GG_Q5_0);
    case GG_Q5_K: return GG_CALL_GEMV(GG_Q5_K);
    case GG_Q6_K: return GG_CALL_GEMV(GG_Q6_K);
#ifdef G4R_I8
    case GG_IQ3_XXS: return GG_CALL_GEMV(GG_IQ3_XXS);
#endif
    case GG_F32: return GG_CALL_GEMV(GG_F32);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_GEMV
}

#ifdef G4R_CR
#include "g4r_cr_kernel.inc"
/* G4R_CR (a -DG4R_CR build): 1, the decode rows of the dense layers, the experts and the output layer correctly rounded
 * (g4r_cr_kernel.inc), in place of every other decode form; 2, prompts too, through the same kernel (slow: for scoring). */
/* A named function: as a lambda the SDK's compiler merged it with g4r_gv_w16's, and G4R_GV_W16 switched this on instead (tests/settings_check.py). */
static int g4r_cr_read() {
    const char* e = g4r_getenv("G4R_CR");
    const int v = e ? std::atoi(e) : 0;
    if (v != 1 && v != 2) return 0;
    std::fprintf(stderr, "g4r: G4R_CR=%d: %s correctly rounded (every output the nearest to the exact sum)\n", v,
                 v == 2 ? "dense, expert and output rows, prompts included," : "dense, expert and output decode rows");
    return v;
}
static const int g4r_cr_mode = g4r_cr_read();
#else
constexpr int g4r_cr_mode = 0;
#endif

int gg_launch_tiled(RadStream s, int ty, int bm, bool moe, bool f32out, const GgTiledArgs& A,
                    dim3 grid, unsigned lds) {
#define GG_CALL_TILED(T) gg_launch_tiled_t<T>(s, bm, moe, f32out, A, grid, lds)
    switch (ty) {
    case GG_Q4_K: return GG_CALL_TILED(GG_Q4_K);
    case GG_IQ4_XS: return GG_CALL_TILED(GG_IQ4_XS);
    case GG_IQ2_S: return GG_CALL_TILED(GG_IQ2_S);
    case GG_IQ3_S: return GG_CALL_TILED(GG_IQ3_S);
    case GG_Q2_0: return GG_CALL_TILED(GG_Q2_0);
    case GG_Q1_0: return GG_CALL_TILED(GG_Q1_0);
    case GG_Q2_K: return GG_CALL_TILED(GG_Q2_K);
    case GG_Q5_K: return GG_CALL_TILED(GG_Q5_K);
    case GG_IQ4_NL: return GG_CALL_TILED(GG_IQ4_NL);
    case GG_IQ2_XS: return GG_CALL_TILED(GG_IQ2_XS);
    case GG_IQ1_M: return GG_CALL_TILED(GG_IQ1_M);
    case GG_Q3_K: return GG_CALL_TILED(GG_Q3_K);
    case GG_Q4_0: return GG_CALL_TILED(GG_Q4_0);
    case GG_Q5_0: return GG_CALL_TILED(GG_Q5_0);
    case GG_F32: return GG_CALL_TILED(GG_F32);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_TILED
}

int gg_launch_embed(RadStream s, int ty, const int32_t* tok, const uint8_t* w, long long w_ld,
                    uint16_t* x, long long x_ld, int M, int E, int V, long long voff, float mult, bool chain) {
    const unsigned grid = (unsigned)(M < 4096 ? M : 4096);
    const unsigned lds = (unsigned)gg_r16(gg_tab_bytes(ty));
#define GG_EMBED_X(T, CH) \
    R4D_EMIT(s, (gg_embed_kernel<T, CH>), dim3(grid), dim3(kGgThreads), lds, tok, w, w_ld, x, x_ld, M, E, V, voff, mult)
#define GG_CALL_EMBED(T) (chain ? GG_EMBED_X(T, r4dchain) : GG_EMBED_X(T, R4dUnchained))
    switch (ty) {
    case GG_Q4_K: return GG_CALL_EMBED(GG_Q4_K);
    case GG_IQ4_XS: return GG_CALL_EMBED(GG_IQ4_XS);
    case GG_IQ2_S: return GG_CALL_EMBED(GG_IQ2_S);
    case GG_IQ3_S: return GG_CALL_EMBED(GG_IQ3_S);
    case GG_Q2_0: return GG_CALL_EMBED(GG_Q2_0);
    case GG_IQ2_XS: return GG_CALL_EMBED(GG_IQ2_XS);
    case GG_IQ1_M: return GG_CALL_EMBED(GG_IQ1_M);
    case GG_Q3_K: return GG_CALL_EMBED(GG_Q3_K);
    case GG_F32: return GG_CALL_EMBED(GG_F32);
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_EMBED
#undef GG_EMBED_X
}

/* The weight operand of a linear: native blocks (u8, [N, K] declared or [N, row bytes]) or the
 * float logical form [N, K]. Sets the kernel type and the row stride in bytes. */
int gg_weight2(const RadTensor* w, const GgType* gt, long long N, long long K, int* ty, long long* ld) {
    if (!w || !w->data || w->rank != 2 || w->shape[0] != N) return R4D_NO(RAD_E_SHAPE);
    const long long rb = K / gt->qk * gt->bb;
    if (w->dtype == RAD_U8) {
        if (w->shape[1] != rb && w->shape[1] != K) return R4D_NO(RAD_E_SHAPE);
        if ((uintptr_t)w->data & 1u) return R4D_NO(RAD_E_STRIDE);
        *ty = gt->t;
        *ld = rb;
        return RAD_OK;
    }
    if (w->dtype == RAD_F32) {
        if (w->shape[1] != K || !gg_inner1(w) || ((uintptr_t)w->data & 3u)) return R4D_NO(RAD_E_SHAPE);
        *ty = GG_F32;
        if (!g4r_built(*ty)) return R4D_NO(RAD_E_DTYPE);
        *ld = (long long)w->stride[0] * 4;
        return RAD_OK;
    }
    return R4D_NO(RAD_E_DTYPE);
}

/* gemm_nt_ggml: y[M, N] = x[M, K] . w[N, K]^T. */
int gg_gemm(const RadArgs* a, RadStream s, const char* nN, const char* nK, bool logits, bool gemv) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return R4D_NO(RAD_E_INVAL);
    const GgType* gt = gg_type(r4d_gets(a, "type"));
    if (!gt) return R4D_NO(RAD_E_DTYPE);
    const long long N = r4d_geti_or(a, nN, 0), K = r4d_geti_or(a, nK, 0);
    if (N <= 0 || K <= 0 || K % gt->qk || N > 0x7fffffffLL || K > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    /* x is [rows..., K] and y [rows..., N]: the engine passes views with more than two axes. */
    if (x->dtype != RAD_BF16 || y->dtype != (logits ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    long long M = 0, My = 0;
    const long long xp = r4d_rows_pitch(x, K, &M), yp = r4d_rows_pitch(y, N, &My);
    const long long Mb = r4d_geti_or(a, "M", 0);
    if (xp < 0 || yp < 0 || M <= 0 || M > 0x7fffffffLL || (Mb > 0 && M > Mb) || My < M) {
        if (r4d_trace_on())
            std::fprintf(stderr, "[g4r] gemm N=%lld K=%lld: x rank %u %lldx%lld pitch %lld, y rank %u "
                         "%lldx%lldx%lld pitch %lld\n", N, K, x->rank, (long long)x->shape[0],
                         (long long)x->shape[1], xp, y->rank, (long long)y->shape[0],
                         (long long)y->shape[1], (long long)y->shape[2], yp);
        return R4D_NO(RAD_E_SHAPE);
    }
    int ty = 0;
    long long w_ld = 0;
    const int rc = gg_weight2(w, gt, N, K, &ty, &w_ld);
    if (rc != RAD_OK) return rc;
    const long long x_ld = M > 1 ? xp : K, y_ld = M > 1 ? yp : N;
    const int x_al = gg_al16(x->data, x_ld) ? 1 : 0;
    const long long tb = gg_r16(gg_tab_bytes(ty));
    /* The row's `chain` parameter (RadKernelChainFn): the decode band's kernels in their chained forms. */
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    /* Every pass of up to kGgDecodeRows rows runs the decode kernel, whichever row (gemv or tiled)
     * the engine picked: a row's outputs are then the same bits whatever else is in the pass
     * (decode, a speculative verify pass and a short prefill agree); the tiled kernel sums in
     * another order. */
    (void)gemv;
    if (M <= kGgDecodeRows || g4r_cr_mode == 2) {
        GgGemvArgs A{};
        A.x = (const uint16_t*)x->data; A.x_ld = x_ld;
        A.w = (const uint8_t*)w->data; A.wtab = nullptr; A.w_ld = w_ld; A.w_es = 0;
        A.y = y->data; A.y_ld = y_ld;
        A.M = (int)M; A.N = (int)N; A.K = (int)K;
        A.XM = (int)(M < kGgXM ? M : kGgXM);
#ifdef G4R_CR
        if (g4r_cr_mode) {                               /* one weight row a wave, a block a row group */
            const long long xb = gg_xbuf(A.XM, K, &A.XLM, &A.XR, &A.KC);
            const long long nrg = (N + kGgWaves - 1) / kGgWaves;
            A.rgpi = 1; A.ipe = (int)nrg; A.x_al = x_al;
            A.live_off = (int)tb; A.x_off = (int)tb;
            return gg_launch_cr(s, ty, false, logits, A, (unsigned)nrg, (unsigned)(tb + xb * 4), chain);
        }
#endif
        const int pf = gg_gv_pf(ty, M, logits);
        long long xbuf = gg_xbuf(A.XM, K, &A.XLM, &A.XR, &A.KC);
        const bool gvi8 = M <= g4r_gv_i8 && !logits && (!g4r_gv_i8_wide || N > K) && (ty == GG_Q4_K || ty == GG_Q5_K || ty == GG_Q6_K);
        if (gvi8) {                                      /* half a float a value */
            A.XR = (int)K / 2;
            A.XLM = std::min(A.XM, 9216 / A.XR);
            A.KC = (int)std::min(1024LL * std::max(1, 9216 / (A.XM * 512)), (K + 1023) / 1024 * 1024);
            const long long whole = (long long)A.XLM * A.XR, chunk = (long long)A.XM * A.KC / 2;
            xbuf = A.XLM >= A.XM ? whole : std::max(whole, chunk);
        } else if (pf & kGvDot) {                        /* gg_xbuf's rule for rows of 5/8 float a value */
            A.XR = gg_xr16((int)K);
            A.XLM = std::min(A.XM, 9216 / A.XR);
            A.KC = (int)std::min(1024LL * std::max(1, 9216 / (A.XM * gg_xr16(1024))), (K + 1023) / 1024 * 1024);
            const long long whole = (long long)A.XLM * A.XR, chunk = (long long)A.XM * gg_xr16(A.KC);
            xbuf = A.XLM >= A.XM ? whole : std::max(whole, chunk);
        }
        /* Two weight rows a wave at 3 or more token rows on wide weights; one otherwise. Other rules were tried and
         * lost (docs/attempts, 18 Dec: RPW1, RPW_M2 / M3, B14, B18). */
        const bool wide = ty != GG_F32 && (N + 15) / 16 >= 128;
        /* At two token rows the K-quants' rows of 2560 values lose 0-10 % to it; every other type and shape gains (docs/attempts).
         * Three and four rows only with G4R_GV_TIGHT=2: up to 25 % faster there, most with two weight rows a wave (docs/attempts, 27 Dec). */
        const bool tight = gvi8 || (g4r_gv_tight && (pf & kGvDot) && (M == 1 || (M == 2 && (K > 2560 || (ty != GG_Q4_K && ty != GG_Q5_K && ty != GG_Q6_K)))
                                                                     || (M <= g4r_gv_tight && M >= 3)));
        int rpw = (!gvi8 && M >= 3 && wide) ? 2 : 1;
        /* Tight rows: one weight row a wave, or two with G4R_GV_TIGHT_RPW=2 at three and four rows (8-wave blocks). */
        if (tight) rpw = !gvi8 && M >= 3 && wide && g4r_gv_tight_rpw == 2 && !(pf & kGvW16) ? 2 : 1;
        /* Tight rows from two token rows: a pair of CUs has 128 KB of LDS and room for 64 waves, so past 16 KB of staged rows 8-wave
         * blocks can't fill it (K 6144: 30 KB, half the waves); 16-wave blocks can. Two rows a wave keep 8-wave blocks. */
        const bool w16 = (pf & kGvW16) || (tight && M >= 2 && rpw == 1 && xbuf * 4 > 16384);
        const int gw = w16 ? 2 * kGgWaves : kGgWaves;
        const long long nrg = (N + gw * rpw - 1) / (gw * rpw);
        A.rgpi = 1; A.ipe = (int)nrg;
        A.x_al = x_al;
        const long long tbd = (pf & kGvDot) && (ty == GG_IQ4_XS || ty == GG_IQ4_NL) ? kGgIq4PairBytes : tb;
        A.live_off = (int)tbd; A.x_off = (int)tbd;
        const long long lds = tbd + xbuf * 4;
        /* A block per row group, not capped: a decode pass over more blocks is faster than one capped at 256
         * blocks, and a cap of 64 is clearly slower. The rows are independent, so the bits do not change. */
        const unsigned grid = (unsigned)nrg + (unsigned)g4r_gv_pad;   /* G4R_GV_PAD: empty blocks after the last row group */
        if (g4r_gv_hold && !gvi8 && (pf & kGvDot) && (M == 1 || M == 2) && K <= 3072 && gg_hold_type(ty) &&
            (!logits || ty != GG_IQ4_NL))
            return gg_launch_hold(s, ty, logits, A, (unsigned)tbd, chain, g4r_gv_hold, (unsigned)g4r_gv_pad);
        if (tight) return gg_launch_exact(s, ty, logits, A, grid, (unsigned)lds, chain, w16, gvi8, rpw);
        if (pf) return gg_launch_gemv_pf(s, ty, rpw, logits, A, grid, (unsigned)lds, chain, pf);
        return gg_launch_gemv(s, ty, rpw, false, logits, A, grid, (unsigned)lds, chain);
    }
    GgTiledArgs A{};
    A.x = (const uint16_t*)x->data; A.x_ld = x_ld;
    A.w = (const uint8_t*)w->data; A.wtab = nullptr; A.w_ld = w_ld; A.w_es = 0;
    A.y = y->data; A.y_ld = y_ld;
    A.M = (int)M; A.N = (int)N; A.K = (int)K;
    A.x_al = x_al; A.tab_bytes = (int)tb;
    if (x_al && g4r_wm_ok(ty, A.K)) return g4r_launch_wm(s, ty, false, logits, A);
    const long long gy = (N + kTN - 1) / kTN;
    if (gy > 65535) return R4D_NO(RAD_E_SHAPE);
    const int bm = M <= 64 ? 32 : 128;
    const dim3 grid((unsigned)((M + bm - 1) / bm), (unsigned)gy);
    return gg_launch_tiled(s, ty, bm, false, logits, A, grid, (unsigned)(tb + 32 * (kTP + bm + 4) * 4));
}

/* moe_gemm_ggml: y[i] = a[row(i)] . w[e(i)]^T over the expert-sorted rows. */
#ifdef G4R_I8
/* One int8 expert launch: gg_i8_kernel, in its UNI form unless G4R_I8_UNI=0 (not for the K4 rows). */
template <int T, class CH, int O>
int gg_i8_emit(RadStream s, dim3 g8, unsigned lds8, const GgGemvArgs& A) {
    constexpr int kHoldForm = (O >> kI8HoldShift) & 3;
    if constexpr (!(O & (kI8K4 | kI8Uni)) && (kHoldForm == 0 || kHoldForm == 3))
        if (g4r_i8_uni) return gg_i8_emit<T, CH, O | kI8Uni>(s, g8, lds8, A);
    return R4D_EMIT(s, (gg_i8_kernel<T, CH, O>), g8, dim3(kGgThreads), lds8, A);
}
#endif
int gg_moe(const RadArgs* a, RadStream s, bool gemv) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor *A_ = r4d_opt(a, 0), *W = r4d_opt(a, 1), *so = r4d_opt(a, 2), *of = r4d_opt(a, 3),
                    *Y = r4d_opt(a, 4);
    if (!A_ || !W || !so || !of || !Y || !A_->data || !W->data || !so->data || !of->data || !Y->data)
        return R4D_NO(RAD_E_INVAL);
    const GgType* gt = gg_type(r4d_gets(a, "type"));
    if (!gt) return R4D_NO(RAD_E_DTYPE);
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const long long ne = r4d_geti_or(a, "n_expert", 0), top_k = r4d_geti_or(a, "top_k", 0);
    const char* ord = r4d_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return R4D_NO(RAD_E_UNSUPPORTED);
    if (N <= 0 || K <= 0 || K % gt->qk || ne <= 0 || ne > kGgMaxExpert || top_k <= 0 ||
        N > 0x7fffffffLL || K > 0x7fffffffLL)
        return R4D_NO(RAD_E_SHAPE);
    if (A_->rank != 2 || A_->dtype != RAD_BF16 || A_->shape[1] != K || !gg_inner1(A_)) return R4D_NO(RAD_E_SHAPE);
    if (Y->rank != 2 || Y->dtype != RAD_BF16 || Y->shape[1] != N || !gg_inner1(Y)) return R4D_NO(RAD_E_SHAPE);
    const long long T = Y->shape[0], AR = A_->shape[0];
    if (T <= 0 || AR <= 0 || T > 0x7fffffffLL || AR > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if ((so->dtype != RAD_I32 && so->dtype != RAD_U32) || (of->dtype != RAD_I32 && of->dtype != RAD_U32) ||
        !r4d_contig(so) || !r4d_contig(of))
        return R4D_NO(RAD_E_DTYPE);
    if (r4d_numel(so) < T || r4d_numel(of) < ne + 1) return R4D_NO(RAD_E_SHAPE);
    if (W->rank != 3 || W->shape[0] < ne || W->shape[1] != N) return R4D_NO(RAD_E_SHAPE);
    const long long rb = K / gt->qk * gt->bb;
    int ty = 0;
    long long w_ld = 0, w_es = 0;
    const bool table = W->stride[0] == 0;
    if (W->dtype == RAD_U8) {
        if (W->shape[2] != rb && W->shape[2] != K) return R4D_NO(RAD_E_SHAPE);
        ty = gt->t;
        w_ld = rb;
        w_es = N * rb;
        if (!table && ((uintptr_t)W->data & 1u)) return R4D_NO(RAD_E_STRIDE);
    } else if (W->dtype == RAD_F32) {
        if (W->shape[2] != K || W->stride[2] != 1) return R4D_NO(RAD_E_SHAPE);
        ty = GG_F32;
        if (!g4r_built(ty)) return R4D_NO(RAD_E_DTYPE);
        w_ld = (long long)W->stride[1] * 4;
        w_es = (long long)W->stride[0] * 4;
    } else {
        return R4D_NO(RAD_E_DTYPE);
    }
    const long long x_ld = AR > 1 ? A_->stride[0] : K, y_ld = T > 1 ? Y->stride[0] : N;
    const long long tb = gg_r16(gg_tab_bytes(ty));
    const long long tokens = a_sorted ? (T + top_k - 1) / top_k : AR;
    const long long L = ne < T ? ne : T;       /* experts that can have rows */
    /* G4R_MOE_CHAIN_ROWS (default 8): the expert steps that launch chained. */
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && tokens <= g4r_moe_chain_rows() && r4d_chain_rows_ok(tokens);
    /* One kernel for the decode band whichever row (gemv or tiled) the engine picked, so a token's
     * outputs are the same bits whatever else is in the pass. */
    (void)gemv;
#ifdef G4R_I8
    const bool force_dec = g4r_force_decode && g4r_i8_has(ty);
#else
    const bool force_dec = false;
#endif
    if (tokens <= 16 || force_dec || g4r_cr_mode == 2) {
        GgGemvArgs A{};
        A.x = (const uint16_t*)A_->data; A.x_ld = x_ld;
        A.w = table ? nullptr : (const uint8_t*)W->data;
        A.wtab = table ? (const uint8_t* const*)W->data : nullptr;
        A.w_ld = w_ld; A.w_es = w_es;
        A.y = Y->data; A.y_ld = y_ld;
        A.sorted = (const int32_t*)so->data; A.off = (const int32_t*)of->data;
        A.M = (int)T; A.N = (int)N; A.K = (int)K;
        /* An expert's run is at most a row a token under a valid routing (top-k picks distinct
         * experts); a longer one takes more passes. */
        A.XM = (int)(tokens < kGgXM ? (tokens < 1 ? 1 : tokens) : kGgXM);
        const long long xbuf = gg_xbuf(A.XM, K, &A.XLM, &A.XR, &A.KC);
        /* Two weight rows a wave on wide experts of the multi-word unit types (twice the loads in
         * flight); the I-quants' three-word units already keep eight in flight a lane. */
        const int rpw = ((ty == GG_Q4_K || ty == GG_IQ4_XS) && N >= 1024) ? 2 : 1;
        const long long nrg = (N + 8 * rpw - 1) / (8 * rpw);
        long long rgpi = (L * nrg + 255) / 256;
        if (g4r_moe_split) {
            /* G4R_MOE_SPLIT: at most 256 / L items an expert, so live experts x items never pass the 256-block grid
             * and no block takes a second item after the rest have finished. Rows are independent: the same bits. */
            const long long ipe0 = L < 256 ? 256 / L : 1;
            rgpi = (nrg + ipe0 - 1) / ipe0;
#ifdef G4R_I8
            /* The three-rows-a-wave downs walk row groups three at a time: whole passes. */
            if (g4r_proto_i8 && g4r_i8_tri && (ty == GG_Q2_0 || ty == GG_IQ4_NL) && K <= 1024) rgpi = (rgpi + 2) / 3 * 3;
#endif
        }
        /* G4R_DOWN_RGPI=P (10 to 100): the int8 downs' (iq4_nl, q2_0) row groups a block, as P % of the usual: more, smaller blocks (26 Dec
         * bench: 50 is 1 to 3 % faster at 2 to 4 token rows; at one row it was 36 % slower on q2_0, so one row keeps the usual blocks; the same bits) */
        if (g4r_down_rgpi != 100 && tokens >= 2 && (ty == GG_Q2_0 || ty == GG_IQ4_NL) && K <= 1024) rgpi = ((rgpi * g4r_down_rgpi + 99) / 100 + 2) / 3 * 3;
        if (rgpi < 1) rgpi = 1;
        const long long ipe = (nrg + rgpi - 1) / rgpi;
        A.rgpi = (int)rgpi; A.ipe = (int)ipe;
        A.n_expert = (int)ne; A.top_k = (int)top_k; A.a_sorted = a_sorted ? 1 : 0; A.AR = (int)AR;
        A.x_al = gg_al16(A_->data, x_ld) ? 1 : 0;
        A.live_off = (int)tb;
        A.x_off = (int)(tb + gg_r16(ne * 4));
#ifdef G4R_CR
        if (g4r_cr_mode) {                               /* one weight row a wave */
            const long long nrg1 = (N + kGgWaves - 1) / kGgWaves;
            long long rg1 = (L * nrg1 + 255) / 256;
            if (rg1 < 1) rg1 = 1;
            const long long ipe1 = (nrg1 + rg1 - 1) / rg1, items = L * ipe1;
            A.rgpi = (int)rg1; A.ipe = (int)ipe1;
            return gg_launch_cr(s, ty, true, false, A, (unsigned)(items < 256 ? items : 256), (unsigned)(A.x_off + xbuf * 4), chain);
        }
#endif
#ifdef G4R_I8
        if (g4r_proto_i8 && g4r_i8_has(ty) && g4r_i8_type(ty) &&
            (K <= 3072 || (K <= 4096 && (ty == GG_IQ2_XXS || ty == GG_IQ2_XS || ty == GG_IQ3_XXS))) &&
            (tokens <= g4r_i8_rows || force_dec)) {
            const long long lds8 = A.x_off + 2 * K + 4 * (K / 32) * 4;
            const long long items8 = L * ipe;
            const dim3 g8((unsigned)(items8 < 256 ? items8 : 256));
            if (g4r_i8_lean && A.x_al && K <= ((ty == GG_Q2_0 && !g4r_i8_upq2) || ty == GG_IQ4_NL ? 1024 : 3072)) {
#define GG_I8_LEAN_B(T, BT) { if (K <= 2048 && g4r_i8_u2) GG_I8_LEAN_U(T, BT, (gg_i8_up(T) ? 2 : 3)) GG_I8_LEAN_U(T, BT, 3) }
#define GG_I8_LEAN_U(T, BT, NU) { if (chain) return R4D_EMIT(s, (gg_i8_lean_kernel<T, r4dchain, BT, NU>), g8, dim3(kGgThreads), (unsigned)lds8, A); \
                                return R4D_EMIT(s, (gg_i8_lean_kernel<T, R4dUnchained, BT, NU>), g8, dim3(kGgThreads), (unsigned)lds8, A); }
#define GG_I8_LEAN(T) { if (g4r_i8_bits) GG_I8_LEAN_B(T, 1) GG_I8_LEAN_B(T, 0) }
                if (ty == GG_IQ2_S) GG_I8_LEAN(GG_IQ2_S)
                if (ty == GG_IQ3_XXS) GG_I8_LEAN(GG_IQ3_XXS)
                if (ty == GG_IQ3_S) GG_I8_LEAN(GG_IQ3_S)
                if (ty == GG_IQ2_XXS) GG_I8_LEAN(GG_IQ2_XXS)
                if (ty == GG_IQ2_XS) GG_I8_LEAN(GG_IQ2_XS)
                if (ty == GG_IQ1_M) GG_I8_LEAN(GG_IQ1_M)
                if (ty == GG_Q1_0) GG_I8_LEAN(GG_Q1_0)
                if (ty == GG_Q2_0 && K > 1024) GG_I8_LEAN(GG_Q2_0U)
                if (ty == GG_Q2_0) GG_I8_LEAN(GG_Q2_0)
                if (g4r_i8_nlp) { if (g4r_i8_bits) GG_I8_LEAN_B(GG_IQ4_NL, 3) GG_I8_LEAN_B(GG_IQ4_NL, 2) }
                GG_I8_LEAN(GG_IQ4_NL)
#undef GG_I8_LEAN
#undef GG_I8_LEAN_B
#undef GG_I8_LEAN_U
            }
#define GG_I8_EMIT_O(T, O) { if (chain) return gg_i8_emit<T, r4dchain, O>(s, g8, (unsigned)lds8, A); \
                                return gg_i8_emit<T, R4dUnchained, O>(s, g8, (unsigned)lds8, A); }
            /* The gate_up types: hold 3 (192) and WIDE (4), each on its switch. */
#define GG_I8_EMIT_UP(T) { if (g4r_i8_hold == 3) { if (g4r_i8_wide) GG_I8_EMIT_O(T, 196) GG_I8_EMIT_O(T, 192) } \
                           if (g4r_i8_wide) GG_I8_EMIT_O(T, 4) GG_I8_EMIT_O(T, 0) }
            /* The down types: TRI (8) on its switch. */
#define GG_I8_EMIT(T) { if (g4r_i8_tri) GG_I8_EMIT_O(T, 8) GG_I8_EMIT_O(T, 0) }
            /* K in (3072, 4096]: WIDE always; G4R_I8_HOLD=3 takes hold 3, anything else hold 1 (68). */
#define GG_I8_EMIT_K4(T) { if (g4r_i8_hold == 3) GG_I8_EMIT_O(T, kI8K4 | kI8Uni | 196) GG_I8_EMIT_O(T, kI8K4 | 68) }
            if (K > 3072) {
                if (ty == GG_IQ2_XXS) GG_I8_EMIT_K4(GG_IQ2_XXS)
                if (ty == GG_IQ2_XS) GG_I8_EMIT_K4(GG_IQ2_XS)
                GG_I8_EMIT_K4(GG_IQ3_XXS)
            }
#undef GG_I8_EMIT_K4
            if (ty == GG_IQ2_S) GG_I8_EMIT_UP(GG_IQ2_S)
            if (ty == GG_IQ3_XXS) GG_I8_EMIT_UP(GG_IQ3_XXS)
            if (ty == GG_IQ3_S) GG_I8_EMIT_UP(GG_IQ3_S)
            if (ty == GG_IQ2_XXS) GG_I8_EMIT_UP(GG_IQ2_XXS)
            if (ty == GG_IQ2_XS) GG_I8_EMIT_UP(GG_IQ2_XS)
            if (ty == GG_IQ1_M) GG_I8_EMIT_UP(GG_IQ1_M)
            if (ty == GG_Q1_0) GG_I8_EMIT_UP(GG_Q1_0)
            if (ty == GG_Q2_0 && K > 1024 && g4r_i8_upq2) GG_I8_EMIT_UP(GG_Q2_0U)
            if (ty == GG_Q2_0) GG_I8_EMIT(GG_Q2_0)
            GG_I8_EMIT(GG_IQ4_NL)
#undef GG_I8_EMIT
#undef GG_I8_EMIT_UP
#undef GG_I8_EMIT_O
        }
#endif
        const long long lds = A.x_off + xbuf * 4;
        const long long items = L * ipe;
        const unsigned grid = (unsigned)(items < 256 ? items : 256);
        return gg_launch_gemv(s, ty, rpw, true, false, A, grid, (unsigned)lds, chain);
    }
    GgTiledArgs A{};
    A.x = (const uint16_t*)A_->data; A.x_ld = x_ld;
    A.w = table ? nullptr : (const uint8_t*)W->data;
    A.wtab = table ? (const uint8_t* const*)W->data : nullptr;
    A.w_ld = w_ld; A.w_es = w_es;
    A.y = Y->data; A.y_ld = y_ld;
    A.sorted = (const int32_t*)so->data; A.off = (const int32_t*)of->data;
    A.M = (int)T; A.N = (int)N; A.K = (int)K;
    A.n_expert = (int)ne; A.top_k = (int)top_k; A.a_sorted = a_sorted ? 1 : 0; A.AR = (int)AR;
    A.x_al = gg_al16(A_->data, x_ld) ? 1 : 0;
    A.tab_bytes = (int)tb;
    if (A.x_al && g4r_wm_ok(ty, A.K)) return g4r_launch_wm(s, ty, true, false, A);
    /* 32-row tiles while the experts' runs average under 64 rows (prefill over many experts). */
    const int bm = T < 64 * L ? 32 : 128;
    const long long gx = (T + bm - 1) / bm + L, gy = (N + kTN - 1) / kTN;
    if (gy > 65535 || gx > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    return gg_launch_tiled(s, ty, bm, true, false, A, dim3((unsigned)gx, (unsigned)gy),
                           (unsigned)(tb + 32 * (kTP + bm + 4) * 4));
}

/* ================================================================== g4r_ssm_regroup
 *
 * y[M, n_head_v * head_v] from x of the same shape: head p = r * n_group + k of y takes head
 * k * (n_head_v / n_group) + r of x. */
/* CH `r4dchain`: the chained form (r4d_chain.h). A block past M skips the copy but still adds to the counter. */
template <class CH>
__global__ __launch_bounds__(256) void g4r_regroup_kernel(const uint16_t* x, long long x_ld,
                                                          uint16_t* y, long long y_ld, int M,
                                                          int head_v, int n_head_v, int n_group) {
    if (CH::on) r4d_chain_wait();
    const int p = (int)blockIdx.x, m = (int)g4r_block_y();
    const int per = n_head_v / n_group;
    const int from = (p % n_group) * per + p / n_group;
    if (m < M) {
        for (int i = (int)threadIdx.x; i < head_v; i += 256)
            y[(long long)m * y_ld + (long long)p * head_v + i] =
                x[(long long)m * x_ld + (long long)from * head_v + i];
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== logit_rerank over GGUF blocks
 *
 * One block a row m: the R candidate ids of idx_in[m] are read into LDS first (idx_in and idx may
 * be one buffer: the MTP block reranks in place), then group g of 256 / Rp threads (Rp: R rounded up
 * to a power of two) takes candidate g's dot product with x[m], its lanes striding the row; the
 * group's partial sums are added in LDS as a tree (a fixed order, so a row's value is the same on
 * every launch). Thread 0 pads the ids outside this rank's rows and sorts (g4r_rerank.h). */
template <class CH, int T>
__global__ __launch_bounds__(256) void g4r_rerank_kernel(const uint16_t* x, long long x_ld,
                                                         const uint8_t* w, long long w_ld,
                                                         const int32_t* idx_in, long long in_ld,
                                                         int32_t* idx, long long idx_ld, float* val,
                                                         long long val_ld, int M, int R, int lg,
                                                         int K, long long voff, long long V) {
    if (CH::on) r4d_chain_wait();
    __shared__ int   sid[g4r_rr::RMAX];
    __shared__ float sval[g4r_rr::RMAX];
    __shared__ float red[256];
    const int m = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (m < M) {
        if (tid < R) sid[tid] = idx_in[(long long)m * in_ld + tid];
        __syncthreads();
        const int G = 256 >> lg, g = tid >> (8 - lg), lane = tid & (G - 1);
        float acc = 0.f;
        if (g < R) {
            const int id = sid[g];
            if (g4r_rr::in_rows(id, voff, V)) {
                const uint16_t* xr = x + (long long)m * x_ld;
                const uint8_t* row = w + ((long long)id - voff) * w_ld;
                for (int j = lane; j < K; j += G)
                    acc += g4r_rr::bf16_to_f32(xr[j]) * g4r_rr::row_elem<T>(row, j);
            }
        }
        red[tid] = acc;
        __syncthreads();
        for (int s = G >> 1; s > 0; s >>= 1) {
            if (lane < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            for (int c = 0; c < R; ++c) {
                if (g4r_rr::in_rows(sid[c], voff, V)) {
                    sval[c] = red[c * G];
                } else {
                    sid[c] = -1;
                    sval[c] = -__builtin_huge_valf();
                }
            }
            g4r_rr::sort_pairs(sid, sval, R);
        }
        __syncthreads();
        if (tid < R) {
            idx[(long long)m * idx_ld + tid] = sid[tid];
            val[(long long)m * val_ld + tid] = sval[tid];
        }
    }
    if (CH::on) r4d_chain_done();
}

template <class CH>
int g4r_rerank_launch(RadStream s, int ty, const uint16_t* x, long long x_ld, const uint8_t* w,
                      long long w_ld, const int32_t* in, long long in_ld, int32_t* idx, long long idx_ld,
                      float* val, long long val_ld, int M, int R, int lg, int K, long long voff,
                      long long V) {
    if (ty == g4r_rr::Q6_K)
        return R4D_EMIT(s, (g4r_rerank_kernel<CH, g4r_rr::Q6_K>), dim3((unsigned)M), dim3(256), 0, x,
                        x_ld, w, w_ld, in, in_ld, idx, idx_ld, val, val_ld, M, R, lg, K, voff, V);
    if (ty == g4r_rr::Q5_K)
        return R4D_EMIT(s, (g4r_rerank_kernel<CH, g4r_rr::Q5_K>), dim3((unsigned)M), dim3(256), 0, x,
                        x_ld, w, w_ld, in, in_ld, idx, idx_ld, val, val_ld, M, R, lg, K, voff, V);
    if (ty == g4r_rr::IQ4_XS)
        return R4D_EMIT(s, (g4r_rerank_kernel<CH, g4r_rr::IQ4_XS>), dim3((unsigned)M), dim3(256), 0, x,
                        x_ld, w, w_ld, in, in_ld, idx, idx_ld, val, val_ld, M, R, lg, K, voff, V);
    return R4D_EMIT(s, (g4r_rerank_kernel<CH, g4r_rr::Q8_0>), dim3((unsigned)M), dim3(256), 0, x, x_ld,
                    w, w_ld, in, in_ld, idx, idx_ld, val, val_ld, M, R, lg, K, voff, V);
}

}  // namespace

extern "C" int g4r_gemm_nt_ggml(const RadArgs* a, RadStream s) { return gg_gemm(a, s, "N", "K", false, true); }
/* logits_gemm_ggml: the same rows into f32 logits (the IQ2_XS build's iq4_xs head). */
extern "C" int g4r_logits_gemm_ggml(const RadArgs* a, RadStream s) { return gg_gemm(a, s, "n_vocab", "n_embd", true, true); }
extern "C" int g4r_moe_gemm_ggml(const RadArgs* a, RadStream s) { return gg_moe(a, s, true); }

/* embed_lookup_ggml: the id's row dequantised, times `mult`, rounded once. A negative id or one
 * outside [vocab_offset, vocab_offset + n_vocab) writes a zero row (libref also refuses an id past
 * the vocabulary on a rank holding all of it, which a device launch cannot see). */
extern "C" int g4r_embed_lookup_ggml(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return R4D_NO(RAD_E_INVAL);
    const RadTensor *tok = r4d_opt(a, 0), *w = r4d_opt(a, 1), *x = r4d_opt(a, 2);
    if (!tok || !w || !x || !tok->data || !w->data || !x->data) return R4D_NO(RAD_E_INVAL);
    const GgType* gt = gg_type(r4d_gets(a, "type"));
    if (!gt) return R4D_NO(RAD_E_DTYPE);
    const long long E = r4d_geti_or(a, "n_embd", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long voff = r4d_geti_or(a, "vocab_offset", 0);
    if (E <= 0 || V <= 0 || voff < 0 || E % gt->qk || E > 0x7fffffffLL || V > 0x7fffffffLL)
        return R4D_NO(RAD_E_SHAPE);
    if (tok->dtype != RAD_I32 || !r4d_contig(tok)) return R4D_NO(RAD_E_DTYPE);
    if (x->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (!w->data || w->rank != 2 || w->shape[0] < V) return R4D_NO(RAD_E_SHAPE);
    const long long rb = E / gt->qk * gt->bb;
    int ty = 0;
    long long w_ld = 0;
    if (w->dtype == RAD_U8) {
        if (w->shape[1] != rb && w->shape[1] != E) return R4D_NO(RAD_E_SHAPE);
        if ((uintptr_t)w->data & 1u) return R4D_NO(RAD_E_STRIDE);
        ty = gt->t;
        w_ld = rb;
    } else if (w->dtype == RAD_F32) {
        if (w->shape[1] != E || !gg_inner1(w)) return R4D_NO(RAD_E_SHAPE);
        ty = GG_F32;
        if (!g4r_built(ty)) return R4D_NO(RAD_E_DTYPE);
        w_ld = (long long)w->stride[0] * 4;
    } else {
        return R4D_NO(RAD_E_DTYPE);
    }
    long long M = 0;
    const long long x_ld = r4d_rows_pitch(x, E, &M);
    if (x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || M > 0x7fffffffLL || r4d_numel(tok) < M) return R4D_NO(RAD_E_SHAPE);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    return gg_launch_embed(s, ty, (const int32_t*)tok->data, (const uint8_t*)w->data, w_ld,
                           (uint16_t*)x->data, x_ld, (int)M, (int)E, (int)V, voff, mult,
                           r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M));
}


extern "C" int g4r_ssm_regroup(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return R4D_NO(RAD_E_INVAL);
    const RadTensor *x = r4d_opt(a, 0), *y = r4d_opt(a, 1);
    if (!x || !y || !x->data || !y->data) return R4D_NO(RAD_E_INVAL);
    const long long hv = r4d_geti_or(a, "head_v", 0), nh = r4d_geti_or(a, "n_head_v", 0);
    const long long ng = r4d_geti_or(a, "n_group", 0), cap = r4d_geti_or(a, "M", 0);
    if (hv <= 0 || nh <= 0 || ng <= 0 || nh % ng) return R4D_NO(RAD_E_SHAPE);
    const long long K = hv * nh;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    long long Mx = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, K, &Mx), y_ld = r4d_rows_pitch(y, K, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    const long long M = Mx < My ? Mx : My;
    if (M <= 0 || M > 65535 || (cap > 0 && M > cap)) return R4D_NO(RAD_E_SHAPE);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    if (chain)
        return R4D_EMIT(s, (g4r_regroup_kernel<r4dchain>), dim3((unsigned)nh, (unsigned)M), dim3(256), 0,
                        (const uint16_t*)x->data, x_ld, (uint16_t*)y->data, y_ld, (int)M, (int)hv,
                        (int)nh, (int)ng);
    return R4D_EMIT(s, (g4r_regroup_kernel<R4dUnchained>), dim3((unsigned)nh, (unsigned)M), dim3(256), 0,
                    (const uint16_t*)x->data, x_ld, (uint16_t*)y->data, y_ld, (int)M, (int)hv,
                    (int)nh, (int)ng);
}

/* logit_rerank over a GGUF head (g4r_rerank.h). Operands: x [M, n_embd] bf16, head (the weight, u8
 * [rows, n_embd / QK * BB] llama.cpp blocks, or the same bytes declared [rows, n_embd]), idx_in
 * [M, R] i32, idx [M, R] i32, val [M, R] f32, pairs (a vocab-parallel head's; not served here:
 * the MTP head runs at one rank). */
extern "C" int g4r_logit_rerank_ggml(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return R4D_NO(RAD_E_INVAL);
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *in = r4d_opt(a, 2), *ix = r4d_opt(a, 3),
                    *vl = r4d_opt(a, 4), *pr = a->n_t > 5 ? r4d_opt(a, 5) : nullptr;
    if (!x || !w || !in || !ix || !vl || !x->data || !w->data || !in->data || !ix->data || !vl->data)
        return R4D_NO(RAD_E_INVAL);
    if (pr && pr->data) return R4D_NO(RAD_E_UNSUPPORTED);
    const char* tn = r4d_gets(a, "type");
    int ty = -1, qk = 0, bb = 0;
    if (tn && !std::strcmp(tn, "q6_K")) {
        ty = g4r_rr::Q6_K; qk = g4r_rr::Blk<g4r_rr::Q6_K>::QK; bb = g4r_rr::Blk<g4r_rr::Q6_K>::BB;
    } else if (tn && !std::strcmp(tn, "q8_0")) {
        ty = g4r_rr::Q8_0; qk = g4r_rr::Blk<g4r_rr::Q8_0>::QK; bb = g4r_rr::Blk<g4r_rr::Q8_0>::BB;
    } else if (tn && !std::strcmp(tn, "q5_K")) {
        ty = g4r_rr::Q5_K; qk = g4r_rr::Blk<g4r_rr::Q5_K>::QK; bb = g4r_rr::Blk<g4r_rr::Q5_K>::BB;
    } else if (tn && !std::strcmp(tn, "iq4_xs")) {
        ty = g4r_rr::IQ4_XS; qk = g4r_rr::Blk<g4r_rr::IQ4_XS>::QK; bb = g4r_rr::Blk<g4r_rr::IQ4_XS>::BB;
    } else {
        return R4D_NO(RAD_E_DTYPE);
    }
    const long long K = r4d_geti_or(a, "n_embd", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long R = r4d_geti_or(a, "R", 0), voff = r4d_geti_or(a, "vocab_off", 0);
    if (K <= 0 || K % qk || K > 0x7fffffffLL || V <= 0 || voff < 0 || R < 1 || R > g4r_rr::RMAX)
        return R4D_NO(RAD_E_SHAPE);
    if (x->dtype != RAD_BF16 || in->dtype != RAD_I32 || ix->dtype != RAD_I32 || vl->dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    /* The head as the engine hands it over: u8 blocks, [rows, row bytes] as the layout stores it
     * or [rows, n_embd] as the model declares it (gg_weight2 takes both). Rows past V are another
     * rank's or padding. */
    const long long rb = K / qk * bb;
    if (w->dtype != RAD_U8 || w->rank != 2 || w->shape[0] < V || (w->shape[1] != rb && w->shape[1] != K))
        return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Mi = 0, Mo = 0, Mv = 0;
    const long long x_ld = r4d_rows_pitch(x, K, &M), in_ld = r4d_rows_pitch(in, R, &Mi);
    const long long ix_ld = r4d_rows_pitch(ix, R, &Mo), vl_ld = r4d_rows_pitch(vl, R, &Mv);
    if (x_ld < 0 || in_ld < 0 || ix_ld < 0 || vl_ld < 0) return R4D_NO(RAD_E_STRIDE);
    const long long cap = r4d_geti_or(a, "M", 0);
    if (M <= 0 || M > 0x7fffffffLL || Mi < M || Mo < M || Mv < M || (cap > 0 && M > cap))
        return R4D_NO(RAD_E_SHAPE);
    int lg = 0;
    while ((1LL << lg) < R) ++lg;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(M);
    const long long w_ld = rb;
    if (chain)
        return g4r_rerank_launch<r4dchain>(s, ty, (const uint16_t*)x->data, x_ld, (const uint8_t*)w->data,
                                           w_ld, (const int32_t*)in->data, in_ld, (int32_t*)ix->data, ix_ld,
                                           (float*)vl->data, vl_ld, (int)M, (int)R, lg, (int)K, voff, V);
    return g4r_rerank_launch<R4dUnchained>(s, ty, (const uint16_t*)x->data, x_ld, (const uint8_t*)w->data,
                                           w_ld, (const int32_t*)in->data, in_ld, (int32_t*)ix->data, ix_ld,
                                           (float*)vl->data, vl_ld, (int)M, (int)R, lg, (int)K, voff, V);
}
