// MODIFIED from Radiance 2.14.0 libgeneric/gen_ple_conv_bf16.hip (Apache-2.0, see third_party/NOTICE.radiance). Changes: see third_party/THIRD_PARTY.md.
/* g4r_ple_conv.hip -- `g4r_ple_conv`: Radiance's ple_conv for a weight stored in f16.
 *
 * The n-gram layer's depthwise convolution (blk.N.ple_conv1d.weight, 10240 x 4) is f16 in every Flash-Next GGUF, and Radiance's
 * kernel reads bf16 only. This is that kernel's general form with the weight read as f16, which a float holds exactly: the same
 * sums in the same order, so weights that both formats can hold give the same bytes (tests/ple_conv_check.sh). Its own op, so
 * Radiance still serves `ple_conv` for every other weight. The model plugin asks for it (rad_block_ple.h).
 *
 * MODIFIED from Radiance 2.12.0's libgeneric/gen_ple_conv_bf16.hip (Apache-2.0, LICENSES/Apache-2.0.txt): the one body kept, without the
 * bias, sconv_res and causal_conv1d forms and the width-4, dilation-1 fast path; r4d's helpers in place of libgeneric's.
 *
 *   y[t][c] = resid[t][c] + silu( sum_j w[c][j] * x[t - (width-1-j)*dilation][c] )
 *
 * One thread a channel, 32 tokens a tile. The comments in the body are Radiance's. */
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "g4r_grid.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "g4r_dev.h"

namespace {

enum { kPcThreads = 256, kPcBT = 32, kPcMaxW = 8, kPcMaxHist = 16 };
/* The window is written back in tile 0, which is sound only while the deepest tap is inside it. */
static_assert(kPcMaxHist < kPcBT, "the conv history must fit inside tile 0 for the fused write-back");

__device__ __forceinline__ float pc_silu(float z) { return z / (1.0f + expf(-z)); }
/* Rounded once, a NaN kept quiet, as libgeneric's gen_f2bf. */
__device__ __forceinline__ uint16_t pc_bf(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x7fffffffu) > 0x7f800000u ? (uint16_t)((u >> 16) | 0x0040u) : (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
#define G4R_PLE_CONV_PARAMS                                                                      \
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, uint16_t* __restrict__ cs,   \
    const int32_t* __restrict__ cu, const uint16_t* __restrict__ resid,                          \
    const int32_t* __restrict__ sidx, const int32_t* __restrict__ hini,                          \
    const int32_t* __restrict__ nacc, uint16_t* __restrict__ y, uint32_t n, uint32_t wid,        \
    uint32_t dil, uint32_t hist, uint32_t xld, uint32_t rld, uint32_t yld, uint32_t wld,         \
    long long cs_slot, long long cs_ch, long long cs_tok, long long state_len
__device__ __forceinline__ void g4r_ple_conv_body(G4R_PLE_CONV_PARAMS) {

    const uint32_t c = blockIdx.x * kPcThreads + threadIdx.x;
    if (c >= n) return;
    const uint32_t s = blockIdx.z;
    const int32_t bos = cu[s];
    const int32_t slen = cu[s + 1] - bos;
    if (slen <= 0) return;
    const int32_t t0 = (int32_t)(g4r_block_y() * kPcBT);
    if (t0 >= slen) return;
    const int32_t t1 = min(t0 + (int32_t)kPcBT, slen);

    const int32_t slot = sidx ? sidx[s] : (int32_t)s;
    if (slot < 0) return;
    /* A cold slot's window is zeros: a fresh sequence on a recycled slot would otherwise convolve
     * the previous sequence's tail into its first `hist` tokens. */
    const bool warm = cs && (!hini || hini[s] != 0);
    const long long off = nacc ? (long long)nacc[s] - 1 : 0;
    if (cs && (off < 0 || off + (long long)hist > state_len)) return;

    /* This channel's taps, read once for the whole tile. */
    float wt[kPcMaxW];
#pragma unroll
    for (uint32_t j = 0; j < kPcMaxW; ++j) wt[j] = j < wid ? gg_h2f(w[(size_t)c * wld + j]) : 0.0f;   /* the one change: f16 */

    const uint16_t* __restrict__ xc = x + (size_t)bos * xld + c;
    const uint16_t* __restrict__ rc = resid ? resid + (size_t)bos * rld + c : nullptr;
    uint16_t* __restrict__ dst = cs ? cs + (size_t)slot * cs_slot + (size_t)c * cs_ch : nullptr;
    const uint16_t* __restrict__ hc = warm ? dst + off * cs_tok : nullptr;
    uint16_t* __restrict__ yc = y + (size_t)bos * yld + c;

    for (int32_t t = t0; t < t1; ++t) {
        float acc = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < kPcMaxW; ++j) {
            if (j < wid) {
                const int32_t src = t - (int32_t)hist + (int32_t)(j * dil);
                const float v = src >= 0 ? bf16_to_f32(xc[(size_t)src * xld])
                                         : (hc ? bf16_to_f32(hc[(src + (int32_t)hist) * cs_tok]) : 0.0f);
                acc += v * wt[j];
            }
        }
        const float r = rc ? bf16_to_f32(rc[(size_t)t * rld]) : 0.0f;
        yc[(size_t)t * yld] = pc_bf(r + pc_silu(acc));
    }

    /* The window this step leaves, in the same launch with no barrier. History is read only where
     * `t - hist + j*dilation < 0`, i.e. by tokens below `hist` (9, against a 32-token tile), so
     * tile 0 is the only block touching state[slot][c]. One thread owns the whole channel there, so
     * its reads precede its writes in program order. At decode the op's cost is the dispatch itself
     * (flat from M=1 to M=8), so a second launch would roughly double it.
     *
     * The layout is libref/ref_ple.cpp's, chosen by `num_accepted`. Present, this is a decode step
     * whose drafts a verify may reject: the history read shifts down by one and every input of the
     * step follows it, slot i holding position i + 1 of (window read ++ step), so a next step that
     * kept k tokens reads at k - 1. Absent, every token commits and the last `hist` inputs land at
     * offset zero. The two agree at one token. Slots past `state_len` are not written; the manager
     * sizes the window hist + n_spec, enough for a step of 1 + n_spec tokens.
     *
     * Values are copied as bf16 bits, the same tensor's bytes on both sides. The step's rows come
     * from the read-only `x`, so other tiles reading them is no hazard. Every history value is
     * loaded before the first store. */
    if (!dst || g4r_block_y() != 0) return;
    uint16_t keep[kPcMaxHist];
    if (nacc) {
#pragma unroll
        for (uint32_t i = 0; i + 1 < kPcMaxHist; ++i)
            if (i + 1 < hist) keep[i] = hc ? hc[(size_t)(i + 1) * cs_tok] : (uint16_t)0;
#pragma unroll
        for (uint32_t i = 0; i + 1 < kPcMaxHist; ++i)
            if (i + 1 < hist) dst[(size_t)i * cs_tok] = keep[i];
        for (int32_t t = 0; t < slen && (long long)hist - 1 + t < state_len; ++t)
            dst[(size_t)(hist - 1 + (uint32_t)t) * cs_tok] = xc[(size_t)t * xld];
        return;
    }
#pragma unroll
    for (uint32_t i = 0; i < kPcMaxHist; ++i) {
        if (i < hist) {
            const int32_t src = slen - (int32_t)hist + (int32_t)i;
            keep[i] = src >= 0 ? xc[(size_t)src * xld]
                               : (hc ? hc[(src + (int32_t)hist) * cs_tok] : (uint16_t)0);
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < kPcMaxHist; ++i)
        if (i < hist) dst[(size_t)i * cs_tok] = keep[i];
}

/* CH `r4dchain`: the chained form (r4d_chain.h). A block with no work still adds to the counter. */
template <class CH>
__global__ __launch_bounds__(kPcThreads) void g4r_ple_conv_kernel(G4R_PLE_CONV_PARAMS) {
    if (CH::on) r4d_chain_wait();
    g4r_ple_conv_body(x, w, cs, cu, resid, sidx, hini, nacc, y, n, wid, dil, hist, xld, rld, yld, wld, cs_slot, cs_ch, cs_tok,
                      state_len);
    if (CH::on) r4d_chain_done();
}

}  // namespace

/* Operands as ple_conv's: x, w (f16), conv_state, cu, resid?, cache_idx?, has_init?, num_accepted?, y. */
extern "C" int g4r_ple_conv(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *cs = r4d_opt(a, 2), *cu = r4d_opt(a, 3), *resid = r4d_opt(a, 4),
                    *cidx = r4d_opt(a, 5), *hini = r4d_opt(a, 6), *nacc = r4d_opt(a, 7), *y = r4d_opt(a, 8);
    if (!x || !w || !cu || !y || !x->data || !w->data || !cu->data || !y->data) return R4D_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_F16 || y->dtype != RAD_BF16 || (resid && resid->dtype != RAD_BF16) ||
        (cs && cs->dtype != RAD_BF16) || cu->dtype != RAD_I32 || (cidx && cidx->dtype != RAD_I32) ||
        (hini && hini->dtype != RAD_I32) || (nacc && nacc->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", 0), wid = r4d_geti_or(a, "width", 0), dil = r4d_geti_or(a, "dilation", 1);
    if (n <= 0 || wid <= 0 || dil <= 0) return R4D_NO(RAD_E_SHAPE);
    const long long hist = (wid - 1) * dil;
    if (wid > kPcMaxW || hist > kPcMaxHist) return R4D_NO(RAD_E_UNSUPPORTED);
    long long T = 0, ty = 0, tr = 0, wrows = 0;
    const long long xld = r4d_rows_pitch(x, n, &T), yld = r4d_rows_pitch(y, n, &ty);
    const long long rld = resid ? r4d_rows_pitch(resid, n, &tr) : 0, wld = r4d_rows_pitch(w, wid, &wrows);
    if (xld < 0 || yld < 0 || rld < 0 || wld < 0) return R4D_NO(RAD_E_STRIDE);
    if (T <= 0 || ty != T || (resid && tr != T) || wrows < n) return R4D_NO(RAD_E_SHAPE);
    const long long N = r4d_numel(cu) - 1;
    if (N <= 0) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(cu)) return R4D_NO(RAD_E_STRIDE);
    long long cs_slot = 0, cs_ch = 0, cs_tok = 0, state_len = 0;
    if (cs && hist > 0) {
        if (cs->rank != 3 || cs->shape[1] < n || cs->shape[2] < hist) return R4D_NO(RAD_E_SHAPE);
        cs_slot = cs->stride[0]; cs_ch = cs->stride[1]; cs_tok = cs->stride[2]; state_len = cs->shape[2];
    } else {
        cs = nullptr;
    }
    const dim3 grid((unsigned)((n + kPcThreads - 1) / kPcThreads), (unsigned)((T + kPcBT - 1) / kPcBT), (unsigned)N);
#define G4R_PC(CH)                                                                                                         \
    R4D_EMIT(s, (g4r_ple_conv_kernel<CH>), grid, dim3(kPcThreads), 0, (const uint16_t*)x->data, (const uint16_t*)w->data,  \
             cs ? (uint16_t*)cs->data : nullptr, (const int32_t*)cu->data,                                                 \
             resid ? (const uint16_t*)resid->data : nullptr, cidx ? (const int32_t*)cidx->data : nullptr,                  \
             hini ? (const int32_t*)hini->data : nullptr, nacc ? (const int32_t*)nacc->data : nullptr, (uint16_t*)y->data, \
             (uint32_t)n, (uint32_t)wid, (uint32_t)dil, (uint32_t)hist, (uint32_t)xld, (uint32_t)rld, (uint32_t)yld,       \
             (uint32_t)wld, cs_slot, cs_ch, cs_tok, state_len)
    if (r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(T)) return G4R_PC(r4dchain);
    return G4R_PC(R4dUnchained);
#undef G4R_PC
}
