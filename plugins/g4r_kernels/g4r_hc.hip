/* g4r_hc.hip -- hc_read and hc_write_read for bf16 mixing matrices at the decode band (1..8 rows), as
 * plugin rows behind the switch G4R_HC (g4r_plugin.cpp). Off (0, the default) the rows are not
 * declared and Radiance serves these ops as before. Forms 1 and 2 are 2.9.0's per-row kernels; 4 and 5 are 2.13.0's form G.
 *
 * MODIFIED from Radiance 2.9.0's libr4d/r4d_hc_bf16.hip (tag v2.9.0, commit acd90986; rotated-only outputs as in v2.10.0, 666dc202, Apache-2.0,
 * LICENSES/Apache-2.0.txt): only the bf16 per-row decode path is kept (the E4M3, tiled, prefill and G/S
 * forms are left out), the kernels carry a g4r_ prefix, and the forms below are added. The kept
 * bodies are Radiance's text with the E4M3 branches removed; their comments are Radiance's.
 *
 *   G4R_HC=1  HC0: the copy. Radiance's launch decisions at rows <= 8 (kernel A or A with the write,
 *             then the fused up-mix, or the unfused fallbacks), so the bytes are Radiance's.
 *   G4R_HC=2  HC1: as HC0, with kernel A's preloaded prologue (every load of h, the gain and, for
 *             hc_write_read, y issued at once) at hc 4, n 2560 for bf16 too. Radiance has it only
 *             for E4M3, whose N is stored in natural order; here N goes to the transposed layout
 *             (wave_dot_swz) one element at a time. Same values in the same order.
 *   G4R_HC=4  HCG: Radiance 2.13.0's decode form G (kernel A' and kernel B3, copied from its r4d_hc_bf16.hip at fdf733d9,
 *             bf16 at hc 4, n 2560, lowrank 320) with hc_write folded into both: one launch fewer a connection. Only the
 *             hc_write_read row is declared, at that shape and 1..8 rows (the section "form G, from Radiance 2.13.0").
 *   G4R_HC=5  HCG0: the same copy without the fold (hc_write, A', B3 as Radiance launches them), for the byte check.
 *   HC2 (G4R_HC=3, kernels A and B as one grid with a W_up preload) lost to HC1 and is gone
 *             (docs/attempts, 14 Dec); 3 now reads as 2. The up-mix body keeps Radiance's WAIT form
 *             (its E4M3 fused grid's), which no kernel here instantiates.
 *
 * The arrival and ticket counters are hc_mix_ctr's per-stream block, copied: a self-resetting
 * counter cannot live in the engine's scratch, which is neither zeroed nor kept between launches. */
#include "../g4r_env.h"
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <utility>
#include "r4d_args.h"
#include "r4d_chain.h"
#include "g4r_grid.h"
#include "r4d_common.h"
#include "g4r_wave.h"
#include "r4d_emit.h"
#include "r4d_q8.h"
#include "g4r_rows.h"

namespace {

/* ---- r4d_gdn_args.h (Radiance 2.9.0) */
static inline int r4d_dt(const RadTensor* t, uint32_t want) {
    if (!t) return RAD_OK;                       /* an absent optional operand has no dtype */
    return t->dtype == want ? RAD_OK : RAD_E_DTYPE;
}
#define R4D_DT(t, want) \
    do { const int _d = r4d_dt((t), (want)); if (_d != RAD_OK) return R4D_NO(_d); } while (0)

/* ---- r4d_gdn_wmma.h (Radiance 2.9.0): the bf16 conversions. */
// Software f32 -> bf16 (gfx1201 has no convert). Round-half-away (u + 0x8000) is one add where
// RTNE needs bfe + add3 + shift; they differ only when the discarded bits are exactly 0x8000.
__device__ __forceinline__ unsigned short f2bf(float f) {
  return (unsigned short)((__builtin_bit_cast(unsigned, f) + 0x8000u) >> 16);
}
// Pack two floats into one dword of bf16 in 3 instructions (2 adds + v_perm_b32)
// instead of 2 converts plus a shift/or.
__device__ __forceinline__ unsigned f2bf2(float a, float b) {
  unsigned ua = __builtin_bit_cast(unsigned, a) + 0x8000u;
  unsigned ub = __builtin_bit_cast(unsigned, b) + 0x8000u;
  return __builtin_amdgcn_perm(ub, ua, 0x07060302u);   // {b_hi16, a_hi16}
}
__device__ __forceinline__ float bf2f(unsigned short h) {
  return __builtin_bit_cast(float, (unsigned)h << 16);
}

/* ---- r4d_hc_bf16.hip (Radiance 2.9.0) from here, bf16 only. */
constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kHcMax   = 8;      // streams; the reference refuses hc <= 1 and nothing needs > 8
constexpr int kDownTAMax = 64;   // columns of W_down a workgroup owns, at most
constexpr int kUpRows  = 64;     // rows of W_up a workgroup owns
constexpr int kWantWG  = 64;     // workgroups worth launching, when the CU count cannot be read

/* Returns WGPs, not CUs: `hipDeviceProp_t::multiProcessorCount` reports WGPs on RDNA, two CUs
 * each (the R9700 has 64 CUs in 32 WGPs). Left as is on purpose: it is a floor on workgroups worth
 * launching, and here grids of 40, 80 and 160 perform the same. */
static inline int want_wg() {
    static const int v = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return kWantWG;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return kWantWG;
        return pr.multiProcessorCount > 0 ? pr.multiProcessorCount : kWantWG;
    }();
    return v;
}

constexpr int kUpTB    = 128;    // CHANNELS a workgroup owns -- and one fp8 scale group
constexpr int kFp8Grp  = 128;
constexpr int kDotU    = 4;      // 512-byte loads a wave keeps in flight over a long weight row

__device__ __forceinline__ float sigmoidf_(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float siluf_(float v)    { return v * sigmoidf_(v); }
__device__ __forceinline__ float nbf(float v)       { return bf2f(f2bf(v)); }

/* bf16 in whole registers (pairs packed with f2bf2, same rounding as f2bf; lone bf16 loaded
 * zero-extended), the same bits. */
__device__ __forceinline__ uint4 f2bf8(const float (&f)[8]) {
    return make_uint4(f2bf2(f[0], f[1]), f2bf2(f[2], f[3]), f2bf2(f[4], f[5]), f2bf2(f[6], f[7]));
}
/* Read through a global pointer; through a generic one the load is still flat_load_d16_b16. */
typedef __attribute__((address_space(1))) const unsigned short* hc_gu16;
__device__ __forceinline__ uint32_t bfw(const unsigned short* p) { return *(hc_gu16)p; }
__device__ __forceinline__ float    bfw_f(uint32_t w)            { return __uint_as_float(w << 16); }

/* On the VALU, not the LDS crossbar (r4d_common.h). Bit-identical: same lanes, same order. */
__device__ __forceinline__ float wave_sum(float v) { return g4r_wave_sum(v); }   /* pinned: g4r_wave.h */

/* A barrier that orders LDS only (global loads stay in flight across it). */
__device__ __forceinline__ void hc_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

/* ============================================================== hc_write
 *
 * h[c][i] += inj[c] * y[i], in place on the unnormed stream: the read's normalisation feeds the
 * block input and gates only, never the residual. */
#define HC_WRITE_PARAMS                                                                          \
    const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,                \
    unsigned short* __restrict__ h, long rows, long n, int hc, long yrow, long irow, long hrow
__device__ __forceinline__ void hc_write_body(HC_WRITE_PARAMS) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    /* Gains go through LDS, not a register array: with a runtime `hc`, `g[c]` would be a dynamic
     * private index, which the compiler spills to scratch. */
    __shared__ float s_g[kHcMax];
    if ((int)threadIdx.x < hc) s_g[threadIdx.x] = bf2f(inj[r * irow + threadIdx.x]);
    __syncthreads();
    const unsigned short* yp = y + r * yrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)g4r_block_y() * kThreads + threadIdx.x; i < n; i += (long)gridDim.y * kThreads) {
        const float v = bf2f(yp[i]);
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long)c * n + i;
            *p = f2bf(bf2f(*p) + s_g[c] * v);
        }
    }
}

template <class CH = R4dUnchained>
__global__ __launch_bounds__(kThreads)
void g4r_hc_write_kernel(HC_WRITE_PARAMS) {
    if (CH::on) r4d_chain_wait();
    hc_write_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
    if (CH::on) r4d_chain_done();
}
#undef HC_WRITE_PARAMS

/* A wave's dot product of the LDS vector with a contiguous bf16 row, using 512-byte loads but
 * summing in the scalar form's order: the wide load is staged through LDS and each lane reads back
 * its strided subset, ascending (lane L sums j = L, L+32, ...). `stage` is this wave's own
 * 256-entry slot, so no barrier is needed: a wave's LDS operations complete in order.
 *
 * An unaligned row (base or `HN % 8`) falls back to the scalar loop. */
__device__ __forceinline__ float sv_at(const unsigned short* p, long i) { return bf2f(p[i]); }
__device__ __forceinline__ float sv_at(const float* p, long i) { return p[i]; }

/* `kU` is how many loads a wave keeps in flight. Bit-identical: the summation order is unchanged,
 * only arrival time moves. */
template <int kU, typename SV>
__device__ __forceinline__ float wave_dot_lds(const SV* __restrict__ sv,
                                              const unsigned short* __restrict__ wr, long HN,
                                              int lane, unsigned short* stage) {
    constexpr long kPer = kWave * 8;
    float acc = 0.0f;
    long  j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        if (kU > 1) {
            for (; j + kPer * kU <= HN; j += kPer * kU) {
                uint4 v[kU > 1 ? kU : 1];
#pragma unroll
                for (int u = 0; u < kU; ++u)
                    v[u] = *(const uint4*)(wr + j + (long)u * kPer + lane * 8);
#pragma unroll
                for (int u = 0; u < kU; ++u) {
                    *(uint4*)(stage + lane * 8) = v[u];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int jj = lane + t * kWave;
                        acc += sv_at(sv, j + (long)u * kPer + jj) * bf2f(stage[jj]);
                    }
                }
            }
        }
        for (; j + kPer <= HN; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int jj = lane + t * kWave;
                acc += sv_at(sv, j + jj) * bf2f(stage[jj]);
            }
        }
    }
    for (long i = j + lane; i < HN; i += kWave) acc += sv_at(sv, i) * bf2f(wr[i]);
    return acc;
}

typedef __bf16 hc_bf16x2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float hc_dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(hc_bf16x2, a), __builtin_bit_cast(hc_bf16x2, b), c, false);
}
__device__ __forceinline__ float hc_dot2x4(uint4 a, uint4 b, float c) {
    c = hc_dot2(a.x, b.x, c); c = hc_dot2(a.y, b.y, c); c = hc_dot2(a.z, b.z, c); return hc_dot2(a.w, b.w, c);
}

/* Swizzled form: N is held in LDS transposed within each 256-element chunk (logical p at physical
 * (p % 32) * 8 + (p / 32)), and the weight is transposed by the load (global_load_tr_b128), so lane
 * L multiplies elements L, L+32, ... L+224 in ascending order. Requires n % 256 == 0 so a chunk
 * never straddles a sub-stream (the `swz` flag). Bit-identical to wave_dot_lds.
 * PAIR (G4R_HC_DN2): the same elements in the same lanes, two a v_dot2_f32_bf16; other last bits. */
template <int kU, bool PAIR = false>
__device__ __forceinline__ float wave_dot_swz(const unsigned short* __restrict__ sv,
                                              const unsigned short* __restrict__ wr, long HN,
                                              int lane) {
    constexpr long kPer = kWave * 8;
    const long woff = 8 * (long)(lane / 8) + 32 * (long)(lane % 8);
    float acc = 0.0f;
    long  j = 0;
    for (; j + kPer * kU <= HN; j += kPer * kU) {
        uint4 v[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u)
            v[u] = __builtin_bit_cast(uint4, load_tr_b128(wr + j + (long)u * kPer + woff));
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const uint4 g = *(const uint4*)(sv + j + (long)u * kPer + lane * 8);
            if constexpr (PAIR) { acc = hc_dot2x4(g, v[u], acc); continue; }
            const unsigned short* gp = (const unsigned short*)&g;
            const unsigned short* wp = (const unsigned short*)&v[u];
#pragma unroll
            for (int t = 0; t < 8; ++t) acc += bf2f(gp[t]) * bf2f(wp[t]);
        }
    }
    for (; j + kPer <= HN; j += kPer) {
        const uint4 g = *(const uint4*)(sv + j + lane * 8);
        const unsigned short* gp = (const unsigned short*)&g;
        const uint4 w = __builtin_bit_cast(uint4, load_tr_b128(wr + j + woff));
        if constexpr (PAIR) { acc = hc_dot2x4(g, w, acc); continue; }
        const unsigned short* wp = (const unsigned short*)&w;
#pragma unroll
        for (int t = 0; t < 8; ++t) acc += bf2f(gp[t]) * bf2f(wp[t]);
    }
    return acc;
}

/* Kernel A's static LDS beside N (reduction planes and staging slots). N's dynamic allocation must
 * fit in the rest of 64 KiB, so the launcher bounds hc * n with this; the kernel asserts it. */
constexpr long kHcReadAStaticLds = (long)(kWaves * kHcMax + kHcMax) * (long)sizeof(float)
                                 + (long)kWaves * kWave * 8 * (long)sizeof(unsigned short);

/* ============================================================== hc_read, kernel A
 *
 * The grouped norm, then `d = silu(W_down @ N / hc)` for this workgroup's `ta` columns. One
 * workgroup also produces the hc inject gains and publishes the per-stream norm scales for kernel
 * B, which reads only its own 128 channels of `h` and so cannot recompute them.
 *
 * HCP and PER, when nonzero, are hc and n / kThreads known at compile time (4 and 10 at
 * Flash-Next's shape). Thread t's elements of `h` are then t + e * kThreads for e < HCP * PER, the
 * stream being e / PER, so every one of them and of the norm weight can be loaded before the first
 * is used. The sums and N take the same values in the same order, so the output is bit-identical
 * to the loops below.
 *
 * g4r (HC1): Radiance builds the preloaded forms for E4M3 only, whose dot reads N in natural order.
 * Here they also serve bf16: with `swz`, element e of thread tid (logical offset tid in the chunk
 * starting at e * kThreads) is stored at the transposed position (tid % 32) * 8 + tid / 32 of that
 * chunk, which is where the plain path's 16-byte stores put it. */
template <int HCP = 0, int PER = 0, bool WR = false, bool DN2 = false>
__device__ __forceinline__ void hc_read_a_body(const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const unsigned short* __restrict__ down,
                      const unsigned short* __restrict__ injw,
                      unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                      float* __restrict__ scaleout,
                      long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                      float eps, float wadd, unsigned bx, unsigned by,
                      unsigned xpub,
                      const unsigned short* yv = nullptr, const unsigned short* injp = nullptr,
                      unsigned short* hw = nullptr, long yrow = 0, long iprow = 0) {
    /* 16-byte aligned, for the 16-byte LDS reads of the dots. */
    extern __shared__ __attribute__((aligned(16))) unsigned short sN[];   /* [hc * n], transposed per 256-element chunk */
    __shared__ float s_part[kWaves][kHcMax];
    __shared__ float s_scale[kHcMax];
    /* One 256-entry staging slot per wave (4 KiB); no barrier, a wave uses only its own. */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];
    static_assert(sizeof(s_part) + sizeof(s_scale) + sizeof(s_stage) == kHcReadAStaticLds,
                  "the launcher sizes N's allocation against this kernel's static LDS");

    constexpr long kPer = kWave * 8;

    const long r  = by;
    if (r >= rows) return;
    const long HN = (long)hc * n;
    /* The inject gains get a block of their own for load balance: the grid is one wider and the
     * last block owns no columns. */
    const bool pub = (bx == xpub);
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const unsigned short* hp = h + r * hrow;

    /* The transposed layout follows from the shape: the chunk must sit inside one sub-stream
     * (n % 256) and every 16-byte group be aligned in LDS and in `h`; otherwise the plain layout,
     * with the same N. */
    const bool swz = (n % kPer == 0) && (((uintptr_t)hp   & 15u) == 0u)
                  && (((uintptr_t)down & 15u) == 0u)
                  && (!injw || ((uintptr_t)injw & 15u) == 0u);
    /* g4r (HC1): where the preloaded forms put element e of this thread in LDS. */
    const int  tpos = swz ? (tid & (kWave - 1)) * 8 + tid / kWave : tid;

    if constexpr (HCP > 0 && WR) {
        /* hc_write_read, preloaded: the WR prologue below with every load of h, y and the gain
         * issued at once. Same expressions in the same per-thread order, so bit-identical to it. */
        constexpr int kE = HCP * PER;
        if (tid < HCP) s_scale[tid] = bf2f(injp[r * iprow + tid]);
        const unsigned short* yp = yv + r * yrow;
        unsigned short* hs = hw + r * HN;
        uint32_t hv[kE], yw[PER];
        float    wv[kE];
#pragma unroll
        for (int p = 0; p < PER; ++p) yw[p] = bfw(yp + tid + (long)p * kThreads);
#pragma unroll
        for (int e = 0; e < kE; ++e) {
            hv[e] = bfw(hp + tid + (long)e * kThreads);
            wv[e] = w[tid + (long)e * kThreads];
        }
        __syncthreads();
        float g[HCP];
#pragma unroll
        for (int c = 0; c < HCP; ++c) g[c] = s_scale[c];
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = c * PER + p;
                const unsigned short hb = f2bf(bfw_f(hv[e]) + g[c] * bfw_f(yw[p]));
                hv[e] = hb;
                if (pub) hs[tid + (long)e * kThreads] = hb;
                const float v = bf2f(hb);
                acc += v * v;
            }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        __syncthreads();
        if (tid < HCP) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            const float sc = s_scale[c];
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = c * PER + p;
                sN[tpos + (long)e * kThreads] = f2bf(bf2f((unsigned short)hv[e]) * sc * (wv[e] + wadd));
            }
        }
        __syncthreads();
    } else if constexpr (HCP > 0) {
        /* The preloaded form (see the kernel's note). */
        constexpr int kE = HCP * PER;
        uint32_t hv[kE];
        float    wv[kE];
#pragma unroll
        for (int e = 0; e < kE; ++e) {
            hv[e] = bfw(hp + tid + (long)e * kThreads);
            wv[e] = w[tid + (long)e * kThreads];
        }
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int p = 0; p < PER; ++p) { const float v = bfw_f(hv[c * PER + p]); acc += v * v; }
            acc = wave_sum(acc);
            if (lane == 0) s_part[wave][c] = acc;
        }
        __syncthreads();
        if (tid < HCP) {
            float ss = 0.0f;
            for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
            s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
            if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < HCP; ++c) {
            const float sc = s_scale[c];
#pragma unroll
            for (int p = 0; p < PER; ++p) {
                const int e = c * PER + p;
                sN[tpos + (long)e * kThreads] = f2bf(bfw_f(hv[e]) * sc * (wv[e] + wadd));
            }
        }
        __syncthreads();
    } else if constexpr (WR) {
    /* hc_write_read: the previous connection's write, h' = h + inj_prev * y rounded as
     * hc_write_kernel rounds it, staged in sN; the sums of squares come from h' in the plain
     * prologue's per-thread order and N from sN in place, so N is bit-identical to a separate write
     * and read. The publishing block also stores h' to `hw` (the read's `u` scratch), and kernel B,
     * whose blocks partition the stream, reads h' there and writes it to `h`. The gains borrow
     * s_scale, rewritten only after a barrier. */
    if (tid < hc) s_scale[tid] = bf2f(injp[r * iprow + tid]);
    __syncthreads();
    const unsigned short* yp = yv + r * yrow;
    unsigned short* hs = hw + r * HN;
    constexpr int kPreW = 8;
    for (int c = 0; c < hc; ++c) {
        const long  cb = (long)c * n;
        const float gc = s_scale[c];
        float acc = 0.0f;
        long  i = tid;
        for (; i + (long)(kPreW - 1) * kThreads < n; i += (long)kPreW * kThreads) {
            uint32_t hv[kPreW], yw[kPreW];
#pragma unroll
            for (int p = 0; p < kPreW; ++p) {
                hv[p] = bfw(hp + cb + i + (long)p * kThreads);
                yw[p] = bfw(yp + i + (long)p * kThreads);
            }
#pragma unroll
            for (int p = 0; p < kPreW; ++p) {
                const unsigned short hb = f2bf(bfw_f(hv[p]) + gc * bfw_f(yw[p]));
                sN[cb + i + (long)p * kThreads] = hb;
                if (pub) hs[cb + i + (long)p * kThreads] = hb;
                const float v = bf2f(hb);
                acc += v * v;
            }
        }
        for (; i < n; i += kThreads) {
            const unsigned short hb = f2bf(bf2f(hp[cb + i]) + gc * bf2f(yp[i]));
            sN[cb + i] = hb;
            if (pub) hs[cb + i] = hb;
            const float v = bf2f(hb);
            acc += v * v;
        }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][c] = acc;
    }
    __syncthreads();
    if (tid < hc) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
        if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
    }
    __syncthreads();
    /* N in place: transposed per 256-element chunk when `swz` holds, natural order otherwise. */
    for (int c = 0; c < hc; ++c) {
        const long  cb = (long)c * n;
        const float sc = s_scale[c];
        if (swz) {
            for (long base = 0; base < n; base += (long)kThreads * 8) {
                const long q = base + (long)tid * 8;
                uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                if (q < n) {
                    const long ch = cb + (q & ~(kPer - 1));
                    float out[8];
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const long li = ch + lane + (long)t * kWave;
                        out[t] = bf2f(sN[li]) * sc * (w[li] + wadd);
                    }
                    packed = f2bf8(out);
                }
                hc_lds_barrier();
                if (q < n) *(uint4*)(sN + cb + q) = packed;
            }
        } else {
            long i = tid;
            for (; i + (long)(kPreW - 1) * kThreads < n; i += (long)kPreW * kThreads) {
                float wv[kPreW];
#pragma unroll
                for (int p = 0; p < kPreW; ++p) wv[p] = w[cb + i + (long)p * kThreads];
#pragma unroll
                for (int p = 0; p < kPreW; ++p) {
                    const long e = cb + i + (long)p * kThreads;
                    sN[e] = f2bf(bf2f(sN[e]) * sc * (wv[p] + wadd));
                }
            }
            for (; i < n; i += kThreads)
                sN[cb + i] = f2bf(bf2f(sN[cb + i]) * sc * (w[cb + i] + wadd));
        }
    }
    __syncthreads();
    } else {
    constexpr int kPreSs = 8;      // n / kThreads is 10 a stream at this shape, and 12 spills
    for (int c = 0; c < hc; ++c) {
        const long cb = (long)c * n;
        float acc = 0.0f;
        long  i = tid;
        for (; i + (long)(kPreSs - 1) * kThreads < n; i += (long)kPreSs * kThreads) {
            uint32_t hv[kPreSs];
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) hv[p] = bfw(hp + cb + i + (long)p * kThreads);
#pragma unroll
            for (int p = 0; p < kPreSs; ++p) { const float v = bfw_f(hv[p]); acc += v * v; }
        }
        for (; i < n; i += kThreads) { const float v = bf2f(hp[cb + i]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][c] = acc;
    }
    __syncthreads();
    if (tid < hc) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)n + eps);
        /* One workgroup publishes; the others compute the identical value. */
        if (pub && scaleout) scaleout[r * kHcMax + tid] = s_scale[tid];
    }
    __syncthreads();

    /* ---- N into LDS, narrowed to bf16 where the reference narrows it. */
    for (int c = 0; c < hc; ++c) {
        const long  cb = (long)c * n;
        const float sc = s_scale[c];
        if (swz) {
            /* A thread owns one (chunk, lane) group: logical elements `lane + 32t`, one 16-byte
             * store at physical `q`. */
            for (long base = 0; base < n; base += (long)kThreads * 8) {
                const long q = base + (long)tid * 8;
                if (q >= n) break;
                const long ch = cb + (q & ~(kPer - 1));
                float out[8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const long li = ch + lane + (long)t * kWave;
                    out[t] = bfw_f(bfw(hp + li)) * sc * (w[li] + wadd);
                }
                *(uint4*)(sN + cb + q) = f2bf8(out);
            }
        } else {
            constexpr int kPreScale = 8;
            long i = tid;
            for (; i + (long)(kPreScale - 1) * kThreads < n; i += (long)kPreScale * kThreads) {
                float          wv[kPreScale];
                uint32_t       hv[kPreScale];
#pragma unroll
                for (int p = 0; p < kPreScale; ++p) {
                    wv[p] = w[cb + i + (long)p * kThreads];
                    hv[p] = bfw(hp + cb + i + (long)p * kThreads);
                }
#pragma unroll
                for (int p = 0; p < kPreScale; ++p)
                    sN[cb + i + (long)p * kThreads] = f2bf(bfw_f(hv[p]) * sc * (wv[p] + wadd));
            }
            for (; i < n; i += kThreads)
                sN[cb + i] = f2bf(bf2f(hp[cb + i]) * sc * (w[cb + i] + wadd));
        }
    }
    __syncthreads();
    }

    /* ---- this workgroup's columns of W_down, one wave per column. */
    const float inv_hc = 1.0f / (float)hc;
    const long  k0 = (long)bx * ta;
    for (long k = k0 + wave; k < k0 + ta && k < lr; k += kWaves) {
        const unsigned short* wr = down + k * HN;
        float acc = swz ? wave_dot_swz<kDotU, DN2>(sN, wr, HN, lane)
                        : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
        acc = wave_sum(acc);
        if (lane == 0) dout[r * lr + k] = f2bf(siluf_(acc * inv_hc));
    }

    /* ---- the inject gains, on the block that owns no columns and already holds N. */
    if (pub && injw && inj) {
        for (int c = wave; c < hc; c += kWaves) {
            const unsigned short* wr = injw + (long)c * HN;
            float acc = swz ? wave_dot_swz<kDotU, DN2>(sN, wr, HN, lane)
                            : wave_dot_lds<kDotU>(sN, wr, HN, lane, s_stage[wave]);
            acc = wave_sum(acc);
            if (lane == 0) inj[r * irow + c] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

/* Radiance's bf16 form keeps the full waves-per-EU range. */
template <int HCP = 0, int PER = 0, class CH = R4dUnchained, bool DN2 = false>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(1, 16)))
void g4r_hc_read_a_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const unsigned short* __restrict__ down,
                          const unsigned short* __restrict__ injw,
                          unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                          float* __restrict__ scaleout,
                          long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                          float eps, float wadd) {
    if (CH::on) r4d_chain_wait();
    hc_read_a_body<HCP, PER, false, DN2>(h, w, down, injw, dout, inj, scaleout, rows, n, hc, lr, ta,
                             hrow, irow, eps, wadd, g4r_block_y(), blockIdx.x, gridDim.y - 1u);
    if (CH::on) r4d_chain_done();
}

/* Kernel A with the previous connection's hc_write in front (hc_write_read): reads `h`, stores
 * h' to `hstash` [rows, hc * n] for kernel B. */
template <int HCP = 0, int PER = 0, class CH = R4dUnchained, bool DN2 = false>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(1, 16)))
void g4r_hc_read_aw_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                           const unsigned short* __restrict__ down,
                           const unsigned short* __restrict__ injw,
                           unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
                           float* __restrict__ scaleout,
                           long rows, long n, int hc, long lr, long ta, long hrow, long irow,
                           float eps, float wadd, const unsigned short* yv,
                           const unsigned short* __restrict__ injp, unsigned short* hstash, long yrow,
                           long iprow) {
    if (CH::on) r4d_chain_wait();
    hc_read_a_body<HCP, PER, true, DN2>(h, w, down, injw, dout, inj, scaleout, rows, n, hc, lr,
                                   ta, hrow, irow, eps, wadd, g4r_block_y(), blockIdx.x,
                                   gridDim.y - 1u, yv, injp, hstash, yrow, iprow);
    if (CH::on) r4d_chain_done();
}

/* ============================================================== hc_read, kernel B1
 *
 * `u = sigmoid(W_up @ d)`, one wave per row of W_up (the unfused fallback). RG rows share one
 * block and one pass over the weight. Bit-identical to wave_dot_lds: only the loop nest changes
 * (rows move innermost). */
template <int RG>
__device__ __forceinline__ void wave_dot_lds_rows(const float* __restrict__ sv, long sv_ld,
                                                  const unsigned short* __restrict__ wr, long HN,
                                                  int lane, unsigned short* stage,
                                                  float* __restrict__ acc) {
    constexpr long kPer = kWave * 8;
#pragma unroll
    for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
    long j = 0;
    if (((uintptr_t)wr & 15u) == 0u) {
        for (; j + kPer <= HN; j += kPer) {
            *(uint4*)(stage + lane * 8) = *(const uint4*)(wr + j + lane * 8);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int   jj = lane + t * kWave;
                const float wv = bf2f(stage[jj]);
#pragma unroll
                for (int r = 0; r < RG; ++r) acc[r] += sv_at(sv, (long)r * sv_ld + j + jj) * wv;
            }
        }
    }
    for (long i = j + lane; i < HN; i += kWave) {
        const float wv = bf2f(wr[i]);
#pragma unroll
        for (int r = 0; r < RG; ++r) acc[r] += sv_at(sv, (long)r * sv_ld + i) * wv;
    }
}

template <int RG>
__global__ __launch_bounds__(kThreads)
void g4r_hc_up_kernel(const unsigned short* __restrict__ up, const unsigned short* __restrict__ dbuf,
                      unsigned short* __restrict__ ubuf, long rows, long hn, long lr) {
    extern __shared__ __attribute__((aligned(16))) float sd[];   /* [RG * lr] */
    __shared__ unsigned short s_stage[kWaves][kWave * 8];   /* wave_dot_lds, one slot a wave */
    const long r0 = (long)g4r_block_y() * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;

    /* A dead row of the tail group is zero-filled, so its dot is defined; its store is dropped. */
    for (long k = tid; k < (long)RG * lr; k += kThreads) {
        const long r = k / lr;
        sd[k] = (r0 + r < rows) ? bf2f(dbuf[(r0 + r) * lr + (k - r * lr)]) : 0.0f;
    }
    __syncthreads();

    const long j0 = (long)blockIdx.x * kUpRows;
    for (long t = wave; t < kUpRows; t += kWaves) {
        const long j = j0 + t;
        if (j >= hn) break;
        float acc[RG];
        wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float a = wave_sum(acc[r]);
            /* Narrowed as in the reference, where the sigmoid output is bf16 before the multiply. */
            if (lane == 0 && r0 + r < rows) ubuf[(r0 + r) * hn + j] = f2bf(sigmoidf_(a));
        }
    }
}

/* Rotated codes of one 128-channel group, for a consumer whose weight carries a 128-wide Hadamard:
 * quantised exactly as the rotated quant_act_fp8 kernel does (I8: had_quant_act_i8g's codes). */
template <bool I8>
__device__ __forceinline__ void hc_rot_group(float* v, int lane, unsigned char* qg, float* sg) {
    r4d_fwht_wave<kUpTB>(v, lane);
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
    m = r4d_wave_max(m);
    constexpr float kTop = I8 ? 127.0f : 448.0f;
    const float sc = m > 0.0f ? m * (1.0f / kTop) : 1.0f;
    if (lane == 0) *sg = sc;
    const float inv = 1.0f / sc;
    if constexpr (I8) {
        unsigned b = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            b |= ((unsigned)(int)rintf(fminf(fmaxf(v[j] * inv, -127.0f), 127.0f)) & 0xFFu) << (8 * j);
        *(unsigned*)(qg + lane * 4) = b;
        return;
    }
    int pk = 0;
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[0] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[1] * inv, -448.0f), 448.0f), pk, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v[2] * inv, -448.0f), 448.0f),
                                         fminf(fmaxf(v[3] * inv, -448.0f), 448.0f), pk, true);
    *(unsigned*)(qg + lane * 4) = (unsigned)pk;
}

/* The up product on bf16 pairs (G4R_HC_UP2, off by default): `d` is bf16 already and a lane always meets the same LR / 32
 * elements of it, so they stay in registers and the loop over weight rows touches no LDS (wave_dot_lds_rows writes every
 * weight to LDS, reads it back, and reads `d` as f32 for each token row). Lane L sums elements 8 L .. 8 L + 7, then
 * 256 + 2 L and the next: another order than wave_dot_lds's, so other last bits. For lr 320 only. */
constexpr long kUp2Lr = 320;
struct HcUp5 { uint4 a; uint32_t b; };
__device__ __forceinline__ HcUp5 hc_up5(const unsigned short* p, int lane) {
    return { *(const uint4*)(p + lane * 8), *(const uint32_t*)(p + 256 + lane * 2) };
}
__device__ __forceinline__ float hc_up5_dot(const HcUp5& d, const HcUp5& w) {
    float s = hc_dot2(d.a.x, w.a.x, 0.0f);
    s = hc_dot2(d.a.y, w.a.y, s); s = hc_dot2(d.a.z, w.a.z, s); s = hc_dot2(d.a.w, w.a.w, s);
    return hc_dot2(d.b, w.b, s);
}

/* The fused form's wait: its B blocks hold here until every A block has published `d` and the
 * scales. Tickets, A blocks done, B blocks past the wait (Radiance keeps its form G's tile counters
 * behind these; the block is sized the same). */
constexpr unsigned kHcGTilesMax = 192;   /* tiles x row groups */
constexpr unsigned kHcSyncCtr = 3 + kHcGTilesMax;

__device__ __forceinline__ void hc_role_wait(unsigned int* __restrict__ sync, unsigned na,
                                             unsigned nb_all) {
    if (threadIdx.x == 0) {
        const unsigned long t0 = wall_clock64();
        /* Relaxed while polling, acquired once after: an acquire load also invalidates the
         * vector caches, and a poll of them would keep emptying them under the A blocks. */
        while (__hip_atomic_load(&sync[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < na) {
            __builtin_amdgcn_s_sleep(1);
            /* 0.5 s at the 100 MHz wall clock. A blocks that never finish are a counter fault:
             * trap rather than read a stale `d`. */
            if (wall_clock64() - t0 > 50000000ull) __builtin_trap();
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (__hip_atomic_fetch_add(&sync[2], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u
            == nb_all) {
            __hip_atomic_store(&sync[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[1], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&sync[2], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    /* Every wave, not only thread 0's: a workgroup's waves can sit on both CUs of a WGP, each
     * with its own vector cache, and `d` must be read past it. Invalidate the scalar data cache
     * as well (a wave-uniform `scalein` load may be an s_load). */
    r4d_chain_acquire(true);
}

/* ============================================================== hc_read, kernels B and B2 as one
 *
 * This workgroup owns 64 / hc channels in all hc sub-streams (the same 64 rows of W_up, as hc runs
 * of 64 / hc rows), so `u` stays in LDS. An arrival counter replaces the whole 128-channel scale
 * group: the last workgroup covering a group of a row group quantises it from the bf16 `x` the
 * others wrote. Bit-identical to the pair: the same per-row dots and narrowing as hc_up, the mean
 * over c ascending as in hc_mix, and codes from the same bf16 values and amax.
 *
 * WAIT is the fused form's: `d` and kernel A's scales are read only after hc_role_wait. */
/* UP2, when not 0, is the pair form with that many weight rows' loads in flight a wave. */
template <int RG, bool I8 = false, bool WAIT = false, int UP2 = 0>
__device__ __forceinline__ void hc_up_mix_body(const unsigned short* __restrict__ up,
                      const unsigned short* __restrict__ dbuf,
                      const unsigned short* __restrict__ h, const float* __restrict__ w,
                      const float* __restrict__ scalein,
                      unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                      float* __restrict__ qs, unsigned char* __restrict__ rq,
                      float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                      long rows, long n, int hc, long lr, long hrow, long xrow,
                      long qrow, long srow, long rqrow, long rsrow, float wadd, unsigned bx, unsigned by,
                      unsigned int* __restrict__ sync = nullptr, unsigned na = 0, unsigned nb_all = 0,
                      unsigned short* __restrict__ hout = nullptr, long horow = 0) {
    constexpr int kBR = kUpRows;                    /* rows of W_up this workgroup owns */
    extern __shared__ __attribute__((aligned(16))) float sd[];   /* [RG * lr] */
    static_assert(UP2 == 0 || UP2 == 8 || (!WAIT && (UP2 == 1 || UP2 == 2 || UP2 == 4)), "UP2: rows in flight; all 8 under WAIT");
    __shared__ unsigned short s_u[RG * kBR];
    const long r0 = (long)by * RG;
    if (r0 >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int  ipb = kBR / hc;                      /* channels this workgroup owns */
    const long i0  = (long)bx * ipb;

    /* Every load this kernel makes before its first barrier, issued together: `d` first, then,
     * when one mix item a thread covers the block's (always at hc 4), the hc values N of its
     * channel from `h`, the norm gain and kernel A's scales. Only the issue order moves. */
    constexpr int kDStage = 2;
    const bool dpre = UP2 == 0 && lr <= (long)kDStage * kThreads;
    HcUp5 d5[RG];
    auto load_d5 = [&]() __attribute__((always_inline)) {
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            if (r0 + r < rows) d5[r] = hc_up5(dbuf + (r0 + r) * lr, lane);
            else               d5[r] = { make_uint4(0u, 0u, 0u, 0u), 0u };
        }
    };
    /* In the merged grid the wave's eight weight rows load before the wait, `d` after it. */
    HcUp5 w8[WAIT && UP2 != 0 ? 8 : 1];
    if constexpr (WAIT && UP2 != 0) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int t = wave + u * kWaves;
            w8[u] = hc_up5(up + ((long)(t / ipb) * n + i0 + t % ipb) * lr, lane);
        }
    } else if constexpr (UP2 != 0) load_d5();
    unsigned short dv[RG][kDStage];
    if (dpre && !WAIT) {
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
#pragma unroll
            for (int s = 0; s < kDStage; ++s) {
                const long k = tid + (long)s * kThreads;
                dv[r][s] = (live && k < lr) ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
            }
        }
    }
    const bool one = RG * ipb <= kThreads;
    float Npre[kHcMax];
    if constexpr (WAIT) {
        /* The fused form: `h` and the gain here, kernel A's half after it. */
        float hv[kHcMax], wv[kHcMax];
        const int  rl = one && tid < RG * ipb ? tid / ipb : 0, ii = tid - rl * ipb;
        const long r  = r0 + rl < rows ? r0 + rl : rows - 1;
        if (one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                const long j = (long)c * n + i0 + ii;
                if (!hout) hv[c] = bf2f(h[r * hrow + j]);
                wv[c] = w[j];
            }
        }
        hc_role_wait(sync, na, nb_all);
        if constexpr (UP2 != 0) load_d5();
        /* hc_write_read: `h` is the stash, written by kernel A, so it is read past the wait. */
        if (hout && one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                const long j = (long)c * n + i0 + ii;
                const unsigned short hb = h[r * hrow + j];
                if (r0 + rl < rows) hout[r * horow + j] = hb;
                hv[c] = bf2f(hb);
            }
        }
        if (dpre) {
#pragma unroll
            for (int rr = 0; rr < RG; ++rr) {
                const bool live = r0 + rr < rows;
#pragma unroll
                for (int s2 = 0; s2 < kDStage; ++s2) {
                    const long k = tid + (long)s2 * kThreads;
                    dv[rr][s2] = (live && k < lr) ? dbuf[(r0 + rr) * lr + k] : (unsigned short)0;
                }
            }
        }
        if (one && tid < RG * ipb) {
#pragma unroll
            for (int c = 0; c < kHcMax; ++c) {
                if (c >= hc) break;
                Npre[c] = nbf(hv[c] * scalein[r * kHcMax + c] * (wv[c] + wadd));
            }
        }
    } else if (one && tid < RG * ipb) {
        const int  rl = tid / ipb, ii = tid - rl * ipb;
        const long r  = r0 + rl < rows ? r0 + rl : rows - 1;
        const long i  = i0 + ii;
#pragma unroll
        for (int c = 0; c < kHcMax; ++c) {
            if (c >= hc) break;
            const long j = (long)c * n + i;
            const unsigned short hb = h[r * hrow + j];
            /* hc_write_read: `h` is kernel A's h', and this block is the one reading this element. */
            if (hout && r0 + rl < rows) hout[r * horow + j] = hb;
            Npre[c] = nbf(bf2f(hb) * scalein[r * kHcMax + c] * (w[j] + wadd));
        }
    }

    /* `d` as floats. */
    if constexpr (UP2 != 0) {
    } else if (dpre) {
#pragma unroll
        for (int r = 0; r < RG; ++r)
#pragma unroll
            for (int s = 0; s < kDStage; ++s) {
                const long k = tid + (long)s * kThreads;
                if (k >= lr) continue;
                sd[(long)r * lr + k] = bf2f(dv[r][s]);
            }
    } else {
        /* Row by row rather than `k / lr`, a 64-bit division per element. */
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const bool live = r0 + r < rows;
            for (long k = tid; k < lr; k += kThreads) {
                const unsigned short v = live ? dbuf[(r0 + r) * lr + k] : (unsigned short)0;
                sd[(long)r * lr + k] = bf2f(v);
            }
        }
    }
    if constexpr (UP2 == 0) __syncthreads();

    /* Row t of this workgroup's slice of W_up is sub-stream t / ipb of channel i0 + t % ipb. */
    if constexpr (UP2 != 0) {
        for (int t0 = wave; t0 < kUpRows; t0 += kWaves * UP2) {
            HcUp5 w5[UP2];
#pragma unroll
            for (int u = 0; u < UP2; ++u) {
                const int t = t0 + u * kWaves;
                if constexpr (WAIT) w5[u] = w8[u];
                else w5[u] = hc_up5(up + ((long)(t / ipb) * n + i0 + t % ipb) * lr, lane);
            }
#pragma unroll
            for (int u = 0; u < UP2; ++u) {
#pragma unroll
                for (int r = 0; r < RG; ++r) {
                    const float a = wave_sum(hc_up5_dot(d5[r], w5[u]));
                    if (lane == 0) s_u[r * kBR + t0 + u * kWaves] = f2bf(sigmoidf_(a));
                }
            }
        }
    } else {
        __shared__ unsigned short s_stage[kWaves][kWave * 8];   /* wave_dot_lds, one slot a wave */
        for (int t = wave; t < kUpRows; t += kWaves) {
            const long j = (long)(t / ipb) * n + i0 + t % ipb;
            float acc[RG];
            wave_dot_lds_rows<RG>(sd, lr, up + j * lr, lr, lane, s_stage[wave], acc);
#pragma unroll
            for (int r = 0; r < RG; ++r) {
                const float a = wave_sum(acc[r]);
                if (lane == 0) s_u[r * kBR + t] = f2bf(sigmoidf_(a));
            }
        }
    }
    __syncthreads();

    const float inv_hc = 1.0f / (float)hc;
    if (one) {
        if (tid < RG * ipb) {
            const int  rl = tid / ipb, ii = tid - rl * ipb;
            const long r  = r0 + rl;
            if (r < rows) {
                float acc = 0.0f;
#pragma unroll
                for (int c = 0; c < kHcMax; ++c) {
                    if (c >= hc) break;
                    acc += bf2f(s_u[rl * kBR + c * ipb + ii]) * Npre[c];
                }
                acc *= inv_hc;
                x[r * xrow + i0 + ii] = f2bf(acc);
            }
        }
    } else
    for (int idx = tid; idx < RG * ipb; idx += kThreads) {
        const int  rl = idx / ipb, ii = idx - rl * ipb;
        const long r  = r0 + rl;
        if (r >= rows) continue;
        const long i = i0 + ii;
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const long j = (long)c * n + i;
            const unsigned short hb = h[r * hrow + j];
            if (hout) hout[r * horow + j] = hb;
            const float Nv = nbf(bf2f(hb) * scalein[r * kHcMax + c]
                                 * (w[j] + wadd));
            acc += bf2f(s_u[rl * kBR + c * ipb + ii]) * Nv;
        }
        acc *= inv_hc;
        x[r * xrow + i] = f2bf(acc);
    }
    if ((!q && !rq) || !ctr) return;

    /* The group's last workgroup quantises it: kUpTB / ipb of them cover one group of a row group. */
    const int nb = kUpTB / ipb;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int s_arrived;
    const unsigned slot = by * (unsigned)(n / kUpTB) + (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (s_arrived + 1u != (unsigned)nb) return;
    if (tid == 0)
        __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();

    /* One wave per row (RG <= wave count); a lane takes four of the group's 128 channels, one
     * packed dword of codes. */
    if (wave >= RG) return;
    const long r = r0 + wave;
    if (r >= rows) return;
    const long base = (i0 / kUpTB) * kUpTB;
    const unsigned short* const xr = x + r * xrow + base;
    static_assert(kUpTB == 4 * kWave, "a lane holds four channels of the group");
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = bf2f(xr[lane * 4 + j]);
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = r4d_wave_max(m);
    const float sc  = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    const float inv = 1.0f / sc;
    if (q) {
        if (lane == 0) qs[r * srow + base / kUpTB] = sc;
        const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
        *(unsigned*)(q + r * qrow + base + lane * 4) = (unsigned)pk;
    }
    if (rq) hc_rot_group<I8>(v, lane, rq + r * rqrow + base, rqs + r * rsrow + base / kUpTB);
}

template <int RG, bool I8 = false, class CH = R4dUnchained, int UP2 = 0>
__global__ __launch_bounds__(kThreads)
void g4r_hc_up_mix_kernel(const unsigned short* __restrict__ up,
                          const unsigned short* __restrict__ dbuf,
                          const unsigned short* __restrict__ h, const float* __restrict__ w,
                          const float* __restrict__ scalein,
                          unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                          float* __restrict__ qs, unsigned char* __restrict__ rq,
                          float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                          long rows, long n, int hc, long lr, long hrow, long xrow,
                          long qrow, long srow, long rqrow, long rsrow, float wadd,
                          unsigned short* __restrict__ hout, long horow) {
    if (CH::on) r4d_chain_wait();
    hc_up_mix_body<RG, I8, false, UP2>(up, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n,
                           hc, lr, hrow, xrow, qrow, srow, rqrow, rsrow, wadd, blockIdx.x,
                           g4r_block_y(), nullptr, 0u, 0u, hout, horow);
    if (CH::on) r4d_chain_done();
}

/* ============================================================== hc_read, A and B in one grid (G4R_HC_ONE)
 *
 * The pair forms of both kernels as one launch, Radiance's fused grid for the roles: a block's ticket says which body it
 * runs, tickets below `na` kernel A's, so every block a B block waits for has started already. A B block has loaded its
 * weight rows by then. The bytes are the two launches' (tests/hc_bench.cpp). hc 4, n 2560, lr 320. */
template <int RG, bool I8, class CH, bool WR>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(1, 16)))
void g4r_hc_one_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                       const unsigned short* __restrict__ down, const unsigned short* __restrict__ injw,
                       unsigned short* __restrict__ dbuf, unsigned short* __restrict__ inj, float* __restrict__ scale,
                       long ta, long irow, float eps, const unsigned short* __restrict__ up,
                       unsigned short* __restrict__ x, unsigned char* __restrict__ q, float* __restrict__ qs,
                       unsigned char* __restrict__ rq, float* __restrict__ rqs, unsigned int* __restrict__ ctr,
                       long rows, long n, int hc, long lr, long hrow, long xrow, long qrow, long srow, long rqrow,
                       long rsrow, float wadd, unsigned int* __restrict__ sync, unsigned na, unsigned gxa, unsigned gxb,
                       unsigned nb_all, const unsigned short* yv, const unsigned short* injp, unsigned short* hstash,
                       long iprow) {
    if (CH::on) r4d_chain_wait();
    __shared__ unsigned s_ticket;
    if (threadIdx.x == 0)
        s_ticket = __hip_atomic_fetch_add(&sync[0], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const unsigned tk = s_ticket;
    if (tk < na) {
        hc_read_a_body<4, 10, WR, true>(h, w, down, injw, dbuf, inj, scale, rows, n, hc, lr, ta, hrow, irow, eps, wadd,
                                        tk % gxa, tk / gxa, gxa - 1u, yv, injp, hstash, xrow, iprow);
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) __hip_atomic_fetch_add(&sync[1], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
        const unsigned b = tk - na;
        hc_up_mix_body<RG, I8, true, 8>(up, dbuf, WR ? hstash : h, w, scale, x, q, qs, rq, rqs, ctr, rows, n, hc, lr,
                                        WR ? (long)hc * n : hrow, xrow, qrow, srow, rqrow, rsrow, wadd, b % gxb, b / gxb,
                                        sync, na, nb_all, WR ? (unsigned short*)h : nullptr, hrow);
    }
    if (CH::on) r4d_chain_done();
}

/* ============================================================== hc_read, kernel B2 (fallback)
 *
 * `x = mean_c( u[c] * N[c] )` for this workgroup's 128 channels, plus their fp8 codes: 128 is one
 * scale group, so the amax needs no second pass. */
template <bool I8 = false>
__global__ __launch_bounds__(kThreads)
void g4r_hc_mix_kernel(const unsigned short* __restrict__ h, const float* __restrict__ w,
                       const unsigned short* __restrict__ ubuf, const float* __restrict__ scalein,
                       unsigned short* __restrict__ x, unsigned char* __restrict__ q,
                       float* __restrict__ qs, unsigned char* __restrict__ rq,
                       float* __restrict__ rqs,
                       long rows, long n, int hc, long hrow, long xrow,
                       long qrow, long srow, long rqrow, long rsrow, float wadd) {
    __shared__ float s_x[kUpTB];
    __shared__ float s_amax[kWaves];

    const long r = blockIdx.x;
    if (r >= rows) return;
    const int  tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const long i0  = (long)g4r_block_y() * kUpTB;
    const long hn  = (long)hc * n;

    const float inv_hc = 1.0f / (float)hc;
    if (tid < kUpTB) {
        const long i = i0 + tid;
        float acc = 0.0f;
        if (i < n) {
            for (int c = 0; c < hc; ++c) {
                const long j = (long)c * n + i;
                const float Nv = nbf(bf2f(h[r * hrow + j]) * scalein[r * kHcMax + c]
                                     * (w[j] + wadd));
                acc += bf2f(ubuf[r * hn + j]) * Nv;
            }
            acc *= inv_hc;
            x[r * xrow + i] = f2bf(acc);
        }
        s_x[tid] = acc;
    }
    if (!q && !rq) return;
    __syncthreads();
    if (q) {

        /* Quantise what was written: `s_x` is narrowed to bf16 first, as the reference reads it back. */
        float m = 0.0f;
        for (int t = tid; t < kUpTB; t += kThreads) m = fmaxf(m, fabsf(nbf(s_x[t])));
        m = r4d_wave_max(m);
        if (lane == 0) s_amax[wave] = m;
        __syncthreads();
        float amax = 0.0f;
        for (int k = 0; k < kWaves; ++k) amax = fmaxf(amax, s_amax[k]);
        const float sc  = amax > 0.0f ? amax * (1.0f / q8_top<I8>()) : 1.0f;
        const float inv = 1.0f / sc;
        if (tid == 0) qs[r * srow + g4r_block_y()] = sc;
        if (tid < kUpTB / 4) {
            const long c0 = i0 + (long)tid * 4;
            float v[4];
            for (int j = 0; j < 4; ++j) v[j] = (c0 + j) < n ? nbf(s_x[tid * 4 + j]) : 0.0f;
            const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
            if (c0 < n) *(unsigned*)(q + r * qrow + c0) = (unsigned)pk;
        }
    }
    /* The rotated codes from the same narrowed values; the launch requires whole groups. */
    if (rq && wave == 0) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = nbf(s_x[lane * 4 + j]);
        hc_rot_group<I8>(v, lane, rq + r * rqrow + i0, rqs + r * rsrow + g4r_block_y());
    }
}

/* ============================================================== launches */

/* Row group size: the row count, up to eight, bounded by LDS (RG rows of `d` beside 4 KiB of
 * staging). */
static inline long hc_up_rg(long long rows, long long lr) {
    constexpr long kLdsCap = 60 * 1024;          /* leave the 4 KiB of staging slots room */
    long rg = rows < 8 ? (rows > 1 ? (long)rows : 1) : 8;
    while (rg > 1 && (long long)rg * lr * (long long)sizeof(float) > kLdsCap) --rg;
    return rg;
}

static inline int hc_up_launch(const unsigned short* up, const unsigned short* dbuf,
                               unsigned short* ubuf, long long rows, long long HN, long long lr,
                               RadStream stream) {
    int emit_rc = RAD_OK;
    const long rg = hc_up_rg(rows, lr);
    const dim3 grid((unsigned)((HN + kUpRows - 1) / kUpRows),
                    (unsigned)((rows + rg - 1) / rg));
    const unsigned lds = (unsigned)(rg * lr * sizeof(float));
#define HC_UP1_CASE(RG_)                                                                         \
    emit_rc = R4D_EMIT(stream, (g4r_hc_up_kernel<RG_>), grid, dim3(kThreads), lds, up,          \
                       dbuf, ubuf, (long)rows, (long)HN, (long)lr)
    switch (rg) {
        case 8:  HC_UP1_CASE(8); break;
        case 7:  HC_UP1_CASE(7); break;
        case 6:  HC_UP1_CASE(6); break;
        case 5:  HC_UP1_CASE(5); break;
        case 4:  HC_UP1_CASE(4); break;
        case 3:  HC_UP1_CASE(3); break;
        case 2:  HC_UP1_CASE(2); break;
        default: HC_UP1_CASE(1); break;
    }
#undef HC_UP1_CASE
    return emit_rc;
}

/* g4r_hc_up_mix_kernel's launch: hc_up's row group; counter slots are (rows / rg) row groups of
 * n / kUpTB scale groups. */
static int g_up2 = [] {
    const char* e = g4r_getenv("G4R_HC_UP2");
    const int v = e && *e ? std::atoi(e) : 0;
    return v == 1 || v == 2 || v == 4 || v == 8 ? v : 0;
}();
static int g_dn2 = [] { const char* e = g4r_getenv("G4R_HC_DN2"); return e && *e ? std::atoi(e) : 0; }();
static int g_one = [] { const char* e = g4r_getenv("G4R_HC_ONE"); return e && *e ? std::atoi(e) : 0; }();
static inline int hc_up_mix_launch(const unsigned short* up, bool i8,
                                   const unsigned short* dbuf,
                                   const unsigned short* h, const float* w, const float* scale,
                                   unsigned short* x, unsigned char* q, float* qs,
                                   unsigned char* rq, float* rqs,
                                   unsigned int* ctr, long long rows, long long n, int hc,
                                   long long lr, long long hrow, long long xrow, long long qrow,
                                   long long srow, long long rqrow, long long rsrow, float wadd,
                                   RadStream stream, unsigned short* hout,
                                   long long horow, bool chain) {
    int emit_rc = RAD_OK;
    const long rg = hc_up_rg(rows, lr);
    const dim3 grid((unsigned)(n / (kUpRows / hc)), (unsigned)((rows + rg - 1) / rg));
    const int up2 = lr == kUp2Lr && (((uintptr_t)up | (uintptr_t)dbuf) & 15u) == 0u ? g_up2 : 0;
    const unsigned lds = up2 ? 0u : (unsigned)(rg * lr * sizeof(float));
#define HC_UPMIX_E(RG_, I8_, CH_, UP_)                                                                \
    emit_rc = R4D_EMIT(stream, (g4r_hc_up_mix_kernel<RG_, I8_, CH_, UP_>), grid,                      \
                       dim3(kThreads), lds, up, dbuf, h, w, scale, x, q, qs, rq, rqs, ctr,       \
                       (long)rows, (long)n, hc, (long)lr, (long)hrow, (long)xrow, (long)qrow,    \
                       (long)srow, (long)rqrow, (long)rsrow, wadd, hout, (long)horow)
#define HC_UPMIX_U(RG_, I8_, CH_)                                                                \
    do {                                                                                         \
        if (up2 == 8)      HC_UPMIX_E(RG_, I8_, CH_, 8);                                         \
        else if (up2 == 4) HC_UPMIX_E(RG_, I8_, CH_, 4);                                         \
        else if (up2 == 2) HC_UPMIX_E(RG_, I8_, CH_, 2);                                         \
        else if (up2 == 1) HC_UPMIX_E(RG_, I8_, CH_, 1);                                         \
        else               HC_UPMIX_E(RG_, I8_, CH_, 0);                                         \
    } while (0)
#define HC_UPMIX_K(RG_, I8_)                                                                     \
    do {                                                                                         \
        if (chain) HC_UPMIX_U(RG_, I8_, r4dchain);                                               \
        else       HC_UPMIX_U(RG_, I8_, R4dUnchained);                                           \
    } while (0)
#define HC_UPMIX_CASE(RG_)                                                                       \
    do { if (i8) HC_UPMIX_K(RG_, true); else HC_UPMIX_K(RG_, false); } while (0)
    switch (rg) {
        case 8:  HC_UPMIX_CASE(8); break;
        case 7:  HC_UPMIX_CASE(7); break;
        case 6:  HC_UPMIX_CASE(6); break;
        case 5:  HC_UPMIX_CASE(5); break;
        case 4:  HC_UPMIX_CASE(4); break;
        case 3:  HC_UPMIX_CASE(3); break;
        case 2:  HC_UPMIX_CASE(2); break;
        default: HC_UPMIX_CASE(1); break;
    }
#undef HC_UPMIX_CASE
#undef HC_UPMIX_K
#undef HC_UPMIX_U
#undef HC_UPMIX_E
    return emit_rc;
}

/* The mix finisher's arrival counters (and the fused grid's tickets behind them), one block per
 * stream: a self-resetting counter is sound only while two launches of its kernel cannot overlap,
 * which one stream guarantees. Allocation failure is not an error; the caller runs the unfused
 * pair. */
constexpr unsigned kMaxMixCtr = 2048;

unsigned int* hc_mix_ctr(RadStream s) {
    static std::mutex m[16];
    constexpr int kSlots = 64;
    struct Slot { std::atomic<RadStream> key{nullptr}; std::atomic<unsigned int*> ctr{nullptr}; };
    static Slot slot[16][kSlots];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return nullptr;
    for (int i = 0; i < kSlots; ++i) {
        unsigned int* const p = slot[dev][i].ctr.load(std::memory_order_acquire);
        if (p && slot[dev][i].key.load(std::memory_order_relaxed) == s) return p;
    }
    std::lock_guard<std::mutex> lk(m[dev]);
    for (int i = 0; i < kSlots; ++i) {
        unsigned int* const p = slot[dev][i].ctr.load(std::memory_order_relaxed);
        if (p && slot[dev][i].key.load(std::memory_order_relaxed) == s) return p;
    }
    int fi = -1;
    for (int i = 0; i < kSlots; ++i)
        if (slot[dev][i].ctr.load(std::memory_order_relaxed) == nullptr) { fi = i; break; }
    if (fi < 0) return nullptr;
    void* p = nullptr;
    if (hipMalloc(&p, (size_t)(kMaxMixCtr + kHcSyncCtr) * sizeof(unsigned int)) != hipSuccess)
        return nullptr;
    /* Zero before any launch reads it, and wait: under HIP's own runtime hipMemset runs on the
     * null stream, which a non-blocking stream does not wait for. */
    if (hipMemset(p, 0, (size_t)(kMaxMixCtr + kHcSyncCtr) * sizeof(unsigned int)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }
    slot[dev][fi].key.store(s, std::memory_order_relaxed);
    slot[dev][fi].ctr.store((unsigned int*)p, std::memory_order_release);
    return (unsigned int*)p;
}

enum { HCR_H = 0, HCR_W, HCR_DOWN, HCR_UP, HCR_INJW, HCR_X, HCR_INJ, HCR_Q, HCR_S, HCR_RQ, HCR_RS };
enum { HCR_INJP = HCR_RS + 1 };

/* LDS for kernel A's bf16 N beside its static planes. */
static const long kHcLdsMaxHN = (65536 - kHcReadAStaticLds) / (long)sizeof(unsigned short);
/* The band these rows declare (g4r_plugin.cpp): Radiance's per-row decode kernels serve it, 1..8 rows in Radiance.
 * G4R_HC_ROWS (g4r_rows.h, default 8, at most the build's G4R_HC_MAXM) widens it to 16 for steps of several
 * sequences: rows 9..16 run the same per-row kernel A and the up-mix in a second row group of up to 8 rows
 * (hc_up_rg), so each row keeps the sums it has at 8 rows or fewer (tests/hc_bench.cpp checks every row against a
 * launch of that row alone). Above the cap Radiance's own rows serve, which switch to their tiled forms at 9 rows. */
static const long long kG4rHcMaxRows = g4r_hc_rows_cap();

/* The switch, read once; g4r_hc_set_level overrides it (tests). */
static int g_level = [] {
    const char* e = g4r_getenv("G4R_HC");
    const int v = e && *e ? std::atoi(e) : 0;
    if (v == 4 || v == 5) return v;        /* HCG, HCG0: Radiance 2.13.0's form G, with and without the write folded */
    return v < 0 ? 0 : v > 2 ? 2 : v;      /* 3, HC2, is gone: it reads as 2 */
}();

static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow, long long hc_min = 2) {
    *n  = r4d_geti_or(a, "n", 0);
    *hc = r4d_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < hc_min || *hc > kHcMax) return R4D_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = r4d_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return R4D_NO(RAD_E_STRIDE);
    return RAD_OK;
}

/* Radiance's hc_read_impl at the rows it sends to the per-row kernels for bf16 (1..8), with the
 * g4r forms. `injp`: hc_write_read's previous gains, with `x` holding the previous block's output
 * on entry; null for a plain read. */
static int hc_read_impl(const RadArgs* a, RadStream s, const RadTensor* injp) {
    int emit_rc = RAD_OK;
    const int  level = g_level < 1 ? 1 : g_level;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const RadTensor* h    = r4d_opt(a, HCR_H);
    const RadTensor* w    = r4d_opt(a, HCR_W);
    const RadTensor* down = r4d_opt(a, HCR_DOWN);
    const RadTensor* up   = r4d_opt(a, HCR_UP);
    const RadTensor* injw = r4d_opt(a, HCR_INJW);
    const RadTensor* x    = r4d_opt(a, HCR_X);
    const RadTensor* inj  = r4d_opt(a, HCR_INJ);
    const RadTensor* q    = r4d_opt(a, HCR_Q);
    const RadTensor* qs   = r4d_opt(a, HCR_S);
    const RadTensor* rq   = r4d_opt(a, HCR_RQ);
    const RadTensor* rqs  = r4d_opt(a, HCR_RS);
    if (!h || !w || !down || !up || !x) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(w, RAD_F32);
    R4D_DT(down, RAD_BF16); R4D_DT(up, RAD_BF16);
    R4D_DT(x, RAD_BF16);
    if ((injw != nullptr) != (inj != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (injw) { R4D_DT(injw, RAD_BF16); R4D_DT(inj, RAD_BF16); }
    if ((q != nullptr) != (qs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (q && q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (q) R4D_DT(qs, RAD_F32);
    if ((rq != nullptr) != (rqs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (rq && rq->dtype != RAD_F8E4M3 && rq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    /* Radiance 2.10.0 asks for the rotated codes alone (no q) where the connection feeds only them. */
    const bool i8 = q ? (q->dtype == RAD_I8) : (rq && rq->dtype == RAD_I8);
    const bool any_q = q != nullptr || rq != nullptr;
    if (rq) {
        if (q && rq->dtype != q->dtype) return R4D_NO(RAD_E_DTYPE);
        R4D_DT(rqs, RAD_F32);
    }

    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    if (rows > kG4rHcMaxRows) return R4D_NO(RAD_E_SHAPE);   /* the tiled forms are Radiance's */
    const long long HN = n * hc;
    if (HN > kHcLdsMaxHN) return R4D_NO(RAD_E_SHAPE);
    if (n % kUpTB) return R4D_NO(RAD_E_SHAPE);

    const long long lr = r4d_geti_or(a, "lowrank", 0);
    if (lr <= 0) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(down) < lr * HN || r4d_numel(up) < HN * lr) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(w) < HN) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(w) || !r4d_contig(down) || !r4d_contig(up)) return R4D_NO(RAD_E_STRIDE);
    if (injw && (!r4d_contig(injw) || r4d_numel(injw) < hc * HN)) return R4D_NO(RAD_E_STRIDE);

    long long xrows = 0, irows = 0;
    const long long xrow = r4d_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return R4D_NO(RAD_E_STRIDE);
    long long irow = hc;
    if (inj) {
        irow = r4d_rows_pitch(inj, hc, &irows);
        if (irow < 0 || irows < rows) return R4D_NO(RAD_E_STRIDE);
    }

    long long qrow = 0, srow = 0;
    if (q) {
        const long long group = r4d_geti_or(a, "group", 0);
        if (group != kFp8Grp) return R4D_NO(RAD_E_SHAPE);
        long long qrows = 0, srows = 0;
        qrow = r4d_rows_pitch(q, n, &qrows);
        srow = r4d_rows_pitch(qs, n / kFp8Grp, &srows);
        if (qrow < 0 || srow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
    }
    long long rqrow = 0, rsrow = 0;
    if (rq) {
        if (r4d_geti_or(a, "group", 0) != kFp8Grp) return R4D_NO(RAD_E_SHAPE);
        long long qrows = 0, srows = 0;
        rqrow = r4d_rows_pitch(rq, n, &qrows);
        rsrow = r4d_rows_pitch(rqs, n / kFp8Grp, &srows);
        if (rqrow < 0 || rsrow < 0 || qrows < rows || srows < rows) return R4D_NO(RAD_E_STRIDE);
        if ((((uintptr_t)rq->data | (uintptr_t)rqrow) & 3u) != 0u) return R4D_NO(RAD_E_STRIDE);
    }

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);

    /* `d`, the scales and `u` at Radiance's offsets for the band's M (g4r_hc_read_scratch). */
    const long long Mband = r4d_geti_or(a, "M", 0);
    if (Mband <= 0) return R4D_NO(RAD_E_SHAPE);
    if (rows > Mband) return R4D_NO(RAD_E_SHAPE);
    const long long ubytes = Mband * HN * 2;
    const long long fixed  = Mband * (lr * 2 + (long long)kHcMax * 4) + ubytes;
    if (!a->scratch || a->scratch_bytes < fixed) return R4D_NO(RAD_E_SCRATCH);
    unsigned short* dbuf  = (unsigned short*)a->scratch;
    float*          scale = (float*)((unsigned char*)a->scratch + Mband * lr * 2);
    unsigned short* ubuf  = (unsigned short*)((unsigned char*)a->scratch
                                              + Mband * (lr * 2 + kHcMax * 4));
    const bool ch_dec = chain;            /* rows <= kG4rHcMaxRows */
    const unsigned short* const upd = (const unsigned short*)up->data;

    /* hc_write_read: the write rides kernel A (g4r_hc_read_aw_kernel) when kernel B is the fused
     * up-mix, which writes h' back; otherwise g4r_hc_write_kernel runs in front. */
    bool aw = false;
    long long iprow = 0;
    if (injp) {
        R4D_DT(injp, RAD_BF16);
        long long iprows = 0;
        iprow = r4d_rows_pitch(injp, hc, &iprows);
        if (iprow < 0 || iprows < rows) return R4D_NO(RAD_E_STRIDE);
        const long long ipb_ = (kUpRows % hc) == 0 ? kUpRows / hc : 0;
        const long long rg_  = hc_up_rg(rows, lr);
        aw = inj && inj->data != injp->data && x->data != h->data
             && ipb_ > 0 && (kUpTB % ipb_) == 0 && (n % ipb_) == 0
             && ((rows + rg_ - 1) / rg_) * (n / kUpTB) <= (long long)kMaxMixCtr
             && (!any_q || hc_mix_ctr(s) != nullptr) && ubytes >= rows * HN * 2;
        if (!aw) {
            const unsigned wb = (unsigned)((n + kThreads - 1) / kThreads);
#define G4R_HCW_F(CH_)                                                                           \
            R4D_EMIT(s, g4r_hc_write_kernel<CH_>, dim3((unsigned)rows, wb), dim3(kThreads), 0,   \
                     (const unsigned short*)x->data, (const unsigned short*)injp->data,          \
                     (unsigned short*)h->data, (long)rows, (long)n, (int)hc, (long)xrow,         \
                     (long)iprow, (long)hrow)
            emit_rc = ch_dec ? G4R_HCW_F(r4dchain) : G4R_HCW_F(R4dUnchained);
#undef G4R_HCW_F
            if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
        }
    }

    long long ta = kDownTAMax;
    /* Target two workgroups per WGP, i.e. one per CU (Radiance's ladder, unchanged). */
    while (ta > 4 && ((lr + ta - 1) / ta) * rows < 2 * want_wg()) ta >>= 1;
    if (rows >= 4 && lr <= 256 && ta == 16) ta = 24;

    /* HC1: kernel A preloaded at hc 4, n 2560. */
    const bool pre = level >= 2 && hc == 4 && n == 10LL * kThreads;
    const bool dn2 = pre && g_dn2 != 0;

    if (g_one && pre && lr == kUp2Lr && rows <= 8 && (!injp || aw)
        && (((uintptr_t)up->data | (uintptr_t)dbuf | (uintptr_t)down->data | (uintptr_t)h->data | (uintptr_t)(hrow * 2)) & 15u) == 0u) {
        if (unsigned int* const mc = hc_mix_ctr(s)) {
            const unsigned gxa = (unsigned)((lr + ta - 1) / ta) + 1u, na = gxa * (unsigned)rows;
            const unsigned gxb = (unsigned)(n / (kUpRows / 4));       /* one row group: rows <= 8 */
#define HC_ONE_E(RG_, I8_, CH_, WR_)                                                                                      \
    emit_rc = R4D_EMIT(s, (g4r_hc_one_kernel<RG_, I8_, CH_, WR_>), dim3(na + gxb), dim3(kThreads),                        \
        (unsigned)(HN * sizeof(unsigned short)), (const unsigned short*)h->data, (const float*)w->data,                  \
        (const unsigned short*)down->data, injw ? (const unsigned short*)injw->data : nullptr, dbuf,                     \
        inj ? (unsigned short*)inj->data : nullptr, scale, (long)ta, (long)irow, eps, upd, (unsigned short*)x->data,     \
        q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr, rq ? (unsigned char*)rq->data : nullptr,  \
        rq ? (float*)rqs->data : nullptr, mc, (long)rows, (long)n, (int)hc, (long)lr, (long)hrow, (long)xrow,            \
        (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd, mc + kMaxMixCtr, na, gxa, gxb, gxb,                       \
        (const unsigned short*)x->data, aw ? (const unsigned short*)injp->data : nullptr, ubuf, (long)iprow)
#define HC_ONE_W(RG_, I8_, CH_) do { if (aw) HC_ONE_E(RG_, I8_, CH_, true); else HC_ONE_E(RG_, I8_, CH_, false); } while (0)
#define HC_ONE_C(RG_, I8_) do { if (ch_dec) HC_ONE_W(RG_, I8_, r4dchain); else HC_ONE_W(RG_, I8_, R4dUnchained); } while (0)
#define HC_ONE(RG_) case RG_: if (i8) HC_ONE_C(RG_, true); else HC_ONE_C(RG_, false); break
            switch (rows) { HC_ONE(1); HC_ONE(2); HC_ONE(3); HC_ONE(4); HC_ONE(5); HC_ONE(6); HC_ONE(7); HC_ONE(8); }
#undef HC_ONE
#undef HC_ONE_C
#undef HC_ONE_W
#undef HC_ONE_E
            if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
            return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
        }
    }

#define HC_READ_A(KERNEL_)                                                                       \
    R4D_EMIT(s, KERNEL_, dim3((unsigned)rows, (unsigned)((lr + ta - 1) / ta) + 1u),              \
             dim3(kThreads), (unsigned)(HN * sizeof(unsigned short)),                             \
             (const unsigned short*)h->data, (const float*)w->data,                              \
             (const unsigned short*)down->data,                                                  \
             injw ? (const unsigned short*)injw->data : nullptr, dbuf,                           \
             inj ? (unsigned short*)inj->data : nullptr, scale, (long)rows, (long)n, (int)hc,     \
             (long)lr, (long)ta, (long)hrow, (long)irow, eps, wadd)
#define HC_READ_AW(KERNEL_)                                                                      \
    R4D_EMIT(s, KERNEL_, dim3((unsigned)rows, (unsigned)((lr + ta - 1) / ta) + 1u),              \
             dim3(kThreads), (unsigned)(HN * sizeof(unsigned short)),                             \
             (const unsigned short*)h->data, (const float*)w->data,                              \
             (const unsigned short*)down->data,                                                  \
             injw ? (const unsigned short*)injw->data : nullptr, dbuf,                           \
             inj ? (unsigned short*)inj->data : nullptr, scale, (long)rows, (long)n,             \
             (int)hc, (long)lr, (long)ta, (long)hrow, (long)irow, eps, wadd,                     \
             (const unsigned short*)x->data, (const unsigned short*)injp->data, ubuf,            \
             (long)xrow, (long)iprow)
    if (aw) {
        if (pre) emit_rc = ch_dec ? (dn2 ? HC_READ_AW((g4r_hc_read_aw_kernel<4, 10, r4dchain, true>)) : HC_READ_AW((g4r_hc_read_aw_kernel<4, 10, r4dchain>)))
                                  : (dn2 ? HC_READ_AW((g4r_hc_read_aw_kernel<4, 10, R4dUnchained, true>)) : HC_READ_AW((g4r_hc_read_aw_kernel<4, 10>)));
        else     emit_rc = ch_dec ? HC_READ_AW((g4r_hc_read_aw_kernel<0, 0, r4dchain>))
                                  : HC_READ_AW((g4r_hc_read_aw_kernel<>));
    } else if (pre) emit_rc = ch_dec ? (dn2 ? HC_READ_A((g4r_hc_read_a_kernel<4, 10, r4dchain, true>)) : HC_READ_A((g4r_hc_read_a_kernel<4, 10, r4dchain>)))
                                     : (dn2 ? HC_READ_A((g4r_hc_read_a_kernel<4, 10, R4dUnchained, true>)) : HC_READ_A((g4r_hc_read_a_kernel<4, 10>)));
    else            emit_rc = ch_dec ? HC_READ_A((g4r_hc_read_a_kernel<0, 0, r4dchain>))
                                     : HC_READ_A((g4r_hc_read_a_kernel<>));
#undef HC_READ_AW
#undef HC_READ_A
    if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);

    /* Up product and mix in one launch whenever hc divides a workgroup's 64 rows and the
     * finisher's counters fit (always, at this model's hc 4). */
    const long long ipb   = (hc > 0 && (kUpRows % hc) == 0) ? kUpRows / hc : 0;
    const long long slots = ((rows + hc_up_rg(rows, lr) - 1) / hc_up_rg(rows, lr)) * (n / kUpTB);
    unsigned int* mctr = nullptr;
    bool fused = ipb > 0 && (kUpTB % ipb) == 0 && (n % ipb) == 0 && slots <= (long long)kMaxMixCtr;
    if (fused && any_q) {
        mctr = hc_mix_ctr(s);
        fused = (mctr != nullptr);
    }
    if (fused)
        emit_rc = hc_up_mix_launch(upd, i8, dbuf,
                                   aw ? ubuf : (const unsigned short*)h->data,
                                   (const float*)w->data,
                                   scale, (unsigned short*)x->data,
                                   q ? (unsigned char*)q->data : nullptr,
                                   q ? (float*)qs->data : nullptr,
                                   rq ? (unsigned char*)rq->data : nullptr,
                                   rq ? (float*)rqs->data : nullptr, mctr, rows, n, (int)hc, lr,
                                   aw ? HN : hrow, xrow, qrow, srow, rqrow, rsrow, wadd, s,
                                   aw ? (unsigned short*)h->data : nullptr, hrow, ch_dec);
    else if (aw)
        return R4D_NO(RAD_E_INVAL);   /* h' would not reach `h`: the decision above is out of step */
    else
        emit_rc = hc_up_launch(upd, dbuf, ubuf, rows, HN, lr, s);
    if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    if (hipGetLastError() != hipSuccess) return R4D_NO(RAD_E_DEVICE);

    if (!fused) {
#define HC_MIX_EMIT(I8_)                                                                         \
        R4D_EMIT(s, g4r_hc_mix_kernel<I8_>,                                                      \
                 dim3((unsigned)rows, (unsigned)(n / kUpTB)),                                    \
                 dim3(kThreads), 0,                                                              \
                 (const unsigned short*)h->data, (const float*)w->data, ubuf, scale,             \
                 (unsigned short*)x->data, q ? (unsigned char*)q->data : nullptr,                \
                 q ? (float*)qs->data : nullptr,                                                 \
                 rq ? (unsigned char*)rq->data : nullptr,                                        \
                 rq ? (float*)rqs->data : nullptr,                                               \
                 (long)rows, (long)n, (int)hc, (long)hrow, (long)xrow,                           \
                 (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd)
        emit_rc = i8 ? HC_MIX_EMIT(true) : HC_MIX_EMIT(false);
#undef HC_MIX_EMIT
    }

    if (emit_rc != RAD_OK) return emit_rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}


/* ============================================================== form G, from Radiance 2.13.0
 *
 * G4R_HC=4 (HCG) and G4R_HC=5 (HCG0). Radiance 2.13.0 serves a bf16 hc_write_read at hc 4, n 2560, lowrank 320 and one to
 * eight rows with three launches: hc_write_kernel (h += inj_prev * y), its decode form G's kernel A' (the grouped norm and the
 * down product, as (16-column tile, stream) blocks with a counter finisher) and kernel B3 (the up product and the mix,
 * hc_up_w_kernel). The two bodies below are its text (r4d_hc_bf16.hip at fdf733d9: hc_read_g_down_body and hc_up_w_body),
 * bf16 only (the E4M3 branches and the n 2048 form left out), with one addition, WR:
 *
 *   WR = false  Radiance's kernels as they are. HCG0 runs hc_write, A' and B3 as Radiance does: the same launches and bytes.
 *   WR = true   the write folded into both, so the step has one launch fewer a connection (about 100 a decode step). A' makes
 *               h' = bf16(h + inj_prev[c] * y) in registers, in hc_write_body's arithmetic (one multiply, one add, the same
 *               rounding), where Radiance's A' reads h' from memory; it writes nothing of it. B3 makes the same h' for its own
 *               channels and rows, uses it for the mix as Radiance's B3 uses the h' it reads, and writes it into h, so h holds
 *               after B3 what it holds after Radiance's three launches. A' reads y and the old gains before B3 overwrites
 *               x and before anything writes h; B3 reads y at exactly the channels it later writes x at, in the same wave
 *               iteration (RG <= 8: one 16-row tile), so every load of a wave comes before its stores.
 *
 * WR needs the new gains in another buffer than the old ones (A' writes inj while other blocks read inj_prev), as Radiance's
 * write-fused per-row form does; where they share one, or x is h, the launcher runs HCG0's three launches instead. Same
 * bits as Radiance's by construction: tests/hc_bench.cpp compares every output byte with libr4d's own entry point. */
constexpr long kHcGN    = 2560;
constexpr int  kHcGTile = 16;                     /* W_down columns a block owns */
constexpr int  kHcBCh   = 32;                     /* B3: channels a block */
constexpr long kHcGLr   = 320;

/* v_rcp_f32 is within one unit in the last place of the quotient below this d. */
constexpr float kRcpTop = 0x1p120f;
__device__ __forceinline__ unsigned rcp_tie_dist(float r) {
    return (__float_as_uint(r) - 0x7fffu) & 0xffffu;
}

typedef __bf16 hcg_v8bf_t __attribute__((ext_vector_type(8)));
typedef float  hcg_v8f_t  __attribute__((ext_vector_type(8)));
__device__ __forceinline__ hcg_v8f_t hcg_mma(hcg_v8bf_t a, hcg_v8bf_t b, hcg_v8f_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ hcg_v8bf_t hcg_v8bf(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    union { uint4 u; hcg_v8bf_t v; } r;
    r.u = make_uint4(a, b, c, d);
    return r.v;
}
struct HcgU4 { uint32_t x, y, z, w; };
__device__ __forceinline__ void hcg_bf8_f(uint4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}

/* h' = bf16(h + g * y), hc_write_body's arithmetic, on zero-extended bf16 words. */
__device__ __forceinline__ uint32_t hcg_hw(uint32_t hw, float g, uint32_t yw) {
    return (uint32_t)f2bf(bfw_f(hw) + g * bfw_f(yw));
}

template <int RG, bool CH, bool WR>
__device__ __forceinline__ void g4r_hcg_down_body(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned short* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows,
    const unsigned short* __restrict__ y, const unsigned short* __restrict__ injp, long yrow, long iprow) {
    constexpr long HCGN    = kHcGN;
    constexpr int  kSlice  = (int)HCGN / kWaves;
    constexpr int  kChunks = kSlice / 32;
    constexpr int  kPer    = (int)HCGN / kThreads;
    extern __shared__ __attribute__((aligned(16))) unsigned short sN[];   /* [RG][HCGN] */
    __shared__ float s_red[kWaves][16][16];
    __shared__ float s_part[kWaves][RG];
    __shared__ float s_scale[RG];
    __shared__ unsigned s_last;
    constexpr int  hc = 4;
    constexpr long HN = hc * HCGN;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int t = (int)blockIdx.x / hc, c = (int)blockIdx.x % hc;
    /* This block's row group: rows r0 .. r0 + rr - 1 of the step (RG a group, the last may be short). */
    const long r0 = (long)blockIdx.y * RG;
    const int  rr = (int)(rows - r0 < RG ? rows - r0 : RG);
    h += r0 * hrow;
    dout += r0 * lr;
    if (inj) inj += r0 * irow;
    if (scaleout) scaleout += r0 * kHcMax;
    if constexpr (WR) { y += r0 * yrow; injp += r0 * iprow; }
    part += (long)blockIdx.y * (ntd + 1) * hc * RG * kHcGTile;
    tctr += (long)blockIdx.y * (ntd + 1);
    const int col = lane & 15, hh = lane >> 4;
    const long kslice = (long)c * HCGN + (long)wave * kSlice;        /* the wave's first K */
    const long kl = kslice + 16 * hh;                                /* the lane half's */

    /* ---- constant operands, before the chain wait */
    HcgU4 wc[kChunks];
    long k_col = (long)t * kHcGTile + col;
    if (k_col >= lr) k_col = lr - 1;
    {
        /* BF16 mixing rows: the slice's first half (two loads per chunk) now. */
        const unsigned short* row = downv + k_col * dld;
#pragma unroll
        for (int j = 0; j < kChunks / 2; ++j) {
            wc[2 * j]     = *(const HcgU4*)(row + kl + 32 * j);
            wc[2 * j + 1] = *(const HcgU4*)(row + kl + 32 * j + 8);
        }
    }
    float wv[kPer];
#pragma unroll
    for (int p = 0; p < kPer; ++p) wv[p] = w[(long)c * HCGN + tid + (long)p * kThreads];
    if constexpr (CH) r4d_chain_wait();

    /* ---- the grouped norm of stream c for every row, as hc_read_a_body's preloaded form */
    uint32_t hv[RG][kPer];
#pragma unroll
    for (int r = 0; r < RG; ++r)
#pragma unroll
        for (int p = 0; p < kPer; ++p)
            hv[r][p] = bfw(h + (long)(r < rr ? r : rr - 1) * hrow + (long)c * HCGN + tid + (long)p * kThreads);
    if constexpr (WR) {
        /* g4r: the write, h' = h + inj_prev[c] * y, as hc_write_kernel stores it (the rows past rr repeat the last). */
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const long ry = (long)(r < rr ? r : rr - 1);
            const float g = bf2f(injp[ry * iprow + c]);
#pragma unroll
            for (int p = 0; p < kPer; ++p) hv[r][p] = hcg_hw(hv[r][p], g, bfw(y + ry * yrow + tid + (long)p * kThreads));
        }
    }
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < kPer; ++p) { const float v = bfw_f(hv[r][p]); acc += v * v; }
        acc = wave_sum(acc);
        if (lane == 0) s_part[wave][r] = acc;
    }
    lds_barrier();
    if (tid < RG) {
        float ss = 0.0f;
        for (int k = 0; k < kWaves; ++k) ss += s_part[k][tid];
        s_scale[tid] = __frsqrt_rn(ss / (float)HCGN + eps);
        if (t == 0 && scaleout && tid < rr) scaleout[(long)tid * kHcMax + c] = s_scale[tid];
    }
    lds_barrier();
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        const float sc = s_scale[r];
#pragma unroll
        for (int p = 0; p < kPer; ++p)
            sN[(long)r * HCGN + tid + (long)p * kThreads] = f2bf(bfw_f(hv[r][p]) * sc * (wv[p] + wadd));
    }
    lds_barrier();

    /* ---- the dots: rows of N as A (rows past RG repeat the last; their D rows are dropped) */
    const unsigned short* nr = sN + (long)(col < rr ? col : rr - 1) * HCGN + (kl - (long)c * HCGN);
    float P[8];
    hcg_v8f_t D = {};
    {
        const unsigned short* row = downv + k_col * dld;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (half == 1) {
#pragma unroll
                for (int j = 0; j < kChunks / 2; ++j) {
                    const long o = kl + 32 * (j + kChunks / 2);
                    wc[2 * j]     = *(const HcgU4*)(row + o);
                    wc[2 * j + 1] = *(const HcgU4*)(row + o + 8);
                }
            }
#pragma unroll
            for (int j = 0; j < kChunks / 2; ++j) {
                const int jj = j + half * (kChunks / 2);
                const uint4 a0 = *(const uint4*)(nr + 32 * jj);
                const uint4 a1 = *(const uint4*)(nr + 32 * jj + 8);
                D = hcg_mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w),
                            hcg_v8bf(wc[2 * j].x, wc[2 * j].y, wc[2 * j].z, wc[2 * j].w), D);
                D = hcg_mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w),
                            hcg_v8bf(wc[2 * j + 1].x, wc[2 * j + 1].y, wc[2 * j + 1].z, wc[2 * j + 1].w), D);
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) P[e] = D[e];
    }

    /* ---- the waves' partials, summed in ascending wave order; this block's into scratch */
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][col][8 * hh + e] = P[e];
    lds_barrier();
    const long pstride = (long)RG * kHcGTile;                 /* one stream's partials of a tile */
    float* const pt = part + (long)t * hc * pstride;
    if (tid < RG * kHcGTile) {
        const int r = tid / kHcGTile, n = tid % kHcGTile;
        float v = 0.0f;
        for (int k = 0; k < kWaves; ++k) v += s_red[k][n][r];
        pt[(long)c * pstride + r * kHcGTile + n] = v;
    }

    /* ---- fold the 4-row inject projection into tile 0 (68 -> 64 WGs on 64-CU RDNA4).
     * Batch each half's injw loads (4x2 uint4 = 8 loads in flight) instead of serialising
     * load->mma per chunk; reuses the now-dead wc[] registers so VGPRs do not grow. */
    if (t == 0 && inj && injw) {
        const unsigned short* irow_w = injw + (long)(col < hc ? col : hc - 1) * HN;
        constexpr int kHalfC = kChunks / 2;
        HcgU4 iw0[kHalfC], iw1[kHalfC];
#pragma unroll
        for (int j = 0; j < kHalfC; ++j) {
            const long o = kl + 32 * j;
            iw0[j] = *(const HcgU4*)(irow_w + o);
            iw1[j] = *(const HcgU4*)(irow_w + o + 8);
        }
        lds_barrier();
        hcg_v8f_t Di = {};
#pragma unroll
        for (int j = 0; j < kHalfC; ++j) {
            const uint4 a0 = *(const uint4*)(nr + 32 * j);
            const uint4 a1 = *(const uint4*)(nr + 32 * j + 8);
            Di = hcg_mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w),
                         hcg_v8bf(iw0[j].x, iw0[j].y, iw0[j].z, iw0[j].w), Di);
            Di = hcg_mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w),
                         hcg_v8bf(iw1[j].x, iw1[j].y, iw1[j].z, iw1[j].w), Di);
        }
#pragma unroll
        for (int j = 0; j < kHalfC; ++j) {
            const long o = kl + 32 * (j + kHalfC);
            iw0[j] = *(const HcgU4*)(irow_w + o);
            iw1[j] = *(const HcgU4*)(irow_w + o + 8);
        }
#pragma unroll
        for (int j = 0; j < kHalfC; ++j) {
            const int jj = j + kHalfC;
            const uint4 a0 = *(const uint4*)(nr + 32 * jj);
            const uint4 a1 = *(const uint4*)(nr + 32 * jj + 8);
            Di = hcg_mma(hcg_v8bf(a0.x, a0.y, a0.z, a0.w),
                         hcg_v8bf(iw0[j].x, iw0[j].y, iw0[j].z, iw0[j].w), Di);
            Di = hcg_mma(hcg_v8bf(a1.x, a1.y, a1.z, a1.w),
                         hcg_v8bf(iw1[j].x, iw1[j].y, iw1[j].z, iw1[j].w), Di);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wave][col][8 * hh + e] = Di[e];
        lds_barrier();
        if (tid < RG * hc) {
            const int r = tid / hc, n = tid % hc;
            float v = 0.0f;
            for (int k = 0; k < kWaves; ++k) v += s_red[k][n][r];
            float* const pti = part + (long)ntd * hc * pstride;
            pti[(long)c * pstride + r * kHcGTile + n] = v;
        }
    }

    /* ---- the tile's last block finishes: c ascending, then silu (and doubled sigmoid on t==0) */
    __threadfence();
    __syncthreads();
    if (tid == 0)
        s_last = __hip_atomic_fetch_add(&tctr[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT)
                 + 1u == (unsigned)hc;
    lds_barrier();
    if (!s_last) return;
    /* Every wave: a workgroup's waves may sit on both CUs of a WGP, each with its own cache. The
     * reset goes after the payload, so this acquire waits for no store. */
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    struct ResetAtEnd {
        unsigned int* c;
        bool on;
        __device__ ~ResetAtEnd() { if (on) __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
    } reset_at_end{ &tctr[t], tid == 0 };
    const float inv_hc = 1.0f / (float)hc;
    if (tid < RG * kHcGTile) {
        const int r = tid / kHcGTile, n = tid % kHcGTile;
        if (r < rr) {
            const float* pp = pt + r * kHcGTile + n;
            float acc = pp[0];
            acc += pp[pstride];
            acc += pp[2 * pstride];
            acc += pp[3 * pstride];
            const long k = (long)t * kHcGTile + n;
            if (k < lr) dout[(long)r * lr + k] = f2bf(siluf_(acc * inv_hc));
        }
    }
    if (t == 0 && inj && injw && tid < RG * hc) {
        const int r = tid / hc, n = tid % hc;
        if (r < rr) {
            const float* pp = part + (long)ntd * hc * pstride + r * kHcGTile + n;
            float acc = pp[0];
            acc += pp[pstride];
            acc += pp[2 * pstride];
            acc += pp[3 * pstride];
            inj[(long)r * irow + n] = f2bf(2.0f * sigmoidf_(acc * inv_hc));
        }
    }
}

template <int RG, bool CH, bool I8, bool WR>
__device__ __forceinline__ void g4r_hcg_up_body(
    const unsigned short* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,
    unsigned short* __restrict__ h, const float* __restrict__ w, const float* __restrict__ scalein,
    unsigned short* __restrict__ x, unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs, unsigned int* __restrict__ ctr,
    long rows, long n, long lr, long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow,
    float wadd, const unsigned short* __restrict__ injp, long iprow) {
    constexpr int hc = 4;
    constexpr int kLr = (int)kHcGLr;
    constexpr int kQ = kLr / 4, kStepsQ = kQ / 16, kHalfQ = kQ / 2;
    static_assert(RG <= 16, "WR keeps every load of a wave before its stores only within one 16-row tile");
    __shared__ __attribute__((aligned(16))) unsigned short sd[RG * kLr];  /* d [RG][lr] */
    __shared__ unsigned s_arrived;
    const int tid = threadIdx.x, lane = tid & (kWave - 1), wave = tid / kWave;
    const int col = lane & 15, hh = lane >> 4;
    const long i0 = (long)blockIdx.x * kHcBCh;
    const long iw = i0 + 4 * wave;

    /* ---- constant operands before the chain wait: this lane's W_up row (m = col), its half of every quarter */
    HcgU4 wc16[4][kStepsQ];
    {
        const unsigned short* wr16 = upv + ((long)(col & 3) * n + iw + (col >> 2)) * uld;
#pragma unroll
        for (int qq = 0; qq < 4; ++qq)
#pragma unroll
            for (int st = 0; st < kStepsQ; ++st) wc16[qq][st] = *(const HcgU4*)(wr16 + qq * kQ + kHalfQ * hh + 8 * st);
    }
    float wv[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < hc; ++c) wv[a][c] = w[(long)c * n + iw + 2 * hh + a] + wadd;
    if constexpr (CH) r4d_chain_wait();

    /* ---- one batch: d (uint4, contiguous rows), the mix items' h and scales */
    constexpr int kD8 = RG * kLr / 8;
    constexpr int kMT = (RG + 15) / 16;
    const int rlim = (int)(rows < RG ? rows : RG);
    const int d8_live = rlim * (kLr / 8);
    uint4 dq[(kD8 + kThreads - 1) / kThreads];
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        dq[i] = k < d8_live ? ((const uint4*)dbuf)[k] : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int i = 0; i < (kD8 + kThreads - 1) / kThreads; ++i) {
        const int k = tid + i * kThreads;
        if (k < kD8) ((uint4*)sd)[k] = dq[i];
    }
    lds_barrier();

    /* Lanes past the step's rows take its last row, so every lane computes a real row and the
     * mix below needs no branch (see the store). */
    const float inv_hc = 1.0f / (float)hc;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const int r_cand = 16 * mt + col;
        const int rr = r_cand < rlim ? r_cand : rlim - 1;
        float sc[4];
        uint32_t hv2[4];
#pragma unroll
        for (int c = 0; c < hc; ++c) {
            sc[c] = scalein[(long)rr * kHcMax + c];
            hv2[c] = *(const uint32_t*)(h + (long)rr * hrow + (long)c * n + iw + 2 * hh);
        }
        if constexpr (WR) {
            /* g4r: the write for this lane's two channels of row rr, as hc_write_kernel stores it, then into h. A lane past
             * the step's rows makes and stores its last row's values, bit for bit what that row's own lane stores; all of the
             * wave's loads above come first. */
            const uint32_t yw = *(const uint32_t*)(x + (long)rr * xrow + iw + 2 * hh);
#pragma unroll
            for (int c = 0; c < hc; ++c) {
                const float g = bf2f(injp[(long)rr * iprow + c]);
                const uint32_t lo = hcg_hw(hv2[c] & 0xffffu, g, yw & 0xffffu);
                const uint32_t hi = hcg_hw(hv2[c] >> 16, g, yw >> 16);
                hv2[c] = lo | (hi << 16);
            }
#pragma unroll
            for (int c = 0; c < hc; ++c) *(uint32_t*)(h + (long)rr * hrow + (long)c * n + iw + 2 * hh) = hv2[c];
        }
        float Npre[2][4];
#pragma unroll
        for (int c = 0; c < hc; ++c)
#pragma unroll
            for (int a = 0; a < 2; ++a)
                Npre[a][c] = nbf(bfw_f(a ? (hv2[c] >> 16) : (hv2[c] & 0xffffu)) * sc[c] * wv[a][c]);

        /* ---- the up product: per quarter five WMMA steps */
        float U[8];
        const unsigned short* dr = sd + (long)rr * kLr + kHalfQ * hh;
        {
            hcg_v8f_t D = {};
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
#pragma unroll
                for (int st = 0; st < kStepsQ; ++st) {
                    const uint4 b = *(const uint4*)(dr + qq * kQ + 8 * st);
                    D = hcg_mma(hcg_v8bf(wc16[qq][st].x, wc16[qq][st].y, wc16[qq][st].z, wc16[qq][st].w),
                                hcg_v8bf(b.x, b.y, b.z, b.w), D);
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) U[e] = D[e];
        }

        /* No branch on the lane between the WMMA and this store: ROCm 7.2's compiler (clang 22)
         * sinks the up product into a lane-divergent `if` around the store, where the WMMA runs
         * with part of EXEC off and returns garbage (NaN in x at one to twelve rows). Every lane
         * stores; a lane past the step's rows repeats its last row, bit for bit the value that
         * row's own lane stores. */
        float acc[2];
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            float d[hc], qv[hc];
            unsigned tie = 0xffffu;
            float dsum = 0.0f;
#pragma unroll
            for (int c = 0; c < hc; ++c) {
                d[c]  = 1.0f + __expf(-U[4 * a + c]);
                qv[c] = __builtin_amdgcn_rcpf(d[c]);
                const unsigned td = rcp_tie_dist(qv[c]);
                tie = td < tie ? td : tie;
                dsum += d[c];
            }
            if (__builtin_amdgcn_ballot_w32(tie < 3u || !(dsum < kRcpTop))) {
#pragma unroll
                for (int c = 0; c < hc; ++c) qv[c] = 1.0f / d[c];
            }
            acc[a] = 0.0f;
#pragma unroll
            for (int c = 0; c < hc; ++c) acc[a] += nbf(qv[c]) * Npre[a][c];
            acc[a] *= inv_hc;
        }
        *(uint32_t*)(x + (long)rr * xrow + iw + 2 * hh) = f2bf2(acc[0], acc[1]);
    }
    if ((!q && !rq) || !ctr) return;

    /* ---- the 128-channel group's last block quantises it */
    const int nb = kUpTB / kHcBCh;
    __threadfence();
    __syncthreads();
    const unsigned slot = (unsigned)(i0 / kUpTB);
    if (tid == 0)
        s_arrived = __hip_atomic_fetch_add(&ctr[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    if (s_arrived + 1u != (unsigned)nb) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const long base = (i0 / kUpTB) * kUpTB;
    for (int r = wave; r < RG && r < rows; r += kWaves) {
        const unsigned short* const xr = x + (long)r * xrow + base;
        const uint2 raw = *(const uint2*)(xr + lane * 4);
        const unsigned short* xs = reinterpret_cast<const unsigned short*>(&raw);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = bf2f(xs[j]);
        if (q) {
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = r4d_wave_max(m);
            const float scq = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
            const float inv = 1.0f / scq;
            if (lane == 0) qs[(long)r * srow + base / kUpTB] = scq;
            const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
            *(unsigned*)(q + (long)r * qrow + base + lane * 4) = (unsigned)pk;
        }
        if (rq) hc_rot_group<I8>(v, lane, rq + (long)r * rqrow + base, rqs + (long)r * rsrow + base / kUpTB);
    }
    if (tid == 0) __hip_atomic_store(&ctr[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <int RG, class CH_, bool WR>
__global__ __launch_bounds__(kThreads) void g4r_hcg_down_kernel(
    const unsigned short* __restrict__ h, const float* __restrict__ w,
    const unsigned short* __restrict__ downv, long dld, const unsigned short* __restrict__ injw,
    unsigned short* __restrict__ dout, unsigned short* __restrict__ inj,
    float* __restrict__ scaleout, float* __restrict__ part, unsigned int* __restrict__ tctr,
    long lr, long hrow, long irow, float eps, float wadd, int ntd, long rows,
    const unsigned short* __restrict__ y, const unsigned short* __restrict__ injp, long yrow, long iprow) {
    if constexpr (CH_::on) gg_scalar_flush();   /* g4r: the body loads operands before the wait */
    g4r_hcg_down_body<RG, CH_::on, WR>(h, w, downv, dld, injw, dout, inj, scaleout, part, tctr, lr, hrow, irow, eps, wadd,
                                      ntd, rows, y, injp, yrow, iprow);
    if constexpr (CH_::on) r4d_chain_done();
}

template <int RG, bool I8, class CH_, bool WR>
__global__ __launch_bounds__(kThreads) void g4r_hcg_up_kernel(
    const unsigned short* __restrict__ upv, long uld, const unsigned short* __restrict__ dbuf,
    unsigned short* __restrict__ h, const float* __restrict__ w, const float* __restrict__ scalein,
    unsigned short* __restrict__ x, unsigned char* __restrict__ q, float* __restrict__ qs,
    unsigned char* __restrict__ rq, float* __restrict__ rqs, unsigned int* __restrict__ ctr,
    long rows, long n, long lr, long hrow, long xrow, long qrow, long srow, long rqrow, long rsrow,
    float wadd, const unsigned short* __restrict__ injp, long iprow) {
    if constexpr (CH_::on) gg_scalar_flush();   /* g4r: the body loads operands before the wait */
    g4r_hcg_up_body<RG, CH_::on, I8, WR>(upv, uld, dbuf, h, w, scalein, x, q, qs, rq, rqs, ctr, rows, n, lr, hrow, xrow, qrow,
                                        srow, rqrow, rsrow, wadd, injp, iprow);
    if constexpr (CH_::on) r4d_chain_done();
}

/* hc_write_body's form at hc 4 with 16-byte rows, the one Radiance runs in front of form G (rows < 256: plain loads). */
template <class CH_>
__global__ __launch_bounds__(kThreads) void g4r_hcg_write_kernel(const unsigned short* __restrict__ y,
                                                                 const unsigned short* __restrict__ inj,
                                                                 unsigned short* __restrict__ h, long rows, long n,
                                                                 long yrow, long irow, long hrow) {
    if constexpr (CH_::on) r4d_chain_wait();
    const long r = blockIdx.x;
    if (r < rows) {
        const unsigned short* yp = y + r * yrow;
        unsigned short*       hp = h + r * hrow;
        const unsigned short* ir = inj + r * irow;
        const float g0 = bf2f(ir[0]), g1 = bf2f(ir[1]), g2 = bf2f(ir[2]), g3 = bf2f(ir[3]);
        for (long i8 = ((long)blockIdx.y * kThreads + threadIdx.x) * 8; i8 < n; i8 += (long)gridDim.y * kThreads * 8) {
            const uint4 yv  = *(const uint4*)(yp + i8);
            const uint4 hv0 = *(const uint4*)(hp + i8);
            const uint4 hv1 = *(const uint4*)(hp + n + i8);
            const uint4 hv2 = *(const uint4*)(hp + 2 * n + i8);
            const uint4 hv3 = *(const uint4*)(hp + 3 * n + i8);
            float vf[8], h0[8], h1[8], h2[8], h3[8];
            hcg_bf8_f(yv, vf);
            hcg_bf8_f(hv0, h0); hcg_bf8_f(hv1, h1); hcg_bf8_f(hv2, h2); hcg_bf8_f(hv3, h3);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                h0[q] = h0[q] + g0 * vf[q];
                h1[q] = h1[q] + g1 * vf[q];
                h2[q] = h2[q] + g2 * vf[q];
                h3[q] = h3[q] + g3 * vf[q];
            }
            *(uint4*)(hp + i8)         = f2bf8(h0);
            *(uint4*)(hp + n + i8)     = f2bf8(h1);
            *(uint4*)(hp + 2 * n + i8) = f2bf8(h2);
            *(uint4*)(hp + 3 * n + i8) = f2bf8(h3);
        }
    }
    if constexpr (CH_::on) r4d_chain_done();
}

/* The launcher: Radiance's form G rule at the shape these rows are constrained to (hc 4, n 2560, lowrank 320, bf16, 1..8 rows,
 * with the inject gains). `injp` null: hc_read (form G alone, Radiance's bytes). Anything form G can't take is refused: the
 * rows' constraints keep the engine from asking. */
static int hcg_impl(const RadArgs* a, RadStream s, const RadTensor* injp, bool fold) {
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const RadTensor* h    = r4d_opt(a, HCR_H);
    const RadTensor* w    = r4d_opt(a, HCR_W);
    const RadTensor* down = r4d_opt(a, HCR_DOWN);
    const RadTensor* up   = r4d_opt(a, HCR_UP);
    const RadTensor* injw = r4d_opt(a, HCR_INJW);
    const RadTensor* x    = r4d_opt(a, HCR_X);
    const RadTensor* inj  = r4d_opt(a, HCR_INJ);
    const RadTensor* q    = r4d_opt(a, HCR_Q);
    const RadTensor* qs   = r4d_opt(a, HCR_S);
    const RadTensor* rq   = r4d_opt(a, HCR_RQ);
    const RadTensor* rqs  = r4d_opt(a, HCR_RS);
    if (!h || !w || !down || !up || !x || !injw || !inj) return R4D_NO(RAD_E_INVAL);
    R4D_DT(h, RAD_BF16); R4D_DT(w, RAD_F32); R4D_DT(down, RAD_BF16); R4D_DT(up, RAD_BF16); R4D_DT(x, RAD_BF16);
    R4D_DT(injw, RAD_BF16); R4D_DT(inj, RAD_BF16);
    if ((q != nullptr) != (qs != nullptr) || (rq != nullptr) != (rqs != nullptr)) return R4D_NO(RAD_E_INVAL);
    if (q && q->dtype != RAD_F8E4M3 && q->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (rq && rq->dtype != RAD_F8E4M3 && rq->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (q && rq && rq->dtype != q->dtype) return R4D_NO(RAD_E_DTYPE);
    if (q) R4D_DT(qs, RAD_F32);
    if (rq) R4D_DT(rqs, RAD_F32);
    const bool i8 = q ? (q->dtype == RAD_I8) : (rq && rq->dtype == RAD_I8);
    const bool any_q = q != nullptr || rq != nullptr;

    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    const long long lr = r4d_geti_or(a, "lowrank", 0);
    if (hc != 4 || n != kHcGN || lr != kHcGLr || rows < 1 || rows > 8) return R4D_NO(RAD_E_SHAPE);
    const long long HN = n * hc;
    if (r4d_numel(down) < lr * HN || r4d_numel(up) < HN * lr || r4d_numel(w) < HN || r4d_numel(injw) < hc * HN)
        return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(w) || !r4d_contig(down) || !r4d_contig(up) || !r4d_contig(injw)) return R4D_NO(RAD_E_STRIDE);
    long long xrows = 0, irows = 0;
    const long long xrow = r4d_rows_pitch(x, n, &xrows);
    const long long irow = r4d_rows_pitch(inj, hc, &irows);
    if (xrow < 0 || xrows < rows || irow < 0 || irows < rows) return R4D_NO(RAD_E_STRIDE);
    long long qrow = 0, srow = 0, rqrow = 0, rsrow = 0;
    if (q || rq) {
        if (r4d_geti_or(a, "group", 0) != kUpTB) return R4D_NO(RAD_E_SHAPE);
        long long qr = 0, sr = 0;
        if (q) {
            qrow = r4d_rows_pitch(q, n, &qr); srow = r4d_rows_pitch(qs, n / kUpTB, &sr);
            if (qrow < 0 || srow < 0 || qr < rows || sr < rows) return R4D_NO(RAD_E_STRIDE);
        }
        if (rq) {
            rqrow = r4d_rows_pitch(rq, n, &qr); rsrow = r4d_rows_pitch(rqs, n / kUpTB, &sr);
            if (rqrow < 0 || rsrow < 0 || qr < rows || sr < rows) return R4D_NO(RAD_E_STRIDE);
            if ((((uintptr_t)rq->data | (uintptr_t)rqrow) & 3u) != 0u) return R4D_NO(RAD_E_STRIDE);
        }
    }
    long long iprow = 0;
    if (injp) {
        R4D_DT(injp, RAD_BF16);
        long long iprows = 0;
        iprow = r4d_rows_pitch(injp, hc, &iprows);
        if (iprow < 0 || iprows < rows) return R4D_NO(RAD_E_STRIDE);
    }
    /* Form G's and B3's alignment (Radiance's `fuses` and `hcw` rules). */
    if ((((uintptr_t)h->data | (uintptr_t)down->data | (uintptr_t)up->data | (uintptr_t)w->data) & 15u) != 0u ||
        (hrow % 8) != 0 || (xrow % 2) != 0)
        return R4D_NO(RAD_E_STRIDE);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);

    /* Scratch: `d`, the scales and Radiance's `u` region at its offsets, then form G's partials. */
    const long long Mband = r4d_geti_or(a, "M", 0);
    if (Mband < rows) return R4D_NO(RAD_E_SHAPE);
    const long long fixed = Mband * (lr * 2 + (long long)kHcMax * 4) + Mband * HN * 2;
    const long hcg_nt = (long)(lr / kHcGTile);
    const long long need = fixed + (long long)(hcg_nt + 1) * hc * rows * kHcGTile * 4;
    if (!a->scratch || a->scratch_bytes < need) return R4D_NO(RAD_E_SCRATCH);
    unsigned short* dbuf  = (unsigned short*)a->scratch;
    float*          scale = (float*)((unsigned char*)a->scratch + Mband * lr * 2);
    float*          part  = (float*)((unsigned char*)a->scratch + fixed);
    unsigned int*   mc    = hc_mix_ctr(s);
    if (!mc) return R4D_NO(RAD_E_DEVICE);
    unsigned int* tctr = mc + kMaxMixCtr + 3;
    unsigned int* qctr = any_q ? mc : nullptr;

    /* The fold needs the old gains apart from the new ones and x apart from h; otherwise Radiance's three launches. */
    const bool wr = injp && fold && inj->data != injp->data && x->data != h->data;
    const bool vec8 = (n & 7) == 0 && (xrow & 7) == 0 && (hrow & 7) == 0 && (((uintptr_t)x->data & 15u) == 0u);
    if (injp && !wr) {
        if (!vec8) return R4D_NO(RAD_E_STRIDE);
        const unsigned wb = (unsigned)((n / 8 + kThreads - 1) / kThreads);
        const int erc = chain
            ? R4D_EMIT(s, g4r_hcg_write_kernel<r4dchain>, dim3((unsigned)rows, wb), dim3(kThreads), 0,
                       (const unsigned short*)x->data, (const unsigned short*)injp->data, (unsigned short*)h->data,
                       (long)rows, (long)n, (long)xrow, (long)iprow, (long)hrow)
            : R4D_EMIT(s, g4r_hcg_write_kernel<R4dUnchained>, dim3((unsigned)rows, wb), dim3(kThreads), 0,
                       (const unsigned short*)x->data, (const unsigned short*)injp->data, (unsigned short*)h->data,
                       (long)rows, (long)n, (long)xrow, (long)iprow, (long)hrow);
        if (erc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    }
    const unsigned short* yp  = wr ? (const unsigned short*)x->data : nullptr;
    const unsigned short* ipp = wr ? (const unsigned short*)injp->data : nullptr;

    int erc = RAD_OK;
#define HCG_DN(RG_, CH_, WR_)                                                                                            \
    erc = R4D_EMIT(s, (g4r_hcg_down_kernel<RG_, CH_, WR_>), dim3((unsigned)(hcg_nt * hc), 1u), dim3(kThreads),            \
                   (unsigned)(RG_ * kHcGN * sizeof(unsigned short)), (const unsigned short*)h->data,                      \
                   (const float*)w->data, (const unsigned short*)down->data, (long)HN, (const unsigned short*)injw->data,  \
                   dbuf, (unsigned short*)inj->data, scale, part, tctr, (long)lr, (long)hrow, (long)irow, eps, wadd,       \
                   (int)hcg_nt, (long)rows, yp, ipp, (long)xrow, (long)iprow)
#define HCG_DN_W(RG_, CH_) do { if (wr) HCG_DN(RG_, CH_, true); else HCG_DN(RG_, CH_, false); } while (0)
#define HCG_DN_C(RG_) do { if (chain) HCG_DN_W(RG_, r4dchain); else HCG_DN_W(RG_, R4dUnchained); } while (0)
    switch (rows) {
        case 8: HCG_DN_C(8); break; case 7: HCG_DN_C(7); break; case 6: HCG_DN_C(6); break; case 5: HCG_DN_C(5); break;
        case 4: HCG_DN_C(4); break; case 3: HCG_DN_C(3); break; case 2: HCG_DN_C(2); break; default: HCG_DN_C(1); break;
    }
#undef HCG_DN_C
#undef HCG_DN_W
#undef HCG_DN
    if (erc != RAD_OK) return R4D_NO(RAD_E_DEVICE);

#define HCG_UP(RG_, I8_, CH_, WR_)                                                                                       \
    erc = R4D_EMIT(s, (g4r_hcg_up_kernel<RG_, I8_, CH_, WR_>), dim3((unsigned)(n / kHcBCh)), dim3(kThreads), 0,         \
                   (const unsigned short*)up->data, (long)lr, (const unsigned short*)dbuf, (unsigned short*)h->data,       \
                   (const float*)w->data, (const float*)scale, (unsigned short*)x->data,                                  \
                   q ? (unsigned char*)q->data : nullptr, q ? (float*)qs->data : nullptr,                                \
                   rq ? (unsigned char*)rq->data : nullptr, rq ? (float*)rqs->data : nullptr, qctr, (long)rows, (long)n,  \
                   (long)lr, (long)hrow, (long)xrow, (long)qrow, (long)srow, (long)rqrow, (long)rsrow, wadd, ipp,         \
                   (long)iprow)
#define HCG_UP_W(RG_, I8_, CH_) do { if (wr) HCG_UP(RG_, I8_, CH_, true); else HCG_UP(RG_, I8_, CH_, false); } while (0)
#define HCG_UP_C(RG_, I8_) do { if (chain) HCG_UP_W(RG_, I8_, r4dchain); else HCG_UP_W(RG_, I8_, R4dUnchained); } while (0)
#define HCG_UP_I(RG_) do { if (i8) HCG_UP_C(RG_, true); else HCG_UP_C(RG_, false); } while (0)
    switch (rows) {
        case 8: HCG_UP_I(8); break; case 7: HCG_UP_I(7); break; case 6: HCG_UP_I(6); break; case 5: HCG_UP_I(5); break;
        case 4: HCG_UP_I(4); break; case 3: HCG_UP_I(3); break; case 2: HCG_UP_I(2); break; default: HCG_UP_I(1); break;
    }
#undef HCG_UP_I
#undef HCG_UP_C
#undef HCG_UP_W
#undef HCG_UP
    if (erc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

}  // namespace

/* `d` [M, lowrank] bf16, the per-stream norm scales [M, 8] f32 and `u` [M, hc*n] bf16, at
 * Radiance's offsets. Radiance's hook adds the tiled forms' split-K partials and PF2 planes; the
 * rows here never reach those forms. */
extern "C" int64_t g4r_hc_read_scratch(const RadArgs* a) {
    const long long M  = r4d_geti_or(a, "M", 0);
    const long long lr = r4d_geti_or(a, "lowrank", 0);
    const long long n  = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (M <= 0 || lr <= 0 || n <= 0 || hc <= 0) return R4D_NO(RAD_E_SHAPE);
    const long long base = M * ((long long)lr * 2 + (long long)kHcMax * 4) + M * hc * n * 2;
    /* Form G's partials (G4R_HC=4, 5) behind them: (tiles + the inject tile) x streams x rows x 16 floats, at most 8 rows. */
    return base + ((lr + kHcGTile - 1) / kHcGTile + 1) * hc * (M < 8 ? M : 8) * kHcGTile * 4;
}
extern "C" int g4r_hc_read(const RadArgs* a, RadStream s) {
    if (g_level >= 4) return hcg_impl(a, s, nullptr, false);
    return hc_read_impl(a, s, nullptr);
}
extern "C" int g4r_hc_write_read(const RadArgs* a, RadStream s) {
    const RadTensor* injp = r4d_opt(a, HCR_INJP);
    if (!injp) return R4D_NO(RAD_E_INVAL);
    if (g_level >= 4) return hcg_impl(a, s, injp, g_level == 4);
    return hc_read_impl(a, s, injp);
}
/* The switch as read at load (0 off, 1 HC0, 2 HC1, 4 HCG, 5 HCG0); g4r_plugin.cpp declares the rows from it
 * and says so once on stderr. At 4 and 5 only hc_write_read is declared, at hc 4, n 2560, lowrank 320. */
extern "C" int g4r_hc_level(void) {
    static const int v = [] {
        if (g_level > 0)
            std::fprintf(stderr, "g4r_kernels: hc_read and hc_write_read rows on at 1..%lld rows, "
                                 "G4R_HC=%d (%s)\n",
                         g_level >= 4 ? 8LL : kG4rHcMaxRows, g_level,
                         g_level == 1 ? "HC0 copy" : g_level == 2 ? "HC1 preload"
                         : g_level == 4 ? "HCG, 2.13.0's form G with the write folded" : "HCG0, 2.13.0's form G");
        return g_level;
    }();
    return v;
}
/* Test hook (tests/hc_bench.cpp): the form for later launches. */
extern "C" void g4r_hc_set_level(int level) {
    g_level = (level == 4 || level == 5) ? level : level < 1 ? 1 : level > 2 ? 2 : level;
}
/* Test hook (tests/hc_bench.cpp): the up product's form for later launches, 0 = as G4R_HC says. */
extern "C" void g4r_hc_set_up2(int rows_in_flight) { g_up2 = rows_in_flight; }
extern "C" void g4r_hc_set_dn2(int on) { g_dn2 = on; }
extern "C" void g4r_hc_set_one(int on) { g_one = on; }
