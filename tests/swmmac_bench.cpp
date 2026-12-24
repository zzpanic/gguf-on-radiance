/* swmmac_bench -- does the sparse matrix-core instruction (v_swmmac_f32_16x16x32_bf16) suit the dense decode rows at 1 to 8 token
 * rows, and does it give the bits of today's dot path? Standalone: no plugin, no Radiance. Three parts, each printed as it ends:
 *
 *   1. Layout probe. One wave per element of the B fragment sets that element to 1 and A to a code of the logical K it holds; the D
 *      that comes back says which K and which column each A and B element really is. It must match the map the kernel below is written
 *      for (sw_a_k, sw_b_k, D lane L = column L % 16, rows 8 (L / 16) + e). On a mismatch it prints what it saw and stops: the map in
 *      the ISA guide's words is not certain, and this is how a cloud session without a card checked it.
 *   2. Bits. A dense row block in the factored form our served rows use (value = a code + o, codes 0..15, a and o per 32 values, f16):
 *        dot  today's arithmetic, gg_unit_dot's: per eight values a v_dot2_f32_bf16 chain from 0, then acc = fma(a, s, acc),
 *             acc = fma(o, X8, acc), each lane its units, a wave sum at the end;
 *        sw   SWMMAC: a wave holds 16 weight rows; each token row is two half-rows of the 2:4 sparse A (positions 0,1 and 2,3 of every
 *             four, index words 0x44444444 and 0xEEEEEEEE, as vLLM #45559); the tile's f32 sum P of 32 products, the two halves
 *             added, then acc = fma(a, P, acc), acc = fma(o, X32, acc); four waves split K, summed in LDS in a fixed order.
 *      Both against a double-precision sum: how many outputs are bit-identical between the two, and each one's error (rms and max over
 *      the reference's rms). Zero-loss only if every output is identical; otherwise sw is lossy (another order of the same exact
 *      products), to be priced like the pair forms (measured r 0-0.15).
 *      The int8 forms: activations int8 with one scale a 32 (as G4R_GV_I8 and the served experts), the matrix core's iu8 SWMMAC against
 *      v_dot4 with the same split, order and epilogue. Integer sums have no order, so the two must give the same bits: if they do, SWMMAC
 *      is zero-loss against an int8 form built the same way (and lossy against today's bf16 path only by the int8 rounding itself, the
 *      price G4R_GV_I8 measured: 0.0008 KL on WikiText-2).
 *   3. Speed. Both kernels at 1, 2, 4 and 8 token rows on the given shape: median us a launch, GB/s of weights, and against 639 GB/s.
 *      Compare with tests/gemv_bench.cpp's served form on a real type of the same bytes (q5_K is 5.5 bits a value; this layout is 5).
 *      A bench can reject the form; only the server can accept it (docs/OPTIMISING.md, rule 5).
 *
 *   hipcc -O3 --offload-arch=gfx1201 -ffp-contract=off -std=c++17 tests/swmmac_bench.cpp -o build/swmmac_bench
 *   build/swmmac_bench [N K]            default 8192 2560; weights copied until a launch reads past the Infinity Cache
 *
 * The device code compiles with tools/devcc.sh's compiler (clang 20) in the cloud; it has not run. Written 24 Dec 2026 (kernel push). */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef __bf16 v16bf __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

constexpr int kMaxM = 8;            /* token rows */
constexpr int kSwWaves = 4;         /* waves a block in the sw kernel: K split four ways */
constexpr int kDotWaves = 8;        /* waves a block in the dot kernel: a weight row each */

/* ---- the fragment maps (wave32, gfx12) the sw kernel is written for; part 1 checks them --------------------------------------- */
/* A: lane L is half-row L % 16; its stored element 2 g + j (g 0..3, j 0..1) is logical K 16 (L / 16) + 4 g + j + 2 (L & 1): a half-row
 * of parity 0 keeps positions 0, 1 of each four (index nibble 0b0100), parity 1 keeps 2, 3 (0b1110). */
__host__ __device__ constexpr int sw_a_k(int lane, int e) { return 16 * (lane >> 4) + 4 * (e >> 1) + (e & 1) + 2 * (lane & 1); }
__host__ __device__ constexpr uint32_t sw_idx(int lane) { return (lane & 1) ? 0xEEEEEEEEu : 0x44444444u; }
/* B: lane L is column L % 16; its element i (0..15) is logical K 16 (L / 16) + i. */
__host__ __device__ constexpr int sw_b_k(int lane, int i) { return 16 * (lane >> 4) + i; }
/* D: lane L is column L % 16, element e is row 8 (L / 16) + e. */

__device__ __forceinline__ v8f sw_mma(v8bf a, v16bf b, v8f c, uint32_t idx) {
    return __builtin_amdgcn_swmmac_f32_16x16x32_bf16_w32(a, b, c, (int)idx);
}
__device__ __forceinline__ uint16_t f2bf_bits(float f) {           /* to nearest even; inputs are finite */
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ __bf16 bits2bf(uint16_t h) { return __builtin_bit_cast(__bf16, h); }
__device__ __forceinline__ float bf2f(uint16_t h) { return __builtin_bit_cast(float, (uint32_t)h << 16); }

/* ---- part 1: layout probe ------------------------------------------------------------------------------------------------------ */
/* Block b sets B element (lane b / 16, element b % 16) to 1. A's stored element e of lane L holds the code 1 + sw_a_k(L, e) (exact
 * in bf16). D[e] of lane L is written out: out[b][L][e]. */
__global__ void probe_kernel(float* out) {
    const int b = (int)blockIdx.x, lane = (int)threadIdx.x;
    v8bf a;
    v16bf bb;
#pragma unroll
    for (int e = 0; e < 8; ++e) a[e] = (__bf16)(float)(1 + sw_a_k(lane, e));
#pragma unroll
    for (int i = 0; i < 16; ++i) bb[i] = (__bf16)((lane == b / 16 && i == b % 16) ? 1.0f : 0.0f);
    v8f c = {};
    c = sw_mma(a, bb, c, sw_idx(lane));
#pragma unroll
    for (int e = 0; e < 8; ++e) out[(b * 32 + lane) * 8 + e] = c[e];
}

/* ---- the bench's weight layout ------------------------------------------------------------------------------------------------ */
/* Row n: K / 2 bytes of 4-bit codes (value k in byte k / 2, low nibble for even k), then per 32 values one f16 pair (a, o) in a
 * separate array. value = a * code + o. Activations x: bf16 [M][K]. X8 / X32: f32 sums of the bf16 values, per 8 and per 32. */
struct Args {
    const uint8_t* w; const uint32_t* s;  /* s[n * (K / 32) + u] = a (low half, f16) | o (high half, f16) */
    const uint16_t* x; const float* x8; const float* x32;
    float* y;                             /* f32 [M][N] */
    int N, K, M;
};
__device__ __forceinline__ float h2f(uint32_t h) { return (float)__builtin_bit_cast(_Float16, (uint16_t)h); }
__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2_f32_bf16(__builtin_bit_cast(bf16x2, a), __builtin_bit_cast(bf16x2, b), c, false);
}
/* A code 0..15 as a bf16 pair word: a small integer's f32 has a zero low half, so its high half is its bf16, exactly. */
__device__ __forceinline__ uint32_t code_pair(uint32_t c0, uint32_t c1) {
    return (__builtin_bit_cast(uint32_t, (float)c0) >> 16) | (__builtin_bit_cast(uint32_t, (float)c1) & 0xffff0000u);
}

/* dot: one weight row a wave, lane = unit (32 values), as gg_unit_dot; x read straight from global (L2), both kernels alike. */
template <int MR>
__global__ __launch_bounds__(kDotWaves * 32) void dot_kernel(Args A) {
    const int lane = (int)threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 5);
    const int n = (int)blockIdx.x * kDotWaves + wave;
    if (n >= A.N) return;
    const int U = A.K / 32;
    float acc[MR] = {};
    for (int u = lane; u < U; u += 32) {
        const u32x4 cw = *(const u32x4*)(A.w + (long long)n * (A.K / 2) + 16 * u);
        const uint32_t sc = A.s[(long long)n * U + u];
        const float a = h2f(sc & 0xffffu), o = h2f(sc >> 16);
#pragma unroll
        for (int G = 0; G < 4; ++G) {
            uint32_t q[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t byte = (cw[G] >> (8 * i)) & 0xffu;
                q[i] = code_pair(byte & 15u, byte >> 4);
            }
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                const u32x4 xv = *(const u32x4*)(A.x + (long long)m * A.K + 32 * u + 8 * G);
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) s = dot2(xv[i], q[i], s);
                acc[m] = __builtin_fmaf(a, s, acc[m]);
                acc[m] = __builtin_fmaf(o, A.x8[(long long)m * (A.K / 8) + 4 * u + G], acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MR; ++m) {
        float v = acc[m];
#pragma unroll
        for (int off = 16; off; off >>= 1) v += __shfl_xor(v, off, 32);
        if (lane == 0) A.y[(long long)m * A.N + n] = v;
    }
}

/* sw: 16 weight rows a block, kSwWaves waves split K by units (u = wave, wave + 4, ...). Each unit is one SWMMAC: A the token rows'
 * half-rows of the unit, B the 16 rows' codes as bf16, C zero; then the halves added and the unit's a and o applied, as the dot form
 * applies them, but once a 32. */
template <int MR>
__global__ __launch_bounds__(kSwWaves * 32) void sw_kernel(Args A) {
    __shared__ float part[kSwWaves][32][4];
    const int lane = (int)threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 5);
    const int n0 = (int)blockIdx.x * 16, col = lane & 15, h = lane >> 4;
    const int n = min(n0 + col, A.N - 1);                       /* past N: the last row, not stored */
    const int U = A.K / 32;
    /* A: this lane is half-row lane % 16 = token t = (lane % 16) / 2, parity lane & 1. Tokens past MR are zeros. */
    const int t = (lane & 15) >> 1;
    const bool live = t < MR;
    const uint32_t idx = sw_idx(lane);
    float acc[4] = {};                                           /* D rows 8 h + e, e = 0..7: tokens 4 h + e / 2, two halves each */
    for (int u = wave; u < U; u += kSwWaves) {
        /* B: column `col`'s 16 codes of logical K 16 h .. 16 h + 15 of the unit: bytes 8 h .. 8 h + 7 of its 16. */
        const uint2 cw = *(const uint2*)(A.w + (long long)n * (A.K / 2) + 16 * u + 8 * h);
        v16bf b;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t word = i < 8 ? cw.x : cw.y;
            const uint32_t c = (word >> (4 * (i & 7))) & 15u;
            b[i] = bits2bf((uint16_t)(__builtin_bit_cast(uint32_t, (float)c) >> 16));
        }
        /* Its stored elements 2 g, 2 g + 1 are logical K 16 h + 4 g + 2 (lane & 1) + 0, 1: one bf16 pair word a g. */
        const uint32_t* xr = (const uint32_t*)(A.x + (long long)(live ? t : 0) * A.K + 32 * u + 16 * h + 2 * (lane & 1));
        u32x4 aw;
#pragma unroll
        for (int g = 0; g < 4; ++g) aw[g] = live ? xr[2 * g] : 0u;
        const v8bf a = __builtin_bit_cast(v8bf, aw);
        v8f z = {};
        const v8f P = sw_mma(a, b, z, idx);
        const uint32_t sc = A.s[(long long)n * U + u];
        const float sa = h2f(sc & 0xffffu), so = h2f(sc >> 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tt = 4 * h + j;
            if (tt < MR) {
                const float p = P[2 * j] + P[2 * j + 1];
                acc[j] = __builtin_fmaf(sa, p, acc[j]);
                acc[j] = __builtin_fmaf(so, A.x32[(long long)tt * U + u], acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) part[wave][lane][j] = acc[j];
    __syncthreads();
    if (wave == 0 && n0 + col < A.N) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tt = 4 * h + j;
            if (tt >= MR) continue;
            float v = part[0][lane][j];
            for (int w = 1; w < kSwWaves; ++w) v += part[w][lane][j];
            A.y[(long long)tt * A.N + n0 + col] = v;
        }
    }
}

/* ---- the int8 forms: activations as int8, one scale a 32 (symmetric, largest / 127, as G4R_GV_I8 and the experts); codes as bytes -----
 * K inside a 32-value tile is relabelled so that the weight's bytes need no shuffle: logical l holds actual position kPi[l], for each 16:
 * the even positions, then the odd ones, as (w & 0x0F0F0F0F) and (w >> 4 & 0x0F0F0F0F) give them. The activations are staged in that order
 * once (xq, here by the host; in a kernel at staging, as q2_0's PERM). Both int8 kernels split K and reduce exactly alike, so their
 * bits are the same if and only if the matrix core's integer sum is the dot product's: an exact check of the instruction. */
__host__ __device__ constexpr int kPi(int l) {
    return 16 * (l >> 4) + 8 * ((l >> 3) & 1) + 2 * (l & 3) + ((l >> 2) & 1);
}
struct Args8 {
    const uint8_t* w; const uint32_t* s;
    const int8_t* xq;                     /* [M][K], relabelled: xq[m][32 u + l] = round(x[m][32 u + kPi(l)] / sx) */
    const float* sx; const float* x32;    /* [M][K / 32] */
    float* y; int N, K, M;
};
__device__ __forceinline__ v8i sw8_mma(uint2 a, u32x4 b, v8i c, uint32_t idx) {
    typedef int v2i __attribute__((ext_vector_type(2)));
    typedef int v4i __attribute__((ext_vector_type(4)));
    return __builtin_amdgcn_swmmac_i32_16x16x32_iu8_w32(true, __builtin_bit_cast(v2i, a), false, __builtin_bit_cast(v4i, b), c, (int)idx, false);
}
/* The unit's codes for column `col`, lane half h, as the 16 bytes of B: logical 16 h + i is actual kPi(16 h + i). */
__device__ __forceinline__ u32x4 sw8_b(const Args8& A, int n, int u, int h) {
    const uint2 cw = *(const uint2*)(A.w + (long long)n * (A.K / 2) + 16 * u + 8 * h);
    return u32x4{ cw.x & 0x0F0F0F0Fu, (cw.x >> 4) & 0x0F0F0F0Fu, cw.y & 0x0F0F0F0Fu, (cw.y >> 4) & 0x0F0F0F0Fu };
}
/* The epilogue both int8 kernels share: one unit's integer sum for token tt into acc. */
__device__ __forceinline__ void i8_epi(const Args8& A, int n, int u, int U, int tt, int dot, float& acc) {
    const uint32_t sc = A.s[(long long)n * U + u];
    acc = __builtin_fmaf(h2f(sc & 0xffffu) * A.sx[(long long)tt * U + u], (float)dot, acc);
    acc = __builtin_fmaf(h2f(sc >> 16), A.x32[(long long)tt * U + u], acc);
}
template <int MR, bool SW>
__global__ __launch_bounds__(kSwWaves * 32) void i8_kernel(Args8 A) {
    __shared__ float part[kSwWaves][32][4];
    const int lane = (int)threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x >> 5);
    const int n0 = (int)blockIdx.x * 16, col = lane & 15, h = lane >> 4;
    const int n = min(n0 + col, A.N - 1);
    const int U = A.K / 32, t = (lane & 15) >> 1;
    const bool live = t < MR;
    float acc[4] = {};
    for (int u = wave; u < U; u += kSwWaves) {
        const u32x4 b = sw8_b(A, n, u, h);
        if constexpr (SW) {
            /* A: stored byte 2 g + j is logical 16 h + 4 g + j + 2 (lane & 1): a pair of bytes a g. */
            const uint16_t* xr = (const uint16_t*)(A.xq + (long long)(live ? t : 0) * A.K + 32 * u + 16 * h + 2 * (lane & 1));
            uint32_t a0 = 0, a1 = 0;
            if (live) { a0 = (uint32_t)xr[0] | ((uint32_t)xr[2] << 16); a1 = (uint32_t)xr[4] | ((uint32_t)xr[6] << 16); }
            v8i z = {};
            const v8i P = sw8_mma(make_uint2(a0, a1), b, z, sw_idx(lane));
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (4 * h + j < MR) i8_epi(A, n, u, U, 4 * h + j, P[2 * j] + P[2 * j + 1], acc[j]);
        } else {
            /* Lane L has half h of column col; the dot over 32 needs both halves for tokens 4 h + j: each lane computes its half for
             * all eight tokens, and the partner lane's half comes over by a swap. Integer sums: the order is free. */
            int halfdot[kMaxM];
#pragma unroll
            for (int tt = 0; tt < kMaxM; ++tt) {
                halfdot[tt] = 0;
                if (tt < MR) {
                    const u32x4 xa = *(const u32x4*)(A.xq + (long long)tt * A.K + 32 * u + 16 * h);
#pragma unroll
                    for (int i = 0; i < 4; ++i) halfdot[tt] = __builtin_amdgcn_sudot4(true, (int)b[i], true, (int)xa[i], halfdot[tt], false);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tt = 4 * h + j;
                /* own half of token tt plus the partner's half of token tt: the partner (lane ^ 16) sends its halfdot[tt]. */
                const int send0 = halfdot[j], send1 = halfdot[4 + j];               /* what h = 0 and h = 1 lanes want */
                const int give = h ? send0 : send1;                                  /* the partner's half is the other h */
                const int got = __builtin_amdgcn_permlanex16(give, give, 0x76543210u, 0xFEDCBA98u, true, false);
                if (tt < MR) i8_epi(A, n, u, U, tt, (h ? send1 : send0) + got, acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) part[wave][lane][j] = acc[j];
    __syncthreads();
    if (wave == 0 && n0 + col < A.N) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tt = 4 * h + j;
            if (tt >= MR) continue;
            float v = part[0][lane][j];
            for (int w = 1; w < kSwWaves; ++w) v += part[w][lane][j];
            A.y[(long long)tt * A.N + n0 + col] = v;
        }
    }
}

/* ---- host ------------------------------------------------------------------------------------------------------------------- */
static uint16_t h_f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static float h_bf2f(uint16_t h) { const uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static float h_h2f(uint16_t h) { _Float16 x; std::memcpy(&x, &h, 2); return (float)x; }
static uint16_t h_f2h(float f) { const _Float16 x = (_Float16)f; uint16_t h; std::memcpy(&h, &x, 2); return h; }

template <class F> static float median_us(F launch, int reps) {
    hipEvent_t a, b; HIP(hipEventCreate(&a)); HIP(hipEventCreate(&b));
    std::vector<float> t;
    for (int r = 0; r < reps; ++r) {
        HIP(hipEventRecord(a)); launch(r); HIP(hipEventRecord(b)); HIP(hipEventSynchronize(b));
        float ms; HIP(hipEventElapsedTime(&ms, a, b)); t.push_back(1000.0f * ms);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main(int argc, char** argv) {
    const int N = argc > 2 ? std::atoi(argv[1]) : 8192, K = argc > 2 ? std::atoi(argv[2]) : 2560;
    if (N % 16 || K % 128) { std::fprintf(stderr, "N a multiple of 16, K of 128\n"); return 2; }
    int bad = 0;

    /* 1. layout probe */
    {
        float* d; HIP(hipMalloc(&d, 512 * 32 * 8 * sizeof(float)));
        probe_kernel<<<512, 32>>>(d); HIP(hipDeviceSynchronize());
        std::vector<float> o(512 * 32 * 8); HIP(hipMemcpy(o.data(), d, o.size() * 4, hipMemcpyDeviceToHost)); HIP(hipFree(d));
        int miss = 0;
        for (int b = 0; b < 512; ++b) {
            const int bl = b / 16, bi = b % 16, want_col = bl & 15, want_k = sw_b_k(bl, bi);
            for (int L = 0; L < 32; ++L)
                for (int e = 0; e < 8; ++e) {
                    const float v = o[(b * 32 + L) * 8 + e];
                    const int row = 8 * (L >> 4) + e, colL = L & 15;
                    /* Row `row` is half-row of parity row & 1; it holds K positions with (k % 4 >= 2) == parity, from A lanes row and row + 16. */
                    const bool covers = ((want_k & 3) >= 2) == ((row & 1) != 0);
                    const float want = (colL == want_col && covers) ? (float)(1 + want_k) : 0.0f;
                    if (v != want) { if (++miss <= 8) std::printf("probe: B(lane %d, elt %d) -> D lane %d elt %d = %g, expected %g\n", bl, bi, L, e, v, want); }
                }
        }
        std::printf("part 1, layout probe: %s (%d of %d D values off the assumed maps)\n", miss ? "FAILED" : "passed", miss, 512 * 256);
        if (miss) return 1;
    }

    /* data: real-looking scales (a around 1e-3, o a negative fraction of it), gaussian activations */
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 1.0f);
    const int U = K / 32;
    const size_t wbytes = (size_t)N * K / 2 + (size_t)N * U * 4;
    const int copies = (int)std::max<size_t>(1, ((size_t)512 << 20) / wbytes + 1);   /* past the 64 MB Infinity Cache, with room */
    std::vector<uint8_t> w((size_t)N * K / 2);
    std::vector<uint32_t> s((size_t)N * U);
    for (auto& v : w) v = (uint8_t)rng();
    for (auto& v : s) {
        const float a = std::ldexp(1.0f + (float)(rng() % 1000) / 1000.0f, -10 - (int)(rng() % 3));
        v = (uint32_t)h_f2h(a) | ((uint32_t)h_f2h(-a * (float)(rng() % 8)) << 16);
    }
    std::vector<uint16_t> x((size_t)kMaxM * K);
    std::vector<float> x8((size_t)kMaxM * K / 8), x32((size_t)kMaxM * U);
    for (int m = 0; m < kMaxM; ++m)
        for (int k = 0; k < K; ++k) x[(size_t)m * K + k] = h_f2bf(g(rng) * (k % 97 == 0 ? 8.0f : 1.0f));   /* a few large values, as real rows have */
    for (int m = 0; m < kMaxM; ++m)
        for (int k8 = 0; k8 < K / 8; ++k8) {
            float t = 0.0f;
            for (int i = 0; i < 8; ++i) t += h_bf2f(x[(size_t)m * K + 8 * k8 + i]);
            x8[(size_t)m * K / 8 + k8] = t;
        }
    for (int m = 0; m < kMaxM; ++m)
        for (int u = 0; u < U; ++u) {
            float t = 0.0f;
            for (int G = 0; G < 4; ++G) t += x8[(size_t)m * K / 8 + 4 * u + G];
            x32[(size_t)m * U + u] = t;
        }
    uint8_t* dw; uint32_t* ds; uint16_t* dx; float *dx8, *dx32, *dy;
    HIP(hipMalloc(&dw, w.size() * copies)); HIP(hipMalloc(&ds, s.size() * 4 * copies));
    for (int c = 0; c < copies; ++c) {
        HIP(hipMemcpy(dw + w.size() * c, w.data(), w.size(), hipMemcpyHostToDevice));
        HIP(hipMemcpy(ds + s.size() * c, s.data(), s.size() * 4, hipMemcpyHostToDevice));
    }
    HIP(hipMalloc(&dx, x.size() * 2)); HIP(hipMalloc(&dx8, x8.size() * 4)); HIP(hipMalloc(&dx32, x32.size() * 4));
    HIP(hipMalloc(&dy, (size_t)kMaxM * N * 4));
    HIP(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    HIP(hipMemcpy(dx8, x8.data(), x8.size() * 4, hipMemcpyHostToDevice));
    HIP(hipMemcpy(dx32, x32.data(), x32.size() * 4, hipMemcpyHostToDevice));
    /* int8 activations, relabelled within each 32 (kPi), one scale a 32 */
    std::vector<int8_t> xq((size_t)kMaxM * K);
    std::vector<float> sxv((size_t)kMaxM * U);
    for (int m = 0; m < kMaxM; ++m)
        for (int u = 0; u < U; ++u) {
            float am = 0.0f;
            for (int l = 0; l < 32; ++l) am = std::max(am, std::fabs(h_bf2f(x[(size_t)m * K + 32 * u + l])));
            const float inv = am >= 0x1p-121f ? 127.0f / am : 0.0f;
            sxv[(size_t)m * U + u] = am / 127.0f;
            for (int l = 0; l < 32; ++l) {
                const int q = (int)std::nearbyint(h_bf2f(x[(size_t)m * K + 32 * u + kPi(l)]) * inv);
                xq[(size_t)m * K + 32 * u + l] = (int8_t)std::max(-127, std::min(127, q));
            }
        }
    int8_t* dxq; float* dsx;
    HIP(hipMalloc(&dxq, xq.size())); HIP(hipMalloc(&dsx, sxv.size() * 4));
    HIP(hipMemcpy(dxq, xq.data(), xq.size(), hipMemcpyHostToDevice));
    HIP(hipMemcpy(dsx, sxv.data(), sxv.size() * 4, hipMemcpyHostToDevice));
    auto run8 = [&](bool sw, int M, int c) {
        const Args8 A{ dw + w.size() * c, ds + s.size() * c, dxq, dsx, dx32, dy, N, K, M };
#define I8_CASE(MR) case MR: if (sw) i8_kernel<MR, true><<<N / 16, kSwWaves * 32>>>(A); else i8_kernel<MR, false><<<N / 16, kSwWaves * 32>>>(A); break
        switch (M) { I8_CASE(1); I8_CASE(2); I8_CASE(4); I8_CASE(8); default: std::exit(2); }
#undef I8_CASE
    };
    auto args = [&](int c, int M) { return Args{ dw + w.size() * c, ds + s.size() * c, dx, dx8, dx32, dy, N, K, M }; };
    auto run = [&](bool sw, int M, int c) {
        const Args A = args(c, M);
#define SW_CASE(MR) case MR: if (sw) sw_kernel<MR><<<N / 16, kSwWaves * 32>>>(A); else dot_kernel<MR><<<N / kDotWaves, kDotWaves * 32>>>(A); break
        switch (M) { SW_CASE(1); SW_CASE(2); SW_CASE(4); SW_CASE(8); default: std::exit(2); }
#undef SW_CASE
    };

    /* 2. bits and error at 8 token rows (every row's sum is independent of M in both forms) */
    {
        std::vector<float> yd((size_t)kMaxM * N), ys(yd.size());
        run(false, 8, 0); HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yd.data(), dy, yd.size() * 4, hipMemcpyDeviceToHost));
        run(true, 8, 0); HIP(hipDeviceSynchronize()); HIP(hipMemcpy(ys.data(), dy, ys.size() * 4, hipMemcpyDeviceToHost));
        size_t same = 0;
        double rr = 0, ed2 = 0, es2 = 0, edm = 0, esm = 0, ebias = 0;
        const int nref = std::min(N, 512);
        for (int m = 0; m < kMaxM; ++m)
            for (int n = 0; n < N; ++n) {
                same += std::memcmp(&yd[(size_t)m * N + n], &ys[(size_t)m * N + n], 4) == 0;
                if (n >= nref) continue;
                double ref = 0;
                for (int k = 0; k < K; ++k) {
                    const int c = (w[(size_t)n * K / 2 + k / 2] >> (4 * (k & 1))) & 15;
                    const uint32_t sc = s[(size_t)n * U + k / 32];
                    ref += (double)h_bf2f(x[(size_t)m * K + k]) * ((double)h_h2f(sc & 0xffffu) * c + (double)h_h2f(sc >> 16));
                }
                rr += ref * ref;
                const double a = yd[(size_t)m * N + n] - ref, b = ys[(size_t)m * N + n] - ref;
                ed2 += a * a; es2 += b * b; edm = std::max(edm, std::fabs(a)); esm = std::max(esm, std::fabs(b)); ebias += b - a;
            }
        const double rms = std::sqrt(rr / (kMaxM * nref));
        std::printf("part 2, bits: %zu of %zu outputs identical between dot and sw (%s)\n", same, yd.size(),
                    same == yd.size() ? "zero-loss: the same bits" : "not the same bits: sw is lossy, priced as another order of exact products");
        std::printf("        error over the reference's rms, first %d rows: dot rms %.3g max %.3g; sw rms %.3g max %.3g; sw - dot mean %.3g\n", nref,
                    std::sqrt(ed2 / (kMaxM * nref)) / rms, edm / rms, std::sqrt(es2 / (kMaxM * nref)) / rms, esm / rms, ebias / (kMaxM * nref) / rms);
        if (std::sqrt(es2 / (kMaxM * nref)) / rms > 1e-4) { std::printf("        sw's error is far above rounding: a bug\n"); bad = 1; }
    }
    {
        std::vector<float> yd((size_t)kMaxM * N), ys(yd.size());
        run8(false, 8, 0); HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yd.data(), dy, yd.size() * 4, hipMemcpyDeviceToHost));
        run8(true, 8, 0); HIP(hipDeviceSynchronize()); HIP(hipMemcpy(ys.data(), dy, ys.size() * 4, hipMemcpyDeviceToHost));
        size_t same = 0;
        for (size_t i = 0; i < yd.size(); ++i) same += std::memcmp(&yd[i], &ys[i], 4) == 0;
        std::printf("part 2, int8: %zu of %zu outputs identical between the dot4 form and SWMMAC iu8 (%s)\n", same, yd.size(),
                    same == yd.size() ? "the matrix core's integer sums are exact: zero loss against an int8 form of the same order"
                                      : "FAILED: an integer sum differs, so a layout or index is wrong");
        if (same != yd.size()) bad = 1;
    }

    /* 3. speed */
    std::printf("part 3, speed, N %d K %d, %.1f MB of weights a launch, %d copies:\n", N, K, wbytes / 1e6, copies);
    for (int M : { 1, 2, 4, 8 }) {
        float t[2];
        for (int f = 0; f < 2; ++f) {
            for (int r = 0; r < 3; ++r) run(f, M, r % copies);
            HIP(hipDeviceSynchronize());
            t[f] = median_us([&](int r) { run(f, M, r % copies); }, 101);
        }
        float t8[2];
        for (int f = 0; f < 2; ++f) {
            for (int r = 0; r < 3; ++r) run8(f, M, r % copies);
            HIP(hipDeviceSynchronize());
            t8[f] = median_us([&](int r) { run8(f, M, r % copies); }, 101);
        }
        std::printf("  M %d: int8 dot4 %8.1f us | int8 SWMMAC %8.1f us | sw8/dot4 %.3f\n", M, t8[0], t8[1], t8[1] / t8[0]);
        std::printf("  M %d: dot %8.1f us %6.0f GB/s | sw %8.1f us %6.0f GB/s | floor at 639 GB/s %6.1f us | sw/dot %.3f\n", M, t[0],
                    wbytes / t[0] / 1e3, t[1], wbytes / t[1] / 1e3, wbytes / 639e3, t[1] / t[0]);
    }
    std::printf("%s\n", bad ? "FAILED" : "swmmac_bench: done");
    return bad;
}
