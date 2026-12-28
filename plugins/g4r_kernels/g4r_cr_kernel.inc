/* G4R_CR (a -DG4R_CR build): the decode rows correctly rounded (g4r_cr.h). Included by g4r_kernels.hip after gg_gemv_kernel.
 *
 * gg_gemv_cr_kernel is gg_gemv_kernel with one weight row a wave and a Dot2 sum (g4r_cr::Acc, Acc3 for the output layer's f32)
 * in place of the f32 one. The weights and the staged token rows are the exact kernel's (Q::dec, gg_stage: ggml's f32 values and
 * the bf16 widened); only the sum changes, and its result is the one output format value nearest to the exact sum, whatever the
 * order. So every pass shape gives the same bits -- one token row or eight, K whole or in chunks, a decode step, a draft check or a
 * prompt (G4R_CR=2) -- and the kernel's error is the output's one rounding. An output the f32 sums can't decide (a bf16 within the
 * bound of a rounding boundary: rare) is summed again in f64 by the same wave, reading its token row and weights from memory. */

/* An xor exchange across the wave (wave32). */
__device__ __forceinline__ float gg_cr_xor(float v, int m) {
    const int l = (int)__builtin_amdgcn_mbcnt_lo(~0u, 0u);
    return __int_as_float(__builtin_amdgcn_ds_bpermute((l ^ m) << 2, __float_as_int(v)));
}
__device__ __forceinline__ double gg_cr_xor(double v, int m) {
    const uint64_t u = g4r_cr::d2u(v);
    const uint32_t lo = (uint32_t)__float_as_int(gg_cr_xor(__int_as_float((int)(uint32_t)u), m));
    const uint32_t hi = (uint32_t)__float_as_int(gg_cr_xor(__int_as_float((int)(uint32_t)(u >> 32)), m));
    return g4r_cr::u2d(((uint64_t)hi << 32) | lo);
}
/* The wave's sum, every lane the same bits: merge() is symmetric in its inputs. */
__device__ __forceinline__ g4r_cr::Acc gg_cr_wave(g4r_cr::Acc z) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) z = g4r_cr::merge(z, g4r_cr::Acc{ gg_cr_xor(z.s, m), gg_cr_xor(z.c, m), gg_cr_xor(z.a, m) });
    return z;
}
__device__ __forceinline__ g4r_cr::Acc3 gg_cr_wave(g4r_cr::Acc3 z) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1)
        z = g4r_cr::merge(z, g4r_cr::Acc3{ gg_cr_xor(z.s, m), gg_cr_xor(z.c, m), gg_cr_xor(z.cc, m), gg_cr_xor(z.a, m) });
    return z;
}
__device__ __forceinline__ g4r_cr::Acc64 gg_cr_wave(g4r_cr::Acc64 z) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) z = g4r_cr::merge(z, g4r_cr::Acc64{ gg_cr_xor(z.s, m), gg_cr_xor(z.c, m) });
    return z;
}

/* gg_unit for one weight row, into Dot2 sums. */
template <int T, class Z>
__device__ __forceinline__ void gg_unit_cr(const uint32_t (&raw)[Gg<T>::NR], int U, const float* xs, int xr, int kb, int mc,
                                           const void* tab, Z (&acc)[kGgXM]) {
    using Q = Gg<T>;
    const int b = U / Q::UPB, u = U - b * Q::UPB;
    gg_for<4>([&](auto gi) {
        constexpr int G = decltype(gi)::value;
        const int kk = b * Q::QK + Q::goff(u, G) - kb;
        float w[8];
        Q::template dec<G>(raw, u, tab, w);
#pragma unroll
        for (int m = 0; m < kGgXM; ++m) {
            if (m < mc) {
                const float* xp = xs + m * xr + gg_xphys(kk);
                const float4 a = *(const float4*)xp;
                const float4 c = *(const float4*)(xp + 4);
                const float xv[8] = { a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w };
#pragma unroll
                for (int t = 0; t < 8; ++t) g4r_cr::add_prod(acc[m], xv[t], w[t]);
            }
        }
    });
}
/* gg_row for one weight row: lane = unit mod 32, UF units a lane in flight. */
template <int T, class Z>
__device__ __forceinline__ void gg_row_cr(const uint8_t* wr, const float* xs, int xr, int kb, int U0, int U1, int mc, int lane,
                                          const void* tab, Z (&acc)[kGgXM]) {
    using Q = Gg<T>;
    constexpr int UF = Q::NR <= 4 ? 8 : 2;
    for (int U = U0 + lane; U < U1; U += 32 * UF) {
        uint32_t raw[UF][Q::NR];
        gg_for<UF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            const int V = U + 32 * F;
            if (V < U1) {
                const int b = V / Q::UPB;
                Q::template load<false>(wr + (long long)b * Q::BB, V - b * Q::UPB, raw[F]);
            }
        });
        gg_for<UF>([&](auto fi) {
            constexpr int F = decltype(fi)::value;
            const int V = U + 32 * F;
            if (V < U1) gg_unit_cr<T>(raw[F], V, xs, xr, kb, mc, tab, acc);
        });
    }
}
/* One output again in f64, by the whole wave: the token row and the weights read from memory. */
template <int T>
__device__ __noinline__ g4r_cr::Acc64 gg_row_cr64(const uint8_t* wr, const uint16_t* xrow, int UK, int lane, const void* tab) {
    using Q = Gg<T>;
    g4r_cr::Acc64 z = g4r_cr::zero64();
    for (int U = lane; U < UK; U += 32) {
        uint32_t raw[Q::NR];
        const int b = U / Q::UPB, u = U - b * Q::UPB;
        Q::template load<false>(wr + (long long)b * Q::BB, u, raw);
        gg_for<4>([&](auto gi) {
            constexpr int G = decltype(gi)::value;
            const int k = b * Q::QK + Q::goff(u, G);
            float w[8];
            Q::template dec<G>(raw, u, tab, w);
#pragma unroll
            for (int t = 0; t < 8; ++t) g4r_cr::add_prod(z, __uint_as_float(ldg_u16(xrow + k + t) << 16), w[t]);
        });
    }
    return gg_cr_wave(z);
}

template <int T, bool MOE, typename OT, class CH>
__global__ __launch_bounds__(kGgThreads) void gg_gemv_cr_kernel(GgGemvArgs A) {
    if constexpr (g4r_built(T)) {
    constexpr bool F32 = std::is_same<OT, float>::value;
    using Z = typename std::conditional<F32, g4r_cr::Acc3, g4r_cr::Acc>::type;
    using Q = Gg<T>;
    if (CH::on) r4d_chain_wait();
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    __shared__ int s_nlive;
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    gg_load_table<T>(gg_smem);
    const void* tab = gg_smem;
    int* live = (int*)(gg_smem + A.live_off);
    float* xs = (float*)(gg_smem + A.x_off);
    constexpr int RG = kGgWaves;                     /* one weight row a wave */
    const int nrg = (A.N + RG - 1) / RG;
    const int UK = A.K / Q::QK * Q::UPB;
    const int XRC = A.KC + A.KC / 8;
    const int nb = A.K + 64;                         /* products a sum, and the merges: g4r_cr::bound's n */
    int n_items = A.ipe;
    if constexpr (MOE) {
        if (wave == 0) {
            int cnt = 0;
            for (int e0 = 0; e0 < A.n_expert; e0 += 32) {
                const int e = e0 + lane;
                int s = 0, t = 0;
                if (e < A.n_expert) gg_range(A.off, e, A.n_expert, A.M, &s, &t);
                const bool nz = e < A.n_expert && t > s;
                const uint32_t bal = gg_ballot32((int)threadIdx.x, nz);
                if (nz) live[cnt + __builtin_popcount(bal & ((1u << lane) - 1u))] = e;
                cnt += __builtin_popcount(bal);
            }
            if (lane == 0) s_nlive = cnt;
        }
        __syncthreads();
        n_items = s_nlive * A.ipe;
    } else {
        __syncthreads();
    }
    int cur_e = -1, cur_p = -1;
    for (int it = (int)blockIdx.x; it < n_items; it += (int)gridDim.x) {
        int e = 0, ri = it, rs = 0, re = A.M;
        const uint8_t* wb = A.w;
        if constexpr (MOE) {
            e = live[it / A.ipe];
            ri = it - (it / A.ipe) * A.ipe;
            gg_range(A.off, e, A.n_expert, A.M, &rs, &re);
            wb = A.wtab ? A.wtab[e] : A.w + (long long)e * A.w_es;
        }
        const int rg0 = ri * A.rgpi, rg1 = min(rg0 + A.rgpi, nrg);
        for (int p0 = rs; p0 < re; p0 += A.XM) {
            const int mc = min(A.XM, re - p0);
            const bool whole = mc <= A.XLM;
            if (whole && (cur_e != e || cur_p != p0)) {
                lds_barrier();
                gg_stage<MOE, kGgThreads>(A, xs, p0, mc, 0, A.K, A.XR);
                lds_barrier();
                cur_e = e;
                cur_p = p0;
            }
            uint32_t livem = (1u << mc) - 1u;
            if constexpr (MOE) {
                livem = 0;
                for (int m = 0; m < mc; ++m)
                    if (gg_moe_tok(A.sorted, p0 + m, A.top_k, A.a_sorted, A.AR) >= 0) livem |= 1u << m;
            }
            for (int rg = rg0; rg < rg1; ++rg) {
                const int n = rg * RG + wave;
                const bool active = n < A.N;            /* wave-uniform */
                const uint8_t* wr = wb + (long long)(active ? n : 0) * A.w_ld;
                Z acc[kGgXM];
#pragma unroll
                for (int m = 0; m < kGgXM; ++m) acc[m] = Z{};
                if (whole) {
                    if (active) gg_row_cr<T>(wr, xs, A.XR, 0, 0, UK, mc, lane, tab, acc);
                } else {
                    for (int k0 = 0; k0 < A.K; k0 += A.KC) {
                        const int k1 = min(k0 + A.KC, A.K);
                        lds_barrier();
                        gg_stage<MOE, kGgThreads>(A, xs, p0, mc, k0, k1, XRC);
                        lds_barrier();
                        if (active) gg_row_cr<T>(wr, xs, XRC, k0, k0 / Q::QK * Q::UPB, k1 / Q::QK * Q::UPB, mc, lane, tab, acc);
                    }
                    cur_e = -1;
                }
                if (!active) continue;
#pragma unroll
                for (int m = 0; m < kGgXM; ++m) {
                    if (m >= mc) continue;
                    const bool on = (livem >> m) & 1u;
                    const Z z = gg_cr_wave(acc[m]);
                    OT* yp = (OT*)A.y + (long long)(p0 + m) * A.y_ld + n;
                    if constexpr (F32) {
                        float v;
                        if (!g4r_cr::cert_f32(z, nb, v) && on)            /* the same bits in every lane: wave-uniform */
                            v = g4r_cr::final_f32(gg_row_cr64<T>(wr, gg_xrow<MOE>(A, p0 + m), UK, lane, tab));
                        if (lane == 0) *yp = on ? v : 0.0f;
                    } else {
                        uint16_t v;
                        if (!g4r_cr::cert_bf16(z, nb, v) && on)
                            v = g4r_cr::final_bf16(gg_row_cr64<T>(wr, gg_xrow<MOE>(A, p0 + m), UK, lane, tab));
                        if (lane == 0) *yp = on ? v : (uint16_t)0;
                    }
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
    }
}

template <int T, class CH>
int gg_launch_cr_t(RadStream s, bool moe, bool f32out, const GgGemvArgs& A, unsigned grid, unsigned lds) {
    if (moe) return R4D_EMIT(s, (gg_gemv_cr_kernel<T, true, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    if (f32out) return R4D_EMIT(s, (gg_gemv_cr_kernel<T, false, float, CH>), dim3(grid), dim3(kGgThreads), lds, A);
    return R4D_EMIT(s, (gg_gemv_cr_kernel<T, false, uint16_t, CH>), dim3(grid), dim3(kGgThreads), lds, A);
}
int gg_launch_cr(RadStream s, int ty, bool moe, bool f32out, const GgGemvArgs& A, unsigned grid, unsigned lds, bool chain) {
#define GG_CALL_CR(T) case T: return chain ? gg_launch_cr_t<T, r4dchain>(s, moe, f32out, A, grid, lds) \
                                           : gg_launch_cr_t<T, R4dUnchained>(s, moe, f32out, A, grid, lds);
    switch (ty) {
    GG_CALL_CR(GG_Q4_K) GG_CALL_CR(GG_IQ4_XS) GG_CALL_CR(GG_IQ2_S) GG_CALL_CR(GG_IQ3_S) GG_CALL_CR(GG_Q2_0)
    GG_CALL_CR(GG_Q1_0) GG_CALL_CR(GG_Q2_K)
    GG_CALL_CR(GG_IQ4_NL) GG_CALL_CR(GG_IQ2_XXS) GG_CALL_CR(GG_IQ2_XS) GG_CALL_CR(GG_IQ1_M) GG_CALL_CR(GG_Q3_K)
    GG_CALL_CR(GG_Q4_0) GG_CALL_CR(GG_Q5_0) GG_CALL_CR(GG_Q5_K) GG_CALL_CR(GG_Q6_K) GG_CALL_CR(GG_F32)
#ifdef G4R_I8
    GG_CALL_CR(GG_IQ3_XXS)
#endif
    default: return R4D_NO(RAD_E_DTYPE);
    }
#undef GG_CALL_CR
}
