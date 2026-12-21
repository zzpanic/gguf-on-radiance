/* gg_i8_kernel's body (g4r_kernels.hip). It had a second user, the CU-mode twin (C1, dropped, docs/attempts); kept in
 * a file of its own, as g4r_gemv_body.inc is, so the kernel compiles to the instructions it had. */
    using Q = Gg<TY>;
    constexpr bool kUp = gg_i8_up(TY);
    constexpr bool kWide = kUp && (OPT & kI8Wide) != 0;
    constexpr bool kTri = (TY == GG_Q2_0 || TY == GG_IQ4_NL) && (OPT & kI8Tri) != 0;
    constexpr int kKeep = kUp ? (OPT >> kI8HoldShift) & 3 : 0;   /* B19 hold form */
    static_assert(((OPT >> kI8HoldShift) & 3) == 0 || kKeep != 0, "B19: gate_up types");
    static_assert(kKeep != 2, "B19: hold form 2 lost (docs/attempts)");
    static_assert((OPT & ~(kI8Wide | kI8Tri | kI8Uni | (3 << kI8HoldShift) | kI8K4)) == 0, "no other forms are left");
    constexpr int NRW = Q::NR > 4 ? Q::NR : 4;
    constexpr int RM = 2;                              /* token rows a pass */
    /* kI8K4: the 32-value units a lane takes of a weight row, lane + 32 F: three reach K = 3072, four K = 4096. */
    constexpr int NF = (OPT & kI8K4) ? 4 : 3;
    static_assert(NF == 3 || (kUp && !kTri), "kI8K4: gate_up types, WIDE and the hold forms only");
    if (CH::on) r4d_chain_wait();
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    __shared__ int s_nlive;
    constexpr bool kUni = (OPT & kI8Uni) != 0;
    const int tid = (int)threadIdx.x, lane = tid & 31;
    /* G10: a wave32's tid >> 5 is the same in every lane; say so, and the row address stays scalar. */
    const int wave = kUni ? __builtin_amdgcn_readfirstlane(tid >> 5) : tid >> 5;
    gg_load_table<TY>(gg_smem);
    const uint32_t* grid = (const uint32_t*)gg_smem;
    int* live = (int*)(gg_smem + A.live_off);
    uint8_t* xq = gg_smem + A.x_off;
    float* sx = (float*)(gg_smem + A.x_off + RM * A.K);
    int* sq = (int*)(gg_smem + A.x_off + RM * A.K + 4 * RM * (A.K / 32));
    const int ng = A.K / 32, UK = A.K / 32, nrg = (A.N + 7) / 8;
    {
        if (wave == 0) {
            int cnt = 0;
            for (int e0 = 0; e0 < A.n_expert; e0 += 32) {
                const int e = e0 + lane;
                int s0 = 0, t0 = 0;
                if (e < A.n_expert) gg_range(A.off, e, A.n_expert, A.M, &s0, &t0);
                const bool nz = e < A.n_expert && t0 > s0;
                const uint32_t bal = gg_ballot32(tid, nz);
                if (nz) live[cnt + __builtin_popcount(bal & ((1u << lane) - 1u))] = e;
                cnt += __builtin_popcount(bal);
            }
            if (lane == 0) s_nlive = cnt;
        }
    }
    __syncthreads();
    const int n_items = s_nlive * A.ipe;
    for (int it = (int)blockIdx.x; it < n_items; it += (int)gridDim.x) {
        const int e = kUni ? __builtin_amdgcn_readfirstlane(live[it / A.ipe]) : live[it / A.ipe];
        const int ri = it - (it / A.ipe) * A.ipe;
        int rs, re;
        gg_range(A.off, e, A.n_expert, A.M, &rs, &re);
        if constexpr (kUni) { rs = __builtin_amdgcn_readfirstlane(rs); re = __builtin_amdgcn_readfirstlane(re); }
        const uint8_t* wb = A.wtab ? A.wtab[e] : A.w + (long long)e * A.w_es;
        const int rg0 = ri * A.rgpi, rg1 = min(rg0 + A.rgpi, nrg);
        for (int p0 = rs; p0 < re; p0 += RM) {
            const int mc = min(RM, re - p0);
            lds_barrier();
            for (int idx = tid; idx < mc * ng; idx += kGgThreads) {
                const int m = idx / ng, g = idx - m * ng;
                const uint16_t* xr = gg_xrow<true>(A, p0 + m);
#ifdef G4R_I8_SKIPQ
                /* TIMING ONLY, never in a served build (plan 0n, T5): the gate_up staging as a copy of rows already
                 * quantised elsewhere, 32 bytes a group from the activation row read as int8, one scale and no sum.
                 * The output is wrong; tests/quant_cost.sh times it against the kernel as it is. */
                if constexpr (kUp) {
                    uint32_t q8[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
                    if (xr) __builtin_memcpy(q8, xr + g * 16, 32);
                    uint32_t* dst = (uint32_t*)(xq + m * A.K + g * 32);
#pragma unroll
                    for (int c = 0; c < 8; ++c) dst[c] = q8[c];
                    sx[m * ng + g] = 1.0f / 127.0f;
                    sq[m * ng + g] = 0;
                    continue;
                }
#endif
                float v[32];
                if (xr) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) gg_x8(xr + g * 32 + 8 * c, A.x_al != 0, v + 8 * c);
                } else {
#pragma unroll
                    for (int c = 0; c < 32; ++c) v[c] = 0.0f;
                }
                float am = 0.0f;
#pragma unroll
                for (int c = 0; c < 32; ++c) am = fmaxf(am, fabsf(v[c]));
                /* Below 2^-121, 127 / am overflows to infinity and v * inv to infinity or NaN, whose conversion to int
                 * is undefined: such a group quantises to zeros (boosts, INVARIANTS r549). It contributes under 1e-35
                 * either way, so no real activation's bits move. */
                const float inv = am >= 0x1p-121f ? 127.0f / am : 0.0f;
                sx[m * ng + g] = am / 127.0f;
                int qv[32];
                int qs = 0;
#pragma unroll
                for (int c = 0; c < 32; ++c) {
                    const int q = (int)__builtin_rintf(v[c] * inv);
                    qv[c] = q > 127 ? 127 : q < -127 ? -127 : q;
                    qs += qv[c];
                }
                sq[m * ng + g] = qs;
                uint32_t* dst = (uint32_t*)(xq + m * A.K + g * 32);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint32_t w = 0;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int src = I8U<TY>::PERM ? (c >> 2) * 16 + 4 * t + (c & 3) : 4 * c + t;
                        w |= ((uint32_t)qv[src] & 0xffu) << (8 * t);
                    }
                    dst[c] = w;
                }
            }
            lds_barrier();
            uint32_t livem = 0;
            for (int m = 0; m < mc; ++m)
                if (gg_moe_tok(A.sorted, p0 + m, A.top_k, A.a_sorted, A.AR) >= 0) livem |= 1u << m;
            if constexpr (kTri) {   /* three rows a wave (see kI8Tri) */
                if (UK <= 32) {                       /* block-uniform */
                    for (int rg = rg0; rg < rg1; rg += 3) {
                        int nr[3];
                        bool ok[3];                   /* wave-uniform */
#pragma unroll
                        for (int j = 0; j < 3; ++j) {
                            nr[j] = (rg + j) * 8 + wave;
                            ok[j] = rg + j < rg1 && nr[j] < A.N;
                        }
                        if (!ok[0]) continue;
                        const int V = lane, Vc = V < UK ? V : UK - 1;   /* idle lanes load a unit they do not use */
                        uint32_t r3[3][Q::NR > 4 ? Q::NR : 4];
#pragma unroll
                        for (int j = 0; j < 3; ++j)
                            Q::template load<false>(wb + (long long)(ok[j] ? nr[j] : nr[0]) * A.w_ld + (long long)(Vc / Q::UPB) * Q::BB, Vc % Q::UPB, r3[j]);
                        float acc[3][RM] = {};
                        if (V < UK) {
                            const uint32_t* xp[RM];
                            int isum[RM];
#pragma unroll
                            for (int m = 0; m < RM; ++m) { xp[m] = (const uint32_t*)(xq + m * A.K + 32 * V); isum[m] = sq[m * ng + V]; }
#pragma unroll
                            for (int j = 0; j < 3; ++j) {
                                if (!ok[j]) continue;
                                float part[RM] = {};
                                I8U<TY>::template dot<RM>(r3[j], V % Q::UPB, grid, xp, isum, mc, part);
#pragma unroll
                                for (int m = 0; m < RM; ++m)
                                    if (m < mc) acc[j][m] += sx[m * ng + V] * part[m];
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 3; ++j) {
                            if (!ok[j]) continue;
#pragma unroll
                            for (int m = 0; m < RM; ++m) {
                                if (m >= mc) continue;
                                const float v = r4d_wave_sum(acc[j][m]);
                                if (lane == 0)
                                    gg_put((uint16_t*)A.y + (long long)(p0 + m) * A.y_ld + nr[j], ((livem >> m) & 1u) ? v : 0.0f);
                            }
                        }
                    }
                    continue;
                }
            }
            /* B19 (kKeep): the scales and activations this lane's units read, loaded once for the pass. */
            constexpr int KF = kKeep >= 3 ? NF : 0;     /* units whose activations are held */
            float hsx[NF][RM];
            uint32_t hx[KF > 0 ? KF : 1][RM][8];
            int hsq[NF][RM];                           /* q2_0 (PERM): the activation sums, held as the scales are */
            if constexpr (kKeep > 0 && I8U<TY>::PERM) {
#pragma unroll
                for (int F = 0; F < NF; ++F) {
                    const int V = lane + 32 * F;
#pragma unroll
                    for (int m = 0; m < RM; ++m) hsq[F][m] = V < UK && m < mc ? sq[m * ng + V] : 0;
                }
            }
            if constexpr (kKeep > 0) {
#pragma unroll
                for (int F = 0; F < NF; ++F) {
                    const int V = lane + 32 * F;
#pragma unroll
                    for (int m = 0; m < RM; ++m) hsx[F][m] = V < UK && m < mc ? sx[m * ng + V] : 0.0f;
                }
#pragma unroll
                for (int F = 0; F < KF; ++F) {
                    const int V = lane + 32 * F;
#pragma unroll
                    for (int m = 0; m < RM; ++m) {
                        const uint32_t* xs = (const uint32_t*)(xq + m * A.K + 32 * V);
#pragma unroll
                        for (int i = 0; i < 8; ++i) hx[F][m][i] = V < UK && m < mc ? xs[i] : 0u;
                    }
                }
            }
            for (int rg = rg0; rg < rg1; ++rg) {
                const int n = rg * 8 + wave;
                if (n >= A.N) continue;
                const uint8_t* wr = wb + (long long)n * A.w_ld;
                uint32_t raw[NF][NRW];
#pragma unroll
                for (int F = 0; F < NF; ++F) {
                    const int V = lane + 32 * F, Vc = kWide && V >= UK ? UK - 1 : V;
                    if (kWide || V < UK) Q::template load<false>(wr + (long long)(Vc / Q::UPB) * Q::BB, Vc % Q::UPB, raw[F]);
                }
                float acc[RM] = {};
#pragma unroll
                for (int F = 0; F < NF; ++F) {
                    const int V = lane + 32 * F;
                    if (V >= UK) continue;
                    const uint32_t* xp[RM];
                    int isum[RM];
#pragma unroll
                    for (int m = 0; m < RM; ++m) { xp[m] = (const uint32_t*)(xq + m * A.K + 32 * V); isum[m] = sq[m * ng + V]; }
                    if constexpr (kKeep > 0 && I8U<TY>::PERM) {
#pragma unroll
                        for (int m = 0; m < RM; ++m) isum[m] = hsq[F][m];
                    }
                    if constexpr (KF > 0) {
                        if (F < KF) {
#pragma unroll
                            for (int m = 0; m < RM; ++m) xp[m] = hx[F < KF ? F : 0][m];
                        }
                    }
                    float part[RM] = {};
                    I8U<TY>::template dot<RM>(raw[F], V % Q::UPB, grid, xp, isum, mc, part);
#pragma unroll
                    for (int m = 0; m < RM; ++m)
                        if (m < mc) acc[m] += (kKeep > 0 ? hsx[F][m] : sx[m * ng + V]) * part[m];
                }
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    if (m >= mc) continue;
                    const float v = r4d_wave_sum(acc[m]);
                    if (lane == 0) gg_put((uint16_t*)A.y + (long long)(p0 + m) * A.y_ld + n, ((livem >> m) & 1u) ? v : 0.0f);
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
