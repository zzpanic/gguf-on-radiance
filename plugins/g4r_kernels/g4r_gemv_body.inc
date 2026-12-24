/* gg_gemv_kernel's body (g4r_kernels.hip). It had a second user, the folded forms (G3, dropped, docs/attempts); kept in
 * a file of its own so the kernel compiles to the instructions it had: the same function, its argument the same
 * by-value kernel argument. */
    using Q = Gg<T>;
    if (CH::on) r4d_chain_wait();
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    __shared__ int s_nlive;
    const int tid = (int)threadIdx.x, lane = tid & 31;
    const int wave = (PF & kGvUni) ? __builtin_amdgcn_readfirstlane(tid >> 5) : tid >> 5;   /* G4R_GV_UNI: uniform, the same value */
    if constexpr ((PF & kGvDot) && gg_iq4_type<T>()) gg_load_iq4_pairs(gg_smem);
    else gg_load_table<T>(gg_smem);
    const void* tab = gg_smem;
    int* live = (int*)(gg_smem + A.live_off);
    float* xs = (float*)(gg_smem + A.x_off);
    constexpr int RG = GW * RPW;                    /* GW: the kernel's waves a block */
    const int nrg = (A.N + RG - 1) / RG;
    const int UK = A.K / Q::QK * Q::UPB;              /* units a row */
    const int XRC = (PF & kGvDot) ? gg_xr16(A.KC) : A.KC + A.KC / 8;                  /* floats a chunked row */
    int n_items = A.ipe;
    if constexpr (MOE) {
        /* The experts with rows, in ascending order. */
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
    int cur_e = -1, cur_p = -1;                       /* the rows the LDS buffer holds whole */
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
            const bool whole = mc <= A.XLM;            /* block-uniform */
            if (whole && (cur_e != e || cur_p != p0)) {
                lds_barrier();
                if constexpr (PF & kGvDot) gg_stage16<GW * 32>(A, xs, p0, mc, 0, A.K, A.XR);
                else gg_stage<MOE, GW * 32, (PF & kGvFact) != 0>(A, xs, p0, mc, 0, A.K, A.XR);
                lds_barrier();
                cur_e = e;
                cur_p = p0;
            }
            /* The pass's live rows (a dropped slot writes zeros), read once, not a row group. */
            uint32_t livem = (1u << mc) - 1u;
            if constexpr (MOE) {
                livem = 0;
                for (int m = 0; m < mc; ++m)
                    if (gg_moe_tok(A.sorted, p0 + m, A.top_k, A.a_sorted, A.AR) >= 0) livem |= 1u << m;
            }
            for (int rg = rg0; rg < rg1; ++rg) {
                const int n0 = rg * RG + wave * RPW;
                const bool active = n0 < A.N;          /* wave-uniform */
                float acc[RPW][kGgXM];
#pragma unroll
                for (int r = 0; r < RPW; ++r)
#pragma unroll
                    for (int m = 0; m < kGgXM; ++m) acc[r][m] = 0.0f;
                if (whole) {
                    if (active) gg_row<T, RPW, PF>(A, wb, xs, A.XR, 0, 0, UK, n0, mc, lane, tab, acc);
                } else {
                    /* The pass's rows do not fit whole: K in chunks, restaged a row group (every
                     * wave takes part in the barriers). */
                    for (int k0 = 0; k0 < A.K; k0 += A.KC) {
                        const int k1 = min(k0 + A.KC, A.K);
                        lds_barrier();
                        if constexpr (PF & kGvDot) gg_stage16<GW * 32>(A, xs, p0, mc, k0, k1, XRC);
                        else gg_stage<MOE, GW * 32, (PF & kGvFact) != 0>(A, xs, p0, mc, k0, k1, XRC);
                        lds_barrier();
                        if (active)
                            gg_row<T, RPW, PF>(A, wb, xs, XRC, k0, k0 / Q::QK * Q::UPB, k1 / Q::QK * Q::UPB,
                                           n0, mc, lane, tab, acc);
                    }
                    cur_e = -1;
                }
                if (!active) continue;
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const int n = n0 + r;
                    if (n >= A.N) continue;
#pragma unroll
                    for (int m = 0; m < kGgXM; ++m) {
                        if (m >= mc) continue;
                        const float v = g4r_wave_sum(acc[r][m]);
                        if (lane == 0)
                            gg_put((OT*)A.y + (long long)(p0 + m) * A.y_ld + n, ((livem >> m) & 1u) ? v : 0.0f);
                    }
                }
            }
        }
    }
    if (CH::on) r4d_chain_done();
