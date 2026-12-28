/* The int8 expert kernel with its waits taken out (G4R_I8_LEAN=1); included by g4r_kernels.hip after gg_i8_kernel. The same bits:
 * each row's staging, dot, multiply-add order and wave sum are g4r_i8_body.inc's. What differs is what a block waits for.
 *
 * gg_i8_kernel makes about sixteen dependent trips to memory before its first weight load (iq2_s, 256 experts, a slot of two rows):
 * the table in two rounds, the expert scan 32 experts at a time by one wave (eight rounds, sixteen at 512 experts), the expert's
 * range, its pointer, the row's slot, the row, then each slot again to see whether it is live. Here there are four:
 *   1. the table before the chain wait (it depends on no launch in front), all its loads together; the scan by all eight waves,
 *      256 experts a round, one bit an expert in LDS, and the item's expert found from the bits;
 *   2. the range and the pointer together;  3. the slots, kept for the live test;  4. the token rows.
 * Then the pass runs in a body built for its one or two token rows, so no row tests stay in the weight loop; a lane past the
 * row's end computes on the last unit and drops the result; and the downs (three rows a wave, G4R_I8_TRI's shape) hold their
 * activations in registers too, so no weight row reads LDS for them. K up to 3072 for the gate_up types, 1024 for the downs;
 * aligned token rows only (the launch checks). */
constexpr bool gg_i8_lean_type(int ty) { return gg_i8_up(ty) || ty == GG_Q2_0 || ty == GG_IQ4_NL; }

template <int T>
__device__ __forceinline__ void gg_load_table_once(uint8_t* lds) {
    constexpr int TB = Gg<T>::TB, NR = (TB + 4095) / 4096;           /* rounds of 256 threads x 16 bytes */
    if constexpr (I8U<T>::PERM || T == GG_IQ4_NL) {}   /* no table in these dots */
    else if constexpr (NR <= 1) gg_load_table<T>(lds);
    else {
        static_assert(TB % 4096 == 0, "whole rounds");
        const r4d_u32x4* src = (T == GG_IQ2_S) ? (const r4d_u32x4*)(const void*)kGgIq2sGrid
                             : (T == GG_IQ2_XS) ? (const r4d_u32x4*)(const void*)kQgIq2xsGrid
                                                : (const r4d_u32x4*)(const void*)kQgIq1GridP1;
        static_assert(T == GG_IQ2_S || T == GG_IQ2_XS || T == GG_IQ1_M, "a table of more than one round");
        r4d_u32x4 v[NR];
#pragma unroll
        for (int i = 0; i < NR; ++i) v[i] = src[(int)threadIdx.x + 256 * i];
#pragma unroll
        for (int i = 0; i < NR; ++i) ((r4d_u32x4*)lds)[(int)threadIdx.x + 256 * i] = v[i];
    }
}

/* One pass of MC token rows over the item's row groups. up: one weight row a wave, three units a lane. Else: three rows, one unit. */
template <int TY, int MC, int BT, int NU>
__device__ __forceinline__ void gg_i8_lean_pass(const GgGemvArgs& A, const uint8_t* wb, int rg0, int rg1, int p0, uint32_t livem,
                                                int lane, int wave, const uint8_t* smem) {
    using Q = Gg<TY>;
    constexpr bool kUp = gg_i8_up(TY);
    /* Two token rows over three units: holding the activations too takes 158 registers (iq2_s), so those are read from LDS and the
     * units decoded one after the other. */
    constexpr bool kHold = !(kUp && MC > 1) || NU == 2;
    constexpr bool kSeq = TY == GG_IQ2_S || TY == GG_IQ3_S || TY == GG_IQ1_M;   /* or a decode of all three at once: 156, 121, 131 */
    constexpr int NF = kUp ? NU : 1, NJ = kUp ? 1 : 3, NRW = Q::NR > 4 ? Q::NR : 4;
    const uint32_t* grid = (const uint32_t*)smem;
    const int ng = A.K / 32, UK = ng;
    const uint8_t* xq = smem + A.x_off;
    const float* sx = (const float*)(smem + A.x_off + 2 * A.K);
    const int* sq = (const int*)(smem + A.x_off + 2 * A.K + 8 * (A.K / 32));
    float hsx[NF][MC];
    int hsq[NF][MC];
    r4d_u32x4 hx[NF][MC][2];
#pragma unroll
    for (int F = 0; F < NF; ++F) {
        const int Vc = min(lane + 32 * F, UK - 1);
#pragma unroll
        for (int m = 0; m < MC; ++m) {
            hsx[F][m] = sx[m * ng + Vc];
            hsq[F][m] = 0;
            if constexpr (I8U<TY>::PERM) hsq[F][m] = sq[m * ng + Vc];
            if constexpr (kHold) {
                const r4d_u32x4* q = (const r4d_u32x4*)(const void*)(xq + m * A.K + 32 * Vc);
                hx[F][m][0] = q[0];
                hx[F][m][1] = q[1];
            }
        }
    }
    for (int rg = rg0; rg < rg1; rg += NJ) {
        if (rg * 8 + wave >= A.N) break;
        uint32_t raw[NJ][NF][NRW];
        int nr[NJ];
        bool ok[NJ];                                                 /* wave-uniform */
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            nr[j] = (rg + j) * 8 + wave;
            ok[j] = rg + j < rg1 && nr[j] < A.N;
            const uint8_t* wr = wb + (long long)(ok[j] ? nr[j] : nr[0]) * A.w_ld;
#pragma unroll
            for (int F = 0; F < NF; ++F) {
                const int Vc = min(lane + 32 * F, UK - 1);
                Q::template load<false>(wr + (long long)(Vc / Q::UPB) * Q::BB, Vc % Q::UPB, raw[j][F]);
            }
        }
        float acc[NJ][MC];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
#pragma unroll
            for (int m = 0; m < MC; ++m) acc[j][m] = 0.0f;
#pragma unroll
            for (int F = 0; F < NF; ++F) {
                if ((!kHold || kSeq) && F > 0) __builtin_amdgcn_sched_barrier(0);
                const int V = lane + 32 * F, Vc = min(V, UK - 1);
                uint32_t xw[MC][8];
                const uint32_t* xp[MC];
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    if constexpr (!kHold) {
                        const r4d_u32x4* q = (const r4d_u32x4*)(const void*)(xq + m * A.K + 32 * Vc);
                        hx[F][m][0] = q[0];
                        hx[F][m][1] = q[1];
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) xw[m][i] = hx[F][m][i >> 2][i & 3];
                    xp[m] = xw[m];
                }
                float part[MC];
#pragma unroll
                for (int m = 0; m < MC; ++m) part[m] = 0.0f;
                I8U<TY>::template dot<MC, BT>(raw[j][F], Vc % Q::UPB, grid, xp, hsq[F], MC, part);
#pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const float t = acc[j][m] + hsx[F][m] * part[m];
                    acc[j][m] = V < UK ? t : acc[j][m];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            if (!ok[j]) continue;
#pragma unroll
            for (int m = 0; m < MC; ++m) {
                const float v = g4r_wave_sum(acc[j][m]);
                if (lane == 0) gg_put((uint16_t*)A.y + (long long)(p0 + m) * A.y_ld + nr[j], ((livem >> m) & 1u) ? v : 0.0f);
            }
        }
    }
}

/* BT: G4R_I8_BITS. NU: units a lane of the gate_up types, 3, or 2 for K up to 2048 (G4R_I8_U2: at K = 1536 the third unit was loaded,
 * decoded and dropped by every lane; two units also leave room to hold two token rows). The same bits. */
template <int TY, class CH, int BT = 0, int NU = 3>
__global__ __launch_bounds__(kGgThreads) void gg_i8_lean_kernel(GgGemvArgs A) {
    if constexpr (g4r_built(TY)) {
    static_assert(gg_i8_lean_type(TY), "a type with an int8 dot and a hold shape");
    constexpr int RM = 2;                                            /* token rows a pass */
    extern __shared__ __attribute__((aligned(16))) uint8_t gg_smem[];
    if (CH::on) gg_scalar_flush();                                   /* the argument slot is reused: before any scalar load */
    gg_load_table_once<TY>(gg_smem);
    if (CH::on) r4d_chain_wait();
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    uint32_t* bits = (uint32_t*)(gg_smem + A.live_off);              /* bit e: expert e has rows */
    uint8_t* xq = gg_smem + A.x_off;
    float* sx = (float*)(gg_smem + A.x_off + RM * A.K);
    int* sq = (int*)(gg_smem + A.x_off + RM * A.K + 4 * RM * (A.K / 32));
    const int ng = A.K / 32, nrg = (A.N + 7) / 8, ne = A.n_expert, T = A.M;
    /* gg_range on loaded offsets (off has ne + 1 of them, checked at launch). */
    auto range = [&](int e, int o0, int o1, int& s, int& t) {
        int a = e == 0 ? 0 : o0, b = e == ne - 1 ? T : o1;
        a = a < 0 ? 0 : (a > T ? T : a);
        b = b < a ? a : (b > T ? T : b);
        s = a;
        t = b;
    };
    for (int e0 = wave * 32; e0 < ne; e0 += kGgThreads) {
        const int e = min(e0 + lane, ne - 1);
        int s, t;
        range(e, A.off[e], A.off[e + 1], s, t);
        const uint32_t w = gg_ballot32(tid, t > s && e0 + lane < ne);
        if (lane == 0) bits[e0 >> 5] = w;
    }
    lds_barrier();
    const int nw = (ne + 31) / 32;
    const uint32_t mk0 = bits[lane < nw ? lane : 0], mk = lane < nw ? mk0 : 0u;
    const uint32_t cn = (uint32_t)__builtin_popcount(mk), pre = r4d_wave_prefix_u32(cn, lane);
    const int n_items = (int)__builtin_amdgcn_readlane((int)pre, 31) * A.ipe;
    for (int it = (int)blockIdx.x; it < n_items; it += (int)gridDim.x) {
        const int k = it / A.ipe, ri = it - k * A.ipe;
        /* The k-th expert with rows: the word it is in, then its bit. */
        const int wd = __builtin_ctz(gg_ballot32(tid, (uint32_t)k < pre));
        uint32_t ms = (uint32_t)__builtin_amdgcn_readlane((int)mk, wd);
        for (int n = k - (__builtin_amdgcn_readlane((int)pre, wd) - __builtin_popcount(ms)); n > 0; --n) ms &= ms - 1u;
        const int e = 32 * wd + __builtin_ctz(ms);
        const int o0 = A.off[e], o1 = A.off[e + 1];
        const uint8_t* wb = A.wtab ? A.wtab[e] : A.w + (long long)e * A.w_es;
        int rs, re;
        range(e, o0, o1, rs, re);
        rs = __builtin_amdgcn_readfirstlane(rs);
        re = __builtin_amdgcn_readfirstlane(re);
        const int rg0 = ri * A.rgpi, rg1 = min(rg0 + A.rgpi, nrg);
        for (int p0 = rs; p0 < re; p0 += RM) {
            const int mc = min(RM, re - p0);
            const int fl[RM] = { __builtin_amdgcn_readfirstlane(A.sorted[p0]), __builtin_amdgcn_readfirstlane(A.sorted[p0 + mc - 1]) };
            uint32_t livem = 0;
            const uint16_t* xr[RM];
#pragma unroll
            for (int m = 0; m < RM; ++m) {                           /* gg_moe_tok; a dropped slot stages row 0 and writes zeros */
                const int tok = A.a_sorted ? min(p0 + m, re - 1) : (fl[m] < 0 ? 0 : fl[m]) / A.top_k;
                const bool on = fl[m] >= 0 && tok < A.AR;
                livem |= (on ? 1u : 0u) << m;
                xr[m] = A.x + (long long)(on ? tok : 0) * A.x_ld;
            }
            lds_barrier();                                           /* the pass before is read */
            if (tid < mc * ng) {                                     /* 2 x K / 32 is at most 192 */
                const int m = tid >= ng ? 1 : 0, g = tid - m * ng;
                const gg_gu128 xs = (gg_gu128)(const void*)((m ? xr[1] : xr[0]) + g * 32);
                r4d_u32x4 xw[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) xw[c] = xs[c];
                float v[32];
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    const uint32_t q = xw[c >> 2][c & 3];
                    v[2 * c] = bf16w_lo(q);
                    v[2 * c + 1] = bf16w_hi(q);
                }
                float am = 0.0f;
#pragma unroll
                for (int c = 0; c < 32; ++c) am = fmaxf(am, fabsf(v[c]));
                const float inv = am >= 0x1p-121f ? 127.0f / am : 0.0f;   /* see g4r_i8_body.inc */
                sx[m * ng + g] = am / 127.0f;
                int qv[32];
                int qs = 0;
#pragma unroll
                for (int c = 0; c < 32; ++c) {
                    const int q = (int)__builtin_rintf(v[c] * inv);
                    qv[c] = q > 127 ? 127 : q < -127 ? -127 : q;
                    qs += qv[c];
                }
                if constexpr (I8U<TY>::PERM) sq[m * ng + g] = qs;
                r4d_u32x4 d[2];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    uint32_t w = 0;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int src = gg_i8_src<I8U<TY>::PERM>(c, t);
                        w |= ((uint32_t)qv[src] & 0xffu) << (8 * t);
                    }
                    d[c >> 2][c & 3] = w;
                }
                r4d_u32x4* dst = (r4d_u32x4*)(void*)(xq + m * A.K + g * 32);
                dst[0] = d[0];
                dst[1] = d[1];
            }
            lds_barrier();
            if (mc == 2) gg_i8_lean_pass<TY, 2, BT, NU>(A, wb, rg0, rg1, p0, livem, lane, wave, gg_smem);
            else gg_i8_lean_pass<TY, 1, BT, NU>(A, wb, rg0, rg1, p0, livem, lane, wave, gg_smem);
        }
    }
    if (CH::on) r4d_chain_done();
    }
}
