/* gemv_bench -- time g4r's dense decode rows (gemm_nt_ggml at 1-48 token rows, gg_gemv_kernel) through the server's
 * own entry point (g4r_gemm_nt_ggml), outside the server, with a checksum. (It also compared B6's and RPW1's forms,
 * which lost and are gone: docs/attempts.)
 *   gemv_bench TYPE N K M                e.g. q4_K 6144 2560 1
 * TYPE: any dense type of tests/block_scales.h. Random blocks of the real shape with small f16 scales; enough copies of the weight that
 * a launch reads one the Infinity Cache does not hold (>= 256 MB in all, a fresh copy a launch); four activation
 * sets of gaussian bf16. It prints
 *   checksum HASH  (FNV-1a over the bf16 outputs of the four activation sets on two weight copies)
 * with BENCH_REF=1 (every type but the iq2 and iq1 grids and iq3_xxs), the error of the first 64 weight rows against a double-precision sum on the CPU,
 * decoded by llama.cpp's formulas: rms and max of |y - ref| over the rms of ref (bf16 rounding alone is about 1e-3);
 * with BENCH_ROWS=1, how many outputs change when each token row is launched alone (should be 0);
 * then the median, min and max microseconds a launch and GB/s at the median. Built by tests/gemv_bench.sh. */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <string>
#include <vector>
#include "g4r_wmma.h"
#include "block_scales.h"
#include "grid_iq3s.h"

extern "C" int g4r_gemm_nt_ggml(const RadArgs* a, RadStream s);
extern "C" int g4r_logits_gemm_ggml(const RadArgs* a, RadStream s);

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

static double h2d(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e ? std::ldexp(1.0 + m / 1024.0, e - 15) : std::ldexp((double)m, -24);
    return h & 0x8000 ? -v : v;
}
/* One 256-value K-quant block as doubles, by ggml-quants.c's dequantize_row_q{4,5,6}_K. False: another type. */
static bool ref_block(const std::string& ty, const uint8_t* b, double* y) {
    auto u16 = [](const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); };
    if (ty == "q6_K") {
        const double d = h2d(u16(b + 208));
        for (int i = 0; i < 256; ++i) {
            const int h = i / 128, j = i % 128, q = j / 32, l = j % 32;
            const int nib = (b[64 * h + 32 * (q & 1) + l] >> (q >= 2 ? 4 : 0)) & 15, hb = (b[128 + 32 * h + l] >> (2 * q)) & 3;
            y[i] = d * (int8_t)b[192 + i / 16] * ((nib | (hb << 4)) - 32);
        }
        return true;
    }
    static const int kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    if (ty == "iq4_xs") {
        const double d = h2d(u16(b));
        for (int i = 0; i < 256; ++i) {
            const int s = i / 32, l = i % 32;
            const int ls = ((b[4 + s / 2] >> (4 * (s & 1))) & 15) | (((u16(b + 2) >> (2 * s)) & 3) << 4);
            y[i] = d * (ls - 32) * kv[(b[8 + 16 * s + l % 16] >> (l < 16 ? 0 : 4)) & 15];
        }
        return true;
    }
    if (ty == "iq4_nl") {                                /* eight 32-value blocks */
        for (int i = 0; i < 256; ++i) {
            const uint8_t* e = b + 18 * (i / 32);
            y[i] = h2d(u16(e)) * kv[(e[2 + i % 16] >> (i % 32 < 16 ? 0 : 4)) & 15];
        }
        return true;
    }
    if (ty == "q4_0" || ty == "q5_0" || ty == "q2_0") {      /* blocks of 32, 32 and 64 values */
        const int qk = ty == "q2_0" ? 64 : 32, bb = ty == "q5_0" ? 22 : 18;
        for (int i = 0; i < 256; ++i) {
            const uint8_t* e = b + bb * (i / qk);
            const int j = i % qk;
            int v;
            if (ty == "q2_0") v = ((e[2 + j / 4] >> (2 * (j % 4))) & 3) - 1;
            else if (ty == "q4_0") v = ((e[2 + j % 16] >> (j < 16 ? 0 : 4)) & 15) - 8;
            else v = (((e[6 + j % 16] >> (j < 16 ? 0 : 4)) & 15) | (((e[2 + j / 8] >> (j % 8)) & 1) << 4)) - 16;
            y[i] = h2d(u16(e)) * v;
        }
        return true;
    }
    if (ty == "q3_K") {                                  /* hmask[32], qs[64], scales[12], d */
        const double d = h2d(u16(b + 108));
        for (int i = 0; i < 256; ++i) {
            const int k = i / 16, l = i % 32, r = i / 32;                  /* sixteen scales; run r of 32 */
            const int lo = k < 8 ? b[96 + k] & 15 : b[96 + k - 8] >> 4, hi = (b[104 + k % 4] >> (2 * (k / 4))) & 3;
            const int q = (b[32 + 32 * (r / 4) + l] >> (2 * (r % 4))) & 3, h = (b[l] >> r) & 1;
            y[i] = d * ((lo | (hi << 4)) - 32) * (q + 4 * h - 4);
        }
        return true;
    }
    if (ty == "iq3_s") {                                 /* d, qs[64], qh[8], signs[32], scales[4] */
        const double d = h2d(u16(b));
        for (int i = 0; i < 256; ++i) {
            const int s = i / 32, l = (i % 32) / 4, t = i % 4;
            const uint32_t g = kGrid3s[b[2 + 8 * s + l] | (((b[66 + s] >> l) & 1) << 8)];
            const double v = d * (1 + 2 * ((b[106 + s / 2] >> (4 * (s & 1))) & 15)) * ((g >> (8 * t)) & 255);
            y[i] = (b[74 + i / 8] >> (i % 8)) & 1 ? -v : v;
        }
        return true;
    }
    if (ty != "q4_K" && ty != "q5_K") return false;
    const bool five = ty == "q5_K";
    const double d = h2d(u16(b)), dm = h2d(u16(b + 2));
    const uint8_t *s = b + 4, *qh = b + 16, *q = b + (five ? 48 : 16);
    for (int i = 0; i < 256; ++i) {
        const int j = i / 32, c = i / 64, l = i % 32, hi = j & 1;
        const int sc = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        const int mn = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
        int v = (q[32 * c + l] >> (hi ? 4 : 0)) & 15;
        if (five) v |= ((qh[l] >> j) & 1) << 4;
        y[i] = d * sc * v - dm * mn;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 5) { std::fprintf(stderr, "usage: gemv_bench TYPE N K M\n"); return 1; }
    const char* ty = argv[1];
    const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), M = std::atoi(argv[4]);
    const BlockType* bt = block_type(ty);
    if (!bt) { std::fprintf(stderr, "type?\n"); return 1; }
    const int qk = bt->qk, bb = bt->bb;
    if (N <= 0 || K <= 0 || K % qk || M < 1 || M > 48) { std::fprintf(stderr, "shape? (K a multiple of %d, M 1..48)\n", qk); return 1; }
    const std::vector<int> pfs = { 0 };   /* one form: the loop below kept its shape from the comparisons */
    const long long rb = (long long)(K / qk) * bb, wsz = (long long)N * rb;
    const int C = (int)std::max(2LL, (256LL << 20) / wsz + 1);          /* weight copies */
    std::vector<uint8_t> w((size_t)wsz);
    /* BENCH_PAD_MB: a buffer allocated first, which moves where the weights land in VRAM (22 Dec: the same kernel code
     * timed 9-11 % apart from one build to the next; the weights' placement is the variable tested). */
    if (const char* pad = std::getenv("BENCH_PAD_MB")) { void* dp; HIP(hipMalloc(&dp, (size_t)std::atoll(pad) << 20)); }
    uint8_t* dw; HIP(hipMalloc(&dw, (size_t)wsz * C));
    std::fprintf(stderr, "weights at %p (%lld MB)\n", (void*)dw, (long long)(wsz * C >> 20));
    uint64_t s = 88172645463325252ull;
    for (int c = 0; c < C; ++c) {
        for (size_t i = 0; i < w.size(); i += 8) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; std::memcpy(&w[i], &s, std::min<size_t>(8, w.size() - i)); }
        for (size_t b = 0; b + bb <= w.size(); b += (size_t)bb)
            set_scale(*bt, &w[b], (uint16_t)(0x2400 + (b / bb + c) % 0x800), (uint16_t)(0x2400 + (b / bb + 7 + c) % 0x800));
        HIP(hipMemcpy(dw + (size_t)c * wsz, w.data(), w.size(), hipMemcpyHostToDevice));
    }
    const int XS = 4;
    std::vector<uint16_t> x((size_t)XS * M * K);
    { std::mt19937 xr(11); std::normal_distribution<float> nd(0.0f, 1.0f);
      for (auto& v : x) { const float f = nd(xr); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); } }
    uint16_t* dx; HIP(hipMalloc(&dx, x.size() * 2)); HIP(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    /* BENCH_LOGITS=1: the output layer's row (logits_gemm_ggml, f32 outputs) in place of the dense one */
    const char* lg = std::getenv("BENCH_LOGITS");
    const bool logits = lg && std::atoi(lg) == 1;
    const int ob = logits ? 4 : 2;
    uint8_t* dy; HIP(hipMalloc(&dy, (size_t)M * N * ob + 64));
    auto run = [&](const RadArgs* ra) { return logits ? g4r_logits_gemm_ggml(ra, nullptr) : g4r_gemm_nt_ggml(ra, nullptr); };
    auto tensor = [](void* d, uint32_t dtp, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> stride) {
        RadTensor r{}; r.data = d; r.dtype = dtp; r.rank = (uint32_t)shape.size();
        std::copy(shape.begin(), shape.end(), r.shape); std::copy(stride.begin(), stride.end(), r.stride); return r; };
    const RadParam par[] = { { "type", RAD_P_STR, 0, 0, ty, 0 }, { logits ? "n_vocab" : "N", RAD_P_INT, N, 0, nullptr, 0 },
                             { logits ? "n_embd" : "K", RAD_P_INT, K, 0, nullptr, 0 } };
    auto launch = [&](int wc, int xi) {
        const RadTensor ops[3] = { tensor(dx + (size_t)xi * M * K, RAD_BF16, { M, K }, { K, 1 }),
                                   tensor(dw + (size_t)wc * wsz, RAD_U8, { N, rb }, { rb, 1 }),
                                   tensor(dy, logits ? RAD_F32 : RAD_BF16, { M, N }, { N, 1 }) };
        RadArgs ra{}; ra.t = ops; ra.n_t = 3; ra.p = par; ra.n_p = 3;
        return run(&ra);
    };
    /* checksums */
    std::vector<uint64_t> sums;
    std::vector<uint8_t> yc((size_t)M * N * ob);
    auto out = [&](const std::vector<uint8_t>& v, size_t i) { uint32_t u = 0; std::memcpy((uint8_t*)&u + 4 - ob, &v[i * ob], ob); float f; std::memcpy(&f, &u, 4); return (double)f; };
    for (int pf : pfs) {
        (void)pf;
        uint64_t h = 1469598103934665603ull;
        for (int wc = 0; wc < 2; ++wc)
            for (int xi = 0; xi < XS; ++xi) {
                HIP(hipMemset(dy, 0xA5, (size_t)M * N * ob));
                if (launch(wc, xi)) { std::fprintf(stderr, "launch refused\n"); return 1; }
                HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yc.data(), dy, yc.size(), hipMemcpyDeviceToHost));
                for (size_t i = 0; i < yc.size(); i += ob) { uint32_t v = 0; std::memcpy(&v, &yc[i], ob); h ^= v; h *= 1099511628211ull; }
            }
        sums.push_back(h);
        std::printf("checksum %016llx\n", (unsigned long long)h);
    }
    if (const char* rf = std::getenv("BENCH_REF"); rf && std::atoi(rf) == 1) {
        const int R = std::min(N, 64);
        HIP(hipMemcpy(w.data(), dw, w.size(), hipMemcpyDeviceToHost));
        if (launch(0, 0)) return 1;
        HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yc.data(), dy, yc.size(), hipMemcpyDeviceToHost));
        auto bf = [](uint16_t v) { const uint32_t u = (uint32_t)v << 16; float f; std::memcpy(&f, &u, 4); return (double)f; };
        double se = 0, sr = 0, mx = 0, bl[256];
        bool have = true;
        for (int n = 0; n < R && have; ++n)
            for (int m = 0; m < M; ++m) {
                double t = 0;
                for (int k = 0; k < K && have; k += 256) {
                    have = ref_block(ty, &w[(size_t)n * rb + (size_t)(k / qk) * bb], bl);
                    for (int i = 0; i < 256; ++i) t += bl[i] * bf(x[(size_t)m * K + k + i]);
                }
                const double er = std::fabs(out(yc, (size_t)m * N + n) - t);
                se += er * er; sr += t * t; mx = std::max(mx, er);
            }
        if (have) std::printf("against f64: rms %.3e  max %.3e  (over the rms output)\n", std::sqrt(se / sr), mx / std::sqrt(sr / (R * M)));
        else std::printf("against f64: no reference for %s\n", ty);
    }
    if (const char* rf = std::getenv("BENCH_ROWS"); rf && std::atoi(rf) == 1 && M > 1) {   /* each token row alone: the same bits? */
        if (launch(0, 0)) return 1;
        HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yc.data(), dy, yc.size(), hipMemcpyDeviceToHost));
        std::vector<uint8_t> y1((size_t)N * ob);
        long long bad = 0;
        for (int m = 0; m < M; ++m) {
            const RadTensor ops[3] = { tensor(dx + (size_t)m * K, RAD_BF16, { 1, K }, { K, 1 }), tensor(dw, RAD_U8, { N, rb }, { rb, 1 }),
                                       tensor(dy, logits ? RAD_F32 : RAD_BF16, { 1, N }, { N, 1 }) };
            RadArgs ra{}; ra.t = ops; ra.n_t = 3; ra.p = par; ra.n_p = 3;
            if (run(&ra)) return 1;
            HIP(hipDeviceSynchronize()); HIP(hipMemcpy(y1.data(), dy, y1.size(), hipMemcpyDeviceToHost));
            for (int n = 0; n < N; ++n) bad += std::memcmp(&y1[(size_t)n * ob], &yc[((size_t)m * N + n) * ob], ob) != 0;
        }
        std::printf("rows alone: %lld of %lld outputs differ\n", bad, (long long)M * N);
    }
    /* timing */
    const int batch = 200, reps = 21, P = (int)pfs.size();
    std::vector<std::vector<float>> us(P);
    hipEvent_t a, b; HIP(hipEventCreate(&a)); HIP(hipEventCreate(&b));
    int seq = 0;
    for (int p = 0; p < P; ++p) for (int i = 0; i < 50; ++i) launch(seq++ % C, i % XS);
    HIP(hipDeviceSynchronize());
    for (int rp = 0; rp < reps; ++rp)
        for (int p = 0; p < P; ++p) {
            HIP(hipEventRecord(a, 0));
            for (int i = 0; i < batch; ++i) launch(seq++ % C, i % XS);
            HIP(hipEventRecord(b, 0)); HIP(hipEventSynchronize(b));
            float ms; HIP(hipEventElapsedTime(&ms, a, b)); us[p].push_back(ms * 1000.0f / batch);
        }
    for (int p = 0; p < P; ++p) {
        std::sort(us[p].begin(), us[p].end());
        const float med = us[p][reps / 2];
        std::printf("%-6s N=%-5d K=%-5d M=%-2d  median %6.2f us  min %6.2f  max %6.2f  (%.1f MB, %.0f GB/s)\n", ty, N, K, M,
                    med, us[p][0], us[p][reps - 1], wsz / 1e6, wsz / (med * 1e3));
    }
    return 0;
}
