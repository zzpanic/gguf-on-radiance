/* gemv_bench -- time g4r's dense decode rows (gemm_nt_ggml at 1-48 token rows, gg_gemv_kernel) through the server's
 * own entry point (g4r_gemm_nt_ggml), outside the server, with a checksum. (It also compared B6's and RPW1's forms,
 * which lost and are gone: docs/attempts.)
 *   gemv_bench TYPE N K M                e.g. q4_K 6144 2560 1
 * TYPE: any dense type of tests/block_scales.h. Random blocks of the real shape with small f16 scales; enough copies of the weight that
 * a launch reads one the Infinity Cache does not hold (>= 256 MB in all, a fresh copy a launch); four activation
 * sets of gaussian bf16. It prints
 *   checksum HASH  (FNV-1a over the bf16 outputs of the four activation sets on two weight copies)
 * then the median, min and max microseconds a launch and GB/s at the median. Built by tests/gemv_bench.sh. */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "g4r_wmma.h"
#include "block_scales.h"

extern "C" int g4r_gemm_nt_ggml(const RadArgs* a, RadStream s);

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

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
    uint16_t* dy; HIP(hipMalloc(&dy, (size_t)M * N * 2 + 64));
    auto tensor = [](void* d, uint32_t dtp, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> stride) {
        RadTensor r{}; r.data = d; r.dtype = dtp; r.rank = (uint32_t)shape.size();
        std::copy(shape.begin(), shape.end(), r.shape); std::copy(stride.begin(), stride.end(), r.stride); return r; };
    const RadParam par[] = { { "type", RAD_P_STR, 0, 0, ty, 0 }, { "N", RAD_P_INT, N, 0, nullptr, 0 }, { "K", RAD_P_INT, K, 0, nullptr, 0 } };
    auto launch = [&](int wc, int xi) {
        const RadTensor ops[3] = { tensor(dx + (size_t)xi * M * K, RAD_BF16, { M, K }, { K, 1 }),
                                   tensor(dw + (size_t)wc * wsz, RAD_U8, { N, rb }, { rb, 1 }),
                                   tensor(dy, RAD_BF16, { M, N }, { N, 1 }) };
        RadArgs ra{}; ra.t = ops; ra.n_t = 3; ra.p = par; ra.n_p = 3;
        return g4r_gemm_nt_ggml(&ra, nullptr);
    };
    /* checksums */
    std::vector<uint64_t> sums;
    std::vector<uint16_t> yc((size_t)M * N);
    for (int pf : pfs) {
        (void)pf;
        uint64_t h = 1469598103934665603ull;
        for (int wc = 0; wc < 2; ++wc)
            for (int xi = 0; xi < XS; ++xi) {
                HIP(hipMemset(dy, 0xA5, (size_t)M * N * 2));
                if (launch(wc, xi)) { std::fprintf(stderr, "launch refused\n"); return 1; }
                HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yc.data(), dy, yc.size() * 2, hipMemcpyDeviceToHost));
                for (uint16_t v : yc) { h ^= v; h *= 1099511628211ull; }
            }
        sums.push_back(h);
        std::printf("checksum %016llx\n", (unsigned long long)h);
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
