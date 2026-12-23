/* moe_bench -- time g4r's expert decode kernel through the server's own entry point (g4r_moe_gemm_ggml),
 * outside the server: random weights of the real shapes, a fresh random routing a launch (experts drawn at
 * random from 256 so no cache flatters it), median and spread of batches of launches.
 *   moe_bench TYPE N K TOKENS EXPERTS_USED [table|stacked]     e.g. iq2_s 1280 2560 1 10 table
 * A prompt chunk: EXPERT_TOPK=10 EXPERT_BATCH=20 moe_bench iq2_s 1280 2560 2048 256 (10 experts a token, 256 in use).
 * TYPE: iq2_s iq3_s q2_0 (the types this plugin serves for decode). Built by tests/so_tests.sh.
 * The last argument "i8" (int8 against exact) works only in a build of the kernels themselves. Against a finished plugin
 * (so_tests.sh) its switch is not reached and it prints 0.0000 %: run twice, with G4R_I8=0 and 1, instead. */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
#include "g4r_wmma.h"
#include "block_scales.h"

extern "C" int g4r_moe_gemm_ggml(const RadArgs* a, RadStream s);
extern int g4r_proto_i8;      /* prototype switch (build with -DG4R_I8) */

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

__global__ void decoy_scan(const uint4* p, size_t n, float* sink) {
    uint32_t acc = 0; for (size_t i = blockIdx.x * 256 + threadIdx.x; i < n; i += 1024 * 256) { uint4 v = p[i]; acc += v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x12345678u) sink[0] = 1.f;
}

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: moe_bench TYPE N K TOKENS EXPERTS_USED [table|stacked]\n"); return 1; }
    const char* ty = argv[1];
    const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), M = std::atoi(argv[4]), used = std::atoi(argv[5]);
    const bool table = argc < 7 || std::strcmp(argv[6], "stacked") != 0;
    const BlockType* bt = block_type(ty);
    if (!bt) { std::fprintf(stderr, "type?\n"); return 1; }
    const int qk = bt->qk, bb = bt->bb;
    const int E = 256, top_k = std::getenv("EXPERT_TOPK") ? std::atoi(std::getenv("EXPERT_TOPK")) : used / M > 0 ? used / M : 1, T = M * top_k;   /* T output rows: used experts, 1 row each */
    const long long rb = (long long)(K / qk) * bb, es = (long long)N * rb, x_ld = K + 8, y_ld = N + 16;
    /* random weights, small f16 scales */
    std::vector<uint8_t> w((size_t)(es * E));
    uint64_t s = 88172645463325252ull;
    for (size_t i = 0; i < w.size(); i += 8) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; std::memcpy(&w[i], &s, std::min<size_t>(8, w.size() - i)); }
    for (size_t b = 0; b + bb <= w.size(); b += (size_t)bb) { const uint16_t d = 0x2800 + (uint16_t)(b % 0x1000); set_scale(*bt, &w[b], d, 0x2000); }
    uint8_t* dw; HIP(hipMalloc(&dw, w.size())); HIP(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    std::vector<const uint8_t*> tab(E); for (int e = 0; e < E; ++e) tab[e] = dw + e * es;
    const uint8_t** dt; HIP(hipMalloc(&dt, E * sizeof(void*))); HIP(hipMemcpy(dt, tab.data(), E * sizeof(void*), hipMemcpyHostToDevice));
    std::vector<uint16_t> x((size_t)M * x_ld);
    { std::mt19937 xr(11); std::normal_distribution<float> nd(0.0f, 1.0f);
      for (auto& v : x) { const float f = nd(xr); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); } }
    uint16_t* dx; HIP(hipMalloc(&dx, x.size() * 2)); HIP(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    uint16_t* dy; HIP(hipMalloc(&dy, (size_t)T * y_ld * 2 + 64));
    /* R routings: `used` distinct experts, ascending, each with its slots */
    const int R = 64;
    std::vector<int32_t> srt((size_t)R * T), off((size_t)R * (E + 1));
    std::mt19937 rng(7);
    for (int r = 0; r < R; ++r) {
        std::vector<int> ex(E); for (int e = 0; e < E; ++e) ex[e] = e;
        std::shuffle(ex.begin(), ex.end(), rng); ex.resize(used > T ? T : used); std::sort(ex.begin(), ex.end());
        std::vector<int> cnt(E, 0);
        for (int i = 0; i < T; ++i) cnt[ex[i % ex.size()]]++;
        for (int e = 0; e < E; ++e) off[(size_t)r * (E + 1) + e + 1] = off[(size_t)r * (E + 1) + e] + cnt[e];
        for (int i = 0; i < T; ++i) srt[(size_t)r * T + i] = i;
    }
    int32_t *ds, *df;
    HIP(hipMalloc(&ds, srt.size() * 4)); HIP(hipMemcpy(ds, srt.data(), srt.size() * 4, hipMemcpyHostToDevice));
    HIP(hipMalloc(&df, off.size() * 4)); HIP(hipMemcpy(df, off.data(), off.size() * 4, hipMemcpyHostToDevice));
    auto tensor = [](void* d, uint32_t dtp, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> stride) {
        RadTensor r{}; r.data = d; r.dtype = dtp; r.rank = (uint32_t)shape.size();
        std::copy(shape.begin(), shape.end(), r.shape); std::copy(stride.begin(), stride.end(), r.stride); return r; };
    const RadParam par[] = { { "type", RAD_P_STR, 0, 0, ty, 0 }, { "N", RAD_P_INT, N, 0, nullptr, 0 }, { "K", RAD_P_INT, K, 0, nullptr, 0 },
                             { "n_expert", RAD_P_INT, E, 0, nullptr, 0 }, { "top_k", RAD_P_INT, top_k, 0, nullptr, 0 },
                             { "a_order", RAD_P_STR, 0, 0, "token", 0 } };
    auto launch = [&](int r) {
        const RadTensor ops[5] = { tensor(dx, RAD_BF16, { M, K }, { x_ld, 1 }),
            tensor(table ? (void*)dt : (void*)dw, RAD_U8, { E, N, rb }, { table ? 0 : es, rb, 1 }),
            tensor(ds + (size_t)r * T, RAD_I32, { T }, { 1 }), tensor(df + (size_t)r * (E + 1), RAD_I32, { E + 1 }, { 1 }),
            tensor(dy, RAD_BF16, { T, N }, { y_ld, 1 }) };
        RadArgs ra{}; ra.t = ops; ra.n_t = 5; ra.p = par; ra.n_p = 6;
        return g4r_moe_gemm_ggml(&ra, nullptr);
    };
    if (argc > 7 && !std::strcmp(argv[7], "i8")) {
        std::vector<uint16_t> ya((size_t)T * y_ld), yb((size_t)T * y_ld);
        double num = 0, den = 0, mx = 0;
        for (int r = 0; r < 4; ++r) {
            g4r_proto_i8 = 0; launch(r); HIP(hipDeviceSynchronize()); HIP(hipMemcpy(ya.data(), dy, ya.size() * 2, hipMemcpyDeviceToHost));
            g4r_proto_i8 = 1; launch(r); HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yb.data(), dy, yb.size() * 2, hipMemcpyDeviceToHost));
            for (int i = 0; i < T; ++i) for (int n = 0; n < N; ++n) {
                uint32_t ua = (uint32_t)ya[(size_t)i * y_ld + n] << 16, ub = (uint32_t)yb[(size_t)i * y_ld + n] << 16; float fa, fb;
                std::memcpy(&fa, &ua, 4); std::memcpy(&fb, &ub, 4);
                num += (double)(fa - fb) * (fa - fb); den += (double)fa * fa; mx = std::max(mx, (double)std::fabs(fa - fb));
            }
        }
        std::printf("int8 vs exact kernel on gaussian activations: relative rms error %.4f %%, max abs error %.3g\n", 100.0 * std::sqrt(num / den), mx);
    }
    {   /* a checksum of the outputs of four routings: two builds of the kernel must print the same one */
        std::vector<uint16_t> yc((size_t)T * y_ld); uint64_t h = 1469598103934665603ull;
        for (int r = 0; r < 4; ++r) {
            if (const int e = launch(r)) { std::fprintf(stderr, "launch refused (routing %d): rc=%d\n", r, e); return 1; }
            HIP(hipDeviceSynchronize()); HIP(hipMemcpy(yc.data(), dy, yc.size() * 2, hipMemcpyDeviceToHost));
            for (int i = 0; i < T; ++i) for (int n = 0; n < N; ++n) { h ^= yc[(size_t)i * y_ld + n]; h *= 1099511628211ull; }
        }
        std::printf("checksum %016llx\n", (unsigned long long)h);
    }
    for (int i = 0; i < 50; ++i) { const int e = launch(i % R);
        if (e) { std::fprintf(stderr, "launch refused (routing %d): rc=%d %s\n", i % R, e, hipGetErrorString(hipGetLastError())); return 1; } }
    HIP(hipDeviceSynchronize());
    hipEvent_t a, b; HIP(hipEventCreate(&a)); HIP(hipEventCreate(&b));
    /* EXPERT_DECOY_MB=n: stream n MB of a separate buffer (a stand-in for the KV scan) before every launch; EXPERT_FIXED=1:
     * the same routing every launch (the weights stay warm, as consecutive decode steps do). The decoy's own time is
     * measured alone and subtracted, so the figure is the expert kernel's. */
    const int batch = std::getenv("EXPERT_BATCH") ? std::atoi(std::getenv("EXPERT_BATCH")) : 200, reps = 21;
    const size_t decoy_mb = std::getenv("EXPERT_DECOY_MB") ? (size_t)std::atoll(std::getenv("EXPERT_DECOY_MB")) : 0;
    const bool fixed = std::getenv("EXPERT_FIXED") && std::atoi(std::getenv("EXPERT_FIXED")) != 0;
    uint4* dd = nullptr; float* dsink = nullptr; const size_t dn = decoy_mb << 16;   /* uint4 count: n MB / 16 B */
    if (decoy_mb) { HIP(hipMalloc(&dd, decoy_mb << 20)); HIP(hipMemset(dd, 1, decoy_mb << 20)); HIP(hipMalloc(&dsink, 1 << 20)); }
    auto decoy = [&]() { if (dd) hipLaunchKernelGGL(decoy_scan, dim3(1024), dim3(256), 0, 0, dd, dn, dsink); };
    auto timed = [&](bool with_expert, bool with_decoy) {
        std::vector<float> v;
        for (int rp = 0; rp < reps; ++rp) {
            HIP(hipEventRecord(a, 0));
            for (int i = 0; i < batch; ++i) { if (with_decoy) decoy(); if (with_expert) launch(fixed ? 0 : (rp * batch + i) % R); }
            HIP(hipEventRecord(b, 0)); HIP(hipEventSynchronize(b));
            float ms; HIP(hipEventElapsedTime(&ms, a, b)); v.push_back(ms * 1000.0f / batch);
        }
        std::sort(v.begin(), v.end()); return v[reps / 2];
    };
    if (decoy_mb) {
        for (int i = 0; i < 20; ++i) decoy(); HIP(hipDeviceSynchronize());
        const float both = timed(true, true), dec = timed(false, true), alone = timed(true, false);
        std::printf("decoy %zu MB%s: expert alone %.1f us, decoy alone %.1f us, decoy+expert %.1f us -> expert after decoy %.1f us (%+.1f us)\n",
                    decoy_mb, fixed ? " fixed routing" : "", alone, dec, both, both - dec, both - dec - alone);
        return 0;
    }
    std::vector<float> us;
    for (int rp = 0; rp < reps; ++rp) {
        HIP(hipEventRecord(a, 0));
        for (int i = 0; i < batch; ++i) launch(fixed ? 0 : (rp * batch + i) % R);
        HIP(hipEventRecord(b, 0)); HIP(hipEventSynchronize(b));
        float ms; HIP(hipEventElapsedTime(&ms, a, b)); us.push_back(ms * 1000.0f / batch);
    }
    std::sort(us.begin(), us.end());
    std::printf("%-6s N=%-5d K=%-5d tokens=%d experts=%-2d %s  median %6.1f us  min %6.1f  max %6.1f  (%.0f MB read, %.0f GB/s at median)\n", ty, N, K, M, used,
                table ? "table  " : "stacked", us[reps / 2], us[0], us[reps - 1], (double)std::min(used, T) * es / 1e6, (double)std::min(used, T) * es / (us[reps / 2] * 1e3));
    return 0;
}
