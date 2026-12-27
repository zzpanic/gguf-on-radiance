/* tests/tolerance_check.cpp -- tests/tol_rec.hip and tests/tol_check.cpp on the CPU, through tests/inject_emu's stand-in for HIP: a made-up
 * plugin with known errors is recorded over made-up steps, then checked against the recording. tests/tolerance_test.py builds and runs it.
 *   tolerance_check rec FILE            record (TOL_REC=FILE)
 *   tolerance_check run none FILE OUT   tol_check's own main; FAKE_ERR=0.03 adds a 3 % error, FAKE_LEAN=0.01 a 1 % lean */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "rad_abi.h"

/* q2_0: a scale in f16, then 64 two-bit values less one. */
static float half(uint16_t h) { const int e = (h >> 10) & 31; return (h >> 15 ? -1.f : 1.f) * std::ldexp(1.f + (h & 1023) / 1024.f, e - 15); }
static float bf(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
static uint16_t tobf(double v) {
    if (v == 0) return 0;
    int e; const double m = std::frexp(std::fabs(v), &e);
    const float f = (float)std::copysign(std::ldexp(std::nearbyint(std::ldexp(m, 8)), e - 8), v);
    uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)(u >> 16);
}
static double dot(const uint8_t* w, const uint16_t* x, int64_t K) {
    double t = 0;
    for (int64_t k = 0; k < K; ++k) { const uint8_t* b = w + k / 64 * 18; t += (double)bf(x[k]) * half((uint16_t)(b[0] | b[1] << 8)) * (((b[2 + k % 64 / 4] >> (2 * (k % 4))) & 3) - 1); }
    return t;
}
static double noisy(double t, uint32_t seed) {
    static const double err = std::getenv("FAKE_ERR") ? std::atof(std::getenv("FAKE_ERR")) : 0, lean = std::getenv("FAKE_LEAN") ? std::atof(std::getenv("FAKE_LEAN")) : 0;
    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed *= 2654435761u;
    return t * (1 + lean) + err * 6.0 * ((seed >> 31 ? 1 : -1));        /* 6: about the rms of the made-up answers; the test scales by what it reads back */
}
static int64_t num(const RadArgs* a, const char* k) { for (int i = 0; i < a->n_p; ++i) if (!std::strcmp(a->p[i].key, k)) return a->p[i].ival; return 0; }
static uint32_t mix(double t) { uint32_t u[2]; std::memcpy(u, &t, 8); return (u[0] ^ (u[1] * 31)) | 1; }

extern "C" int g4r_gemm_nt_ggml(const RadArgs* a, RadStream) {
    const int64_t N = num(a, "N"), K = num(a, "K"), M = a->t[0].shape[0];
    for (int64_t m = 0; m < M; ++m) for (int64_t n = 0; n < N; ++n) {
        const double t = dot((uint8_t*)a->t[1].data + n * (K / 64 * 18), (uint16_t*)a->t[0].data + m * K, K);
        ((uint16_t*)a->t[2].data)[m * N + n] = tobf(noisy(t, mix(t))); }
    return RAD_OK;
}
extern "C" int g4r_logits_gemm_ggml(const RadArgs* a, RadStream) {
    const int64_t N = num(a, "n_vocab"), K = num(a, "n_embd"), M = a->t[0].shape[0];
    for (int64_t m = 0; m < M; ++m) for (int64_t n = 0; n < N; ++n) {
        const double t = dot((uint8_t*)a->t[1].data + n * (K / 64 * 18), (uint16_t*)a->t[0].data + m * K, K);
        ((float*)a->t[2].data)[m * N + n] = (float)noisy(t, mix(t)); }
    return RAD_OK;
}
extern "C" int g4r_moe_gemm_ggml(const RadArgs* a, RadStream) {
    const int64_t N = num(a, "N"), K = num(a, "K"), E = num(a, "n_expert"), k = num(a, "top_k");
    bool by_slot = false; for (int i = 0; i < a->n_p; ++i) by_slot |= !std::strcmp(a->p[i].key, "a_order") && !std::strcmp(a->p[i].sval, "sorted");
    const int32_t *so = (int32_t*)a->t[2].data, *of = (int32_t*)a->t[3].data;
    for (int64_t e = 0; e < E; ++e) for (int i = of[e]; i < of[e + 1]; ++i) {
        if (so[i] < 0) continue;
        const uint8_t* w = a->t[1].stride[0] ? (uint8_t*)a->t[1].data + e * N * (K / 64 * 18) : ((uint8_t**)a->t[1].data)[e];
        for (int64_t n = 0; n < N; ++n) {
            const double t = dot(w + n * (K / 64 * 18), (uint16_t*)a->t[0].data + (by_slot ? i : so[i] / k) * K, K);
            ((uint16_t*)a->t[4].data)[i * N + n] = tobf(noisy(t, mix(t))); }
    }
    return RAD_OK;
}

#ifdef TOL_TEST_REC
static RadKernelInfo rows[3];
static const RadKernelInfo* real_at(int i) {
    rows[0].op = "gemm_nt_ggml"; rows[0].name = "d"; rows[0].launch = g4r_gemm_nt_ggml;
    rows[1].op = "logits_gemm_ggml"; rows[1].name = "l"; rows[1].launch = g4r_logits_gemm_ggml;
    rows[2].op = "moe_gemm_ggml"; rows[2].name = "m"; rows[2].launch = g4r_moe_gemm_ggml;
    return i < 3 ? &rows[i] : nullptr;
}
#define TOL_REAL_AT real_at
#include "tol_rec.hip"

/* The made-up model: 2 dense tensors, an output layer, 6 experts. Weights come from a file the test also writes a pack from. */
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    FILE* f = std::fopen(argv[1], "rb"); std::vector<uint8_t> w(1 << 22); const size_t got = f ? std::fread(w.data(), 1, w.size(), f) : 0;
    const int64_t K = 640, rb = K / 64 * 18, N = 96, E = 6;
    if (got < (size_t)(rb * (N * 2 + 128 + N * E))) return 2;
    uint32_t s = 7; auto rnd = [&] { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
    const RadLaunchFn L[3] = { rad_kernel_at(0)->launch, rad_kernel_at(1)->launch, rad_kernel_at(2)->launch };
    std::vector<uint16_t> x(24 * K), y(24 * 128); std::vector<float> yf(2 * 128);
    auto T = [](void* d, uint32_t t, std::initializer_list<int64_t> sh, std::initializer_list<int64_t> st) { RadTensor r{}; r.data = decltype(r.data)(d); r.dtype = t; r.rank = (uint32_t)sh.size();
        std::copy(sh.begin(), sh.end(), r.shape); std::copy(st.begin(), st.end(), r.stride); return r; };
    for (int step = 0; step < std::atoi(argv[2]); ++step) {
        for (auto& v : x) v = tobf(((int)(rnd() % 2001) - 1000) / 500.0);
        for (int d = 0; d < 2; ++d) {
            const RadTensor t[] = { T(x.data(), RAD_BF16, { 2, K }, { K, 1 }), T(&w[(size_t)(d * N * rb)], RAD_U8, { N, K }, { K, 1 }), T(y.data(), RAD_BF16, { 2, N }, { N, 1 }) };
            const RadParam p[] = { { "type", RAD_P_STR, 0, 0, "q2_0", 0 }, { "N", RAD_P_INT, N, 0, nullptr, 0 }, { "K", RAD_P_INT, K, 0, nullptr, 0 } };
            RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 3; L[0](&a, nullptr);
        }
        {
            const RadTensor t[] = { T(x.data(), RAD_BF16, { 1, K }, { K, 1 }), T(&w[(size_t)(2 * N * rb)], RAD_U8, { 128, K }, { K, 1 }), T(yf.data(), RAD_F32, { 1, 128 }, { 128, 1 }) };
            const RadParam p[] = { { "type", RAD_P_STR, 0, 0, "q2_0", 0 }, { "n_vocab", RAD_P_INT, 128, 0, nullptr, 0 }, { "n_embd", RAD_P_INT, K, 0, nullptr, 0 } };
            RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 3; L[1](&a, nullptr);
        }
        /* Two experts a token, slots sorted by expert: in turn two tokens with a row each, and twelve with a row a slot (24 rows, still no prompt). */
        const bool by_slot = step % 2; const int tk = by_slot ? 12 : 2, sn = 2 * tk;
        std::vector<std::pair<int, int>> sl;
        for (int m = 0; m < tk; ++m) { const int e0 = (int)(rnd() % 6); sl.push_back({ e0, 2 * m }); sl.push_back({ (e0 + 1 + (int)(rnd() % 5)) % 6, 2 * m + 1 }); }
        std::sort(sl.begin(), sl.end()); int32_t so[24], of[7] = {};
        for (int i = 0; i < sn; ++i) { so[i] = sl[(size_t)i].second; ++of[sl[(size_t)i].first + 1]; }
        for (int e = 0; e < 6; ++e) of[e + 1] += of[e];
        uint8_t* tab[6]; for (int e = 0; e < 6; ++e) tab[e] = &w[(size_t)((2 * N + 128 + e * N) * rb)];
        const RadTensor t[] = { T(x.data(), RAD_BF16, { by_slot ? sn : tk, K }, { K, 1 }), T(tab, RAD_U8, { E, N, K }, { 0, K, 1 }), T(so, RAD_I32, { sn }, { 1 }), T(of, RAD_I32, { 7 }, { 1 }), T(y.data(), RAD_BF16, { sn, N }, { N, 1 }) };
        const RadParam p[] = { { "type", RAD_P_STR, 0, 0, "q2_0", 0 }, { "N", RAD_P_INT, N, 0, nullptr, 0 }, { "K", RAD_P_INT, K, 0, nullptr, 0 }, { "n_expert", RAD_P_INT, E, 0, nullptr, 0 },
                               { "top_k", RAD_P_INT, 2, 0, nullptr, 0 }, { "a_order", RAD_P_STR, 0, 0, by_slot ? "sorted" : "token", 0 } };
        RadArgs a{}; a.t = t; a.n_t = 5; a.p = p; a.n_p = 6; L[2](&a, nullptr);
    }
    /* As with the server: asked by a file while the process still runs, which then leaves by _Exit with nothing closed. */
    if (const char* out = out_path()) {
        if (FILE* f = std::fopen((std::string(out) + ".now").c_str(), "wb")) std::fclose(f);
        FILE* f = nullptr;
        for (int i = 0; i < 100 && !(f = std::fopen(out, "rb")); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!f) return 1;
        std::lock_guard<std::mutex> g(g_mu);                            /* the writer is done with its message */
        std::_Exit(0);
    }
    return 0;
}
#endif
