/* ple_conv_check -- g4r_ple_conv (an f16 weight) on the card. Built and run by tests/ple_conv_check.sh.
 *
 * 1. Against Radiance's own ple_conv, loaded from its libgeneric.so: weights that f16 and bf16 both hold exactly, so every byte
 *    of the output and of the window left behind must agree. Decode steps and prompt chunks, one to three sequences, warm and cold.
 * 2. With weights that use all of f16's precision: against a double-precision sum, within one bf16 step.
 * Also the time of a launch, both kernels. Exit 1 on any difference. */
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "rad_abi.h"
#include "rad_plugin.h"

extern "C" int g4r_ple_conv(const RadArgs*, RadStream);
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0, r4d_dispatch_n = 0;

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)
typedef int (*Launch)(const RadArgs*, RadStream);
static std::mt19937 rng(7);
static uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static float bf2f(uint16_t h) { const uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
/* A normal f16 of |w| in [2^-12, 2), `bits` of its 10 mantissa bits used, and the same number as a float. */
static uint16_t f16_draw(int bits, float* f) {
    const uint32_t e = 3 + rng() % 13, m = (rng() & 0x3ffu) & (0x3ffu << (10 - bits)), s = rng() & 1u;
    *f = std::ldexp(1.0f + (float)m / 1024.0f, (int)e - 15) * (s ? -1.0f : 1.0f);
    return (uint16_t)((s << 15) | (e << 10) | m);
}
template <class T> static T* up(const std::vector<T>& v) { void* d; HIP(hipMalloc(&d, v.size() * sizeof(T) + 256)); HIP(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return (T*)d; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> v(n); HIP(hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost)); return v; }
static RadTensor tens(void* d, uint32_t dt, std::initializer_list<int64_t> sh) {
    RadTensor r{}; r.data = d; r.dtype = dt; r.rank = (uint32_t)sh.size(); std::copy(sh.begin(), sh.end(), r.shape);
    int64_t st = 1; for (int i = (int)sh.size() - 1; i >= 0; --i) { r.stride[i] = st; st *= r.shape[i]; } return r;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    void* so = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!so) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
    auto count = (int (*)())dlsym(so, "rad_kernel_count"); auto at = (const RadKernelInfo* (*)(int))dlsym(so, "rad_kernel_at");
    Launch stock = nullptr;
    for (int i = 0; count && at && i < count(); ++i) if (!std::strcmp(at(i)->name, "ple_conv_bf16")) stock = at(i)->launch;
    if (!stock) { std::fprintf(stderr, "no ple_conv_bf16 in %s\n", argv[1]); return 2; }
    const int N = 10240, W = 4, D = 3, H = (W - 1) * D, DEPTH = H + 8, SLOTS = 4;
    int fails = 0;
    struct Case { std::vector<int> len; bool decode, warm; };
    const Case cases[] = { { { 1 }, true, true },  { { 2 }, true, true },   { { 2, 2 }, true, true },     { { 1, 2, 4 }, true, true }, { { 8 }, true, true },
                           { { 1 }, true, false }, { { 5 }, false, false }, { { 33 }, false, true },      { { 200, 64 }, false, true }, { { 2048 }, false, false },
                           { { 2048 }, false, true } };
    for (const Case& c : cases) for (int bits : { 7, 10 }) {
        const int S = (int)c.len.size(); int T = 0; std::vector<int32_t> cu{ 0 }, slot, init, acc;
        for (int s = 0; s < S; ++s) { T += c.len[s]; cu.push_back(T); slot.push_back((s * 3 + 1) % SLOTS); /* distinct: 1, 0, 3 */ init.push_back(c.warm ? 512 : 0); acc.push_back(1 + (int)(rng() % 3)); }
        std::normal_distribution<float> nd(0.f, 2.f);
        std::vector<uint16_t> x((size_t)T * N), r(x.size()), cs((size_t)SLOTS * N * DEPTH), wh((size_t)N * W), wb(wh.size()), y0(x.size(), 0x5a5a);
        std::vector<float> wf(wh.size());
        for (auto& v : x) v = f2bf(nd(rng)); for (auto& v : r) v = f2bf(nd(rng)); for (auto& v : cs) v = f2bf(nd(rng));
        for (size_t i = 0; i < wh.size(); ++i) { wh[i] = f16_draw(bits, &wf[i]); wb[i] = f2bf(wf[i]); }
        uint16_t *dx = up(x), *dr = up(r), *dh = up(wh), *db = up(wb), *cs1 = up(cs), *cs2 = up(cs), *y1 = up(y0), *y2 = up(y0);
        int32_t *dcu = up(cu), *dsl = up(slot), *din = up(init), *dac = up(acc);
        auto launch = [&](Launch f, void* w, uint32_t wt, uint16_t* st, uint16_t* y) {
            const RadTensor t[9] = { tens(dx, RAD_BF16, { T, N }), tens(w, wt, { N, W }), tens(st, RAD_BF16, { SLOTS, N, DEPTH }), tens(dcu, RAD_I32, { S + 1 }),
                tens(dr, RAD_BF16, { T, N }), tens(dsl, RAD_I32, { S }), tens(din, RAD_I32, { S }), tens(c.decode ? dac : nullptr, RAD_I32, { S }), tens(y, RAD_BF16, { T, N }) };
            const RadParam p[] = { { "M", RAD_P_INT, T, 0, nullptr, 0 }, { "n", RAD_P_INT, N, 0, nullptr, 0 }, { "width", RAD_P_INT, W, 0, nullptr, 0 },
                { "dilation", RAD_P_INT, D, 0, nullptr, 0 }, { "dtype", RAD_P_STR, 0, 0, "bf16", 0 } };
            RadArgs a{}; a.t = t; a.n_t = 9; a.p = p; a.n_p = 5; return f(&a, nullptr); };
        const int r1 = launch(g4r_ple_conv, dh, RAD_F16, cs1, y1), r2 = launch(stock, db, RAD_BF16, cs2, y2);
        HIP(hipDeviceSynchronize());
        if (r1 || r2) { std::printf("launch refused: ours %d, stock %d\n", r1, r2); ++fails; continue; }
        const auto a1 = down(y1, x.size()), a2 = down(y2, x.size()), s1 = down(cs1, cs.size()), s2 = down(cs2, cs.size());
        size_t dy = 0, ds = 0, far = 0; for (size_t i = 0; i < a1.size(); ++i) dy += a1[i] != a2[i]; for (size_t i = 0; i < s1.size(); ++i) ds += s1[i] != s2[i];
        for (int s = 0; s < S; ++s) for (int t = 0; t < c.len[s]; ++t) for (int ch = 0; ch < N; ++ch) {      /* the double-precision sum */
            double q = 0;
            for (int j = 0; j < W; ++j) { const int src = t - H + j * D; const double v = src >= 0 ? bf2f(x[(size_t)(cu[s] + src) * N + ch])
                : c.warm ? bf2f(cs[((size_t)slot[s] * N + ch) * DEPTH + (c.decode ? acc[s] - 1 : 0) + src + H]) : 0.0; q += v * wf[(size_t)ch * W + j]; }
            const size_t i = (size_t)(cu[s] + t) * N + ch; const float want = (float)(bf2f(r[i]) + q / (1.0 + std::exp(-q)));
            const double tol = std::max(std::fabs((double)want) / 128.0, 1e-5); far += std::fabs(bf2f(a1[i]) - want) > tol; }
        double us[2];
        for (int k = 0; k < 2; ++k) { std::vector<double> v; for (int b = 0; b < 7; ++b) { const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; ++i) k ? launch(stock, db, RAD_BF16, cs2, y2) : launch(g4r_ple_conv, dh, RAD_F16, cs1, y1);
            HIP(hipDeviceSynchronize()); v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200); }
            std::sort(v.begin(), v.end()); us[k] = v[3]; }
        const bool bad = far || ds || (bits == 7 && dy); fails += bad;
        std::printf("%-7s %d seq %5d tok %s  %s: %zu output and %zu window values differ from stock, %zu far from f64  ours %.1f us, stock %.1f  %s\n", c.decode ? "decode" : "prompt", S, T,
                    c.warm ? "warm" : "cold", bits == 7 ? "shared weights" : "full f16      ", dy, ds, far, us[0], us[1], bad ? "FAILED" : "ok");
        for (void* p : { (void*)dx, (void*)dr, (void*)dh, (void*)db, (void*)cs1, (void*)cs2, (void*)y1, (void*)y2, (void*)dcu, (void*)dsl, (void*)din, (void*)dac }) HIP(hipFree(p));
    }
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
