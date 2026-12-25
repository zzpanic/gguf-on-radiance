/* cr_gpu_check -- G4R_CR on the card: every output of the plugin's dense, output-layer and expert rows must be the bf16 (f32 for
 * the output layer) nearest to the exact sum of its products, bit for bit, at every token-row count.
 *
 *   G4R_CR=1 SO=PLUGIN.so tests/so_tests.sh cr_gpu_check /llama/libggml-base.so TYPE...    (a -DG4R_CR build)
 *   G4R_CR=2 ...  also the prompt shapes (more than 48 rows, more than 16 tokens of experts), through the same kernel
 *
 * The weights are random GGUF blocks (tests/block_scales.h) decoded by llama.cpp's own dequantize_row_TYPE, the definition of
 * their values; the exact sum is an integer (tests/exact_sum.h). There is no tolerance: one output off by one bit fails. Each
 * line gives the shape, the outputs checked, how many differ, and stray bytes written outside the output. A last line per type
 * compares the plain exact kernel (G4R_CR unset gives it) against the same reference, for the size of what G4R_CR removes. */
#include <hip/hip_runtime.h>

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "g4r_wmma.h"
#include "block_scales.h"
#include "exact_sum.h"

extern "C" int g4r_moe_gemm_ggml(const RadArgs* a, RadStream s);
extern "C" int g4r_gemm_nt_ggml(const RadArgs* a, RadStream s);
extern "C" int g4r_logits_gemm_ggml(const RadArgs* a, RadStream s);

namespace {

typedef void (*Dequant)(const void*, float*, int64_t);
std::mt19937 rng(20261225);

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

template <class T> T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    HIP(hipMalloc(&p, v.size() * sizeof(T)));
    HIP(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}
uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf2f(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::vector<uint8_t> blocks(const BlockType& t, long long n) {
    std::vector<uint8_t> b((size_t)(n * t.bb));
    for (auto& c : b) c = (uint8_t)rng();
    for (long long i = 0; i < n; ++i)
        set_scale(t, &b[(size_t)(i * t.bb)], (uint16_t)(0x2000 + rng() % 0x1800), (uint16_t)(0x2000 + rng() % 0x1800));
    return b;
}
void q2_0_row(const void* p, float* y, int64_t k) {           /* as tests/wmma_check.cpp, for a ggml without q2_0 */
    const uint8_t* b = (const uint8_t*)p;
    for (int64_t i = 0; i < k / 64; ++i, b += 18) {
        uint16_t h;
        std::memcpy(&h, b, 2);
        const int e = (h >> 10) & 31;
        const float d = (h >> 15 ? -1.0f : 1.0f) * (e ? std::ldexp(1.0f + (h & 1023) / 1024.0f, e - 15) : std::ldexp((h & 1023) / 1024.0f, -14));
        for (int j = 0; j < 64; ++j) y[i * 64 + j] = d * (float)(((b[2 + j / 4] >> (2 * (j % 4))) & 3) - 1);
    }
}
/* Token values: most of them ordinary, some much smaller (as real activations have), a few large. */
float token_value() {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float v = nd(rng);
    if (rng() % 16 == 0) v = std::ldexp(v, -(int)(rng() % 30));
    if (rng() % 200 == 0) v *= 30.0f;
    return v;
}

struct Case {
    int M, N, K;
    int ne, top_k;          /* ne = 0: dense */
    bool logits, table;
};

int run(const BlockType& t, Dequant dq, const Case& c) {
    const bool moe = c.ne > 0;
    const int T = moe ? c.M * c.top_k : c.M, E = moe ? c.ne : 1;
    const long long x_ld = c.K + 8, y_ld = c.N + 16, rb = (long long)(c.K / t.qk) * t.bb;
    const std::vector<uint8_t> w = blocks(t, (long long)E * c.N * (c.K / t.qk));
    std::vector<float> wf((size_t)((long long)E * c.N * c.K));
    for (long long r = 0; r < (long long)E * c.N; ++r) dq(&w[(size_t)(r * rb)], &wf[(size_t)(r * c.K)], c.K);
    std::vector<uint16_t> x((size_t)(c.M * x_ld));
    for (auto& v : x) v = f2bf(token_value());
    std::vector<int32_t> sorted((size_t)T, 0), off((size_t)E + 1, 0), ex((size_t)T, 0);
    if (moe) {                                     /* each token picks top_k distinct experts; a few slots dropped */
        std::vector<std::pair<int, int>> slots;
        for (int tk = 0; tk < c.M; ++tk) {
            std::vector<int> pick(E);
            for (int e = 0; e < E; ++e) pick[e] = e;
            std::shuffle(pick.begin(), pick.end(), rng);
            for (int k = 0; k < c.top_k; ++k) slots.push_back({ pick[k], tk * c.top_k + k });
        }
        std::stable_sort(slots.begin(), slots.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < slots.size(); ++i) {
            ex[i] = slots[i].first;
            sorted[i] = rng() % 23 == 0 ? -1 : slots[i].second;
            off[(size_t)slots[i].first + 1]++;
        }
        for (int e = 0; e < E; ++e) off[(size_t)e + 1] += off[(size_t)e];
    }
    const size_t esz = c.logits ? 4 : 2, yn = (size_t)(T * y_ld) + 64;
    std::vector<uint8_t> y0(yn * esz, 0x5a);
    uint8_t* dw = upload(w);
    uint16_t* dx = upload(x);
    uint8_t* dy = upload(y0);
    int32_t* ds = upload(sorted);
    int32_t* df = upload(off);
    std::vector<const uint8_t*> tab((size_t)E);
    for (int e = 0; e < E; ++e) tab[(size_t)e] = dw + (long long)e * c.N * rb;
    const uint8_t** dt = upload(tab);
    auto tensor = [](void* d, uint32_t dtp, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> stride) {
        RadTensor r{};
        r.data = d; r.dtype = dtp; r.rank = (uint32_t)shape.size();
        std::copy(shape.begin(), shape.end(), r.shape);
        std::copy(stride.begin(), stride.end(), r.stride);
        return r;
    };
    int rc;
    if (!moe) {
        const RadTensor ops[3] = { tensor(dx, RAD_BF16, { c.M, c.K }, { x_ld, 1 }), tensor(dw, RAD_U8, { c.N, rb }, { rb, 1 }),
                                   tensor(dy, c.logits ? RAD_F32 : RAD_BF16, { c.M, c.N }, { y_ld, 1 }) };
        const RadParam par[] = { { "type", RAD_P_STR, 0, 0, t.name, 0 }, { c.logits ? "n_vocab" : "N", RAD_P_INT, c.N, 0, nullptr, 0 },
                                 { c.logits ? "n_embd" : "K", RAD_P_INT, c.K, 0, nullptr, 0 } };
        RadArgs ra{};
        ra.t = ops; ra.n_t = 3; ra.p = par; ra.n_p = 3;
        rc = (c.logits ? g4r_logits_gemm_ggml : g4r_gemm_nt_ggml)(&ra, nullptr);
    } else {
        const RadTensor ops[5] = {
            tensor(dx, RAD_BF16, { c.M, c.K }, { x_ld, 1 }),
            tensor(c.table ? (void*)dt : (void*)dw, RAD_U8, { c.ne, c.N, rb }, { c.table ? 0 : c.N * rb, rb, 1 }),
            tensor(ds, RAD_I32, { T }, { 1 }), tensor(df, RAD_I32, { c.ne + 1 }, { 1 }),
            tensor(dy, RAD_BF16, { T, c.N }, { y_ld, 1 }) };
        const RadParam par[] = { { "type", RAD_P_STR, 0, 0, t.name, 0 }, { "N", RAD_P_INT, c.N, 0, nullptr, 0 },
                                 { "K", RAD_P_INT, c.K, 0, nullptr, 0 }, { "n_expert", RAD_P_INT, c.ne, 0, nullptr, 0 },
                                 { "top_k", RAD_P_INT, c.top_k, 0, nullptr, 0 }, { "a_order", RAD_P_STR, 0, 0, "token", 0 } };
        RadArgs ra{};
        ra.t = ops; ra.n_t = 5; ra.p = par; ra.n_p = 6;
        rc = g4r_moe_gemm_ggml(&ra, nullptr);
    }
    if (rc) { std::fprintf(stderr, "%s: launch refused (%d)\n", t.name, rc); return 1; }
    HIP(hipDeviceSynchronize());
    std::vector<uint8_t> y(yn * esz);
    HIP(hipMemcpy(y.data(), dy, y.size(), hipMemcpyDeviceToHost));
    long long bad = 0, n_out = 0, stray = 0;
    std::vector<uint8_t> written(yn * esz, 0);
    for (int i = 0; i < T; ++i) {
        const int flat = moe ? sorted[(size_t)i] : i;
        const int tok = flat < 0 ? -1 : (moe ? flat / c.top_k : i);
        const float* wm = &wf[(size_t)((long long)(moe ? ex[(size_t)i] : 0) * c.N * c.K)];
        for (int n = 0; n < c.N; ++n) {
            Exact s;
            if (tok >= 0)
                for (int k = 0; k < c.K; ++k) s.add((double)bf2f(x[(size_t)(tok * x_ld + k)]) * (double)wm[(long long)n * c.K + k]);
            const size_t at = (size_t)(i * y_ld + n);
            std::memset(&written[at * esz], 1, esz);
            ++n_out;
            if (c.logits) {
                const float want = (float)s.round(24);
                float got;
                std::memcpy(&got, &y[at * 4], 4);
                if (std::memcmp(&got, &want, 4) && !(want == 0.0f && got == 0.0f)) {
                    if (bad < 3) std::printf("    row %d col %d: got %a want %a\n", i, n, got, want);
                    ++bad;
                }
            } else {
                const double v = s.round(8);
                const uint16_t want = exact_bf16_bits(v);
                uint16_t got;
                std::memcpy(&got, &y[at * 2], 2);
                if (got != want && !(v == 0.0 && (got & 0x7fffu) == 0)) {
                    if (bad < 3) std::printf("    row %d col %d: got %04x want %04x\n", i, n, got, want);
                    ++bad;
                }
            }
        }
    }
    for (size_t b = 0; b < y.size(); ++b)
        if (!written[b] && y[b] != 0x5a) ++stray;
    std::printf("%-7s M=%-3d N=%-5d K=%-5d %-12s %8lld outputs, %lld not the exact sum's, %lld stray bytes%s\n", t.name, c.M, c.N, c.K,
                moe ? (c.table ? "experts tab" : "experts") : c.logits ? "output layer" : "dense", n_out, bad, stray,
                (bad || stray) ? "  FAIL" : "  ok");
    HIP(hipFree(dw)); HIP(hipFree(dx)); HIP(hipFree(dy)); HIP(hipFree(ds)); HIP(hipFree(df)); HIP(hipFree(dt));
    return (bad || stray) ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    void* ggml = argc > 2 ? dlopen(argv[1], RTLD_NOW | RTLD_LOCAL) : nullptr;
    if (!ggml) { std::fprintf(stderr, "usage: cr_gpu_check libggml-base.so TYPE...\n"); return 2; }
    const char* cr = std::getenv("G4R_CR");
    const int mode = cr ? std::atoi(cr) : 0;
    if (mode == 0) std::printf("G4R_CR is not set: this run measures the plain exact kernels against the exact sums (expect FAIL lines)\n");
    int fails = 0;
    for (int a = 2; a < argc; ++a) {
        const BlockType* t = block_type(argv[a]);
        if (!t) { std::fprintf(stderr, "unknown type %s\n", argv[a]); return 2; }
        Dequant dq = (Dequant)dlsym(ggml, (std::string("dequantize_row_") + t->name).c_str());
        if (!dq && !std::strcmp(t->name, "q2_0")) dq = q2_0_row;
        if (!dq) { std::fprintf(stderr, "ggml has no dequantize_row_%s\n", t->name); return 2; }
        const int Ke = t->qk <= 64 ? 1024 : 2560;      /* gate and up 2560, down 1024: the Coder's shapes, scaled */
        std::vector<Case> cs;
        for (int m : { 1, 2, 3, 4, 8, 16, 48 }) cs.push_back({ m, 520, 2560, 0, 1, false, false });
        for (int m : { 1, 2, 4 }) cs.push_back({ m, 300, 6144, 0, 1, false, false });   /* K staged in chunks */
        for (int m : { 1, 3 }) cs.push_back({ m, 1000, 2560, 0, 1, true, false });
        for (int m : { 1, 2, 4, 8, 16 }) cs.push_back({ m, 256, Ke, 24, 10, false, m == 2 });
        if (mode == 2) {
            cs.push_back({ 100, 260, 2560, 0, 1, false, false });
            cs.push_back({ 40, 256, Ke, 24, 10, false, false });
        }
        for (const Case& c : cs) fails += run(*t, dq, c);
    }
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
