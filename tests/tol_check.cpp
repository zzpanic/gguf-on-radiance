/* tests/tol_check.cpp -- the kernels held against the exact answer, on the model's own inputs and weights, place by place.
 *
 *   SO=PLUGIN.so tests/so_tests.sh tol_check REC.bin OUT.tsv [ROWS...]       (tools/tolerance.sh runs it for each variant)
 *
 * REC.bin is tests/tol_rec.hip's recording. Each sample is one input row with 64 weight rows it met when served. The 64 rows are
 * repeated to the tensor's real N, so the launch has the served shape; the other token rows are other samples. The exact answer is
 * the sum in double precision over llama.cpp's own reading of the blocks: the weights exactly as the GGUF gives them.
 *
 * One line a sample and row count: place, op, type, N, K, token rows, sample, step, expert, rank, outputs, and sums over them:
 *   se     squared error of the kernel           si   the same if the exact answer were only rounded once to the output's format
 *   ss     squared exact answer                  sds  error x exact answer (its lean: sds / ss)
 *   worst  largest error                         faults   outputs that differ from the same weight row's first copy, or stray writes
 * This program measures and judges nothing: tools/tolerance.py does. Exit 1 only for a fault, a refusal or an output that is no number. */
#include <hip/hip_runtime.h>

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "rad_abi.h"
#include "tol_case.h"

extern "C" int g4r_moe_gemm_ggml(const RadArgs* a, RadStream s);
extern "C" int g4r_gemm_nt_ggml(const RadArgs* a, RadStream s);
extern "C" int g4r_logits_gemm_ggml(const RadArgs* a, RadStream s);

namespace {

typedef void (*Dequant)(const void*, float*, int64_t);
#define HIP(x) do { if ((x) != hipSuccess) { std::fprintf(stderr, "tol_check: %s failed\n", #x); std::exit(2); } } while (0)

float bf2f(uint16_t h) { const uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
/* The nearest bf16, ties to even, straight from the double. */
double to_bf16(double v) {
    if (v == 0.0 || !std::isfinite(v)) return v;
    int e;
    const double m = std::frexp(std::fabs(v), &e), r = std::nearbyint(std::ldexp(m, 8));
    return std::copysign(std::ldexp(r, e - 8), v);
}
void q2_0_row(const void* p, float* y, int64_t k) {           /* for a ggml release without it */
    const uint8_t* b = (const uint8_t*)p;
    for (int64_t i = 0; i < k / 64; ++i, b += 18) {
        const int h = b[0] | (b[1] << 8), e = (h >> 10) & 31;
        const float d = (h >> 15 ? -1.0f : 1.0f) * (e ? std::ldexp(1.0f + (h & 1023) / 1024.0f, e - 15) : std::ldexp((h & 1023) / 1024.0f, -14));
        for (int j = 0; j < 64; ++j) y[i * 64 + j] = d * (float)(((b[2 + j / 4] >> (2 * (j % 4))) & 3) - 1);
    }
}

struct Place { TolHead h; std::vector<uint8_t> slot; };
struct Sample { int place, s; const TolSample* t; const uint16_t* x; const uint8_t* w; std::vector<double> want; double ss = 0, si = 0; };

std::vector<Place> load(const char* path) {
    FILE* f = std::fopen(path, "rb");
    char m[8]; uint32_t n = 0;
    if (!f || std::fread(m, 1, 8, f) != 8 || std::memcmp(m, "G4RTOL01", 8) || std::fread(&n, 4, 1, f) != 1 || n > 100000) {
        std::fprintf(stderr, "tol_check: %s is no recording\n", path); std::exit(2); }
    std::vector<Place> v(n);
    for (Place& p : v) {
        if (std::fread(&p.h, sizeof p.h, 1, f) != 1 || p.h.R < 1 || p.h.S < 1 || p.h.K < 1 || p.h.rb < 1 || p.h.bytes != tol_bytes(p.h) || p.h.bytes > (1 << 30)) {
            std::fprintf(stderr, "tol_check: %s is cut short\n", path); std::exit(2); }
        p.slot.resize((size_t)p.h.bytes);
        if (std::fread(p.slot.data(), 1, p.slot.size(), f) != p.slot.size()) { std::fprintf(stderr, "tol_check: %s is cut short\n", path); std::exit(2); }
    }
    std::fclose(f);
    return v;
}

RadTensor tensor(void* d, uint32_t dt, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> stride) {
    RadTensor r{};
    r.data = decltype(r.data)(d); r.dtype = dt; r.rank = (uint32_t)shape.size();
    std::copy(shape.begin(), shape.end(), r.shape); std::copy(stride.begin(), stride.end(), r.stride);
    return r;
}
/* R weight rows at `d`, repeated to N rows. */
void tile(uint8_t* d, const uint8_t* w, int64_t R, int64_t N, int64_t rb) {
    std::vector<uint8_t> b((size_t)(N * rb));
    for (int64_t n = 0; n < N; ++n) std::memcpy(&b[(size_t)(n * rb)], w + (n % R) * rb, (size_t)rb);
    HIP(hipMemcpy(d, b.data(), b.size(), hipMemcpyHostToDevice));
}

struct Bench {
    FILE* out; long long faults = 0, refused = 0;
    /* One output row of one sample against its exact answer. */
    void line(const Place& p, const Sample& q, int M, const uint8_t* y, bool f32, long long stray) {
        double se = 0, sds = 0, worst = 0;
        long long bad = stray;
        const int R = p.h.R, sz = f32 ? 4 : 2;
        for (int64_t n = 0; n < p.h.N; ++n) {
            if (n >= R) { bad += std::memcmp(y + n * sz, y + (n % R) * sz, (size_t)sz) != 0; continue; }
            float g; uint16_t h;
            if (f32) std::memcpy(&g, y + n * 4, 4); else { std::memcpy(&h, y + n * 2, 2); g = bf2f(h); }
            if (!std::isfinite(g)) { ++bad; continue; }
            const double d = (double)g - q.want[(size_t)n];
            se += d * d; sds += d * q.want[(size_t)n]; worst = std::max(worst, std::fabs(d));
        }
        faults += bad;
        std::fprintf(out, "%d\t%s\t%s\t%lld\t%lld\t%d\t%d\t%u\t%u\t%u\t%d\t%.17g\t%.17g\t%.17g\t%.17g\t%.9g\t%lld\n", q.place, p.h.op, p.h.type,
                     (long long)p.h.N, (long long)p.h.K, M, q.s, q.t->step, q.t->expert, q.t->rank, R, se, q.si, q.ss, sds, worst, bad);
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: tol_check libggml-base.so REC.bin OUT.tsv [ROWS...]\n"); return 2; }
    void* ggml = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);       /* absent: q2_0 only */
    std::vector<Place> places = load(argv[2]);
    std::vector<int> Ms;
    for (int i = 4; i < argc; ++i) Ms.push_back(std::atoi(argv[i]));
    if (Ms.empty()) Ms = { 1, 2, 4, 8, 16 };
    const uint32_t first = std::getenv("BENCH_TOL_FROM") ? (uint32_t)std::atoi(std::getenv("BENCH_TOL_FROM")) : 64;   /* earlier steps are the warm-up's */
    Bench B{ std::fopen(argv[3], "w") };
    if (!B.out) { std::fprintf(stderr, "tol_check: can't write %s\n", argv[3]); return 2; }
    std::fprintf(B.out, "place\top\ttype\tN\tK\trows\tsample\tstep\texpert\trank\tn\tse\tsi\tss\tsds\tworst\tfaults\n");

    /* The samples of one op, type and shape run together: the token rows of a launch are each other's company. */
    std::map<std::string, std::vector<Sample>> cases;
    long long early = 0;
    for (size_t i = 0; i < places.size(); ++i) {
        const Place& p = places[i];
        Dequant dq = ggml ? (Dequant)dlsym(ggml, (std::string("dequantize_row_") + p.h.type).c_str()) : nullptr;
        if (!dq && !std::strcmp(p.h.type, "q2_0")) dq = q2_0_row;
        if (!dq) { std::fprintf(stderr, "tol_check: no reader for %s\n", p.h.type); return 2; }
        if (p.h.rb != tol_row_bytes(p.h.type, p.h.K)) { std::fprintf(stderr, "tol_check: %s rows of %lld values recorded as %lld bytes\n", p.h.type, (long long)p.h.K, (long long)p.h.rb); return 2; }
        for (int s = 0; s < p.h.S; ++s) {
            Sample q;
            q.place = (int)i; q.s = s; q.t = (const TolSample*)(p.slot.data() + 64) + s;
            if (q.t->step < first) { ++early; continue; }
            q.x = (const uint16_t*)(p.slot.data() + tol_x_at(p.h, s)); q.w = p.slot.data() + tol_w_at(p.h, s);
            std::vector<float> wf((size_t)p.h.K);
            const bool f32 = p.h.op[0] == 'l';
            for (int r = 0; r < p.h.R; ++r) {
                dq(q.w + (int64_t)r * p.h.rb, wf.data(), p.h.K);
                double t = 0;
                for (int64_t k = 0; k < p.h.K; ++k) t += (double)bf2f(q.x[k]) * (double)wf[(size_t)k];
                const double e = (f32 ? (double)(float)t : to_bf16(t)) - t;
                q.want.push_back(t); q.ss += t * t; q.si += e * e;
            }
            /* The bench's own fault, not a kernel's: weights read from the wrong place, or an input taken before it was written. */
            if (!std::isfinite(q.ss) || q.ss <= 0) { std::fprintf(stderr, "tol_check: place %zu sample %d (%s %lldx%lld): the exact answer is no number; the recording is wrong\n", i, s, p.h.type, (long long)p.h.N, (long long)p.h.K); return 2; }
            cases[std::string(p.h.op) + " " + p.h.type + " " + std::to_string(p.h.N) + " " + std::to_string(p.h.K) + (q.t->by_slot ? " by slot" : "")].push_back(std::move(q));
        }
    }
    if (early) std::fprintf(stderr, "tol_check: %lld samples from the warm-up left out\n", early);
    if (cases.empty()) { std::fprintf(stderr, "tol_check: no samples\n"); return 2; }

    for (auto& [name, v] : cases) {
        const TolHead& h = places[(size_t)v[0].place].h;
        const bool moe = tol_moe(h), f32 = h.op[0] == 'l', by_slot = moe && v[0].t->by_slot;      /* by_slot: an input row a slot, as the down step has */
        const int P = 24, top_k = moe ? 10 : 1;                 /* experts on the card at once */
        const int64_t es = h.N * h.rb;
        const size_t sz = f32 ? 4 : 2;
        uint8_t* dw; HIP(hipMalloc((void**)&dw, (size_t)(es * (moe ? P : 1))));
        std::vector<uint8_t*> tab(P); for (int e = 0; e < P; ++e) tab[(size_t)e] = dw + (moe ? e : 0) * es;
        uint8_t** dt; HIP(hipMalloc((void**)&dt, sizeof(void*) * P)); HIP(hipMemcpy(dt, tab.data(), sizeof(void*) * P, hipMemcpyHostToDevice));
        const int big = *std::max_element(Ms.begin(), Ms.end()), T1 = big * top_k;
        uint16_t* dx; HIP(hipMalloc((void**)&dx, (size_t)((by_slot ? T1 : big) * h.K * 2)));
        uint8_t* dy; HIP(hipMalloc((void**)&dy, (size_t)(T1 * h.N) * sz + 256));
        int32_t *ds, *df; HIP(hipMalloc((void**)&ds, (size_t)T1 * 4)); HIP(hipMalloc((void**)&df, (P + 1) * 4));
        int on_card = -1;
        long long lines = 0;
        for (size_t at = 0; at < v.size(); at += moe ? P : 1) {
            const int here = (int)std::min(v.size() - at, (size_t)(moe ? P : 1));
            if (moe) for (int e = 0; e < P; ++e) tile(tab[(size_t)e], v[at + (size_t)(e % here)].w, h.R, h.N, h.rb);
            else if (on_card != v[at].place) { tile(dw, v[at].w, h.R, h.N, h.rb); on_card = v[at].place; }
            for (int M : Ms) {
                /* Dense: one judged row, in another position each time. Experts: up to M judged tokens, each with its own expert. */
                for (int g = 0; g < here; g += moe ? M : 1) {
                    const int judged = moe ? std::min(M, here - g) : 1, pos = moe ? 0 : (int)(at % (size_t)M);
                    std::vector<uint16_t> x((size_t)(M * h.K));
                    for (int m = 0; m < M; ++m) {
                        const bool own = moe ? m < judged : m == pos;
                        const Sample& q = v[own ? at + (size_t)(moe ? g + m : 0) : (at + (size_t)m + 1) % v.size()];
                        std::memcpy(&x[(size_t)(m * h.K)], q.x, (size_t)h.K * 2);
                    }
                    if (!by_slot) HIP(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
                    const int T = M * top_k;
                    const size_t yb = (size_t)(T * h.N) * sz;
                    std::vector<uint8_t> y(yb + 256, 0x5a);
                    HIP(hipMemcpy(dy, y.data(), y.size(), hipMemcpyHostToDevice));
                    std::vector<int> row_of((size_t)M, 0);
                    int rc;
                    if (moe) {
                        std::vector<std::pair<int, int>> sl;     /* (expert, token * top_k + rank) */
                        for (int m = 0; m < M; ++m)
                            for (int k = 0; k < top_k; ++k) sl.push_back({ ((m < judged ? g + m : m) + k * 2 + (k > 0)) % P, m * top_k + k });
                        std::stable_sort(sl.begin(), sl.end(), [](auto& a, auto& b) { return a.first < b.first; });
                        std::vector<int32_t> so, of((size_t)P + 1, 0);
                        for (size_t i = 0; i < sl.size(); ++i) {
                            so.push_back(sl[i].second); ++of[(size_t)sl[i].first + 1];
                            if (sl[i].second % top_k == 0) row_of[(size_t)(sl[i].second / top_k)] = (int)i;
                        }
                        for (int e = 0; e < P; ++e) of[(size_t)e + 1] += of[(size_t)e];
                        if (by_slot) {
                            x.resize((size_t)(T * h.K));
                            for (int i = 0; i < T; ++i) {
                                const int m = sl[(size_t)i].second / top_k;
                                const bool own = m < judged && sl[(size_t)i].second % top_k == 0;
                                std::memcpy(&x[(size_t)(i * h.K)], v[own ? at + (size_t)(g + m) : (at + (size_t)i + 1) % v.size()].x, (size_t)h.K * 2);
                            }
                            HIP(hipMemcpy(dx, x.data(), x.size() * 2, hipMemcpyHostToDevice));
                        }
                        HIP(hipMemcpy(ds, so.data(), so.size() * 4, hipMemcpyHostToDevice)); HIP(hipMemcpy(df, of.data(), of.size() * 4, hipMemcpyHostToDevice));
                        const RadTensor ops[5] = { tensor(dx, RAD_BF16, { by_slot ? T : M, h.K }, { h.K, 1 }), tensor(dt, RAD_U8, { P, h.N, h.rb }, { 0, h.rb, 1 }),
                                                   tensor(ds, RAD_I32, { T }, { 1 }), tensor(df, RAD_I32, { P + 1 }, { 1 }), tensor(dy, RAD_BF16, { T, h.N }, { h.N, 1 }) };
                        const RadParam par[] = { { "type", RAD_P_STR, 0, 0, h.type, 0 }, { "N", RAD_P_INT, h.N, 0, nullptr, 0 }, { "K", RAD_P_INT, h.K, 0, nullptr, 0 },
                                                 { "n_expert", RAD_P_INT, P, 0, nullptr, 0 }, { "top_k", RAD_P_INT, top_k, 0, nullptr, 0 },
                                                 { "a_order", RAD_P_STR, 0, 0, by_slot ? "sorted" : "token", 0 } };
                        RadArgs ra{}; ra.t = ops; ra.n_t = 5; ra.p = par; ra.n_p = 6;
                        rc = g4r_moe_gemm_ggml(&ra, nullptr);
                    } else {
                        row_of[(size_t)pos] = pos;
                        const RadTensor ops[3] = { tensor(dx, RAD_BF16, { M, h.K }, { h.K, 1 }), tensor(dw, RAD_U8, { h.N, h.rb }, { h.rb, 1 }),
                                                   tensor(dy, f32 ? RAD_F32 : RAD_BF16, { M, h.N }, { h.N, 1 }) };
                        const RadParam par[] = { { "type", RAD_P_STR, 0, 0, h.type, 0 }, { f32 ? "n_vocab" : "N", RAD_P_INT, h.N, 0, nullptr, 0 },
                                                 { f32 ? "n_embd" : "K", RAD_P_INT, h.K, 0, nullptr, 0 } };
                        RadArgs ra{}; ra.t = ops; ra.n_t = 3; ra.p = par; ra.n_p = 3;
                        rc = (f32 ? g4r_logits_gemm_ggml : g4r_gemm_nt_ggml)(&ra, nullptr);
                    }
                    if (rc) { std::fprintf(stderr, "tol_check: %s at %d token rows: refused (%d)\n", name.c_str(), M, rc); ++B.refused; break; }
                    HIP(hipDeviceSynchronize()); HIP(hipMemcpy(y.data(), dy, y.size(), hipMemcpyDeviceToHost));
                    long long stray = 0;
                    for (size_t b = yb; b < y.size(); ++b) stray += y[b] != 0x5a;
                    for (int j = 0; j < judged; ++j) {
                        const Sample& q = v[at + (size_t)(moe ? g + j : 0)];
                        B.line(places[(size_t)q.place], q, M, &y[(size_t)(row_of[(size_t)(moe ? j : pos)] * h.N) * sz], f32, j ? 0 : stray);
                        ++lines;
                    }
                }
            }
        }
        std::fprintf(stderr, "tol_check: %-32s %zu samples, %lld checks\n", name.c_str(), v.size(), lines);
        HIP(hipFree(dw)); HIP(hipFree(dt)); HIP(hipFree(dx)); HIP(hipFree(dy)); HIP(hipFree(ds)); HIP(hipFree(df));
    }
    const bool wrote = std::fclose(B.out) == 0;
    std::printf("%lld faults, %lld refused%s\n", B.faults, B.refused, wrote ? "" : ", OUT NOT WRITTEN");
    return B.faults || B.refused || !wrote ? 1 : 0;
}
