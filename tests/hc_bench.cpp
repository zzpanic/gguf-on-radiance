/* hc_bench -- the g4r hc_read / hc_write_read decode forms (G4R_HC, g4r_hc.hip) against each other and,
 * where the SDK's libr4d can be loaded, against Radiance's own entry points, outside the server.
 *   hc_bench [N HC LOWRANK] [ITERS]          default 2560 4 320 200
 * For each M in 1 2 4 7 8 (and 9 12 16 when the plugin's rows take them: G4R_HC_ROWS=16 in a -DG4R_HC_MAXM=16 build),
 * each output form (no q, i8 q, i8 q + rotated q, e4m3 q) and both ops, it runs HC0 (copy) and HC1 (preload),
 * compares every output byte (x, inj, q, scale, rq, rscale, and h for
 * hc_write_read) with HC0 and with libr4d, and times each form (median microseconds a launch over batches of ITERS).
 * Above 8 rows libr4d's own rows are its tiled forms, another order, so there libr4d is shown but not compared.
 * Row check (the "rows" column): for M > 1 each g4r form's M-row launch must give every row the bytes that M launches
 * of that row alone give, so a sequence's bytes do not depend on how many others share the step.
 * UP.n: the up product on bf16 pairs, n weight rows in flight; DN: the down product on pairs; ONE: both in one launch.
 * These and libr4d give other last bits than HC0, so bytes are compared inside a group (UP.*; DN+UP.* and ONE; HC0 and
 * HC1), rows by the row check, and each form's x and d with f64. HCG0 and HCG (G4R_HC=5, 4: Radiance 2.13.0's form G, without and
 * with the write folded in) are in libr4d's group: their bytes must be libr4d's. HC_FORMS=quick: "i8 q" alone.
 * Exit status 1 on any byte that differs. Built by tests/hc_bench.sh. */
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
#include "rad_abi.h"
#include "g4r_rows.h"

extern "C" int g4r_hc_read(const RadArgs*, RadStream);
extern "C" int g4r_hc_write_read(const RadArgs*, RadStream);
extern "C" int64_t g4r_hc_read_scratch(const RadArgs*);
extern "C" void g4r_hc_set_level(int level);
extern "C" void g4r_hc_set_up2(int rows_in_flight);
extern "C" void g4r_hc_set_dn2(int on);
extern "C" void g4r_hc_set_one(int on);

/* r4d_emit.h's dispatch log, which the plugin defines in g4r_kernels.hip. */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0;
int          r4d_dispatch_n   = 0;

#define HIP(x) do { const hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); std::exit(2); } } while (0)

typedef int (*LaunchFn)(const RadArgs*, RadStream);
typedef int64_t (*ScratchFn)(const RadArgs*);

static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }

struct Buf {
    void* d = nullptr; size_t bytes = 0; std::vector<uint8_t> init;
    void alloc(size_t b) { bytes = b; HIP(hipMalloc(&d, b + 256)); init.assign(b, 0); }
    void upload() { HIP(hipMemcpy(d, init.data(), bytes, hipMemcpyHostToDevice)); }
    std::vector<uint8_t> down() const { std::vector<uint8_t> v(bytes); HIP(hipMemcpy(v.data(), d, bytes, hipMemcpyDeviceToHost)); return v; }
};

static RadTensor tensor(void* d, uint32_t dt, std::initializer_list<int64_t> shape, std::initializer_list<int64_t> stride) {
    RadTensor r{}; r.data = d; r.dtype = dt; r.rank = (uint32_t)shape.size();
    std::copy(shape.begin(), shape.end(), r.shape); std::copy(stride.begin(), stride.end(), r.stride); return r;
}

int main(int argc, char** argv) {
    const long N  = argc > 3 ? std::atol(argv[1]) : 2560;
    const long HC = argc > 3 ? std::atol(argv[2]) : 4;
    const long LR = argc > 3 ? std::atol(argv[3]) : 320;
    const int  IT = argc > 4 ? std::atoi(argv[4]) : argc == 2 ? std::atoi(argv[1]) : 200;
    const long HN = N * HC, MMAX = 16, G = 128;

    /* libr4d, if the SDK has it: Radiance's own entry points are the reference. */
    LaunchFn ref_read = nullptr, ref_wread = nullptr; ScratchFn ref_scr = nullptr;
    for (const char* p : { "libr4d.so", "/opt/radiance/lib/radiance/kernels/libr4d.so", "/opt/radiance/lib/libr4d.so",
                           "/opt/radiance/kernels/libr4d.so" }) {
        if (void* h = dlopen(p, RTLD_NOW | RTLD_LOCAL)) {
            ref_read  = (LaunchFn)dlsym(h, "r4d_rad_hc_read");
            ref_wread = (LaunchFn)dlsym(h, "r4d_rad_hc_write_read");
            ref_scr   = (ScratchFn)dlsym(h, "r4d_rad_hc_read_scratch");
            if (ref_read && ref_wread && ref_scr) { std::printf("reference: %s\n", p); break; }
            ref_read = ref_wread = nullptr; ref_scr = nullptr;
        }
    }
    if (!ref_read) std::printf("reference: libr4d not found (set LD_LIBRARY_PATH); comparing the g4r forms with HC0 only\n");

    std::mt19937 rng(17); std::normal_distribution<float> nd(0.0f, 1.0f);
    auto fill_bf = [&](Buf& b, float sc) { auto* p = (uint16_t*)b.init.data(); for (size_t i = 0; i < b.bytes / 2; ++i) p[i] = bf(nd(rng) * sc); };
    Buf h, w, down, up, injw, x, inj, q, qs, rq, rqs, injp, scr;
    h.alloc(MMAX * HN * 2); fill_bf(h, 1.0f);
    w.alloc(HN * 4); { auto* p = (float*)w.init.data(); for (long i = 0; i < HN; ++i) p[i] = 1.0f + 0.1f * nd(rng); }
    down.alloc(LR * HN * 2); fill_bf(down, 1.0f / std::sqrt((float)HN));
    up.alloc(HN * LR * 2); fill_bf(up, 1.0f / std::sqrt((float)LR));
    injw.alloc(HC * HN * 2); fill_bf(injw, 1.0f / std::sqrt((float)HN));
    x.alloc(MMAX * N * 2); fill_bf(x, 1.0f);           /* hc_write_read: the previous block's output */
    inj.alloc(MMAX * HC * 2);
    q.alloc(MMAX * N); qs.alloc(MMAX * (N / G) * 4); rq.alloc(MMAX * N); rqs.alloc(MMAX * (N / G) * 4);
    injp.alloc(MMAX * HC * 2); fill_bf(injp, 0.5f);
    for (Buf* b : { &h, &w, &down, &up, &injw, &x, &inj, &q, &qs, &rq, &rqs, &injp }) b->upload();

    const int qforms = 4;   /* 0 none, 1 i8, 2 i8 + rotated, 3 e4m3 */
    const char* qname[] = { "no q", "i8 q", "i8 q+rot", "e4m3 q" };
    int bad = 0;
    const long cap = g4r_hc_rows_cap();
    std::printf("plugin hc rows up to %ld (G4R_HC_ROWS; build cap %d)\n", cap, G4R_HC_MAXM);
    std::printf("%-14s %-9s %2s ", "op", "q", "M");
    for (const char* c : { "libr4d", "HC0", "HC1", "UP.1", "UP.2", "UP.4", "UP.8", "DN", "DN+UP.1", "DN+UP.8", "ONE", "HC1b", "HCG0", "HCG" })
        std::printf(" %8s", c);
    std::printf("  rows\n");
    for (int op = 0; op < 2; ++op)
    for (int qf = 0; qf < qforms; ++qf)
    for (long M : { 1L, 2L, 4L, 7L, 8L, 9L, 12L, 16L }) {
        if (M > cap) continue;
        if (std::getenv("HC_FORMS") && qf != 1) continue;
        const uint32_t qdt = qf == 3 ? RAD_F8E4M3 : RAD_I8;
        auto pi = [](const char* k, long long v) { RadParam r{}; r.key = k; r.kind = RAD_P_INT; r.ival = v; return r; };
        auto ps = [](const char* k, const char* v) { RadParam r{}; r.key = k; r.kind = RAD_P_STR; r.sval = v; return r; };
        auto pf = [](const char* k, double v) { RadParam r{}; r.key = k; r.kind = RAD_P_F64; r.dval = v; return r; };
        const RadParam par[] = { pi("M", M), pi("n", N), pi("hc", HC), pi("lowrank", LR), pf("eps", 1e-6),
                                 ps("dtype", "bf16"), pf("wadd", 0.0), pi("inject", 1), pi("group", G),
                                 pi("rotate", qf == 2), ps("mix", "bf16") };
        /* The operands of rows [r0, r0 + m). */
        auto at = [](const Buf& b, long off) { return b.d ? (void*)((char*)b.d + off) : nullptr; };
        auto make_ops = [&](RadTensor* o, long m, long r0) {
            o[0] = tensor(at(h, r0 * HN * 2), RAD_BF16, { m, HN }, { HN, 1 }); o[1] = tensor(w.d, RAD_F32, { HN }, { 1 });
            o[2] = tensor(down.d, RAD_BF16, { LR, HN }, { HN, 1 }); o[3] = tensor(up.d, RAD_BF16, { HN, LR }, { LR, 1 });
            o[4] = tensor(injw.d, RAD_BF16, { HC, HN }, { HN, 1 }); o[5] = tensor(at(x, r0 * N * 2), RAD_BF16, { m, N }, { N, 1 });
            o[6] = tensor(at(inj, r0 * HC * 2), RAD_BF16, { m, HC }, { HC, 1 });
            o[7] = tensor(qf ? at(q, r0 * N) : nullptr, qdt, { m, N }, { N, 1 });
            o[8] = tensor(qf ? at(qs, r0 * (N / G) * 4) : nullptr, RAD_F32, { m, N / G }, { N / G, 1 });
            o[9] = tensor(qf == 2 ? at(rq, r0 * N) : nullptr, qdt, { m, N }, { N, 1 });
            o[10] = tensor(qf == 2 ? at(rqs, r0 * (N / G) * 4) : nullptr, RAD_F32, { m, N / G }, { N / G, 1 });
            o[11] = tensor(at(injp, r0 * HC * 2), RAD_BF16, { m, HC }, { HC, 1 });
        };
        RadTensor ops[12];
        make_ops(ops, M, 0);
        /* An absent optional operand is a null data pointer (r4d_opt). */
        RadArgs a{}; a.p = par; a.n_p = (int)(sizeof par / sizeof par[0]);
        a.t = ops; a.n_t = op ? 12 : 11;
        /* One row alone: M = 1 in the params (the band), the operands at the row. */
        RadParam par1[sizeof par / sizeof par[0]];
        std::copy(std::begin(par), std::end(par), par1);
        par1[0].ival = 1;
        RadTensor ops1[12];
        RadArgs a1 = a; a1.p = par1; a1.t = ops1;
        const int64_t need = std::max<int64_t>(g4r_hc_read_scratch(&a), ref_scr ? ref_scr(&a) : 0);
        if (!scr.d || scr.bytes < (size_t)need) { if (scr.d) HIP(hipFree(scr.d)); scr.alloc((size_t)need); }
        a.scratch = scr.d; a.scratch_bytes = need; a1.scratch = scr.d; a1.scratch_bytes = need;

        auto reset = [&] { for (Buf* b : { &h, &x, &inj, &q, &qs, &rq, &rqs }) b->upload(); HIP(hipMemset(scr.d, 0, scr.bytes)); };
        auto outputs = [&] {
            std::vector<uint8_t> o;
            auto add = [&](const Buf& b, size_t bytes) { auto v = b.down(); o.insert(o.end(), v.begin(), v.begin() + bytes); };
            add(x, M * N * 2); add(inj, M * HC * 2);
            if (op) add(h, M * HN * 2);
            if (qf) { add(q, M * N); add(qs, M * (N / G) * 4); }
            if (qf == 2) { add(rq, M * N); add(rqs, M * (N / G) * 4); }
            return o;
        };
        LaunchFn mine = op ? g4r_hc_write_read : g4r_hc_read;
        LaunchFn ref  = op ? ref_wread : ref_read;
        /* grp: forms of one group must give the same bytes. libr4d has a group of its own: since 2.12.0 its matrix-core
         * forms serve hc 4, n 2560 at bf16, which are another order. */
        struct Form { const char* name; int level; bool ref; int up2, dn2, one, grp; } forms[] = {
            { "libr4d", 0, true, 0, 0, 0, 0 }, { "HC0", 1, false, 0, 0, 0, 1 }, { "HC1", 2, false, 0, 0, 0, 1 },
            { "UP.1", 2, false, 1, 0, 0, 2 }, { "UP.2", 2, false, 2, 0, 0, 2 }, { "UP.4", 2, false, 4, 0, 0, 2 },
            { "UP.8", 2, false, 8, 0, 0, 2 }, { "DN", 2, false, 0, 1, 0, 3 }, { "DN+UP.1", 2, false, 1, 1, 0, 4 },
            { "DN+UP.8", 2, false, 8, 1, 0, 4 }, { "ONE", 2, false, 8, 1, 1, 4 }, { "HC1b", 2, false, 0, 0, 0, 1 },
            /* G4R_HC=5 and 4: Radiance 2.13.0's form G copied, without and with the write folded in. In libr4d's group: every
             * byte must be libr4d's own (1..8 rows; above, they refuse and are skipped). */
            { "HCG0", 5, false, 0, 0, 0, 0 }, { "HCG", 4, false, 0, 0, 0, 0 } };
        constexpr int NF = sizeof forms / sizeof forms[0];
        std::vector<uint8_t> bases[5];
        char cell[NF][16]; std::string verdict, rowcheck = M > 1 ? "same" : "-";
        for (int f = 0; f < NF; ++f) {
            const Form& F = forms[f];
            LaunchFn fn = F.ref ? ref : mine;
            if (!fn || (F.level >= 4 && M > 8)) { std::snprintf(cell[f], 16, "-"); continue; }
            if (!F.ref) { g4r_hc_set_level(F.level); g4r_hc_set_up2(F.up2); g4r_hc_set_dn2(F.dn2); g4r_hc_set_one(F.one); }
            reset();
            int rc = fn(&a, nullptr);
            if (rc != RAD_OK) { std::snprintf(cell[f], 16, "rc %d", rc); if (!F.ref) ++bad; continue; }
            HIP(hipDeviceSynchronize());
            const std::vector<uint8_t> o = outputs();
            /* Rows above 8: libr4d serves them with its tiled forms, so it is no reference there. */
            if (F.ref && M > 8) { std::snprintf(cell[f], 16, "tiled"); continue; }
            if (op == 0 && qf == 1 && f != 1 && f != NF - 1) {   /* x and d against f64 products over what the form itself read */
                const auto sb = scr.down(), xb = x.down();
                const auto* d = (const uint16_t*)sb.data(); const auto* sc = (const float*)(sb.data() + M * LR * 2);
                const auto* xo = (const uint16_t*)xb.data(); const auto* hp = (const uint16_t*)h.init.data();
                const auto* wp = (const float*)w.init.data(); const auto* upw = (const uint16_t*)up.init.data();
                auto fb = [](uint16_t v) { const uint32_t u = (uint32_t)v << 16; float r; std::memcpy(&r, &u, 4); return r; };
                double se = 0, sr = 0, mx = 0; long cnt = 0;
                for (long r = 0; r < M; ++r) for (long i = 0; i < N; i += 5) {
                    double acc = 0;
                    for (long c = 0; c < HC; ++c) {
                        const long j = c * N + i; double a = 0;
                        for (long k = 0; k < LR; ++k) a += (double)fb(d[r * LR + k]) * fb(upw[j * LR + k]);
                        acc += 1.0 / (1.0 + std::exp(-a)) * ((double)fb(hp[r * HN + j]) * sc[r * 8 + c] * wp[j]);
                    }
                    acc /= HC; const double e = fb(xo[r * N + i]) - acc; se += e * e; sr += acc * acc; mx = std::max(mx, std::fabs(e)); ++cnt;
                }
                const auto* dnw = (const uint16_t*)down.init.data(); double de = 0, dr = 0;
                std::vector<double> Nv(HN);
                for (long r = 0; r < M; ++r) {
                    for (long j = 0; j < HN; ++j) Nv[j] = fb(bf(fb(hp[r * HN + j]) * sc[r * 8 + j / N] * wp[j]));
                    for (long k = 0; k < LR; k += 7) {
                        double a = 0; for (long j = 0; j < HN; ++j) a += Nv[j] * fb(dnw[k * HN + j]);
                        a /= HC; a = a / (1.0 + std::exp(-a)); const double e = fb(d[r * LR + k]) - a; de += e * e; dr += a * a;
                    }
                }
                char eb[128]; std::snprintf(eb, 128, "\n      %-8s against f64: x rms %.3e max %.2e, d rms %.3e", F.name, std::sqrt(se / sr),
                                            mx / std::sqrt(sr / cnt), std::sqrt(de / dr)); verdict += eb;
            }
            if (!F.ref && M > 1) {   /* the row check: every row launched alone, one after another, from the same start */
                reset();
                int rc1 = RAD_OK;
                for (long r = 0; r < M; ++r) { make_ops(ops1, 1, r); rc1 |= fn(&a1, nullptr); }
                HIP(hipDeviceSynchronize());
                if (rc1 != RAD_OK) { rowcheck = "rc"; ++bad; }
                else if (outputs() != o) { rowcheck = std::string("DIFF:") + F.name; ++bad; }
            }
            std::vector<uint8_t>& base = bases[F.grp];
            if (base.empty()) base = o;
            else if (o != base) {
                size_t first = 0; while (first < o.size() && o[first] == base[first]) ++first;
                const size_t ndiff = (size_t)std::count_if(o.begin(), o.end(), [&, i = (size_t)0](uint8_t v) mutable { return v != base[i++]; });
                verdict += std::string(" ") + F.name + " differs (" + std::to_string(ndiff) + " bytes, first at " + std::to_string(first) + ")";
                ++bad;
            }
            /* Timing: outputs drift launch to launch; only the time is read. */
            std::vector<float> t;
            hipEvent_t e0, e1; HIP(hipEventCreate(&e0)); HIP(hipEventCreate(&e1));
            for (int b = 0; b < 7; ++b) {
                reset(); HIP(hipDeviceSynchronize());
                HIP(hipEventRecord(e0, nullptr));
                for (int i = 0; i < IT; ++i) rc |= fn(&a, nullptr);
                HIP(hipEventRecord(e1, nullptr)); HIP(hipEventSynchronize(e1));
                float ms = 0; HIP(hipEventElapsedTime(&ms, e0, e1)); t.push_back(ms * 1000.0f / IT);
            }
            HIP(hipEventDestroy(e0)); HIP(hipEventDestroy(e1));
            std::sort(t.begin(), t.end());
            std::snprintf(cell[f], 16, "%.2f", t[t.size() / 2]);
        }
        std::printf("%-14s %-9s %2ld ", op ? "hc_write_read" : "hc_read", qname[qf], M);
        for (int f = 0; f < NF; ++f) std::printf(" %8s", cell[f]);
        std::printf("  %-5s %s\n", rowcheck.c_str(), verdict.empty() ? "same in each group" : verdict.c_str());
    }
    std::printf(bad ? "FAIL: %d\n" : "all identical\n", bad);
    return bad ? 1 : 0;
}
