/* tests/tol_rec.hip -- records what the served kernels are really given, from a finished plugin that isn't changed or rebuilt.
 *
 * Built as a plugin of its own that needs the real one (tools/tolerance.sh): every symbol it doesn't define is the real plugin's, and
 * the rows it hands the engine are the real rows with one small copy launched in front. The engine records that copy with the step
 * and replays it, so a place's samples keep changing as the model writes.
 *
 * A place is one weight tensor, or one layer's experts of one shape. For each, every TOL_EVERY-th decode step keeps one token row
 * and the first 64 weight rows it met; for experts, another expert each time and its rank among the ten. TOL_REC=FILE is written once
 * FILE.now exists, which the script makes when the server is idle. Not when the engine closes: a server's own tools hold its plugins open
 * and it leaves by _Exit, so rad_plugin_close never runs. TOL_REC unset: the real rows, untouched. Launches of more than 16 token rows (prompts) aren't recorded.
 * Never time a run with it: nothing chains or overlaps, and each copy is a launch. */
#include <hip/hip_runtime.h>

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "rad_abi.h"
#include "tol_case.h"

struct TolCopy {
    const uint8_t* x; long long x_pitch;             /* bytes */
    const uint8_t* w; const uint8_t* const* wt; long long w_ld, w_es;
    const int* sorted; const int* off; uint8_t* slot;
    int M, T, E, top_k, by_row, moe, K, rb, R, S, every, pad;
};

__global__ void tol_copy(TolCopy a) {
    __shared__ int sh[6];                            /* go, sample, x row, expert, rank, step */
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        uint32_t* cnt = (uint32_t*)a.slot;
        const uint32_t c = *cnt;
        *cnt = c + 1;
        sh[0] = c % (uint32_t)a.every == 0; sh[1] = (int)((c / (uint32_t)a.every) % (uint32_t)a.S);
        sh[2] = (int)((c / (uint32_t)a.every) % (uint32_t)a.M); sh[3] = 0; sh[4] = 0; sh[5] = (int)c;
        if (sh[0] && a.moe) {
            int i = (int)(((c / (uint32_t)a.every) * 7u + 3u) % (uint32_t)a.T), tries = 0;
            while (tries < a.T && a.sorted[i] < 0) { i = (i + 1) % a.T; ++tries; }      /* a dropped slot has no token */
            if (tries == a.T) sh[0] = 0;
            else {
                int e = 0;
                while (e < a.E - 1 && a.off[e + 1] <= i) ++e;
                sh[2] = a.by_row ? i : a.sorted[i] / a.top_k; sh[3] = e; sh[4] = a.sorted[i] % a.top_k;
            }
        }
    }
    __syncthreads();
    if (!sh[0]) return;
    const int s = sh[1];
    TolSample* h = (TolSample*)(a.slot + 64) + s;
    if (tid == 0) { h->step = (uint32_t)sh[5]; h->row = (uint32_t)sh[2]; h->rows = (uint32_t)a.M; h->expert = (uint32_t)sh[3]; h->rank = (uint32_t)sh[4]; h->by_slot = (uint32_t)a.by_row; }
    const uint32_t* xs = (const uint32_t*)(a.x + (long long)sh[2] * a.x_pitch);
    uint32_t* xd = (uint32_t*)(a.slot + 64 + (long long)a.S * (long long)sizeof(TolSample) + (long long)s * a.K * 2);
    for (int i = tid; i < a.K / 2; i += 256) xd[i] = xs[i];
    const uint8_t* w = a.moe ? (a.wt ? a.wt[sh[3]] : a.w + (long long)sh[3] * a.w_es) : a.w;
    uint8_t* wd = a.slot + 64 + (long long)a.S * ((long long)sizeof(TolSample) + a.K * 2) + (a.moe ? (long long)s * a.R * a.rb : 0);
    const int words = a.rb / 4;
    for (long long i = tid; i < (long long)a.R * words; i += 256) {
        const long long r = i / words, k = i % words;
        ((uint32_t*)(wd + r * a.rb))[k] = ((const uint32_t*)(w + r * a.w_ld))[k];
    }
}

namespace {

int launch_copy(const TolCopy& a, RadStream s) {
#ifdef R4D_EMIT
    return R4D_EMIT(s, tol_copy, dim3(1), dim3(256), 0, a);
#else
    TolCopy c = a;
    void* p[] = { &c, nullptr };
    return hipLaunchKernel((const void*)tol_copy, dim3(1), dim3(256), p, 0, (hipStream_t)s) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
#endif
}
int env(const char* n, int d) { const char* v = std::getenv(n); return v && *v ? std::atoi(v) : d; }
const char* out_path() { static const char* p = std::getenv("TOL_REC"); return p && *p ? p : nullptr; }

struct Place { TolHead h{}; uint8_t* slot = nullptr; };
std::mutex g_mu;
std::map<std::pair<const void*, long long>, Place> g_places;      /* by the weights' address and N: one address, one tensor */
std::vector<const Place*> g_order;
bool g_written = false;

void write_out() {
    std::lock_guard<std::mutex> g(g_mu);
    if (g_written || !out_path()) return;
    g_written = true;
    const std::string part = std::string(out_path()) + ".part";       /* named FILE only when whole */
    FILE* f = std::fopen(part.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "tol_rec: can't write %s\n", part.c_str()); return; }
    uint32_t n = (uint32_t)g_order.size();
    bool ok = std::fwrite("G4RTOL01", 1, 8, f) == 8 && std::fwrite(&n, 4, 1, f) == 1;
    for (const Place* p : g_order)
        ok = ok && std::fwrite(&p->h, sizeof p->h, 1, f) == 1 && std::fwrite(p->slot, 1, (size_t)p->h.bytes, f) == (size_t)p->h.bytes;
    ok = std::fclose(f) == 0 && ok;
    ok = ok && std::rename(part.c_str(), out_path()) == 0;
    std::fprintf(stderr, "tol_rec: %u places %s %s\n", n, ok ? "written to" : "FAILED writing", out_path());
}

void watch() {                                                       /* one thread, until the file is asked for */
    static std::once_flag once;
    std::call_once(once, [] {
        std::thread([now = std::string(out_path()) + ".now"] {
            for (;;) {
                if (FILE* f = std::fopen(now.c_str(), "rb")) { std::fclose(f); return write_out(); }
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
        }).detach();
    });
}

long long geti(const RadArgs* a, const char* k) {
    for (int i = 0; i < a->n_p; ++i) if (!std::strcmp(a->p[i].key, k) && a->p[i].kind == RAD_P_INT) return a->p[i].ival;
    return 0;
}
const char* gets(const RadArgs* a, const char* k) {
    for (int i = 0; i < a->n_p; ++i) if (!std::strcmp(a->p[i].key, k) && a->p[i].kind == RAD_P_STR) return a->p[i].sval;
    return "";
}
void say_once(const std::string& s) {
    static std::map<std::string, int> seen;
    if (!seen[s]++) std::fprintf(stderr, "tol_rec: %s\n", s.c_str());
}

/* One launch: find or make its place, then the copy. Anything unexpected is named once and left alone: the real launch follows either way. */
void record(const RadArgs* a, RadStream s, char op) {
    if (!a || a->n_t < (op == 'm' ? 5 : 3)) return;
    const RadTensor &x = a->t[0], &w = a->t[1];
    const long long N = geti(a, op == 'l' ? "n_vocab" : "N"), K = geti(a, op == 'l' ? "n_embd" : "K");
    const char* type = gets(a, "type");
    char what[160];
    std::snprintf(what, sizeof what, "%s type=%s N=%lld K=%lld", op == 'm' ? "moe" : op == 'l' ? "logits" : "dense", type, N, K);
    auto no = [&](const char* why) { say_once(std::string("not recorded: ") + what + ": " + why); };
    if (x.dtype != RAD_BF16 || x.rank != 2 || x.shape[1] != K || x.stride[1] != 1) return no("input isn't [rows, K] bf16");
    const long long rows = x.shape[0];
    /* The down step has an input row a chosen expert, ten a token: count tokens, or a draft's 20 rows look like a prompt. */
    const bool by_slot = op == 'm' && !std::strcmp(gets(a, "a_order"), "sorted");
    if (rows < 1 || rows > 16 * (by_slot ? std::max(1LL, geti(a, "top_k")) : 1)) return;                /* a prompt */
    const int wr = (int)w.rank;
    const long long rb = tol_row_bytes(type, K);                      /* the kernels step by this, whatever the shape says */
    if (w.dtype != RAD_U8 || wr < 2 || (w.shape[wr - 1] != K && w.shape[wr - 1] != rb)) return no("weights aren't the type's own blocks");
    if (rb <= 0 || rb % 4 || K % 2) return no("weight rows of an odd size");
    TolCopy c{};
    c.x = (const uint8_t*)x.data; c.x_pitch = (rows > 1 ? x.stride[0] : K) * 2;
    c.w_ld = rb; c.M = (int)rows; c.K = (int)K; c.rb = (int)rb;
    if (op == 'm') {
        const RadTensor &so = a->t[2], &of = a->t[3];
        if (wr != 3 || so.dtype != RAD_I32 || of.dtype != RAD_I32) return no("not [experts, N, bytes] with i32 slots");
        c.moe = 1; c.T = (int)so.shape[0]; c.E = (int)w.shape[0]; c.top_k = (int)geti(a, "top_k"); c.by_row = by_slot;
        if (c.T < 1 || c.top_k < 1) return no("no slots");
        c.sorted = (const int*)so.data; c.off = (const int*)of.data;
        if (w.stride[0] == 0) c.wt = (const uint8_t* const*)w.data; else { c.w = (const uint8_t*)w.data; c.w_es = N * rb; }
    } else c.w = (const uint8_t*)w.data;
    std::lock_guard<std::mutex> g(g_mu);
    if (g_written) return;
    Place& p = g_places[{ w.data, N }];
    if (!p.slot) {
        if (p.h.bytes < 0) return;
        std::snprintf(p.h.op, sizeof p.h.op, "%s", op == 'm' ? "moe" : op == 'l' ? "logits" : "dense");
        std::snprintf(p.h.type, sizeof p.h.type, "%s", type);
        p.h.N = N; p.h.K = K; p.h.rb = rb; p.h.R = (int)(N < 64 ? N : 64);
        p.h.S = op == 'l' ? 16 : env("TOL_SAMPLES", 3);               /* the output layer is one place: more of its rows */
        p.h.bytes = tol_bytes(p.h);
        void* m = nullptr;
        if (hipHostMalloc(&m, (size_t)p.h.bytes, hipHostMallocCoherent) != hipSuccess || !m) { p.h.bytes = -1; return no("no memory for its samples"); }
        std::memset(m, 0, (size_t)p.h.bytes);
        p.slot = (uint8_t*)m;
        g_order.push_back(&p);
    }
    c.slot = p.slot; c.R = p.h.R; c.S = p.h.S; c.every = env("TOL_EVERY", 23);
    if (p.h.K != K || p.h.rb != rb || launch_copy(c, s) != RAD_OK) no("the copy was refused");
}

/* The real launches, by row: a function pointer can't carry one, so each kind has its own slot. */
RadLaunchFn g_real[3];
int rec_dense(const RadArgs* a, RadStream s) { record(a, s, 'd'); return g_real[0](a, s); }
int rec_logits(const RadArgs* a, RadStream s) { record(a, s, 'l'); return g_real[1](a, s); }
int rec_moe(const RadArgs* a, RadStream s) { record(a, s, 'm'); return g_real[2](a, s); }

}  // namespace

#ifndef TOL_REAL_AT                                                    /* the CPU test hands in a made-up plugin */
#define TOL_REAL_AT ((const RadKernelInfo* (*)(int))dlsym(RTLD_NEXT, "rad_kernel_at"))
#endif

extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    static auto real = TOL_REAL_AT;
    const RadKernelInfo* k = real ? real(i) : nullptr;
    if (!k || !out_path()) return k;
    const int kind = !std::strcmp(k->op, "gemm_nt_ggml") ? 0 : !std::strcmp(k->op, "logits_gemm_ggml") ? 1 : !std::strcmp(k->op, "moe_gemm_ggml") ? 2 : -1;
    if (kind < 0) return k;
    watch();
    std::lock_guard<std::mutex> g(g_mu);
    static std::map<const RadKernelInfo*, RadKernelInfo*> done;
    auto it = done.find(k);
    if (it != done.end()) return it->second;
    if (g_real[kind] && g_real[kind] != k->launch) {                    /* a second launch function for one op: this table can't hold it */
        say_once(std::string("row ") + k->name + " has another launch function than its op's first: left alone");
        return done[k] = const_cast<RadKernelInfo*>(k);
    }
    g_real[kind] = k->launch;
    RadKernelInfo* c = new RadKernelInfo(*k);
    c->launch = kind == 0 ? rec_dense : kind == 1 ? rec_logits : rec_moe;
    return done[k] = c;
}
/* The copy is a second launch inside the op: nothing may chain onto it or run beside it. */
extern "C" int rad_kernel_chain(int) { return 0; }
extern "C" int rad_kernel_concurrent(int) { return 0; }
