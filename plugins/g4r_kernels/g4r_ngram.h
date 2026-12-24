/* g4r_ngram.h -- the n-gram table's gather at decode, on the host. Original to this project; the arithmetic is embed_lookup_planes'
 * as Radiance's schema gives it: x[m, i] = v * scale[id, i / group] * mult, v = table[code], or the code without a table. The same bits
 * as Radiance's own (tests/ngram_check.sh compares).
 *
 * Why. With `ngram-placement: disk` a GGUF's table lies in the container's mapping as planes: 80 bytes of codes a row in one place, 10
 * bytes of scales in another. A row that isn't in RAM therefore costs two reads of 4 KiB, and a step at MTP depth 1 gathers 32 rows. The
 * scales are a ninth of the table (2.98 of 26.82 GiB) and half of its reads.
 *
 * Two switches, both off by default; without either there is no row and Radiance's gather serves (libavx):
 *   G4R_NGRAM_SCALES=1  a low-priority thread copies the scale plane into this process's memory at the first gather. From then on a cold
 *                       row costs one read. It takes 3 GiB of system RAM, which the page cache loses, and is left out with a line in the
 *                       log when that much isn't free.
 *   G4R_NGRAM_LOG=1     one line a gather: when it began (CLOCK_BOOTTIME, as in a kernel trace), how many pages were not in RAM, and the
 *                       time spent asking for them and reading. tools/profile/ngram_wait.py joins it to the trace. For measuring only.
 *   G4R_NGRAM_LOG=2     the same, and a second line with the gather's rows (4 row + 1 if its codes' page was cold + 2 if its scales'
 *                       page was), for tools/profile/ngram_cache_sim.py: what a RAM cache of
 *                       whole rows would hit, against the page cache's 4 KiB a row. For measuring only; the output is the same.
 *
 * The row serves gathers of up to kRows rows (a decode step of eight tokens); a prompt's go to Radiance's gather, which decodes in
 * parallel. It asks for its pages itself (rad_kernel_fetches_rows), or the engine would still read the scale pages from the drive. */
#pragma once
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "rad_abi.h"
#include "rad_plugin.h"
#include "../g4r_env.h"

namespace g4r_ngram {

constexpr int64_t kRows = 128;
constexpr size_t kPiece = (size_t)64 << 20, kSpare = (size_t)3 << 30;

inline bool on(const char* name, const char* what) {
    const char* e = g4r_getenv(name);
    const bool v = e && std::atoi(e) == 1;
    if (v) std::fprintf(stderr, "g4r: %s=1: %s\n", name, what);
    return v;
}
inline bool scales_on() { static const bool v = on("G4R_NGRAM_SCALES", "the n-gram table's scales are copied into RAM"); return v; }
inline int log_level() {
    static const int v = [] {
        const char* e = g4r_getenv("G4R_NGRAM_LOG");
        const int n = e ? std::atoi(e) : 0;
        if (n == 1 || n == 2)
            std::fprintf(stderr, "g4r: G4R_NGRAM_LOG=%d: a line in this log for each decode gather of n-gram rows%s\n", n, n == 2 ? ", and its row ids" : "");
        return n == 1 || n == 2 ? n : 0;
    }();
    return v;
}
inline bool log_on() { return log_level() > 0; }
inline bool ids_on() { return log_level() == 2; }
inline bool row_on() { return (int)scales_on() | (int)log_on(); }   /* both asked, so that both are named in the log */

inline int64_t now_ns() { timespec t; clock_gettime(CLOCK_BOOTTIME, &t); return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec; }
inline uintptr_t page() { static const uintptr_t p = (uintptr_t)sysconf(_SC_PAGESIZE); return p; }

/* One number of a file such as memory.max or memory.stat ("key 123"); -1 when it isn't there or says "max". */
inline int64_t number(const char* path, const char* key) {
    FILE* f = std::fopen(path, "r");
    if (!f) return -1;
    char line[256]; long long v = -1; const size_t n = std::strlen(key);
    while (std::fgets(line, sizeof line, f))
        if (!std::strncmp(line, key, n)) { if (std::sscanf(line + n, "%lld", &v) != 1) v = -1; break; }
    std::fclose(f);
    return v;
}
/* Bytes that can still be taken without swapping: what the machine has available, or what the container's limit leaves if that is less.
 * File pages count as free, since the kernel gives them up. */
inline int64_t room() {
    const int64_t avail = number("/proc/meminfo", "MemAvailable:") * 1024;
    const std::string at("/sys/fs/cgroup/");
    const int64_t max = number((at + "memory.max").c_str(), ""), cur = number((at + "memory.current").c_str(), "");
    if (max < 0 || cur < 0) return avail;
    const std::string st = at + "memory.stat";
    const int64_t file = std::max<int64_t>(0, number(st.c_str(), "active_file ")) + std::max<int64_t>(0, number(st.c_str(), "inactive_file "));
    return std::min(avail, max - (cur - file));
}

/* What one instance of the row keeps, from init to fini. The copy reads the mapping for a few seconds after the first gather; the engine
 * calls fini when it unloads its plugins, which may be after the mapping is gone, so a server stopped in those seconds can end in a
 * fault instead of a clean exit. Nothing reads the mapping's scales after that. */
struct State {
    std::atomic<const uint8_t*> ram{nullptr};   /* the scale plane's copy, once it is whole */
    const uint8_t* src = nullptr;               /* the plane it is a copy of */
    void* mem = nullptr; size_t bytes = 0;
    std::atomic<bool> stop{false};
    bool asked = false;
    std::thread th;
    std::vector<int64_t> log;                   /* six numbers a gather */
    std::vector<int64_t> ids;                   /* G4R_NGRAM_LOG=2: a gather's row count, then 4 row + cold reads' bits (-1: padding) */

    void copy() {
        (void)setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), 10);
        const int64_t t0 = now_ns();
        for (size_t i = 0; i < bytes; i += kPiece) {
            if (stop.load(std::memory_order_relaxed)) return;
            const size_t n = std::min(kPiece, bytes - i);
            const uintptr_t a = (uintptr_t)(src + i) & ~(page() - 1), z = (uintptr_t)(src + i) + n;
            (void)madvise((void*)a, z - a, MADV_WILLNEED);          /* one long read: the mapping is MADV_RANDOM, a page a fault */
            std::memcpy((uint8_t*)mem + i, src + i, n);
        }
        ram.store((const uint8_t*)mem, std::memory_order_release);
        std::fprintf(stderr, "g4r: n-gram scales in RAM: %.2f GiB, read in %.1f s\n", bytes / 1073741824.0, (now_ns() - t0) / 1e9);
    }
    void start(const uint8_t* plane, size_t n) {
        asked = true;
        const int64_t have = room();
        if (have < (int64_t)(n + kSpare)) {
            std::fprintf(stderr, "g4r: n-gram scales stay on the drive: %.2f GiB and 3 GiB to spare asked, %.2f GiB free\n",
                         n / 1073741824.0, have / 1073741824.0);
            return;
        }
        void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) { std::fprintf(stderr, "g4r: n-gram scales stay on the drive: no memory\n"); return; }
        mem = m; bytes = n; src = plane;
        th = std::thread([this] { copy(); });
    }
    void print() {
        for (size_t i = 0; i + 6 <= log.size(); i += 6)
            std::fprintf(stderr, "g4r: ngram at %lld rows %lld cold %lld+%lld ask_ns %lld read_ns %lld\n", (long long)log[i], (long long)log[i + 1],
                         (long long)log[i + 2], (long long)log[i + 3], (long long)log[i + 4], (long long)log[i + 5]);
        log.clear();
        for (size_t i = 0; i < ids.size();) {
            const int64_t n = ids[i++];
            std::string line = "g4r: ngram ids";
            for (int64_t k = 0; k < n && i < ids.size(); ++k, ++i) line += " " + std::to_string((long long)ids[i]);
            std::fprintf(stderr, "%s\n", line.c_str());
        }
        ids.clear();
    }
    ~State() {
        stop.store(true);
        if (th.joinable()) th.join();
        if (mem) munmap(mem, bytes);
        print();
    }
};
inline int init(const RadParam*, int, int, int, void** out) {
    State* s = new State;
    if (log_on()) s->log.reserve(6 * 64);
    *out = s;
    return RAD_OK;
}
inline void fini(void* s) { delete (State*)s; }

inline bool value(uint32_t dt, const void* p, int64_t i, float* v) {
    uint16_t h;
    switch (dt) {
        case RAD_F32: std::memcpy(v, (const uint8_t*)p + 4 * i, 4); return true;
        case RAD_F16: std::memcpy(&h, (const uint8_t*)p + 2 * i, 2); *v = rad_f16_to_f32(h); return true;
        case RAD_BF16: std::memcpy(&h, (const uint8_t*)p + 2 * i, 2); *v = rad_bf16_to_f32(h); return true;
        case RAD_I8: *v = (float)((const int8_t*)p)[i]; return true;
        default: return false;
    }
}
/* The pages of [p, p + n): asked for, or counted when they aren't in RAM. */
inline void ask(const uint8_t* p, size_t n) {
    const uintptr_t a = (uintptr_t)p & ~(page() - 1), z = ((uintptr_t)p + n + page() - 1) & ~(page() - 1);
    (void)madvise((void*)a, z - a, MADV_WILLNEED);
}
inline int64_t cold(const uint8_t* p, size_t n) {
    int64_t k = 0;
    for (uintptr_t a = (uintptr_t)p & ~(page() - 1); a < (uintptr_t)p + n; a += page()) {
        unsigned char v = 1;
        if (mincore((void*)a, page(), &v) == 0 && !(v & 1)) ++k;
    }
    return k;
}

/* embed_lookup_planes: ids, codes, scale, table (optional), x. */
inline int launch(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 5 || !a->instance || !a->t[0].data || !a->t[1].data || !a->t[2].data || !a->t[4].data) return RAD_E_INVAL;
    const RadTensor &ids = a->t[0], &cd = a->t[1], &sc = a->t[2], &tb = a->t[3], &x = a->t[4];
    const int64_t E = rad_param_geti(a->p, a->n_p, "n_embd", 0), V = rad_param_geti(a->p, a->n_p, "n_vocab", 0),
                  G = rad_param_geti(a->p, a->n_p, "group", 0), voff = rad_param_geti(a->p, a->n_p, "vocab_offset", 0);
    const RadParam* mp = rad_param_find(a->p, a->n_p, "mult");
    const float mult = mp && mp->kind == RAD_P_F64 ? (float)mp->dval : 1.0f;
    if (E <= 0 || V <= 0 || G <= 0 || E % G || voff < 0 || cd.rank != 2 || cd.shape[0] < V || cd.shape[1] != E || sc.rank != 2 ||
        sc.shape[0] < V || sc.shape[1] != E / G || sc.stride[1] != 1 || sc.stride[0] != E / G || x.shape[x.rank - 1] % E)
        return RAD_E_SHAPE;
    const bool nib = cd.dtype == RAD_U4 || cd.dtype == RAD_I4, sgn = cd.dtype == RAD_I4 || cd.dtype == RAD_I8, tab = tb.data != nullptr;
    if ((!nib && cd.dtype != RAD_U8 && cd.dtype != RAD_I8) || (tab && sgn) || ids.dtype != RAD_I32 || x.dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t M = rad_tensor_numel(&x) / E, rb = rad_dtype_bytes(cd.dtype, E), S = E / G, sb = rad_dtype_bytes(sc.dtype, S);
    /* The two shapes the engine passes: x [tokens, heads * E] or [rows, E], and the ids [tokens, heads] or [rows], both dense. */
    if (M <= 0 || M > kRows || rad_tensor_numel(&ids) < M || ids.stride[ids.rank - 1] != 1 || x.stride[x.rank - 1] != 1 ||
        (ids.rank == 2 && ids.stride[0] != ids.shape[1]) || (x.rank == 2 && x.stride[0] != x.shape[1]) || ids.rank > 2 || x.rank > 2)
        return RAD_E_STRIDE;
    float lut[256];
    if (tab) {
        if (rad_tensor_numel(&tb) < (nib ? 16 : 256)) return RAD_E_SHAPE;
        for (int c = 0; c < (nib ? 16 : 256); ++c) if (!value(tb.dtype, tb.data, c, &lut[c])) return RAD_E_DTYPE;
    }
    { float v; if (!value(sc.dtype, sc.data, 0, &v)) return RAD_E_DTYPE; }

    State& st = *(State*)a->instance;
    const uint8_t *codes = (const uint8_t*)cd.data, *plane = (const uint8_t*)sc.data;
    if (scales_on() && !st.asked) st.start(plane, (size_t)(V * sb));
    const uint8_t* ram = st.ram.load(std::memory_order_acquire);
    if (ram && plane != st.src) ram = nullptr;                      /* not the plane that was copied: read this one */
    const uint8_t* scales = ram ? ram : plane;

    const int32_t* id = (const int32_t*)ids.data;
    const bool lg = log_on();
    int64_t t0 = 0, t1 = 0, kc = 0, ks = 0;
    for (int64_t m = 0; m < M; ++m)
        if (id[m] - voff >= V) return RAD_E_INVAL;
    if (lg) {
        if (ids_on()) st.ids.push_back(M);
        for (int64_t m = 0; m < M; ++m) {
            const int64_t r = id[m] - voff;
            if (r < 0) { if (ids_on()) st.ids.push_back(-1); continue; }
            const int64_t c = cold(codes + r * rb, (size_t)rb), d = ram ? 0 : cold(scales + r * sb, (size_t)sb);
            kc += c;
            ks += d;
            if (ids_on()) st.ids.push_back(4 * r + (c ? 1 : 0) + (d ? 2 : 0));   /* the row; bit 0: its codes were cold, bit 1: its scales */
        }
        t0 = now_ns();
    }
    for (int64_t m = 0; m < M; ++m) {
        const int64_t r = id[m] - voff;
        if (r < 0) continue;
        ask(codes + r * rb, (size_t)rb);
        if (!ram) ask(scales + r * sb, (size_t)sb);
    }
    if (lg) t1 = now_ns();
    uint16_t* y = (uint16_t*)x.data;
    for (int64_t m = 0; m < M; ++m, y += E) {
        const int64_t r = id[m] - voff;
        if (r < 0) { std::memset(y, 0, (size_t)E * 2); continue; }
        const uint8_t *row = codes + r * rb, *sr = scales + r * sb;
        for (int64_t g = 0; g < S; ++g) {
            float s;
            (void)value(sc.dtype, sr, g, &s);
            for (int64_t i = g * G; i < (g + 1) * G; ++i) {
                int c = nib ? (row[i >> 1] >> ((i & 1) * 4)) & 15 : row[i];
                if (sgn) c = nib ? (c ^ 8) - 8 : (int)(int8_t)c;
                y[i] = rad_f32_to_bf16((tab ? lut[c] : (float)c) * s * mult);
            }
        }
    }
    if (lg) {
        for (const int64_t v : { t0, M, kc, ks, t1 - t0, now_ns() - t1 }) st.log.push_back(v);
        if (st.log.size() >= 6 * 64) st.print();
    }
    return RAD_OK;
}

inline const RadConstraint kC[] = { RAD_CGE("M", 1), RAD_CLE("M", kRows), RAD_CIN("dtype", "bf16") };
inline const RadKernelInfo kRow = {
    .name = "g4r_ngram_planes", .op = "embed_lookup_planes", .family = "vocab",
    .computes = "a decode step's n-gram rows, with the scales kept in RAM", .shape = "M 1..128", .dtypes = "i4 u4 i8 u8 codes",
    .domain = RAD_DOMAIN_HOST, .priority = 30, .constraints = kC, .n_constraints = 3, .init = init, .fini = fini, .launch = launch,
};

}  /* namespace g4r_ngram */
