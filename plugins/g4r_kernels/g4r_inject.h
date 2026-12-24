/* g4r_inject.h -- a known error added at one place of the calculation, to measure how much the text minds it (G4R_INJ).
 *
 * Off unless G4R_INJ is set: with it unset no rule exists, nothing is launched and no bit changes. The design, the error each
 * mode stands for and the run plan are in docs/INJECTION.md.
 *
 * This header is the arithmetic only, compiled for the card (g4r_inject.hip) and for the CPU (tests/inject_check.cpp, which
 * checks every mode against its definition and against the error it is meant to stand for). It holds no state.
 *
 * The noise is a function of (seed, rule, the values of the row it lands in, the element's place in the row), never of a launch
 * counter: Radiance can replay a recorded step without calling the launch code again, and a counter on the host would then
 * repeat one draw on every step. Two rows with the same values get the same draw; the same arm run twice gives the same bits.
 *
 *   x' = q( m(x) * (1 + bias) )      q: the buffer's own format (bf16 nearest even, or f32), m: the mode below
 *
 *   sham    m(x) = x                          the same launch path with nothing added: must give the bits of the run without it
 *   rel     m(x) = x * (1 + dose n)           a relative error of dose (0.005 is 0.5 %), as rounding a float makes
 *   grp     m(x) = x + dose (max|g| / 127) n / sqrt(12)
 *                                             the size of int8 rounding with one scale per `group` values, as noise: dose 1
 *                                             is int8's, 2 is int7's; nothing kept of its shape but its spread
 *   rms     m(x) = x + dose rms(row) n        an error that follows the row's size, not the value's: a matrix row's output
 *   qgrp    m(x) = rint(x / D) D, D = dose max|g| / 127 (D in f16 first with bits=16)
 *                                             the rounding itself: dose 1 is symmetric int8 per `group`, 2 is 7 bits, 4 is 6
 *   mant    m(x) = x to `bits` stored mantissa bits, nearest even (7 is bf16, 10 is f16; exponent range not cut)
 *   trunc   the same, toward zero: a rounding that leans, as the f16 cut-offs inside Radiance's attention
 *   sr      the same, stochastic: the spread of `mant`, none of its lean
 *   ulp     with probability dose, one unit in the last place of a `bits` mantissa added or taken away: the smallest change
 *           that still changes a bit, to draw as many samples of the floor as wanted (one a seed)
 *
 * n is a draw of unit variance: near-Gaussian (shape g: four uniforms added, so nothing beyond 3.46) or flat on +-sqrt(3) (shape u,
 * the shape of a rounding error). Both are plain arithmetic, so the card and the CPU give the same bits. */
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#define G4R_INJ_HD __host__ __device__ __forceinline__
#else
#define G4R_INJ_HD inline
#endif

namespace g4r_inj {

enum Mode : int { OFF = 0, SHAM, REL, GRP, RMS, QGRP, MANT, TRUNC, SR, ULP, N_MODES };

/* What one rule does, as the kernel reads it: plain numbers, so it goes into a launch as one argument. */
struct Spec {
    int32_t  mode = OFF;
    int32_t  group = 32;      /* grp, qgrp: values a scale */
    int32_t  bits = 7;        /* mant, trunc, sr, ulp: stored mantissa bits; qgrp: 16 rounds the scale to f16 first */
    int32_t  gauss = 1;       /* 1 Gaussian, 0 flat */
    float    dose = 0.f;
    float    bias = 0.f;      /* x (1 + bias) after the mode: a lean of the same size everywhere */
    uint64_t key = 0;         /* seed and rule, mixed */
};

G4R_INJ_HD uint32_t f2u(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(f);
#else
    uint32_t u; std::memcpy(&u, &f, 4); return u;
#endif
}
G4R_INJ_HD float u2f(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float f; std::memcpy(&f, &u, 4); return f;
#endif
}

/* splitmix64's finaliser: every input bit reaches every output bit. */
G4R_INJ_HD uint64_t mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
/* Two independent uniforms on (0, 1) from one 64-bit hash, 24 bits each: never 0 or 1. */
G4R_INJ_HD float u01_hi(uint64_t h) { return ((float)(uint32_t)(h >> 40) + 0.5f) * (1.0f / 16777216.0f); }
G4R_INJ_HD float u01_lo(uint64_t h) { return ((float)(uint32_t)(h & 0xffffffu) + 0.5f) * (1.0f / 16777216.0f); }
/* Unit variance. Near-Gaussian: the sum of four uniforms (Irwin-Hall), cut at +-3.46: plain additions and one multiply, so the
 * card and the CPU give the same bits (sin, cos and log differ between their libraries in the last bit). Or flat on +-sqrt(3). */
G4R_INJ_HD float draw(uint64_t h, int gauss) {
    if (gauss) {
        const uint32_t s = (uint32_t)(h & 0xffffu) + (uint32_t)((h >> 16) & 0xffffu) + (uint32_t)((h >> 32) & 0xffffu) +
                           (uint32_t)(h >> 48) + 2u;
        return ((float)s * (1.0f / 65536.0f) - 2.0f) * 1.73205080756887729353f;
    }
    return (2.0f * u01_hi(h) - 1.0f) * 1.73205080756887729353f;
}

/* bf16, nearest even, a NaN kept quiet: the plugin's gg_put. */
G4R_INJ_HD uint16_t to_bf16(float f) {
    const uint32_t u = f2u(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
G4R_INJ_HD float from_bf16(uint16_t h) { return u2f((uint32_t)h << 16); }

/* f to `bits` stored mantissa bits: 0 nearest even, 1 toward zero, 2 stochastic with the uniform r in [0, 1). Infinities and
 * NaN pass. The exponent range is a float's, so this is the precision of bf16 or f16, not f16's range. */
G4R_INJ_HD float round_mant(float f, int bits, int how, float r) {
    if (bits >= 23) return f;
    const uint32_t u = f2u(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return f;
    const int sh = 23 - (bits < 0 ? 0 : bits);
    const uint32_t low = (1u << sh) - 1u;
    uint32_t v = u;
    if (how == 0) v = u + (low >> 1) + ((u >> sh) & 1u);
    else if (how == 2) v = u + (uint32_t)(r * (float)(1u << sh)) ;
    return u2f(v & ~low);
}

/* One unit in the last place of a `bits` mantissa at |f|'s size (0 for 0, a subnormal's for a subnormal). */
G4R_INJ_HD float ulp_of(float f, int bits) {
    const uint32_t e = (f2u(f) >> 23) & 0xffu;
    if (e == 0u || e == 0xffu) return 0.0f;
    const int pe = (int)e - (bits < 0 ? 0 : bits);
    return pe >= 1 ? u2f((uint32_t)pe << 23) : 0.0f;
}

/* f16 nearest even of a positive scale, as Radiance stores the KV cache's (no subnormals kept: a scale that small is no case
 * here). */
G4R_INJ_HD float scale_f16(float d) {
    if (!(d > 0.0f)) return d;
    if (d > 65504.0f) return 65504.0f;
    if (d < 6.103515625e-05f) return 6.103515625e-05f;
    return round_mant(d, 10, 0, 0.0f);
}

/* The key of a row: its first values, so the same row gets the same draw in every launch and every replay, and another row
 * another. */
G4R_INJ_HD uint64_t row_key(uint64_t key, const uint32_t* head, int n) {
    uint64_t h = mix(key);
    for (int i = 0; i < n; ++i) h = mix(h ^ ((uint64_t)head[i] * 0x100000001b3ull));
    return h;
}
G4R_INJ_HD uint64_t elem_hash(uint64_t rk, uint64_t j) { return mix(rk ^ (j * 0xd1b54a32d192ed03ull)); }

/* One value. `gmax` is its group's largest magnitude (grp, qgrp), `rms` its row's root mean square (rms). */
G4R_INJ_HD float apply(const Spec& s, float x, float gmax, float rms, uint64_t h) {
    float y = x;
    switch (s.mode) {
    case SHAM: break;
    case REL: y = x * (1.0f + s.dose * draw(h, s.gauss)); break;
    case GRP: y = x + s.dose * (gmax / 127.0f) * 0.28867513459481288225f * draw(h, s.gauss); break;
    case RMS: y = x + s.dose * rms * draw(h, s.gauss); break;
    case QGRP: {
        float d = s.dose * gmax / 127.0f;
        if (s.bits == 16) d = scale_f16(d);
        y = d > 0.0f ? rintf(x / d) * d : x;
        break;
    }
    case MANT: y = round_mant(x, s.bits, 0, 0.0f); break;
    case TRUNC: y = round_mant(x, s.bits, 1, 0.0f); break;
    case SR: y = round_mant(x, s.bits, 2, u01_hi(h) - 0.5f / 16777216.0f); break;
    case ULP: {
        if (u01_hi(h) < s.dose) {
            const float q = ulp_of(x, s.bits);
            y = (h & 1u) ? x + q : x - q;
        }
        break;
    }
    default: break;
    }
    return s.bias != 0.0f ? y * (1.0f + s.bias) : y;
}

/* Modes that need the group's largest value, or the row's size. */
G4R_INJ_HD bool wants_gmax(int mode) { return mode == GRP || mode == QGRP; }
G4R_INJ_HD bool wants_rms(int mode) { return mode == RMS; }

}  // namespace g4r_inj

/* ---- the rules, on the host: parsed once from G4R_INJ by both libraries (the kernels' and the model's). Not hidden from the card's
 * compile pass: that pass reads the host functions of g4r_inject.hip too. */
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace g4r_inj {

/* Where a rule acts. The first group is in the kernel library, around our own launches (by op, type and shape); the second is
 * issued by the model plugin around Radiance's (by layer). */
enum Site : int {
    S_NONE = 0,
    S_DENSE_IN, S_DENSE_OUT,       /* gemm_nt_ggml: a dense layer's input row (read by this launch only) or its output */
    S_LOGITS_IN, S_LOGITS_OUT,     /* logits_gemm_ggml: the output layer */
    S_MOE_IN, S_MOE_OUT,           /* moe_gemm_ggml: the experts' input rows, or each expert's output rows */
    S_EMBED_OUT,                   /* embed_lookup_ggml */
    S_ROUTER = 16,                 /* the router's scores, before the choice of experts */
    S_MOE_BLOCK,                   /* the feed-forward block's output (the weighted sum and the shared expert), before the write */
    S_STREAM,                      /* the residual stream after a hyper-connection's write (layer 2l: attention, 2l+1: experts) */
    S_READ,                        /* the normed block input a hyper-connection's read makes (2l, 2l+1 as above); bf16 copy only */
};
inline const char* site_name(int s) {
    switch (s) {
    case S_DENSE_IN: return "dense.in"; case S_DENSE_OUT: return "dense.out";
    case S_LOGITS_IN: return "logits.in"; case S_LOGITS_OUT: return "logits.out";
    case S_MOE_IN: return "moe.in"; case S_MOE_OUT: return "moe.out"; case S_EMBED_OUT: return "embed.out";
    case S_ROUTER: return "router"; case S_MOE_BLOCK: return "moe.block"; case S_STREAM: return "stream"; case S_READ: return "read";
    default: return "?";
    }
}
inline bool model_site(int s) { return s >= S_ROUTER; }

struct Rule {
    int site = S_NONE;
    std::string type;          /* a GGUF block type, or empty for any */
    long long N = 0, K = 0;    /* 0 for any */
    int layer_lo = -1, layer_hi = -1;
    int phase = 0;             /* 0 any, 1 decode (16 token rows or fewer), 2 prompt (more) */
    Spec spec;
    std::string text;          /* as written, for the log */
    int idx = 0;
};

inline int mode_of(const std::string& v) {
    static const char* names[] = { "off", "sham", "rel", "grp", "rms", "qgrp", "mant", "trunc", "sr", "ulp" };
    for (int i = 0; i < N_MODES; ++i)
        if (v == names[i]) return i;
    return -1;
}
inline int site_of(const std::string& v) {
    for (int s : { S_DENSE_IN, S_DENSE_OUT, S_LOGITS_IN, S_LOGITS_OUT, S_MOE_IN, S_MOE_OUT, S_EMBED_OUT, S_ROUTER, S_MOE_BLOCK,
                   S_STREAM, S_READ })
        if (v == site_name(s)) return s;
    return S_NONE;
}

/* G4R_INJ: rules separated by ';', each `key=value` pairs separated by ','. A malformed rule stops the engine with the reason:
 * a rule read wrongly would give a result about something else.
 *   site=dense.out,type=q6_K,N=2560,K=6144,mode=rel,dose=0.005[,bias=0][,shape=g|u][,group=32][,bits=7][,seed=1]
 *        [,layer=12 or layer=0-47][,phase=decode|prompt|any] */
inline std::vector<Rule> parse(const char* env) {
    std::vector<Rule> out;
    if (!env || !*env) return out;
    auto fail = [](const std::string& r, const std::string& why) {
        std::fprintf(stderr, "g4r inject: G4R_INJ rule '%s': %s\n", r.c_str(), why.c_str());
        std::abort();
    };
    std::string all(env);
    size_t p = 0;
    while (p <= all.size()) {
        size_t e = all.find(';', p);
        if (e == std::string::npos) e = all.size();
        std::string r = all.substr(p, e - p);
        p = e + 1;
        if (r.find_first_not_of(" \t") == std::string::npos) continue;
        Rule u;
        u.text = r;
        u.idx = (int)out.size() + 1;
        uint64_t seed = 1;
        bool have_mode = false, have_dose = false;
        size_t q = 0;
        while (q <= r.size()) {
            size_t f = r.find(',', q);
            if (f == std::string::npos) f = r.size();
            std::string kv = r.substr(q, f - q);
            q = f + 1;
            if (kv.empty()) continue;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) fail(r, "'" + kv + "' has no '='");
            const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
            char* end = nullptr;
            auto num = [&](double* d) { *d = std::strtod(v.c_str(), &end); if (!end || *end) fail(r, k + "=" + v + " is not a number"); };
            double d = 0;
            if (k == "site") { u.site = site_of(v); if (!u.site) fail(r, "no site '" + v + "'"); }
            else if (k == "type") u.type = v;
            else if (k == "N") { num(&d); u.N = (long long)d; }
            else if (k == "K") { num(&d); u.K = (long long)d; }
            else if (k == "mode") { const int m = mode_of(v); if (m < 0) fail(r, "no mode '" + v + "'"); u.spec.mode = m; have_mode = true; }
            else if (k == "dose") { num(&d); u.spec.dose = (float)d; have_dose = true; }
            else if (k == "bias") { num(&d); u.spec.bias = (float)d; }
            else if (k == "group") { num(&d); u.spec.group = (int)d; if (u.spec.group < 1 || u.spec.group > 4096) fail(r, "group 1..4096"); }
            else if (k == "bits") { num(&d); u.spec.bits = (int)d; if (u.spec.bits < 0 || u.spec.bits > 23) fail(r, "bits 0..23"); }
            else if (k == "shape") { if (v != "g" && v != "u") fail(r, "shape g or u"); u.spec.gauss = v == "g"; }
            else if (k == "seed") { num(&d); seed = (uint64_t)d; }
            else if (k == "phase") { u.phase = v == "decode" ? 1 : v == "prompt" ? 2 : v == "any" ? 0 : -1; if (u.phase < 0) fail(r, "phase decode, prompt or any"); }
            else if (k == "layer") {
                const size_t dash = v.find('-');
                u.layer_lo = std::atoi(v.substr(0, dash).c_str());
                u.layer_hi = dash == std::string::npos ? u.layer_lo : std::atoi(v.substr(dash + 1).c_str());
                if (u.layer_lo < 0 || u.layer_hi < u.layer_lo) fail(r, "layer L or L1-L2");
            } else fail(r, "unknown key '" + k + "'");
        }
        if (!u.site) fail(r, "no site=");
        if (!have_mode) fail(r, "no mode=");
        if (!have_dose && u.spec.mode != SHAM && u.spec.mode != MANT && u.spec.mode != TRUNC && u.spec.mode != SR)
            fail(r, "no dose=");
        if (u.layer_lo >= 0 && !model_site(u.site)) fail(r, "layer= is for the model's sites only (router, moe.block, stream, read)");
        if (u.spec.mode == ULP && (u.spec.dose < 0 || u.spec.dose > 1)) fail(r, "ulp: dose is a probability, 0..1");
        u.spec.key = mix(mix(seed) ^ (uint64_t)u.idx * 0x9e3779b97f4a7c15ull);
        out.push_back(u);
    }
    return out;
}

inline const std::vector<Rule>& rules() {
    static const std::vector<Rule> r = [] {
        const char* e = std::getenv("G4R_INJ");
        std::vector<Rule> v = parse(e);
        for (const Rule& u : v)
            std::fprintf(stderr, "g4r inject: rule %d: %s\n", u.idx, u.text.c_str());
        return v;
    }();
    return r;
}
inline bool any_rule() { return !rules().empty(); }
inline bool any_model_rule() {
    for (const Rule& u : rules()) if (model_site(u.site)) return true;
    return false;
}
inline bool any_input_rule() {
    for (const Rule& u : rules()) if (u.site == S_DENSE_IN || u.site == S_LOGITS_IN || u.site == S_MOE_IN) return true;
    return false;
}
/* The first rule for this launch, or null. `rows`: the launch's token rows, for the phase. */
inline const Rule* find(int site, const char* type, long long N, long long K, int layer, long long rows) {
    for (const Rule& u : rules()) {
        if (u.site != site) continue;
        if (!u.type.empty() && (!type || u.type != type)) continue;
        if (u.N && u.N != N) continue;
        if (u.K && u.K != K) continue;
        if (u.layer_lo >= 0 && (layer < u.layer_lo || layer > u.layer_hi)) continue;
        if (u.phase == 1 && rows > 16) continue;
        if (u.phase == 2 && rows <= 16) continue;
        return &u;
    }
    return nullptr;
}
/* One row as the kernel changes it, on the CPU: the reference for tests/inject_gpu_check.cpp and the model of tools/inject/.
 * `bf16`: the buffer is bf16 (in holds its values, out is rounded back to it). The row's rms is summed here in order, on the
 * card as a tree, so `rms` alone may differ in its last bit. */
inline void host_row(const Spec& s, const float* in, float* out, int n, bool bf16) {
    uint32_t head[8];
    const int nh = n < 8 ? n : 8;
    for (int i = 0; i < nh; ++i) head[i] = f2u(in[i]);
    float ss = 0.f;
    if (wants_rms(s.mode)) for (int i = 0; i < n; ++i) ss += in[i] * in[i];
    const float rms = std::sqrt(ss / (float)n);
    const uint64_t rk = row_key(s.key, head, nh);
    const int G = wants_gmax(s.mode) ? s.group : 1;
    for (int g0 = 0; g0 < n; g0 += G) {
        const int g1 = g0 + G < n ? g0 + G : n;
        float gmax = 0.f;
        if (G > 1) for (int i = g0; i < g1; ++i) gmax = std::fmax(gmax, std::fabs(in[i]));
        for (int i = g0; i < g1; ++i) {
            const float y = apply(s, in[i], gmax, rms, elem_hash(rk, (uint64_t)i));
            out[i] = bf16 ? from_bf16(to_bf16(y)) : y;
        }
    }
}
inline bool model_wants(int site, int layer) {
    for (const Rule& u : rules())
        if (u.site == site && (u.layer_lo < 0 || (layer >= u.layer_lo && layer <= u.layer_hi))) return true;
    return false;
}

}  // namespace g4r_inj
