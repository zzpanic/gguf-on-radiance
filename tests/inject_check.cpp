/* inject_check.cpp -- G4R_INJ's arithmetic (plugins/g4r_kernels/g4r_inject.h) on the CPU: each mode against its definition and
 * against the rounding it stands for. No card, a second or two.
 *
 *   g++ -O2 -std=c++17 -I plugins/g4r_kernels tests/inject_check.cpp -o /tmp/inject_check && /tmp/inject_check
 *
 * (tests/inject_check.sh does that.) The last line is "inject_check: all N passed" or names what failed. */
#include "g4r_inject.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace g4r_inj;

static int bad = 0, n_ok = 0;
static void expect(bool ok, const char* what, double got, double want) {
    std::printf("%s  %-62s got %.6g, want %.6g\n", ok ? "ok  " : "FAIL", what, got, want);
    ok ? ++n_ok : ++bad;
}

/* Relative error statistics of a mode over groups of `G` values drawn from `gen`, each group passed with its own largest
 * magnitude and the row's rms, as the kernel does. Returns {rms of (y-x)/rms(x), mean of (y-x)/rms(x), mean of (|y|-|x|)/rms(x)}. */
template <class Gen>
static void stats(const Spec& s, int G, int n_groups, Gen gen, double* rms_rel, double* mean_rel, double* lean) {
    std::mt19937_64 rng(7);
    double se = 0, sx = 0, sm = 0, sl = 0;
    long long n = 0;
    std::vector<float> g((size_t)G);
    for (int k = 0; k < n_groups; ++k) {
        float mx = 0.f, ss = 0.f;
        for (int i = 0; i < G; ++i) { g[(size_t)i] = gen(rng); mx = std::fmax(mx, std::fabs(g[(size_t)i])); ss += g[(size_t)i] * g[(size_t)i]; }
        const float rms = std::sqrt(ss / (float)G);
        for (int i = 0; i < G; ++i) {
            const float x = g[(size_t)i];
            const float y = apply(s, x, mx, rms, elem_hash(mix((uint64_t)k * 77 + 1), (uint64_t)i));
            se += (double)(y - x) * (y - x); sx += (double)x * x; sm += y - x; sl += std::fabs(y) - std::fabs(x); ++n;
        }
    }
    const double rx = std::sqrt(sx / (double)n);
    *rms_rel = std::sqrt(se / (double)n) / rx;
    *mean_rel = sm / (double)n / rx;
    *lean = sl / (double)n / rx;
}

int main() {
    std::normal_distribution<float> N01(0.f, 1.f);
    auto gauss = [&](std::mt19937_64& r) { return N01(r); };

    /* 1. The draws: unit variance, no mean, no link between neighbours. */
    for (int gs : { 1, 0 }) {
        double s = 0, s2 = 0, c = 0, prev = 0;
        const int M = 1 << 20;
        for (int i = 0; i < M; ++i) {
            const double v = draw(elem_hash(12345, (uint64_t)i), gs);
            s += v; s2 += v * v; c += v * prev; prev = v;
        }
        const double m = s / M, var = s2 / M - m * m;
        expect(std::fabs(m) < 4.0 / std::sqrt((double)M), gs ? "draw: Gaussian mean 0" : "draw: flat mean 0", m, 0);
        expect(std::fabs(var - 1) < 0.01, gs ? "draw: Gaussian variance 1" : "draw: flat variance 1", var, 1);
        expect(std::fabs(c / M) < 4.0 / std::sqrt((double)M), "draw: neighbours unrelated", c / M, 0);
    }

    /* 2. mant at 7 bits is bf16 nearest even, bit for bit; sham changes nothing. */
    {
        std::mt19937_64 r(3);
        std::uniform_int_distribution<uint32_t> U;
        int diff = 0, sham_diff = 0;
        Spec m; m.mode = MANT; m.bits = 7;
        Spec sh; sh.mode = SHAM;
        for (int i = 0; i < 1000000; ++i) {
            uint32_t u = U(r);
            if ((u & 0x7f800000u) == 0x7f800000u) continue;
            const float x = u2f(u);
            if (f2u(apply(m, x, 0, 0, 0)) != f2u(from_bf16(to_bf16(x)))) ++diff;
            if (f2u(apply(sh, x, 0, 0, 0)) != u) ++sham_diff;
        }
        expect(diff == 0, "mant bits=7 is bf16 nearest even, all bit patterns", diff, 0);
        expect(sham_diff == 0, "sham leaves every bit", sham_diff, 0);
    }

    /* 3. The size of a rounding (Gaussian values, relative to their rms). bf16: 2^-8 / sqrt(3) * E|x| shape factor ~ 0.17 %. */
    double rr, mr, ln;
    {
        Spec m; m.mode = MANT; m.bits = 7;
        stats(m, 1, 400000, gauss, &rr, &mr, &ln);
        expect(rr > 0.0012 && rr < 0.0022, "bf16 rounding: relative rms about 0.17 %", rr, 0.0017);
        expect(std::fabs(ln) < 2e-5, "bf16 rounding: no lean", ln, 0);
        m.bits = 10;
        stats(m, 1, 400000, gauss, &rr, &mr, &ln);
        expect(rr > 0.00015 && rr < 0.00028, "f16 precision: relative rms about 0.02 %", rr, 0.00021);
        const double rne = rr;
        /* A step q: nearest gives q^2/12, stochastic q^2/6, toward zero q^2/3 (a third of it its lean). */
        Spec t = m; t.mode = TRUNC;
        stats(t, 1, 400000, gauss, &rr, &mr, &ln);
        expect(ln < -5e-5, "trunc to f16 leans toward zero (half a step)", ln, -0.5 * 2 * std::sqrt(3.0) * rne);
        expect(std::fabs(rr / rne - 2) < 0.1, "trunc: twice nearest's rms", rr / rne, 2);
        Spec s = m; s.mode = SR;
        stats(s, 1, 400000, gauss, &rr, &mr, &ln);
        expect(std::fabs(ln) < 1.5e-5, "sr to f16: no lean", ln, 0);
        expect(std::fabs(rr / rne - std::sqrt(2.0)) < 0.07, "sr: root 2 times nearest's rms", rr / rne, std::sqrt(2.0));
    }

    /* 4. int8 with a scale per 32, as the int8 expert kernels: about 0.54 % on Gaussian values (docs/attempts, accuracy notes).
     *    grp at dose 1 must have the same spread, and qgrp's dose ladder must grow in proportion. */
    {
        Spec q; q.mode = QGRP; q.dose = 1; q.group = 32;
        stats(q, 32, 60000, gauss, &rr, &mr, &ln);
        expect(rr > 0.0048 && rr < 0.0060, "qgrp dose 1, group 32: relative rms about 0.54 %", rr, 0.0054);
        expect(std::fabs(ln) < 2e-4, "qgrp: no lean", ln, 0);
        const double q1 = rr;
        Spec g; g.mode = GRP; g.dose = 1; g.group = 32;
        stats(g, 32, 60000, gauss, &rr, &mr, &ln);
        expect(std::fabs(rr / q1 - 1) < 0.05, "grp dose 1 has qgrp dose 1's spread (ratio)", rr / q1, 1);
        g.gauss = 0;
        stats(g, 32, 60000, gauss, &rr, &mr, &ln);
        expect(std::fabs(rr / q1 - 1) < 0.05, "grp flat dose 1 has qgrp's spread too (ratio)", rr / q1, 1);
        q.dose = 4;
        stats(q, 32, 60000, gauss, &rr, &mr, &ln);
        expect(std::fabs(rr / q1 - 4) < 0.25, "qgrp dose 4 (6 bits): four times the spread", rr / q1, 4);
        Spec kv; kv.mode = QGRP; kv.dose = 1; kv.group = 256; kv.bits = 16;
        stats(kv, 256, 8000, gauss, &rr, &mr, &ln);
        expect(rr > 0.0060 && rr < 0.0080, "qgrp group 256, f16 scale (the i8 KV cache): about 0.70 %", rr, 0.0070);
    }

    /* 5. rel and rms: the spread asked for. */
    {
        Spec r; r.mode = REL; r.dose = 0.01f;
        stats(r, 1, 400000, gauss, &rr, &mr, &ln);
        expect(std::fabs(rr - 0.01) < 0.0003, "rel dose 0.01: relative rms 1 %", rr, 0.01);
        Spec m; m.mode = RMS; m.dose = 0.02f;
        stats(m, 64, 6000, gauss, &rr, &mr, &ln);
        expect(std::fabs(rr - 0.02) < 0.0008, "rms dose 0.02: 2 % of the row's rms", rr, 0.02);
        r.bias = 0.001f; r.dose = 0;
        stats(r, 1, 100000, gauss, &rr, &mr, &ln);
        expect(std::fabs(ln - 0.001 * std::sqrt(2 / M_PI)) < 5e-5, "bias 0.001: the lean asked for (in |x|)", ln, 0.001 * std::sqrt(2 / M_PI));
    }

    /* 6. ulp: the share changed is the probability, by one bf16 step exactly, and bf16 keeps it. */
    {
        Spec u; u.mode = ULP; u.dose = 0.01f; u.bits = 7;
        std::mt19937_64 r(9);
        int changed = 0, wrong = 0;
        const int M = 400000;
        for (int i = 0; i < M; ++i) {
            const float x = from_bf16(to_bf16(N01(r)));
            const float y = apply(u, x, 0, 0, elem_hash(99, (uint64_t)i));
            const float ys = from_bf16(to_bf16(y));
            if (ys != x) {
                ++changed;
                if (std::fabs(ys - x) != ulp_of(x, 7) && std::fabs(ys - x) * 2 != ulp_of(x, 7)) ++wrong;
            }
        }
        expect(std::fabs((double)changed / M - 0.01) < 0.0008, "ulp dose 0.01: 1 % of values change", (double)changed / M, 0.01);
        expect(wrong == 0, "ulp: each change is one bf16 step", wrong, 0);
    }

    /* 7. The same row, the same draw; another row, another. */
    {
        uint32_t a[8] = { 1, 2, 3, 4, 5, 6, 7, 8 }, b[8] = { 1, 2, 3, 4, 5, 6, 7, 9 };
        expect(row_key(5, a, 8) == row_key(5, a, 8), "row key repeats for the same row", 1, 1);
        expect(row_key(5, a, 8) != row_key(5, b, 8), "row key differs for another row", 0, 0);
        expect(row_key(5, a, 8) != row_key(6, a, 8), "row key differs for another seed", 0, 0);
    }

    /* 8. Rules. */
    {
        auto v = parse("site=dense.out,type=q6_K,N=2560,K=6144,mode=rel,dose=0.005,seed=3;site=router,layer=10-20,mode=ulp,dose=0.01;"
                       "site=moe.in,mode=qgrp,dose=2,group=32,phase=decode");
        expect(v.size() == 3, "three rules read", (double)v.size(), 3);
        expect(v[0].site == S_DENSE_OUT && v[0].type == "q6_K" && v[0].N == 2560 && v[0].K == 6144 && v[0].spec.mode == REL,
               "rule 1 as written", 1, 1);
        expect(v[1].layer_lo == 10 && v[1].layer_hi == 20 && v[1].spec.mode == ULP, "rule 2's layers", v[1].layer_hi, 20);
        expect(v[2].phase == 1 && v[2].spec.group == 32 && v[2].spec.dose == 2.f, "rule 3's phase and group", v[2].phase, 1);
        expect(v[0].spec.key != v[1].spec.key, "each rule its own key", 0, 0);
        expect(parse("").empty() && parse(nullptr).empty(), "no G4R_INJ, no rules", 0, 0);
    }

    std::printf("inject_check: %s %d passed\n", bad ? "FAILED," : "all", n_ok);
    if (bad) std::printf("inject_check: %d FAILED\n", bad);
    return bad ? 1 : 0;
}
