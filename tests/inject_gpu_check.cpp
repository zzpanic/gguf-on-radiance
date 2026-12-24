/* inject_gpu_check.cpp -- G4R_INJ on the card (plugins/g4r_kernels/g4r_inject.hip) against its CPU reference (g4r_inject.h,
 * host_row), bit for bit, every mode, bf16 and f32 buffers; and the wrapper around a dense launch: an input rule changes only
 * the launch's own copy, an output rule the output, no rule nothing. Built and run by tests/inject_gpu_check.sh.
 *
 * The dense kernel is replaced here by a copy (y = x, N = K), so what comes out is exactly what the rules did. */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "rad_abi.h"
#include "g4r_inject.h"

/* r4d_emit.h's launch log, which the plugin defines in Radiance's r4d_rows.cpp */
const void** r4d_dispatch_log = nullptr;
int          r4d_dispatch_cap = 0, r4d_dispatch_n = 0;

using namespace g4r_inj;

#define HIP(x) do { if ((x) != hipSuccess) { std::printf("%s failed\n", #x); std::exit(2); } } while (0)

extern "C" int g4r_inject(const RadArgs*, RadStream);
extern "C" int g4r_inj_gemm_nt_ggml(const RadArgs*, RadStream);

/* The four kernels g4r_inject.hip wraps. Only the dense one is called: a copy of its input rows. */
__global__ void copy_rows(const uint16_t* x, uint16_t* y, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) y[i] = x[i];
}
extern "C" int g4r_gemm_nt_ggml(const RadArgs* a, RadStream s) {
    const RadTensor& x = a->t[0]; const RadTensor& y = a->t[2];
    long long n = 1; for (uint32_t i = 0; i < x.rank; ++i) n *= x.shape[i];
    hipLaunchKernelGGL(copy_rows, dim3(64), dim3(256), 0, (hipStream_t)s, (const uint16_t*)x.data, (uint16_t*)y.data, n);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int g4r_logits_gemm_ggml(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
extern "C" int g4r_moe_gemm_ggml(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
extern "C" int g4r_embed_lookup_ggml(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }

static uint16_t bf(float f) { return to_bf16(f); }
static RadTensor tens(void* d, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2; t.shape[0] = r; t.shape[1] = c; t.stride[0] = c; t.stride[1] = 1; return t;
}
template <class T> static T* up(const std::vector<T>& v) { void* d; HIP(hipMalloc(&d, v.size() * sizeof(T) + 256)); HIP(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return (T*)d; }
template <class T> static std::vector<T> down(const T* d, size_t n) { std::vector<T> v(n); HIP(hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost)); return v; }

int main() {
    /* One rule a case, told apart by layer (the model's sites take a layer), then the wrapper's three. */
    const char* modes[] = { "mode=sham", "mode=rel,dose=0.01", "mode=grp,dose=2,group=32", "mode=grp,dose=1,group=32,shape=u",
                            "mode=rms,dose=0.02", "mode=qgrp,dose=1,group=32", "mode=qgrp,dose=1,group=256,bits=16", "mode=mant,bits=10",
                            "mode=trunc,bits=10", "mode=sr,bits=7", "mode=ulp,dose=0.05", "mode=rel,dose=0.004,bias=-0.001" };
    const int nm = (int)(sizeof modes / sizeof *modes);
    std::string env;
    for (int i = 0; i < nm; ++i) env += "site=stream,layer=" + std::to_string(i) + "," + modes[i] + ";";
    env += "site=dense.in,K=512,mode=qgrp,dose=4,group=32;site=dense.out,N=512,mode=rel,dose=0.02";
    setenv("G4R_INJ", env.c_str(), 1);
    const std::vector<Rule>& R = rules();
    int fails = 0, n_ok = 0;
    std::mt19937 rng(11);
    std::student_t_distribution<float> td(3.f);
    const int rows = 5, n = 2560 + 17;
    for (int c = 0; c < nm; ++c) for (int is_bf : { 1, 0 }) {
        std::vector<float> x((size_t)rows * n);
        for (auto& v : x) v = is_bf ? from_bf16(bf(td(rng))) : td(rng);
        x[3] = 0.f;                                   /* a zero, and a row of zeros: no scale */
        for (int i = 0; i < n; ++i) x[(size_t)2 * n + i] = 0.f;
        std::vector<float> want(x.size());
        for (int r = 0; r < rows; ++r) host_row(R[(size_t)c].spec, &x[(size_t)r * n], &want[(size_t)r * n], n, is_bf);
        void* d;
        if (is_bf) { std::vector<uint16_t> h(x.size()); for (size_t i = 0; i < x.size(); ++i) h[i] = bf(x[i]); d = up(h); }
        else d = up(x);
        const RadTensor t[1] = { tens(d, is_bf ? RAD_BF16 : RAD_F32, rows, n) };
        const RadParam p[] = { { "M", RAD_P_INT, rows, 0, nullptr, 0 }, { "n", RAD_P_INT, n, 0, nullptr, 0 },
                               { "site", RAD_P_INT, S_STREAM, 0, nullptr, 0 }, { "layer", RAD_P_INT, c, 0, nullptr, 0 },
                               { "dtype", RAD_P_STR, 0, 0, is_bf ? "bf16" : "f32", 0 } };
        RadArgs a{}; a.t = t; a.n_t = 1; a.p = p; a.n_p = 5;
        const int rc = g4r_inject(&a, nullptr);
        HIP(hipDeviceSynchronize());
        std::vector<float> got(x.size());
        if (is_bf) { auto h = down((uint16_t*)d, x.size()); for (size_t i = 0; i < x.size(); ++i) got[i] = from_bf16(h[i]); }
        else got = down((float*)d, x.size());
        size_t diff = 0, near = 0;
        for (int r = 0; r < rows; ++r) {
            double ss = 0; for (int i = 0; i < n; ++i) ss += (double)x[(size_t)r * n + i] * x[(size_t)r * n + i];
            const double rr = std::sqrt(ss / n);
            for (int i = 0; i < n; ++i) {
                const size_t j = (size_t)r * n + i;
                if (f2u(got[j]) != f2u(want[j])) ++diff;
                if (std::fabs((double)got[j] - want[j]) > 1e-5 * (std::fabs((double)want[j]) + rr) + 1e-30) ++near;
            }
        }
        /* rms sums in another order on the card: its noise may differ in the last bit, nothing more. */
        const bool rms = R[(size_t)c].spec.mode == RMS;
        const bool ok = rc == RAD_OK && (rms ? near == 0 : diff == 0);
        std::printf("%s  %-44s %s: %zu of %zu values differ from the CPU%s\n", ok ? "ok  " : "FAIL", modes[c], is_bf ? "bf16" : "f32 ", diff,
                    x.size(), rms ? " (rms: last bits allowed)" : "");
        ok ? ++n_ok : ++fails;
        if (R[(size_t)c].spec.mode == SHAM) {
            size_t moved = 0; for (size_t i = 0; i < x.size(); ++i) moved += f2u(got[i]) != f2u(x[i]);
            std::printf("%s  sham leaves the buffer's bits: %zu moved\n", moved ? "FAIL" : "ok  ", moved);
            moved ? ++fails : ++n_ok;
        }
        HIP(hipFree(d));
    }
    /* The wrapper. Input rule (K 512): the copy is quantised 6 bits a value, the caller's buffer stays; output rule (N 512) on top.
     * A launch of another shape: untouched. */
    for (int K : { 512, 256 }) {
        const int M = 3;
        std::vector<uint16_t> xh((size_t)M * K);
        std::vector<float> xf(xh.size());
        for (size_t i = 0; i < xh.size(); ++i) { xh[i] = bf(td(rng)); xf[i] = from_bf16(xh[i]); }
        uint16_t *dx = up(xh), *dy = up(std::vector<uint16_t>(xh.size(), 0));
        void* scr; HIP(hipMalloc(&scr, (size_t)16 * K * 2 + 256));
        const RadTensor t[3] = { tens(dx, RAD_BF16, M, K), tens(nullptr, RAD_U8, K, K), tens(dy, RAD_BF16, M, K) };
        const RadParam p[] = { { "M", RAD_P_INT, M, 0, nullptr, 0 }, { "N", RAD_P_INT, K, 0, nullptr, 0 }, { "K", RAD_P_INT, K, 0, nullptr, 0 },
                               { "type", RAD_P_STR, 0, 0, "q4_K", 0 }, { "dtype", RAD_P_STR, 0, 0, "bf16", 0 } };
        RadArgs a{}; a.t = t; a.n_t = 3; a.p = p; a.n_p = 5; a.scratch = scr; a.scratch_bytes = (int64_t)16 * K * 2 + 256;
        const int rc = g4r_inj_gemm_nt_ggml(&a, nullptr);
        HIP(hipDeviceSynchronize());
        const auto y = down(dy, xh.size()), x2 = down(dx, xh.size());
        std::vector<float> mid(xf.size()), want(xf.size());
        const Rule* in = find(S_DENSE_IN, "q4_K", K, K, -1, M);
        const Rule* out = find(S_DENSE_OUT, "q4_K", K, K, -1, M);
        for (int r = 0; r < M; ++r) {
            const float* src = &xf[(size_t)r * K];
            if (in) host_row(in->spec, src, &mid[(size_t)r * K], K, true); else std::copy(src, src + K, &mid[(size_t)r * K]);
            if (out) host_row(out->spec, &mid[(size_t)r * K], &want[(size_t)r * K], K, true); else std::copy(&mid[(size_t)r * K], &mid[(size_t)r * K] + K, &want[(size_t)r * K]);
        }
        size_t dyv = 0, dxv = 0, moved = 0;
        for (size_t i = 0; i < xh.size(); ++i) { dyv += f2u(from_bf16(y[i])) != f2u(want[i]); dxv += x2[i] != xh[i]; moved += y[i] != xh[i]; }
        const bool ok = rc == RAD_OK && dyv == 0 && dxv == 0 && (K == 512 ? moved > xh.size() / 2 : moved == 0);
        std::printf("%s  dense wrapper, K %d (%s): output off by %zu, caller's input changed in %zu, %zu of %zu values moved\n", ok ? "ok  " : "FAIL", K,
                    K == 512 ? "input and output rules" : "no rule", dyv, dxv, moved, xh.size());
        ok ? ++n_ok : ++fails;
    }
    std::printf("inject_gpu_check: %s %d passed\n", fails ? "FAILED," : "all", n_ok);
    return fails ? 1 : 0;
}
