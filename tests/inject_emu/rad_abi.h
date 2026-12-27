/* A stand-in for Radiance's rad_abi.h, for tests/inject_emu.sh and tests/tolerance_test.py: the few types and helpers they use,
 * shaped as tests/ple_conv_check.cpp uses the real ones. The card build reads the real header from the SDK. */
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
typedef void* RadStream;
enum { RAD_OK = 0, RAD_E_INVAL = -1, RAD_E_SHAPE = -2, RAD_E_DEVICE = -3, RAD_E_DTYPE = -4, RAD_E_STRIDE = -5, RAD_E_UNSUPPORTED = -6,
       RAD_E_SCRATCH = -7 };
enum { RAD_BF16 = 1, RAD_F32 = 2, RAD_F16 = 3, RAD_I32 = 4, RAD_U8 = 5, RAD_U32 = 6, RAD_DT_PLUGIN_BASE = 100 };
enum { RAD_P_INT = 1, RAD_P_F64 = 2, RAD_P_STR = 3, RAD_P_RANGE = 4 };
struct RadParam { const char* key; int kind; long long ival; double dval; const char* sval; long long ihi; };
struct RadTensor { void* data; uint32_t dtype; uint32_t rank; int64_t shape[8]; int64_t stride[8]; };
struct RadArgs { const RadTensor* t; int n_t; const RadParam* p; int n_p; void* scratch; int64_t scratch_bytes; };
typedef int (*RadLaunchFn)(const RadArgs*, RadStream);
typedef int64_t (*RadScratchFn)(const RadArgs*);
struct RadKernelInfo { const char* op; const char* name; RadLaunchFn launch; };      /* tests/tol_rec.hip copies a row whole and changes its launch */
inline const RadTensor* rad_arg_in(const RadArgs* a, int i) { return a && i < a->n_t && a->t[i].data ? &a->t[i] : nullptr; }
inline long long rad_tensor_numel(const RadTensor* t) { long long n = 1; for (uint32_t i = 0; i < t->rank; ++i) n *= t->shape[i]; return n; }
inline int rad_tensor_is_contiguous(const RadTensor* t) {
    long long s = 1;
    for (int i = (int)t->rank - 1; i >= 0; --i) { if (t->shape[i] != 1 && t->stride[i] != s) return 0; s *= t->shape[i]; }
    return 1;
}
inline const char* rad_param_gets(const RadParam* p, int n, const char* k, const char* d) {
    for (int i = 0; i < n; ++i) if (!std::strcmp(p[i].key, k) && p[i].kind == RAD_P_STR) return p[i].sval;
    return d;
}
inline long long rad_param_geti(const RadParam* p, int n, const char* k, long long d) {
    for (int i = 0; i < n; ++i) if (!std::strcmp(p[i].key, k) && p[i].kind == RAD_P_INT) return p[i].ival;
    return d;
}
inline int rad_args_geti(const RadArgs* a, const char* k, long long* o) {
    for (int i = 0; i < a->n_p; ++i) if (!std::strcmp(a->p[i].key, k) && a->p[i].kind == RAD_P_INT) { *o = a->p[i].ival; return 1; }
    return 0;
}
inline long long rad_args_geti_or(const RadArgs* a, const char* k, long long d) { long long v; return rad_args_geti(a, k, &v) ? v : d; }
inline const char* rad_args_gets(const RadArgs* a, const char* k) { return rad_param_gets(a->p, a->n_p, k, nullptr); }
inline double rad_args_getf_or(const RadArgs*, const char*, double d) { return d; }
