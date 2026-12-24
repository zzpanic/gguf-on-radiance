/* g4r_inject.hip -- G4R_INJ on the card: the kernel that adds a known error to a buffer, the wrappers around our own launches
 * that apply it to a launch's input or output, the model's own op `g4r_inject` for Radiance's buffers, and the census of which
 * launches there are (G4R_INJ_CENSUS=1). The arithmetic and the rules are in g4r_inject.h, the design in docs/INJECTION.md.
 *
 * With G4R_INJ unset every wrapper is one test and a tail call: the same launches, the same bits.
 *
 * Input rules copy the launch's input rows, with the error, into the launch's scratch and run the kernel on the copy, so no other
 * reader of that buffer sees the error. They act on decode steps only (16 token rows or fewer) and on rows that are contiguous;
 * a launch outside that is left alone and named once in the log. Output rules change the launch's output in place, any rows. */
#include "../g4r_env.h"
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "r4d_args.h"
#include "r4d_emit.h"
#include "g4r_inject.h"

extern "C" {
int g4r_gemm_nt_ggml(const RadArgs*, RadStream);
int g4r_logits_gemm_ggml(const RadArgs*, RadStream);
int g4r_moe_gemm_ggml(const RadArgs*, RadStream);
int g4r_embed_lookup_ggml(const RadArgs*, RadStream);
}

namespace {

using namespace g4r_inj;
enum { kInjThreads = 256, kInjMaxRows = 16 };

/* One block a row. The row's first values (its key) and its size are read before any value is changed, and each thread owns
 * whole groups, so `src` may be `dst`. */
template <bool BF16>
__global__ __launch_bounds__(kInjThreads) void g4r_inj_kernel(const void* src, long long src_ld, void* dst, long long dst_ld,
                                                             int rows, int n, Spec s) {
    const int r = (int)blockIdx.x, tid = (int)threadIdx.x;
    if (r >= rows) return;
    auto at = [&](int i) -> float {
        if constexpr (BF16) return from_bf16(((const uint16_t*)src)[(long long)r * src_ld + i]);
        else return ((const float*)src)[(long long)r * src_ld + i];
    };
    __shared__ uint32_t head[8];
    __shared__ float red[kInjThreads];
    const int nh = n < 8 ? n : 8;
    if (tid < nh) head[tid] = f2u(at(tid));
    float ss = 0.f;
    if (wants_rms(s.mode))
        for (int i = tid; i < n; i += kInjThreads) { const float v = at(i); ss += v * v; }
    red[tid] = ss;
    __syncthreads();
    for (int h = kInjThreads / 2; h > 0; h >>= 1) {
        if (tid < h) red[tid] += red[tid + h];
        __syncthreads();
    }
    const float rms = sqrtf(red[0] / (float)n);
    const uint64_t rk = row_key(s.key, head, nh);
    const int G = wants_gmax(s.mode) ? s.group : 1;
    for (int g0 = tid * G; g0 < n; g0 += kInjThreads * G) {
        const int g1 = g0 + G < n ? g0 + G : n;
        float gmax = 0.f;
        if (G > 1)
            for (int i = g0; i < g1; ++i) gmax = fmaxf(gmax, fabsf(at(i)));
        for (int i = g0; i < g1; ++i) {
            const float y = apply(s, at(i), gmax, rms, elem_hash(rk, (uint64_t)i));
            if constexpr (BF16) ((uint16_t*)dst)[(long long)r * dst_ld + i] = to_bf16(y);
            else ((float*)dst)[(long long)r * dst_ld + i] = y;
        }
    }
}

int inj_launch(RadStream st, uint32_t dtype, const void* src, long long src_ld, void* dst, long long dst_ld, long long rows,
               long long n, const Spec& s) {
    if (rows <= 0 || n <= 0) return RAD_OK;
    if (rows > 0x7fffffffLL || n > 0x7fffffffLL) return R4D_NO(RAD_E_SHAPE);
    if (dtype == RAD_BF16)
        return R4D_EMIT(st, (g4r_inj_kernel<true>), dim3((unsigned)rows), dim3(kInjThreads), 0, src, src_ld, dst, dst_ld,
                        (int)rows, (int)n, s);
    if (dtype == RAD_F32)
        return R4D_EMIT(st, (g4r_inj_kernel<false>), dim3((unsigned)rows), dim3(kInjThreads), 0, src, src_ld, dst, dst_ld,
                        (int)rows, (int)n, s);
    return R4D_NO(RAD_E_DTYPE);
}

/* The log: each rule's first launch, each launch that a rule matched but could not act on, and with G4R_INJ_CENSUS=1 every
 * distinct (place, type, N, K) the first time it runs. A recorded step replays without calling this code, so the log says what
 * was reached, not how often. */
std::mutex g_log_mu;
std::set<std::string> g_seen;
void note_once(const std::string& line) {
    std::lock_guard<std::mutex> g(g_log_mu);
    if (g_seen.insert(line).second) std::fprintf(stderr, "g4r inject: %s\n", line.c_str());
}
bool census_on() {
    static const bool on = [] { const char* e = g4r_getenv("G4R_INJ_CENSUS"); return e && std::atoi(e) == 1; }();
    return on;
}
void census(const char* op, const char* type, long long N, long long K, long long rows) {
    if (!census_on()) return;
    char b[200];
    std::snprintf(b, sizeof b, "census %s type=%s N=%lld K=%lld %s", op, type ? type : "-", N, K, rows <= kInjMaxRows ? "decode" : "prompt");
    note_once(b);
}
void reached(const Rule* u, const char* type, long long N, long long K, long long rows) {
    char k[300];
    std::snprintf(k, sizeof k, "rule %d (%s) reached: type=%s N=%lld K=%lld", u->idx, u->text.c_str(), type ? type : "-", N, K);
    std::lock_guard<std::mutex> g(g_log_mu);
    if (g_seen.insert(k).second) std::fprintf(stderr, "g4r inject: %s, first at %lld rows\n", k, rows);
}

/* The same arguments with operand 0's data at `x`. RadArgs keeps its tensors in an array or behind a pointer (rad_abi.h); both
 * are handled, so this compiles against either. Strides stay, since the copy keeps the source's layout. */
template <class A>
int call_on(int (*fn)(const A*, RadStream), const A* a, RadStream s, void* x) {
    A b = *a;
    using TT = std::remove_reference_t<decltype(b.t)>;
    if constexpr (std::is_pointer_v<TT>) {
        std::vector<RadTensor> v(b.t, b.t + b.n_t);
        v[0].data = (decltype(v[0].data))x;
        b.t = v.data();
        return fn(&b, s);
    } else {
        b.t[0].data = (decltype(b.t[0].data))x;
        return fn(&b, s);
    }
}

/* An input rule on operand 0 (x: [rows, K], contiguous), then the kernel on the copy. */
int with_input(int (*fn)(const RadArgs*, RadStream), const RadArgs* a, RadStream s, const Rule* u, long long K,
               const char* type, long long N) {
    const RadTensor* x = r4d_opt(a, 0);
    long long rows = 0;
    const long long ld = x ? r4d_rows_pitch(x, K, &rows) : -1;
    char why[160] = "";
    if (!x || !x->data || x->dtype != RAD_BF16) std::snprintf(why, sizeof why, "input is not bf16");
    else if (ld != K || !r4d_contig(x)) std::snprintf(why, sizeof why, "input rows are not contiguous");
    else if (rows > kInjMaxRows) std::snprintf(why, sizeof why, "more than %d rows", (int)kInjMaxRows);
    else if (!a->scratch || a->scratch_bytes < rows * K * 2) std::snprintf(why, sizeof why, "no scratch for the copy");
    if (*why) {
        char b[300];
        std::snprintf(b, sizeof b, "rule %d not applied to type=%s N=%lld K=%lld: %s", u->idx, type ? type : "-", N, K, why);
        note_once(b);
        return fn(a, s);
    }
    reached(u, type, N, K, rows);
    const int rc = inj_launch(s, RAD_BF16, x->data, K, a->scratch, K, rows, K, u->spec);
    if (rc != RAD_OK) return rc;
    return call_on(fn, a, s, a->scratch);
}

/* An output rule on operand `oi` ([rows, N]). */
int with_output(const RadArgs* a, RadStream s, const Rule* u, int oi, long long N, const char* type, long long K) {
    const RadTensor* y = r4d_opt(a, oi);
    long long rows = 0;
    const long long ld = y ? r4d_rows_pitch(y, N, &rows) : -1;
    if (!y || !y->data || ld < 0) {
        char b[200];
        std::snprintf(b, sizeof b, "rule %d not applied to type=%s N=%lld K=%lld: no single row pitch", u->idx, type ? type : "-", N, K);
        note_once(b);
        return RAD_OK;
    }
    reached(u, type, N, K, rows);
    return inj_launch(s, y->dtype, y->data, ld, y->data, ld, rows, N, u->spec);
}

/* Rows of the launch, for the phase: x's for a dense layer, the token rows for the experts. */
long long rows_of(const RadArgs* a, int i, long long width) {
    const RadTensor* t = r4d_opt(a, i);
    long long r = 0;
    return t && r4d_rows_pitch(t, width, &r) >= 0 ? r : 0;
}

/* `rows_at`: the operand whose rows are the launch's token rows (x, or the output for the embedding), `rows_k` true when its
 * width is K, false when N. */
int wrap(int (*fn)(const RadArgs*, RadStream), const RadArgs* a, RadStream s, const char* op, int s_in, int s_out, const char* nN,
         const char* nK, int out_operand, int rows_at = 0, bool rows_k = true) {
    if (!a) return fn(a, s);
    const bool cen = census_on();
    if (!any_rule() && !cen) return fn(a, s);
    const char* type = r4d_gets(a, "type");
    const long long N = r4d_geti_or(a, nN, 0), K = r4d_geti_or(a, nK, 0);
    const long long rows = rows_of(a, rows_at, rows_k ? K : N);
    census(op, type, N, K, rows);
    const Rule* in = s_in ? find(s_in, type, N, K, -1, rows) : nullptr;
    const Rule* out = s_out ? find(s_out, type, N, K, -1, rows) : nullptr;
    const int rc = in ? with_input(fn, a, s, in, K, type, N) : fn(a, s);
    if (rc != RAD_OK || !out) return rc;
    return with_output(a, s, out, out_operand, N, type, K);
}

int64_t scratch_for(const RadArgs* a, int site, const char* nN, const char* nK) {
    if (!a || !any_input_rule()) return 0;
    const char* type = r4d_gets(a, "type");
    const long long N = r4d_geti_or(a, nN, 0), K = r4d_geti_or(a, nK, 0);
    /* The phase is the launch's: ask for decode-sized scratch whenever a rule could match. */
    return find(site, type, N, K, -1, 1) ? (int64_t)kInjMaxRows * K * 2 + 256 : 0;
}

}  // namespace

/* The rows' launch functions (g4r_plugin.cpp points them here). */
extern "C" int g4r_inj_gemm_nt_ggml(const RadArgs* a, RadStream s) {
    return wrap(g4r_gemm_nt_ggml, a, s, "dense", S_DENSE_IN, S_DENSE_OUT, "N", "K", 2);
}
extern "C" int g4r_inj_logits_gemm_ggml(const RadArgs* a, RadStream s) {
    return wrap(g4r_logits_gemm_ggml, a, s, "logits", S_LOGITS_IN, S_LOGITS_OUT, "n_vocab", "n_embd", 2);
}
extern "C" int g4r_inj_moe_gemm_ggml(const RadArgs* a, RadStream s) {
    return wrap(g4r_moe_gemm_ggml, a, s, "moe", S_MOE_IN, S_MOE_OUT, "N", "K", 4);
}
extern "C" int g4r_inj_embed_lookup_ggml(const RadArgs* a, RadStream s) {
    return wrap(g4r_embed_lookup_ggml, a, s, "embed", 0, S_EMBED_OUT, "n_embd", "n_embd", 2, 2, false);
}
extern "C" int64_t g4r_inj_scratch_gemm(const RadArgs* a) { return scratch_for(a, S_DENSE_IN, "N", "K"); }
extern "C" int64_t g4r_inj_scratch_logits(const RadArgs* a) { return scratch_for(a, S_LOGITS_IN, "n_vocab", "n_embd"); }
extern "C" int64_t g4r_inj_scratch_moe(const RadArgs* a) { return scratch_for(a, S_MOE_IN, "N", "K"); }
/* Any rule at all: the plugin then chains no launch (g4r_plugin.cpp, rad_kernel_chain), since a rule adds a launch behind a
 * chained one. */
extern "C" int g4r_inj_active(void) { return any_rule() ? 1 : 0; }
/* G4R_OVERLAP's promise (no scratch, no state) doesn't hold while an input rule copies into scratch. */
extern "C" int g4r_inj_uses_scratch(void) { return any_input_rule() ? 1 : 0; }

/* `g4r_inject`, the model's op (g4r_schema.h): x [M, n] in place, by the rule for (site, layer). No rule, no launch. */
extern "C" int g4r_inject(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 1) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x = r4d_opt(a, 0);
    if (!x || !x->data) return R4D_NO(RAD_E_INVAL);
    const long long n = r4d_geti_or(a, "n", 0), site = r4d_geti_or(a, "site", 0), layer = r4d_geti_or(a, "layer", -1);
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long rows = 0;
    const long long ld = r4d_rows_pitch(x, n, &rows);
    if (ld < 0) return R4D_NO(RAD_E_STRIDE);
    const Rule* u = find((int)site, nullptr, 0, 0, (int)layer, rows);
    if (!u) return RAD_OK;
    char b[300];
    std::snprintf(b, sizeof b, "rule %d (%s) reached: %s layer %lld, n=%lld", u->idx, u->text.c_str(), site_name((int)site), layer, n);
    note_once(b);
    return inj_launch(s, x->dtype, x->data, ld, x->data, ld, rows, n, u->spec);
}
