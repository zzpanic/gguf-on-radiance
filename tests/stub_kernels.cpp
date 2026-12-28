/* stub_kernels.cpp -- TEST ONLY. Host rows for the ops the architecture asks that no stock gfx1201
 * library serves, so that `rad-convert --plan-only --cpu` can declare the whole graph before the
 * real kernels exist. Nothing here computes: every launch fails. Never install it beside a server.
 *
 * Its rows are also the list of kernels still to write (op and GGUF type). */
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "../plugins/g4r_kernels/g4r_schema.h"

#include <cstring>

#define G4R_HOOK(ret) extern "C" int ret
G4R_HOOK(g4r_ggml_layout)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
G4R_HOOK(g4r_ggml_relayout)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
G4R_HOOK(g4r_ggml_unrelayout)(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);

namespace {
int refuse(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }

const RadConstraint kGemm[] = { RAD_CIN("type", "q4_K iq4_xs iq2_s iq3_s q2_0 q3_K q4_0 q5_0") };
/* q3_K and q4_K experts as the real rows do (Hy4.1's Q3_K_S); q2_K and q5_K are the real plugin's only with G4R_Q2K=1 and
 * G4R_Q5K_MOE=1, listed so a pack of ISTA's K-quant builds can be planned; the server decides. */
const RadConstraint kMoe[] = { RAD_CIN("type", "iq2_s iq3_s iq4_xs q2_0 q1_0 iq2_xs iq1_m q3_K q4_K q2_K q5_K") };
const RadConstraint kEmbed[] = { RAD_CIN("type", "iq4_xs iq3_s q3_K") };
const RadConstraint kLogits[] = { RAD_CIN("type", "q4_K iq4_xs iq2_s iq3_s iq2_xs iq1_m q3_K") };

#define STUB(nm, opname, c, nc)                                                              \
    { .name = nm, .op = opname, .family = "stub", .computes = "nothing", .shape = "any",     \
      .dtypes = "bf16", .domain = RAD_DOMAIN_HOST, .priority = 0, .constraints = c,          \
      .n_constraints = nc, .launch = refuse, .layout = g4r_ggml_layout,                         \
      .relayout = g4r_ggml_relayout, .unrelayout = g4r_ggml_unrelayout }

const RadKernelInfo kStandard[] = {
    STUB("stub_gemm_nt_ggml", "gemm_nt_ggml", kGemm, 1),
    STUB("stub_moe_gemm_ggml", "moe_gemm_ggml", kMoe, 1),
    STUB("stub_embed_lookup_ggml", "embed_lookup_ggml", kEmbed, 1),
    STUB("stub_logits_gemm_ggml", "logits_gemm_ggml", kLogits, 1),
};
constexpr int kNS = (int)(sizeof kStandard / sizeof kStandard[0]);
/* The ops of our own (g4r_schema.h). */
const RadKernelInfo kOwn[] = { STUB("stub_g4r_ssm_regroup", "g4r_ssm_regroup", nullptr, 0),
                               STUB("stub_g4r_ple_conv", "g4r_ple_conv", nullptr, 0) };
const RadOpSchema* const kOwnS[] = { &kG4rRegroupSchema, &kG4rPleConvSchema };
constexpr int kNO = 2;

const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, "g4r_stub", "0", "test-only stub rows", "host" };
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_kernel_count(void) { return kNS + kNO; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i < 0 || i >= kNS + kNO ? nullptr : i < kNS ? &kStandard[i] : &kOwn[i - kNS];
}
extern "C" int rad_kernel_schema_count(void) { return kNS + kNO; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    static const RadKernelSchemaSubset sub = rad_build_kernel_schema_subset(kStandard, kNS);
    return i < 0 || i >= kNS + kNO ? nullptr : i < kNS ? sub.items[i] : kOwnS[i - kNS];
}
