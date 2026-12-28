/* g4r_kernels -- the device rows: GEMMs and the embedding gather over q4_K, iq4_xs, iq2_s, iq3_s
 * and Q2_0 blocks, logit_rerank over a q6_K / q8_0 head, and g4r_ssm_regroup. gfx1201. */
#include "../g4r_env.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"

#include "g4r_schema.h"
#include "g4r_shapes.h"
#include "g4r_rows.h"
#include "g4r_ngram.h"

extern "C" {
int g4r_gemm_nt_ggml(const RadArgs*, RadStream);
int g4r_moe_gemm_ggml(const RadArgs*, RadStream);
int g4r_embed_lookup_ggml(const RadArgs*, RadStream);
int g4r_ssm_regroup(const RadArgs*, RadStream);
int g4r_ple_conv(const RadArgs*, RadStream);
int g4r_gdn_conv_recurrent_update(const RadArgs*, RadStream);
int g4r_logit_rerank_ggml(const RadArgs*, RadStream);
int g4r_ggml_layout(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int,
                    RadLayout*);
int g4r_ggml_relayout(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*,
                      int, void*, int64_t);
int g4r_ggml_unrelayout(const RadParam*, int, int, const RadEncoding*, const int*, const void*,
                        int64_t, const RadTensor*, int);
int g4r_logits_gemm_ggml(const RadArgs*, RadStream);
int g4r_hc_read(const RadArgs*, RadStream);
int g4r_hc_write_read(const RadArgs*, RadStream);
int64_t g4r_hc_read_scratch(const RadArgs*);
int g4r_hc_level(void);
/* G4R_INJ (g4r_inject.hip): the same launches with a known error added at their input or output, by rule; unset, each wrapper
 * calls the kernel and nothing else. */
int g4r_inj_gemm_nt_ggml(const RadArgs*, RadStream);
int g4r_inj_logits_gemm_ggml(const RadArgs*, RadStream);
int g4r_inj_moe_gemm_ggml(const RadArgs*, RadStream);
int g4r_inj_embed_lookup_ggml(const RadArgs*, RadStream);
int64_t g4r_inj_scratch_gemm(const RadArgs*);
int64_t g4r_inj_scratch_logits(const RadArgs*);
int64_t g4r_inj_scratch_moe(const RadArgs*);
int g4r_inj_uses_scratch(void);
int g4r_inj_active(void);
int g4r_inject(const RadArgs*, RadStream);
}
/* Every row below launches through G4R_INJ's wrappers. Named here, after the declarations, so the tables read as before. */
#define g4r_gemm_nt_ggml g4r_inj_gemm_nt_ggml
#define g4r_logits_gemm_ggml g4r_inj_logits_gemm_ggml
#define g4r_moe_gemm_ggml g4r_inj_moe_gemm_ggml
#define g4r_embed_lookup_ggml g4r_inj_embed_lookup_ggml

namespace {

#define T256 "q4_K iq4_xs iq2_s iq3_s"
#define T64  "q2_0"
/* The plain rows' 256-value types. */
#define T256P T256 " iq2_xs iq1_m q3_K"
#define T32  "q4_0 q5_0"
#define GEMM_C(types, blk, ...)                                                            \
    { RAD_CGE("M", 1), __VA_ARGS__ RAD_CGE("N", 1), RAD_CGE("K", blk), RAD_CDIV("K", blk), \
      RAD_CIN("type", types), RAD_CIN("dtype", "bf16") }
#define MOE_C(types, blk, ...)                                                             \
    { RAD_CGE("M", 1), __VA_ARGS__ RAD_CGE("N", 1), RAD_CGE("K", blk), RAD_CDIV("K", blk), \
      RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 1024), RAD_CGE("top_k", 1),              \
      RAD_CIN("a_order", "token sorted"), RAD_CIN("type", types), RAD_CIN("dtype", "bf16") }
#define BAND RAD_CLE("M", 16),

const RadConstraint cGemv256[] = GEMM_C(T256P, 256, BAND);
const RadConstraint cGemv64[] = GEMM_C(T64, 64, BAND);
const RadConstraint cTiled256[] = GEMM_C(T256P, 256, );
const RadConstraint cGemv32[] = GEMM_C(T32, 32, BAND);
const RadConstraint cTiled32[] = GEMM_C(T32, 32, );
const RadConstraint cTiled64[] = GEMM_C(T64, 64, );
const RadConstraint cMoeGemv256[] = MOE_C(T256P, 256, BAND);
const RadConstraint cMoeGemv64[] = MOE_C(T64, 64, BAND);
const RadConstraint cMoeTiled256[] = MOE_C(T256P, 256, );
const RadConstraint cMoeTiled64[] = MOE_C(T64, 64, );
/* Experts only: no pack has a dense q1_0 tensor. */
const RadConstraint cMoeGemv128[] = MOE_C("q1_0", 128, BAND);
const RadConstraint cMoeTiled128[] = MOE_C("q1_0", 128, );
/* Hy4.1-flash's K-quant builds (ISTA's Q2_K_XL and Q3_K_S). Off unless switched on, so a build with them claims what it claimed before:
 * G4R_Q2K=1, q2_K experts (no kernel anywhere else: Radiance 2.14.0 neither packs nor serves q2_K); G4R_Q5K_MOE=1, q5_K experts
 * (one tensor in Q2_K_XL; stock's rows may serve it, so ours sit above them only when asked for). Exact decode and matrix-core prompts;
 * no int8 form yet. Unset, the rows' token cap is 0 and they take no step. */
static int g4r_kq_rows(const char* var, const char* what) {
    const char* e = g4r_getenv(var);
    if (!e || std::strcmp(e, "1")) return 0;
    std::fprintf(stderr, "g4r: %s=1: %s experts on this plugin's exact and prompt kernels\n", var, what);
    return 1 << 30;
}
static const int g4r_q2k_rows = g4r_kq_rows("G4R_Q2K", "q2_K");
static const int g4r_q5k_rows = g4r_kq_rows("G4R_Q5K_MOE", "q5_K");
const RadConstraint cMoeGemvQ2K[] = MOE_C("q2_K", 256, RAD_CLE("M", g4r_q2k_rows < 16 ? g4r_q2k_rows : 16),);
const RadConstraint cMoeTiledQ2K[] = MOE_C("q2_K", 256, RAD_CLE("M", g4r_q2k_rows),);
const RadConstraint cMoeGemvQ5K[] = MOE_C("q5_K", 256, RAD_CLE("M", g4r_q5k_rows < 16 ? g4r_q5k_rows : 16),);
const RadConstraint cMoeTiledQ5K[] = MOE_C("q5_K", 256, RAD_CLE("M", g4r_q5k_rows),);
/* iq4_nl is a stock type: these rows take only its prompt side (matrix cores), above stock's tiled
 * rows (30) and below its decode rows (58). Same stored blocks and layout tag as stock. */
const RadConstraint cTiledNl[] = GEMM_C("iq4_nl", 32, );
const RadConstraint cMoeTiledNl[] = MOE_C("iq4_nl", 32, );
#ifdef G4R_I8
/* iq3_xxs (experimental, G4R_I8) and iq2_xxs: stock types; this row takes only the expert steps the int8 kernel takes, up to
 * G4R_I8_ROWS token rows (g4r_rows.h; default 8: four requests at MTP depth 1), above stock's decode row (58).
 * Read at load, so with the variable unset the row is what it was. G4R_I8_XXS_ALLM lifts the token cap for the output
 * test only. */
#ifdef G4R_I8_XXS_ALLM
const RadConstraint cMoeXxs[] = MOE_C("iq3_xxs iq2_xxs", 256, );
#else
/* G4R_I8_XXS=0 hands both types back to stock's decode row (58), to time its kernel against ours: no step has M <= 0. */
static const int g4r_xxs_rows = [] { const char* e = g4r_getenv("G4R_I8_XXS"); return e && !std::strcmp(e, "0") ? 0 : (int)g4r_i8_rows_cap(); }();
const RadConstraint cMoeXxs[] = MOE_C("iq3_xxs iq2_xxs", 256, RAD_CLE("M", g4r_xxs_rows),);
#endif
#endif
const RadConstraint cEmbed[] = { RAD_CGE("M", 1), RAD_CGE("n_embd", 256), RAD_CDIV("n_embd", 256),
                                 RAD_CIN("type", T256P), RAD_CIN("dtype", "bf16") };
/* The output layer over the plugin's types (the IQ2_XS build's head is iq4_xs; q5_K, q6_K and q8_0 heads are stock's). */
#define LOGITS_C(...)                                                                              \
    { RAD_CGE("M", 1), __VA_ARGS__ RAD_CGE("n_vocab", 1), RAD_CGE("n_embd", 256), RAD_CDIV("n_embd", 256), \
      RAD_CIN("type", T256P), RAD_CIN("dtype", "bf16") }
const RadConstraint cLogitsGemv[] = LOGITS_C(BAND);
const RadConstraint cLogitsTiled[] = LOGITS_C();
const RadConstraint cRegroup[] = { RAD_CGE("M", 1), RAD_CIN("dtype", "bf16") };
#define N_OF(a) (int)(sizeof(a) / sizeof((a)[0]))
#define ROW(nm, opname, fam, prio, c, fn, shp)                                                  \
    { .name = nm, .op = opname, .family = fam, .computes = "libr4d's kernel over new blocks",   \
      .shape = "see constraints", .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE,                \
      .priority = prio, .constraints = c, .n_constraints = N_OF(c), .launch = fn,               \
      .layout = g4r_ggml_layout, .relayout = g4r_ggml_relayout, .opd_shape = shp,               \
      .unrelayout = g4r_ggml_unrelayout }


/* The plain `embed_lookup` op (a DFlash2 drafter reads the target's embedding table with it, rad_block_dflash_common.h) names no
 * block type. The weight's encoding does: one row per type, whose hooks add `type` to the params and call the typed ones, so the
 * layout hook declines every other encoding and the weight is joined to blocks exactly as embed_lookup_ggml's is. */
struct PlainP {
    std::vector<RadParam> v;
    PlainP(const RadParam* p, int n, const char* ty) : v(p, p + n) { v.push_back(RAD_STR("type", ty)); }
    const RadParam* data() const { return v.data(); }
    int size() const { return (int)v.size(); }
};
/* RAD_E_UNSUPPORTED from a layout hook means "read as it is stored", so a plain weight (Hy4.1's bf16 embedding) has to be declined by name:
 * these ops are stock's too, and stock serves it. */
inline bool stored_plain(const RadEncoding* e) { return e && rad_enc_is(e, "plain"); }
#define PLAIN_EMBED(ID, TY)                                                                                              \
    int plain_layout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const RadTensor* pl,  \
                          int np, RadLayout* out) {                                                                      \
        if (stored_plain(e)) return RAD_E_DTYPE;                                                                         \
        PlainP q(p, n, TY); return g4r_ggml_layout(q.data(), q.size(), op, e, sel, pl, np, out); }                       \
    int plain_relayout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, \
                            int np, void* dst, int64_t nb) {                                                             \
        PlainP q(p, n, TY); return g4r_ggml_relayout(q.data(), q.size(), op, e, sel, pl, np, dst, nb); }                 \
    int plain_unrelayout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const void* src,   \
                              int64_t nb, const RadTensor* pl, int np) {                                                 \
        PlainP q(p, n, TY); return g4r_ggml_unrelayout(q.data(), q.size(), op, e, sel, src, nb, pl, np); }               \
    int plain_shape_##ID(const RadParam* p, int n, int op, RadOpdDesc* out) {                                            \
        PlainP q(p, n, TY); return g4r::shape_embed(q.data(), q.size(), op, out); }                                      \
    int plain_launch_##ID(const RadArgs* a, RadStream s) {                                                               \
        PlainP q(a->p, a->n_p, TY); RadArgs b = *a; b.p = q.data(); b.n_p = q.size();                                    \
        return g4r_embed_lookup_ggml(&b, s); }
PLAIN_EMBED(q4k, "q4_K")
PLAIN_EMBED(iq4xs, "iq4_xs")
PLAIN_EMBED(iq2s, "iq2_s")
PLAIN_EMBED(iq3s, "iq3_s")
PLAIN_EMBED(q3k, "q3_K")
const RadConstraint cEmbedPlain[] = { RAD_CGE("M", 1), RAD_CGE("n_embd", 256), RAD_CDIV("n_embd", 256), RAD_CIN("dtype", "bf16") };
#define PLAIN_ROW(ID, NAME)                                                                                              \
    { .name = NAME, .op = "embed_lookup", .family = "vocab", .computes = "the embedding gather over llama.cpp blocks",   \
      .shape = "see constraints", .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE, .priority = 30,                         \
      .constraints = cEmbedPlain, .n_constraints = N_OF(cEmbedPlain), .launch = plain_launch_##ID,                      \
      .layout = plain_layout_##ID, .relayout = plain_relayout_##ID, .opd_shape = plain_shape_##ID,                       \
      .unrelayout = plain_unrelayout_##ID }

/* The stock `logit_rerank` op (rad_op_schemas.h) over a GGUF head: the MTP block's 2-bit draft head
 * proposes kDraftTopR candidates and this rescores them against the trunk's own q6_K, q8_0, q5_K or iq4_xs head
 * (g4r_rerank.h). Like the plain embed rows, the op names no block type and the weight's encoding
 * does: one row per type, whose hooks add `type`, so the layout is the one logits_gemm_ggml reads
 * (tag ggml_<type>) and the head is stored once. */
#define RERANK_HOOKS(ID, TY)                                                                                             \
    int rr_layout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const RadTensor* pl,     \
                       int np, RadLayout* out) {                                                                         \
        if (stored_plain(e)) return RAD_E_DTYPE;                                                                         \
        PlainP q(p, n, TY); return g4r_ggml_layout(q.data(), q.size(), op, e, sel, pl, np, out); }                       \
    int rr_relayout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const RadTensor* pl,    \
                         int np, void* dst, int64_t nb) {                                                                \
        PlainP q(p, n, TY); return g4r_ggml_relayout(q.data(), q.size(), op, e, sel, pl, np, dst, nb); }                 \
    int rr_unrelayout_##ID(const RadParam* p, int n, int op, const RadEncoding* e, const int* sel, const void* src,      \
                           int64_t nb, const RadTensor* pl, int np) {                                                    \
        PlainP q(p, n, TY); return g4r_ggml_unrelayout(q.data(), q.size(), op, e, sel, src, nb, pl, np); }               \
    int rr_shape_##ID(const RadParam* p, int n, int op, RadOpdDesc* out) {                                               \
        PlainP q(p, n, TY); return g4r::shape_rerank(q.data(), q.size(), op, out); }                                     \
    int rr_launch_##ID(const RadArgs* a, RadStream s) {                                                                  \
        PlainP q(a->p, a->n_p, TY); RadArgs b = *a; b.p = q.data(); b.n_p = q.size();                                    \
        return g4r_logit_rerank_ggml(&b, s); }
RERANK_HOOKS(q6k, "q6_K")
RERANK_HOOKS(q80, "q8_0")
RERANK_HOOKS(q5k, "q5_K")
RERANK_HOOKS(iq4xs, "iq4_xs")
const RadConstraint cRerank256[] = { RAD_CGE("M", 1), RAD_CGE("R", 1), RAD_CLE("R", 32), RAD_CGE("n_embd", 256),
                                     RAD_CDIV("n_embd", 256), RAD_CIN("dtype", "bf16") };
const RadConstraint cRerank32[] = { RAD_CGE("M", 1), RAD_CGE("R", 1), RAD_CLE("R", 32), RAD_CGE("n_embd", 32),
                                    RAD_CDIV("n_embd", 32), RAD_CIN("dtype", "bf16") };
#define RERANK_ROW(ID, NAME, C)                                                                                          \
    { .name = NAME, .op = "logit_rerank", .family = "vocab",                                                             \
      .computes = "rescores a draft head's candidates against a GGUF head", .shape = "see constraints",                 \
      .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE, .priority = 30, .constraints = C, .n_constraints = N_OF(C),        \
      .launch = rr_launch_##ID, .layout = rr_layout_##ID, .relayout = rr_relayout_##ID, .opd_shape = rr_shape_##ID,     \
      .unrelayout = rr_unrelayout_##ID }

const RadKernelInfo kStandard[] = {
    ROW("g4r_gemm_gemv", "gemm_nt_ggml", "gemm", 58, cGemv256, g4r_gemm_nt_ggml, g4r::shape_gemm),
    ROW("g4r_gemm64_gemv", "gemm_nt_ggml", "gemm", 58, cGemv64, g4r_gemm_nt_ggml, g4r::shape_gemm),
    ROW("g4r_gemm_tiled", "gemm_nt_ggml", "gemm", 30, cTiled256, g4r_gemm_nt_ggml, g4r::shape_gemm),
    ROW("g4r_gemm64_tiled", "gemm_nt_ggml", "gemm", 30, cTiled64, g4r_gemm_nt_ggml, g4r::shape_gemm),
    ROW("g4r_gemm32_gemv", "gemm_nt_ggml", "gemm", 58, cGemv32, g4r_gemm_nt_ggml, g4r::shape_gemm),
    ROW("g4r_gemm32_tiled", "gemm_nt_ggml", "gemm", 30, cTiled32, g4r_gemm_nt_ggml, g4r::shape_gemm),
    ROW("g4r_logits_gemv", "logits_gemm_ggml", "vocab", 58, cLogitsGemv, g4r_logits_gemm_ggml, g4r::shape_logits),
    ROW("g4r_logits_tiled", "logits_gemm_ggml", "vocab", 30, cLogitsTiled, g4r_logits_gemm_ggml, g4r::shape_logits),
    ROW("g4r_moe_gemv", "moe_gemm_ggml", "moe", 58, cMoeGemv256, g4r_moe_gemm_ggml, g4r::shape_moe),
    ROW("g4r_moe64_gemv", "moe_gemm_ggml", "moe", 58, cMoeGemv64, g4r_moe_gemm_ggml, g4r::shape_moe),
    ROW("g4r_moe_tiled", "moe_gemm_ggml", "moe", 30, cMoeTiled256, g4r_moe_gemm_ggml, g4r::shape_moe),
    ROW("g4r_moe64_tiled", "moe_gemm_ggml", "moe", 30, cMoeTiled64, g4r_moe_gemm_ggml, g4r::shape_moe),
    ROW("g4r_moe128_gemv", "moe_gemm_ggml", "moe", 58, cMoeGemv128, g4r_moe_gemm_ggml, g4r::shape_moe),
    ROW("g4r_moe128_tiled", "moe_gemm_ggml", "moe", 30, cMoeTiled128, g4r_moe_gemm_ggml, g4r::shape_moe),
    ROW("g4r_moe_q2k_gemv", "moe_gemm_ggml", "moe", 58, cMoeGemvQ2K, g4r_moe_gemm_ggml, g4r::shape_moe),
    ROW("g4r_moe_q2k_tiled", "moe_gemm_ggml", "moe", 30, cMoeTiledQ2K, g4r_moe_gemm_ggml, g4r::shape_moe),
    ROW("g4r_moe_q5k_gemv", "moe_gemm_ggml", "moe", 59, cMoeGemvQ5K, g4r_moe_gemm_ggml, g4r::shape_moe),
    ROW("g4r_moe_q5k_tiled", "moe_gemm_ggml", "moe", 31, cMoeTiledQ5K, g4r_moe_gemm_ggml, g4r::shape_moe),
    ROW("g4r_gemm_nl_tiled", "gemm_nt_ggml", "gemm", 31, cTiledNl, g4r_gemm_nt_ggml, g4r::shape_gemm),
    ROW("g4r_moe_nl_tiled", "moe_gemm_ggml", "moe", 31, cMoeTiledNl, g4r_moe_gemm_ggml, g4r::shape_moe),
#ifdef G4R_I8
    ROW("g4r_moe_xxs_gemv", "moe_gemm_ggml", "moe", 59, cMoeXxs, g4r_moe_gemm_ggml, g4r::shape_moe),
#endif
    ROW("g4r_embed", "embed_lookup_ggml", "vocab", 30, cEmbed, g4r_embed_lookup_ggml, g4r::shape_embed),
    PLAIN_ROW(q4k, "g4r_embed_plain_q4_K"), PLAIN_ROW(iq4xs, "g4r_embed_plain_iq4_xs"),
    PLAIN_ROW(iq2s, "g4r_embed_plain_iq2_s"), PLAIN_ROW(iq3s, "g4r_embed_plain_iq3_s"),
    PLAIN_ROW(q3k, "g4r_embed_plain_q3_K"),
    RERANK_ROW(q6k, "g4r_logit_rerank_q6_K", cRerank256), RERANK_ROW(q80, "g4r_logit_rerank_q8_0", cRerank32),
    RERANK_ROW(q5k, "g4r_logit_rerank_q5_K", cRerank256), RERANK_ROW(iq4xs, "g4r_logit_rerank_iq4_xs", cRerank256),
};
constexpr int kN = N_OF(kStandard);
const RadConstraint cPleConv[] = { RAD_CIN("dtype", "bf16"), RAD_CGE("width", 2), RAD_CLE("width", 5), RAD_CGE("dilation", 1),
                                   RAD_CLE("dilation", 4) };
const RadConstraint cInject[] = { RAD_CGE("M", 1), RAD_CGE("n", 1) };
const RadConstraint cGdnRg[] = { RAD_CEQ("head_k", 128), RAD_CEQ("head_v", 128), RAD_CEQ("conv_width", 4), RAD_CGE("q_len", 1),
                                 RAD_CLE("q_len", 8) };
/* The ops of our own (g4r_schema.h). */
const RadKernelInfo kOwn[] = {
  { .name = "g4r_ssm_regroup", .op = "g4r_ssm_regroup", .family = "gdn",
    .computes = "regroups the delta net's output heads", .shape = "any", .dtypes = "bf16",
    .domain = RAD_DOMAIN_DEVICE, .priority = 30, .constraints = cRegroup, .n_constraints = 2,
    .launch = g4r_ssm_regroup, .opd_shape = g4r::shape_regroup },
  { .name = "g4r_ple_conv", .op = "g4r_ple_conv", .family = "norm",
    .computes = "Radiance's ple_conv with an f16 weight", .shape = "width 2..5, dilation 1..4", .dtypes = "bf16, weight f16",
    .domain = RAD_DOMAIN_DEVICE, .priority = 30, .constraints = cPleConv, .n_constraints = N_OF(cPleConv),
    .launch = g4r_ple_conv, .opd_shape = g4r::shape_ple_conv },
  /* Radiance's folded convolution and recurrent update with the GGUF head order (`regroup`; g4r_gdn_ru.hip): issued by
   * qwen4exp_gguf only under G4R_GDN_RG=1, in place of gdn_conv_recurrent_update and g4r_ssm_regroup. Radiance's constraints. */
  { .name = "g4r_gdn_conv_recurrent_update", .op = "g4r_gdn_conv_recurrent_update", .family = "gdn",
    .computes = "Radiance's gdn_conv_recurrent_update, its output heads optionally in a GGUF's order", .shape = "head_k, head_v 128, q_len 1..8",
    .dtypes = "bf16, conv weight bf16 or f32, state f32 or f16", .domain = RAD_DOMAIN_DEVICE, .priority = 30,
    .constraints = cGdnRg, .n_constraints = N_OF(cGdnRg), .launch = g4r_gdn_conv_recurrent_update },
  /* G4R_INJ's op for Radiance's buffers (g4r_inject.hip): issued by the model plugin only when a rule names its site. */
  { .name = "g4r_inject", .op = "g4r_inject", .family = "norm",
    .computes = "adds a known error to a buffer in place, for accuracy tests", .shape = "any", .dtypes = "bf16, f32",
    .domain = RAD_DOMAIN_DEVICE, .priority = 30, .constraints = cInject, .n_constraints = N_OF(cInject),
    .launch = g4r_inject, .opd_shape = g4r::shape_inject },
};
constexpr int kNO = N_OF(kOwn);
/* hc_read / hc_write_read at decode (G4R_HC=1 or 2, g4r_hc.hip): stock's bf16 constraints, the
 * decode band only (M <= G4R_HC_ROWS, default 8, read at load; stock's rows serve the rest, and switch to their
 * tiled forms at 9). Off (no rows) unless G4R_HC is set. */
const RadConstraint cHcRead[] = { RAD_CGE("M", 1), RAD_CLE("M", g4r_hc_rows_cap()), RAD_CDIV("n", 128), RAD_CLE("n", 7552),
                                  RAD_CGE("hc", 2), RAD_CLE("hc", 4), RAD_CGE("lowrank", 1),
                                  RAD_CLE("group", 128), RAD_CLE("inject", 1), RAD_CIN("dtype", "bf16"),
                                  RAD_CIN("mix", "bf16") };
#define HC_ROW(nm, opname, fn)                                                                        \
    { .name = nm, .op = opname, .family = "norm", .computes = "libr4d's hc kernels, decode forms",      \
      .shape = "M 1..G4R_HC_ROWS, hc 2..4", .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE, .priority = 50,       \
      .constraints = cHcRead, .n_constraints = N_OF(cHcRead), .launch = fn,                           \
      .scratch = g4r_hc_read_scratch }
const RadKernelInfo kHc[] = {
    HC_ROW("g4r_hc_read", "hc_read", g4r_hc_read),
    HC_ROW("g4r_hc_write_read", "hc_write_read", g4r_hc_write_read),
};
constexpr int kNH = N_OF(kHc);
/* G4R_HC=4 (HCG) and 5 (HCG0): Radiance 2.13.0's decode form G for hc_write_read, at the one shape it is built for (hc 4, n 2560,
 * lowrank 320, 1..8 rows); at 4 with the write folded into it, one launch fewer a connection (g4r_hc.hip). hc_read stays stock's. */
const RadConstraint cHcG[] = { RAD_CGE("M", 1), RAD_CLE("M", 8), RAD_CEQ("n", 2560), RAD_CEQ("hc", 4), RAD_CEQ("lowrank", 320),
                               RAD_CLE("group", 128), RAD_CEQ("inject", 1), RAD_CIN("dtype", "bf16"), RAD_CIN("mix", "bf16") };
const RadKernelInfo kHcG[] = {
    { .name = "g4r_hcg_write_read", .op = "hc_write_read", .family = "norm",
      .computes = "Radiance 2.13.0's hc decode form G, the write folded in at G4R_HC=4", .shape = "M 1..8, hc 4, n 2560, lowrank 320",
      .dtypes = "bf16", .domain = RAD_DOMAIN_DEVICE, .priority = 50, .constraints = cHcG, .n_constraints = N_OF(cHcG),
      .launch = g4r_hc_write_read, .scratch = g4r_hc_read_scratch },
};
/* K56 (G4R_GV_K56=1; off by default, read once at load): stock's q5_K and q6_K dense decode rows
 * (gemm_nt_ggml_qk256_gemv, priority 58) taken here at the same band, M 1..16, one priority above, as v0.1.4's
 * Q4G_GV_K56 row did. With it unset the plugin claims no q5_K or q6_K row, and serves what v0.1.4 serves by default:
 * 21 Dec step 3 put the two types in cGemv256 itself, which claimed them with every switch off and took the served
 * Coder from 85.6 to 31.3 tok/s (docs/attempts, the 21 Dec review round). G4R_GV_W16's q5_K and q6_K forms need it. */
const RadConstraint cGemvK56[] = GEMM_C("q5_K q6_K", 256, BAND);
const RadKernelInfo kK56[] = {
    ROW("g4r_gemm_k56_gemv", "gemm_nt_ggml", "gemm", 59, cGemvK56, g4r_gemm_nt_ggml, g4r::shape_gemm),
};
constexpr int kNK = N_OF(kK56);
/* G4R_GV_LOGITS=1 with G4R_GV_K56=1: stock's q5_K and q6_K output layer at the decode band taken here too, one priority above. */
const RadConstraint cLogitsK56[] = { RAD_CGE("M", 1), BAND RAD_CGE("n_vocab", 1), RAD_CGE("n_embd", 256), RAD_CDIV("n_embd", 256),
                                     RAD_CIN("type", "q5_K q6_K"), RAD_CIN("dtype", "bf16") };
const RadKernelInfo kL56[] = {
    ROW("g4r_logits_k56_gemv", "logits_gemm_ggml", "vocab", 59, cLogitsK56, g4r_logits_gemm_ggml, g4r::shape_logits),
};
const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, "g4r_kernels", "0.1.0",
                              "GGUF q4_K, iq4_xs, iq2_s, iq3_s, iq2_xs, iq1_m, q3_K, q4_0, q5_0, Q2_0 and Q1_0 blocks; q2_K and q5_K experts on a switch", "gfx1201" };
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
/* Chaining (RadKernelChainFn, abi/rad_abi.h). Every row may chain: those whose launch has a chained form (the decode band's
 * gemv rows, the embed row, the int8 expert kernels, the regroup) emit it where the engine asks (parameter `chain`), the
 * others ignore the parameter and launch plain. 2: each chained form's wait empties the scalar data cache before it reads
 * its record and again behind the acquire (r4d_chain.h), so its reads, scalar loads included, see what the launches in
 * front wrote. G4R_NO_CHAIN=1 answers 0 for everything (A/B runs), and so does any G4R_INJ rule; the answer is read once at load. */
static int ngram_at();
extern "C" int rad_kernel_chain(int i) {
    if (i == ngram_at()) return 0;                                  /* on the host: nothing to chain */
    /* G4R_INJ adds a launch behind a chained one inside the same op: no launch chains while a rule is set. Chaining never changes a
     * bit, so the arms still compare. */
    if (g4r_inj_active()) return 0;
    static const int v = [] { const char* e = g4r_getenv("G4R_NO_CHAIN"); return (e && *e && std::strcmp(e, "0")) ? 0 : 2; }();
    return v;
}
/* The hc rows are there only when G4R_HC asks for them, so with it unset the plugin's tables are
 * exactly what they were. Read once. */
static int nh() {
    static const int v = g4r_hc_level() >= 4 ? 1 : g4r_hc_level() >= 1 ? kNH : 0;
    return v;
}
static const RadKernelInfo* hc_row(int j) { return g4r_hc_level() >= 4 ? &kHcG[j] : &kHc[j]; }
static int nk() {
    static const int v = [] {
        const char* e = g4r_getenv("G4R_GV_K56");
        const bool on = e && std::atoi(e) == 1;
        if (on) std::fprintf(stderr, "g4r: G4R_GV_K56=1: q5_K and q6_K dense decode rows served by the plugin\n");
        return on ? kNK : 0;
    }();
    return v;
}
static int nl() {
    static const int v = [] {
        const char *e = g4r_getenv("G4R_GV_LOGITS"), *f = g4r_getenv("G4R_GV_FACT");
        const bool on = nk() && e && std::atoi(e) == 1 && f && std::atoi(f) == 2;
        if (on) std::fprintf(stderr, "g4r: G4R_GV_LOGITS=1: q5_K and q6_K output layer decode rows served by the plugin\n");
        return on ? (int)N_OF(kL56) : 0;
    }();
    return v;
}
/* The n-gram gather (g4r_ngram.h), a host row: only when one of its two switches asks for it. */
static int nn() {
    static const int v = g4r_ngram::row_on() ? 1 : 0;
    return v;
}
/* A row as declared, or, while G4R_INJ has an input rule, a copy whose GEMM, output-layer and expert rows ask for the scratch
 * the rule copies into (g4r_inject.hip). Unset, every row is exactly its table's. Rows are asked for at load, one thread. */
static const RadKernelInfo* inj_row(const RadKernelInfo* k) {
    if (!g4r_inj_uses_scratch() || !k) return k;
    static std::vector<std::pair<const RadKernelInfo*, RadKernelInfo*>> done;
    for (auto& d : done) if (d.first == k) return d.second;
    RadKernelInfo* c = new RadKernelInfo(*k);
    if (c->launch == g4r_inj_gemm_nt_ggml) c->scratch = g4r_inj_scratch_gemm;
    else if (c->launch == g4r_inj_logits_gemm_ggml) c->scratch = g4r_inj_scratch_logits;
    else if (c->launch == g4r_inj_moe_gemm_ggml) c->scratch = g4r_inj_scratch_moe;
    done.emplace_back(k, c);
    return c;
}
static int ngram_at() { return nn() ? kN + kNO + nh() + nk() + nl() : -1; }
extern "C" int rad_kernel_count(void) { return kN + kNO + nh() + nk() + nl() + nn(); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    if (i == ngram_at()) return &g4r_ngram::kRow;
    if (i >= kN + kNO + nh() + nk()) return inj_row(&kL56[i - kN - kNO - nh() - nk()]);
    if (i >= kN + kNO + nh()) return inj_row(&kK56[i - kN - kNO - nh()]);
    return i < kN ? inj_row(&kStandard[i]) : i < kN + kNO ? &kOwn[i - kN] : hc_row(i - kN - kNO);
}
/* The gather asks for its own pages (RadKernelFetchesRowsFn), so the engine leaves them alone. */
extern "C" int rad_kernel_fetches_rows(int i) { return i >= 0 && i == ngram_at(); }
/* G4R_OVERLAP=1: the GEMM, expert and regroup rows promise that a launch touches nothing but its operands (RadKernelConcurrentFn).
 * It holds: they are asked for no scratch and keep no state between launches. Without the promise a recorded pass orders each of
 * our launches behind everything before it, and the next one behind it, though stock makes it for its own rows of these ops. With
 * it, the engine's own range check (Ctx::haz_mark) lets a launch start beside the one in front when neither reads what the other
 * writes: the shared expert's gate and up beside the routed gate_up, its down beside the routed down, a layer's two or three
 * projections of one input. The same launches and the same bits. The other rows (hc has counters of its own) stay ordered. */
extern "C" int rad_kernel_concurrent(int i) {
    static const bool on = [] {
        const char* e = g4r_getenv("G4R_OVERLAP");
        const bool v = e && std::atoi(e) == 1;
        if (v) std::fprintf(stderr, "g4r: G4R_OVERLAP=1: independent GEMM launches may run side by side\n");
        return v;
    }();
    if (!on || i < 0 || i >= rad_kernel_count() || g4r_inj_uses_scratch()) return 0;
    const RadKernelInfo* k = rad_kernel_at(i);
    return k && (!std::strcmp(k->op, "gemm_nt_ggml") || !std::strcmp(k->op, "moe_gemm_ggml") || !std::strcmp(k->op, "g4r_ssm_regroup"));
}
static const RadKernelSchemaSubset& subset() {
    static const RadKernelSchemaSubset s = rad_build_kernel_schema_subset(kStandard, kN);
    return s;
}
static const RadKernelSchemaSubset& hc_subset() {
    static const RadKernelSchemaSubset s = g4r_hc_level() >= 4 ? rad_build_kernel_schema_subset(kHcG, N_OF(kHcG))
                                                                : rad_build_kernel_schema_subset(kHc, kNH);
    return s;
}
static int nhs() { return nh() ? hc_subset().count : 0; }
/* g4r_gdn_conv_recurrent_update's schema: gdn_conv_recurrent_update's, operand for operand, and `regroup` (the GGUF group count, 0
 * or absent for Radiance's head order). Built from the core's own entry, so the two can't drift. */
static const RadOpSchema* gdn_rg_schema() {
    static RadParamSpec params[64];
    static RadOpSchema s{};
    static const RadOpSchema* v = [] () -> const RadOpSchema* {
        const RadOpSchema* base = rad_op_schema_find("gdn_conv_recurrent_update");
        if (!base || base->n_params + 1 > (int)(sizeof params / sizeof params[0])) return nullptr;
        for (int i = 0; i < base->n_params; ++i) params[i] = base->params[i];
        params[base->n_params] = RadParamSpec{ "regroup", RAD_P_INT, RAD_OPTIONAL, 0 };
        s = *base;
        s.op = "g4r_gdn_conv_recurrent_update";
        s.params = params;
        s.n_params = base->n_params + 1;
        s.doc = "gdn_conv_recurrent_update, whose output heads are stored in a GGUF's order when `regroup` names its group count: "
                "head p = r * regroup + k holds the update's head k * (n_head_v / regroup) + r, as g4r_ssm_regroup would move it";
        return &s;
    }();
    return v;
}
extern "C" int rad_kernel_schema_count(void) { return subset().count + kNO + nhs() + nn(); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const int n = subset().count;
    if (i < 0 || i >= n + kNO + nhs() + nn()) return nullptr;
    if (i == n + kNO + nhs()) return rad_op_schema_find("embed_lookup_planes");
    return i < n ? subset().items[i] : i == n ? &kG4rRegroupSchema : i == n + 1 ? &kG4rPleConvSchema
                 : i == n + 2 ? &kG4rInjectSchema : i == n + 3 ? gdn_rg_schema() : hc_subset().items[i - n - kNO];
}
