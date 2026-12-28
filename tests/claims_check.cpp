// claims_check: every row a kernel plugin registers, as text: name, op, family, priority and each constraint, one row a
// line, in registration order. tests/claims_check.sh runs it with no G4R_* or Q4G_* variable set and compares the output
// with tests/claims.expected, so a change to what the plugin claims by default (a type added to a row's IN set, a band
// widened, a priority moved) fails the check until the expected file is changed with it, in the same commit.
// 21 Dec step 3 put q5_K and q6_K into cGemv256 itself; every kernel checksum stayed the same, but the plugin took stock's
// q5_K and q6_K dense rows with every switch off and the served Coder fell from 85.6 to 31.3 tok/s. Checksums can't see
// a claim; this can.
#include <dlfcn.h>
#include <cstdio>
#include <cstring>
#include "rad_abi.h"

static const char* opname(int op) {
    switch (op) {
    case RAD_C_EQ: return "==";
    case RAD_C_LE: return "<=";
    case RAD_C_GE: return ">=";
    case RAD_C_DIV: return "%";
    case RAD_C_IN: return "in";
    default: return "?";
    }
}

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: claims_check PLUGIN.so\n"); return 2; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    auto count = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!count || !at) { std::fprintf(stderr, "%s: not a kernel plugin (no rad_kernel_count / rad_kernel_at)\n", argv[1]); return 2; }
    const int n = count();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = at(i);
        if (!k) { std::printf("row %d: null\n", i); continue; }
        std::printf("%s | %s | %s | %d |", k->name ? k->name : "-", k->op ? k->op : "-", k->family ? k->family : "-",
                    k->priority);
        for (int c = 0; c < k->n_constraints; ++c) {
            const RadConstraint& r = k->constraints[c];
            if (r.op == RAD_C_IN) std::printf(" %s in {%s}", r.key, r.sval ? r.sval : "");
            else std::printf(" %s %s %lld", r.key, opname(r.op), r.ival);
        }
        std::printf("\n");
    }
    std::printf("rows %d\n", n);
    // A row for one of stock's own ops that names no block type tells its weights by their encoding, and must decline a plain one: "stored as is"
    // (RAD_E_UNSUPPORTED) claims it. 28 Dec: g4r_embed_plain_q4_K took Hy4.1's bf16 embedding that way and refused it at the first prompt.
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = at(i);
        if (!k || !k->layout || (std::strcmp(k->op, "embed_lookup") && std::strcmp(k->op, "logit_rerank"))) continue;
        const RadEncoding e = rad_enc_plain(RAD_BF16);
        const RadParam ps[] = { RAD_INT("M", 1), RAD_INT("R", 8), RAD_INT("n_vocab", 512), RAD_INT("n_embd", 3072), RAD_STR("dtype", "bf16") };
        const int64_t shape[2] = { 512, 3072 };
        RadTensor t{}; t.dtype = RAD_BF16; t.rank = 2; t.shape[0] = shape[0]; t.shape[1] = shape[1];
        const int sel[1] = { 0 };
        RadLayout out{};
        const int rc = k->layout(ps, 5, 1, &e, sel, &t, 1, &out);
        if (rc != RAD_E_DTYPE) { std::printf("%s takes a plain bf16 weight (layout returned %d)\n", k->name, rc); ++bad; }
    }
    return bad ? 1 : 0;
}
