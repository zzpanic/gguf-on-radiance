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
    return 0;
}
