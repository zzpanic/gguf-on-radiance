/* so_shim -- the kernel entry points the card tests call, taken from a finished plugin (G4R_SO=/path/g4r_kernels.so) as the
 * engine loads it. The tests then build in seconds, and what runs is the build that ships. The plugin reads its G4R_* switches
 * itself. The direct matrix-core launches (g4r_launch_wm) are not exported, so wmma_check runs its entry-point cases only;
 * those still reach every matrix-core kernel. */
#include "g4r_wmma.h"
#include "rad_abi.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

typedef int (*LaunchFn)(const RadArgs*, RadStream);
static LaunchFn row(const char* name) {
    static void* h = nullptr;
    if (!h) {
        const char* so = std::getenv("G4R_SO");
        h = dlopen(so ? so : "", RTLD_NOW | RTLD_LOCAL);
        if (!so || !h) { std::fprintf(stderr, "G4R_SO: %s\n", so ? dlerror() : "not set"); std::exit(2); }
    }
    auto count = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    for (int i = 0; i < count(); ++i)
        if (!std::strcmp(at(i)->name, name)) return at(i)->launch;
    std::fprintf(stderr, "no row %s in this plugin\n", name);
    std::exit(2);
}
extern "C" int g4r_moe_gemm_ggml(const RadArgs* a, RadStream s) { static LaunchFn f = row("g4r_moe_gemv"); return f(a, s); }
extern "C" int g4r_gemm_nt_ggml(const RadArgs* a, RadStream s) { static LaunchFn f = row("g4r_gemm_gemv"); return f(a, s); }
extern "C" int g4r_logits_gemm_ggml(const RadArgs* a, RadStream s) { static LaunchFn f = row("g4r_logits_gemv"); return f(a, s); }
extern "C" int g4r_logit_rerank_ggml(const RadArgs* a, RadStream s) {      /* one row a type, which adds `type` itself */
    char n[64];
    for (int i = 0; i < a->n_p; ++i)
        if (!std::strcmp(a->p[i].key, "type")) std::snprintf(n, sizeof n, "g4r_logit_rerank_%s", a->p[i].sval);
    return row(n)(a, s);
}
static int env(const char* n, int d) { const char* v = std::getenv(n); return v && *v ? std::atoi(v) : d; }
int g4r_proto_i8 = env("G4R_I8", 0);
int g4r_i8_rows_cap() { return env("G4R_I8_ROWS", 4); }
bool g4r_wm_ok(int, int) { return false; }
int g4r_launch_wm(RadStream, int, bool, bool, const GgTiledArgs&) { return RAD_E_UNSUPPORTED; }
