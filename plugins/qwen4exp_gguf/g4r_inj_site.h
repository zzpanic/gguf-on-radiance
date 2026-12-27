/* g4r_inj_site.h -- the model's places for G4R_INJ (plugins/g4r_kernels/g4r_inject.h, docs/INJECTION.md): Radiance's own
 * buffers, where no launch of ours could add the error. A place declares its op only when a rule names it, so with G4R_INJ
 * unset nothing here declares, issues or changes anything. Include after rad_arch.h. */
#pragma once
#include "../g4r_kernels/g4r_inject.h"
#include <cstdio>
#include <mutex>
#include <set>
#include <utility>

namespace g4r_inj_site {

/* `g4r_inject` over `buf` ([rows, n], changed in place) for (site, layer), or 0 when no rule names it. A rule that names it
 * when no kernel library serves the op says so: the run would otherwise look like a change with no effect. */
inline rad_op declare(RadBuilder* b, int site, int layer, rad_buf buf, int64_t n, int64_t max_rows, const char* dtype) {
    if (!g4r_inj::model_wants(site, layer)) return 0;
    const rad_op op = rad::arch::rw(b, RAD_OP(b, "g4r_inject",
                                   RAD_PARAMS(RAD_RANGE("M", 1, max_rows), RAD_INT("n", n), RAD_INT("site", site),
                                              RAD_INT("layer", layer), RAD_STR("dtype", dtype)),
                                   RAD_NOWEIGHTS),
                         {buf}, {buf});
    if (!op)
        std::fprintf(stderr, "g4r inject: no kernel library serves g4r_inject (%s, layer %d): that rule changes nothing\n",
                     g4r_inj::site_name(site), layer);
    return op;
}

/* Said once a place: a rule names it but this step's path leaves nothing there to change. */
inline void unreachable(int site, int layer, const char* why) {
    static std::mutex m;                                    /* Radiance declares for several step sizes at once */
    static std::set<std::pair<int, int>> said;
    std::lock_guard<std::mutex> lock(m);
    if (!said.insert({ site, layer }).second) return;
    std::fprintf(stderr, "g4r inject: %s, layer %d: not applied, %s\n", g4r_inj::site_name(site), layer, why);
}

}  // namespace g4r_inj_site
