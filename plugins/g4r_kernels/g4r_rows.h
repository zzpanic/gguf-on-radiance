/* g4r_rows.h -- the row caps of the decode-band rows that a step of several sequences reaches, as build-time
 * ceilings and run-time values. Included by g4r_plugin.cpp (the rows' constraints) and by the kernel units (the
 * dispatch), so both read the same variable the same way. Every value is read once, at load.
 *
 * A step's row count is the sequences in it times (1 + the draft depth): one request at MTP depth 1 is 2 rows, two
 * requests 4, four 8, eight 16. The decode band of every GGUF row here ends at 16 (BAND in g4r_plugin.cpp); past
 * it the prompt kernels (tiled, WMMA) serve, which sum in another order. So 16 is the ceiling for every cap here.
 *
 *   G4R_I8_MAXM (build)  the most token rows the int8 expert kernels are built for (default 8, 4 until 22 Dec: four requests at MTP depth 1).
 *                        They take the rows two a pass.
 *   G4R_I8_ROWS (run)    the most token rows a step may have and still take the int8 expert kernels (default
 *                        G4R_I8_MAXM, 8 unless the build says otherwise; set 4 or 2 for the bits of the earlier caps; lower
 *                        it to compare a wider build with a narrower one). A step with more rows takes the exact
 *                        kernels, whose bits differ from the int8 ones. The expert op does not know decode from
 *                        prompt, so a prompt chunk of up to this many tokens takes the int8 kernels too.
 *   G4R_HC_MAXM (build)  the most rows the plugin's hc_read / hc_write_read rows are built for (default 8).
 *   G4R_HC_ROWS (run)    the most rows those rows declare (default 8, the served behaviour; at most G4R_HC_MAXM).
 *                        Above it Radiance's own hc rows serve, which switch to their tiled forms at 9 rows.
 *   G4R_MOE_CHAIN_ROWS   the most token rows of an expert step that launch chained (default 8, 4 until 22 Dec; at most
 *                        16). Above it the expert kernels launch plain. Speed only: chaining never changes a bit. */
#pragma once
#include "../g4r_env.h"
#include <cstdio>
#include <cstdlib>

#ifndef G4R_I8_MAXM
#define G4R_I8_MAXM 8
#endif
#ifndef G4R_HC_MAXM
#define G4R_HC_MAXM 8
#endif
static_assert(G4R_I8_MAXM >= 1 && G4R_I8_MAXM <= 16, "G4R_I8_MAXM: 1..16, the decode band");
static_assert(G4R_HC_MAXM >= 1 && G4R_HC_MAXM <= 16, "G4R_HC_MAXM: 1..16, the decode band");

/* An integer variable in [lo, hi], `def` when unset. A value that isn't a whole number in range stops the engine with the
 * reason, as a build cap that a setting asks past must not be quietly lowered to it. */
static inline int g4r_env_rows(const char* name, int def, int lo, int hi) {
    const char* e = g4r_getenv(name);
    if (!e || !*e) return def;
    char* end = nullptr;
    const long l = std::strtol(e, &end, 10);
    if (!end || *end != '\0' || l < lo || l > hi) {
        std::fprintf(stderr, "g4r: %s=%s: a whole number from %d to %d is wanted (this build's limit is %d)\n", name, e, lo,
                     hi, hi);
        std::abort();
    }
    return (int)l;
}
static inline int g4r_i8_rows_cap() {
    static const int v = g4r_env_rows("G4R_I8_ROWS", G4R_I8_MAXM, 1, G4R_I8_MAXM);
    return v;
}
static inline int g4r_hc_rows_cap() {
    static const int v = g4r_env_rows("G4R_HC_ROWS", 8 < G4R_HC_MAXM ? 8 : G4R_HC_MAXM, 1, G4R_HC_MAXM);
    return v;
}
static inline int g4r_moe_chain_rows() {
    static const int v = g4r_env_rows("G4R_MOE_CHAIN_ROWS", 8, 0, 16);
    return v;
}
