/* g4r_wmma.h -- the tiled kernels' argument block, and the matrix-core (WMMA) launcher in
 * g4r_wmma.hip. */
#pragma once

#include "r4d_plugin.h"
#include <cstdint>

struct GgTiledArgs {
    const uint16_t* x;
    long long x_ld;
    const uint8_t* w;
    const uint8_t* const* wtab;
    long long w_ld, w_es;
    void* y;
    long long y_ld;
    const int32_t* sorted;
    const int32_t* off;
    int M, N, K;                         /* MoE: M is T, the output rows */
    int n_expert, top_k, a_sorted, AR, x_al, tab_bytes;
};

/* True when g4r_launch_wm has a kernel for type `ty` at this width. `x` must be 16-byte aligned.
 * G4R_NO_WMMA=1 in the environment turns the matrix-core rows off. */
bool g4r_wm_ok(int ty, int K);
int g4r_launch_wm(RadStream s, int ty, bool moe, bool f32out, const GgTiledArgs& A);
