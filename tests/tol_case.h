/* tests/tol_case.h -- the file tests/tol_rec.hip writes and tests/tol_check.cpp and tools/tolerance.py read: for each place in the
 * calculation (one weight tensor, or one layer's experts), some of its real input rows with the weight rows they met.
 * File: "G4RTOL01", u32 places, then for each a TolHead and its slot, as they lie in memory. */
#pragma once
#include <cstdint>
#include <cstring>

/* Bytes of a weight row of K values, 0 for a type not listed. The engine hands a kernel [N, K] with K in values, so the row's bytes come
 * from its type, as in the kernels (kGgTypes in g4r_kernels.hip; tests/tolerance_test.py holds this list against tools/gguflib.py). */
inline int64_t tol_row_bytes(const char* type, int64_t K) {
    static const struct { const char* name; int values, bytes; } T[] = {
        { "q4_K", 256, 144 }, { "q5_K", 256, 176 }, { "q6_K", 256, 210 }, { "q3_K", 256, 110 }, { "q4_0", 32, 18 }, { "q5_0", 32, 22 },
        { "q2_0", 64, 18 }, { "iq4_xs", 256, 136 }, { "iq4_nl", 32, 18 }, { "iq3_s", 256, 110 }, { "iq3_xxs", 256, 98 }, { "iq2_s", 256, 82 },
        { "iq2_xs", 256, 74 }, { "iq2_xxs", 256, 66 }, { "iq1_m", 256, 56 }, { "q1_0", 128, 18 } };
    for (const auto& t : T) if (!std::strcmp(t.name, type)) return K % t.values ? 0 : K / t.values * t.bytes;
    return 0;
}

struct TolHead {
    char op[16], type[16];         /* dense, logits or moe; the GGUF block type */
    int64_t N, K, rb;              /* the launch's shape; bytes a weight row */
    int32_t R, S;                  /* weight rows kept; samples kept */
    int64_t bytes;                 /* of the slot */
};
struct TolSample { uint32_t step, row, rows, expert, rank, by_slot, pad[2]; };   /* step: the launch count when it was taken; by_slot: experts with an input
                                                                                     * row a chosen expert (the down step), not a row a token */

/* A slot: u32 count, padding to 64 bytes, S TolSample, S rows of K bf16, then the weights: R rows once (one tensor), or R rows a
 * sample (experts: another expert each time). */
inline int64_t tol_x_at(const TolHead& h, int s) { return 64 + (int64_t)h.S * (int64_t)sizeof(TolSample) + (int64_t)s * h.K * 2; }
inline bool tol_moe(const TolHead& h) { return h.op[0] == 'm'; }
inline int64_t tol_w_at(const TolHead& h, int s) { return tol_x_at(h, h.S) + (tol_moe(h) ? (int64_t)s * h.R * h.rb : 0); }
inline int64_t tol_bytes(const TolHead& h) { return tol_x_at(h, h.S) + (tol_moe(h) ? h.S : 1) * (int64_t)h.R * h.rb; }
