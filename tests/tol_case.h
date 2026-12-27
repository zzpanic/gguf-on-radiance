/* tests/tol_case.h -- the file tests/tol_rec.hip writes and tests/tol_check.cpp and tools/tolerance.py read: for each place in the
 * calculation (one weight tensor, or one layer's experts), some of its real input rows with the weight rows they met.
 * File: "G4RTOL01", u32 places, then for each a TolHead and its slot, as they lie in memory. */
#pragma once
#include <cstdint>

struct TolHead {
    char op[16], type[16];         /* dense, logits or moe; the GGUF block type */
    int64_t N, K, rb;              /* the launch's shape; bytes a weight row */
    int32_t R, S;                  /* weight rows kept; samples kept */
    int64_t bytes;                 /* of the slot */
};
struct TolSample { uint32_t step, row, rows, expert, rank, pad[3]; };   /* step: the launch count when it was taken */

/* A slot: u32 count, padding to 64 bytes, S TolSample, S rows of K bf16, then the weights: R rows once (one tensor), or R rows a
 * sample (experts: another expert each time). */
inline int64_t tol_x_at(const TolHead& h, int s) { return 64 + (int64_t)h.S * (int64_t)sizeof(TolSample) + (int64_t)s * h.K * 2; }
inline bool tol_moe(const TolHead& h) { return h.op[0] == 'm'; }
inline int64_t tol_w_at(const TolHead& h, int s) { return tol_x_at(h, h.S) + (tol_moe(h) ? (int64_t)s * h.R * h.rb : 0); }
inline int64_t tol_bytes(const TolHead& h) { return tol_x_at(h, h.S) + (tol_moe(h) ? h.S : 1) * (int64_t)h.R * h.rb; }
