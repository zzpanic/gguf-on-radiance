# 25 December 2026: launch sizes and masked loads, the two leads of the run plan's listing read

The PC read the SDK build's listings for step 1 of the kernel run plan (25 Dec, no card time) and left two leads: the wide dense
layers launch exactly 6,144, 10,240 or 12,288 waves, all multiples of 2,048, and up to 20 of the 39 prompt (matrix-core) kernels
have a load under an `if` inside a loop. The maintainer asked for code for both, so the PC can time them when the card is free.
Written in a cloud session on branch `claude/project-thread-i34iog` (from `card-20261224`). Nothing here has run on the card.

## Dense launches padded off a multiple of 2,048 waves: `G4R_GV_PAD` (25 Dec, written)

Outcome: Written, compiled for gfx1201; the served kernels' instructions unchanged but for two scalar instructions at the tight kernels' entry; untimed. The note behind it names the last 32 waves before a multiple as slow, not the multiple itself, so 0 is the likely result

**The idea and what it says.** RDNA boosts #78 (and `docs/NEW-KERNELS.md`, "Speed is not smooth in the block count"): a launch whose
wave count falls in the last 32 before a multiple of 2,048 ran about 5x slower. 2,048 is 64 CUs x 32 waves. The Coder's wide dense
launches sit exactly on the multiple (one weight row a wave, 8-wave blocks: 768, 1,280 and 1,536 blocks), which is not the case the
note names. Whether the card cares about either case is what the bench answers.

**Searched first.** `tools/attempts.py find waves`, `empty blocks`, `RPW_M2`, `occupancy`. Rows a wave were tried on 18 and 19 Dec
(`Q4G_GV_RPW_M2`, `RPW_M3`): two rows a wave halve the wave count (3,072, 5,120, 6,144), and they lost at two token rows for every
type but iq4_xs, served +0.07 ms. So changing the rows a wave is answered; a padding of empty blocks moves the wave count and nothing
else, which no earlier test did.

**The form.** `G4R_GV_PAD=B` (1 to 4,096; 0 off) adds B empty blocks after the last row group of every dense decode launch:
`gg_gemv_kernel` and its pair forms, the tight rows (`gg_gemv_exact_kernel`) and the hold rows (`gg_gemv_hold_kernel`). Not the
experts, not `G4R_CR`. B 1 moves 6,144 waves to 6,152 (6,160 with 16-wave blocks). An empty block computes and writes nothing:
`gg_gemv_kernel`'s loop over row groups skips it, the tight kernel returns at entry (after the chained form's wait, and through its
`r4d_chain_done`, so the chain still counts every block), and the hold kernel's waves read their token values, find no row and stop.
Every output is the same bits by construction.

**Listings** (`tools/devcc.sh`, both sides from one compiler, every kernel of `g4r_kernels.hip`):

| | Kernels | Same instructions as before |
|---|---|---|
| all | 1,100 | 806 |
| `gg_gemv_exact_kernel` (tight rows, served with `G4R_GV_TIGHT=1`) | 294 | none: a compare and a branch at entry, on the `N` the kernel already waits for; no change in VGPRs or scratch |
| `gg_gemv_kernel`, `gg_gemv_hold_kernel`, every other kernel | 806 | all |

A first form also ended the hold kernel's empty blocks at entry; it cost 1 VGPR in the chained hold kernels, and q6_K at two rows,
R 2, fell from 8 to 7 waves a SIMD. That guard came out: the hold kernel is now unchanged.

## Masked loads in the prompt kernels: `G4R_WM_FLAT` (25 Dec, written)

Outcome: The K loops have no masked load (by design, as their comments say); the masked loads are in the routed kernels' expert scan, a real loop, and the result stores, once a block. Both written as same-bits forms; compiled; the 39 served prompt kernels' instructions unchanged; untimed

**The idea.** vLLM #67341 (`tools/profile/isa_rules.py`, rule `wait`): a load issued under a lane mask can't be counted, so the
compiler waits for every load before the group that uses one.

**What the listings show** (cloud compiler, `g4r_wmma.hip`, the same 39 kernels as the PC's count). A scan of exec-masked loads
inside backward branches finds them in 29 to 39 kernels depending on how the scan follows `if`/`else` regions, but most of those
"loops" are the compiler's block layout jumping back, not loops. Read by hand:

- **The K loop (the slabs and their WMMAs): no masked load in any kernel.** Every weight and activation load is unconditional,
  past the end rereading the last slab, as the body's comments say ("a load skipped on some path leaves the wait-count pass
  assuming the worst"). The `if (live(mt))` reads are a compile-time true except for Q5_K, whose guard is block-uniform (a scalar
  branch, not a mask), and Q5_K has no prompt kernel of ours.
- **The routed kernels' expert scan (13 kernels):** wave 0 walks the experts 32 at a time to find its block's tile, a real loop of
  `n_expert / 32` trips (8 on the Coder, 16 on IQ3_S), each with two offset loads under `if (ee < n_expert)` and inside
  `if (wave == 0)`, each waiting for the one before. The other seven waves wait at the barrier behind it.
- **The stores (all 39):** each output reads its row's live flag (`s_tok`) from LDS under the masks for rows past the tile and
  columns past N: 48 masked LDS reads a kernel (16 or 48 by type), once a block.

**The forms**, one switch, a bit each, in a kernel of their own (`gg_wm_flat_kernel`) so the served ones keep their names and code:

| `G4R_WM_FLAT` | What changes | Where |
|---|---|---|
| 1 | The scan loads all its offsets up front (two a lane for each 32 experts, the index clamped into the table, a lane past the last expert counted as no rows), then runs the same prefix scan on registers; the wave test is read as uniform, so it is a scalar branch | routed prompt kernels |
| 2 | Each lane reads its rows' live flags once, ahead of the stores' masks (24 reads in place of 48, none masked) | routed and dense prompt kernels |
| 3 | both | |

For the Coder's prompt types only: iq2_s, iq3_s, iq4_xs, iq4_nl, q2_0 and q4_K, bf16 outputs (24 more kernels). Ignored with
`G4R_WM_PREFETCH=0`. Up to 512 experts; above that the scan falls back to the loop.

**Checks, no card:**
- `tests/wm_flat_check.py`: both scans as written, on random routing tables (in order, and out of order and range, which `gg_range`
  clamps) for 1 to 512 experts and every slot of the grid plus some past it: 109,592 slots, the same expert and rows each time. Its
  control, the flat scan without the zero for lanes past the last expert, is caught.
- Listings: the 39 served prompt kernels have the same instructions as before. In the flat kernels the 32 offset loads issue in one
  stretch at full exec, with no branch among them (the served scan: two masked loads a trip); the stores' masked LDS reads go from
  48 or 16 to 0. VGPRs and scratch of the served kernels unchanged.

## The bench plan for the PC

Outcome: Written; not run. Waits for the maintainer's yes

On a build of this branch: `tests/quick.sh q4_K,q5_K,q6_K,iq4_xs,iq4_nl,iq2_s,iq3_s,q2_0` (minutes; both forms of each switch are in
it). Then `python3 tests/settings_check.py build/quick/q4_K-q5_K-q6_K-iq4_xs-iq4_nl-iq2_s-iq3_s-q2_0.so`: `G4R_GV_PAD` and
`G4R_WM_FLAT` must be in it. Every bench below with the final set's switches over the served ones (`EXTRA="..."`). Expected results
written before the runs; a result outside them is a bug to find first.

1. **Padding, dense decode.** `SO=... BENCH=gemv_bench SHAPE="6144 2560" ROWS="1 2 3 4" ON=1 tests/form_bench.sh G4R_GV_PAD q4_K q5_K q6_K iq4_xs iq4_nl`,
   the same for `SHAPE="10240 2560"` and `"12288 2560"`, then `ON=4`. Expect the same bits, and within the repeats' spread: the
   multiple itself isn't the case the note names, and an empty block costs about 5.5 ns.
2. **The slow zone, as a control.** q4_K and q6_K at the same three shapes with `ON=128` (+1,024 waves) and `ON=252` (+2,016:
   6,144 becomes 8,160, in the last 32 before 8,192; the same for the other two). If only the empty blocks cost, 252 is about
   0.7 us dearer than 128. A jump of several us at 252 means the note's slow zone holds on this card: then count the Coder's
   launches that fall in it (`tools/profile/trace.sh`), the only place a pad could pay.
3. **Flat prompt kernels, experts.** `SO=... SHAPE="1280 2560" ROWS="512 2048" EXPERT_BATCH=20 ON=1 tests/form_bench.sh G4R_WM_FLAT iq2_s iq3_s iq4_xs`,
   then `SHAPE="2560 640"` for `iq4_nl q2_0`; then `ON=2` and `ON=3`. Expect the same bits; `ON=1` 0-3 % faster (eight dependent
   offset trips a block become one, while seven waves wait; a guess from latency, not measured), `ON=2` within the spread.
4. **Flat prompt kernels, dense.** `SO=... BENCH=gemv_bench SHAPE="6144 2560" ROWS="512 2048" BENCH_BATCH=20 ON=2 tests/form_bench.sh G4R_WM_FLAT q4_K iq4_xs iq4_nl`.
   Expect the same bits and within the spread.

Stop rule: other bits are a bug (both forms are the same bits by construction). A switch within the spread at every shape and row
count is dropped and taken out of the source (rule 8). A gain beyond the spread goes to a served A/B (step 3 of the run plan):
padding as decode tok/s, paired; the flat forms as the time to the first token of a long prompt, paired.
