# Launch sizes and masked loads: two same-bits forms for the PC to time

Branch `claude/project-thread-i34iog` of the private repository (head `063cab0`), from `card-20261224` (with a0e428d's docs merged). Written and compiled in the
cloud on 25 December; nothing has run on the card. The full record, with the listings, is `docs/attempts/2026-12-25-launch-and-loads.md`.
Both switches are off by default and give the same bits as today by construction.

## The switches

| Switch | What it changes | Kernels |
|---|---|---|
| `G4R_GV_PAD=B` (1 to 4096) | B empty blocks after the last row group of every dense decode launch, so 6,144 / 10,240 / 12,288 waves move off the 2,048 multiple | `gg_gemv_kernel` and its pair forms, the tight rows, the hold rows; not experts, not `G4R_CR` |
| `G4R_WM_FLAT=1` | the routed prompt kernels' expert scan loads every offset up front (index clamped, no lane mask), one trip to memory in place of 8 (16 on IQ3_S) | routed prompt kernels of iq2_s, iq3_s, iq4_xs, iq4_nl, q2_0, q4_K |
| `G4R_WM_FLAT=2` | the stores read each row's live flag once, ahead of their masks | routed and dense prompt kernels of those types |
| `G4R_WM_FLAT=3` | both | |

What the cloud found, briefly:
- **Launch sizes:** the note behind the lead (boosts #78) names the last 32 waves *before* a multiple of 2,048 as about 5x slower, not
  the multiple itself, where the Coder's launches sit. Rows a wave (which also move the wave count) lost on 18-19 Dec. Padding is the
  one untried way to move the count alone. Likely 0.
- **Masked loads:** none in any prompt kernel's K loop. The PC's count came from the expert scan (a real loop, before the K loop, once a
  block) and the stores (once a block); a listing scan reads the compiler's backward jumps as loops.
- **Listings:** the 39 served prompt kernels have the same instructions; of 1,100 decode kernels only the 294 tight dense kernels change,
  by a compare and a branch at entry, with no change in registers.

## Bench plan for the PC (waits for the maintainer's yes)

Build: `tests/quick.sh q4_K,q5_K,q6_K,iq4_xs,iq4_nl,iq2_s,iq3_s,q2_0`, then `python3 tests/settings_check.py build/quick/q4_K-q5_K-q6_K-iq4_xs-iq4_nl-iq2_s-iq3_s-q2_0.so`
(both names must be in it). Every bench with the final set's switches added as `EXTRA="..."`.

| Step | Command | Expected | Stop or change course if |
|---|---|---|---|
| 1. Padding, dense decode | `BENCH=gemv_bench SHAPE="6144 2560" ROWS="1 2 3 4" ON=1 tests/form_bench.sh G4R_GV_PAD q4_K q5_K q6_K iq4_xs iq4_nl`, also `SHAPE` 10240 and 12288, then `ON=4` | same bits; within the repeats' spread (an empty block costs about 5.5 ns) | other bits: a bug. Within the spread everywhere: drop `G4R_GV_PAD` and take it out |
| 2. The slow zone, a control | q4_K and q6_K, the same shapes, `ON=128` and `ON=252` (6,144 waves become 8,160, in the last 32 before 8,192) | 252 about 0.7 us dearer than 128, from the empty blocks alone | a jump of several us at 252: the note holds here; count the Coder's launches in that zone before anything else |
| 3. Flat prompt experts | `SHAPE="1280 2560" ROWS="512 2048" EXPERT_BATCH=20 ON=1 tests/form_bench.sh G4R_WM_FLAT iq2_s iq3_s iq4_xs`, then `SHAPE="2560 640"` for iq4_nl q2_0; then `ON=2`, `ON=3` | same bits; `ON=1` 0-3 % faster (a guess from latency), `ON=2` within the spread | other bits: a bug. Within the spread: drop that bit |
| 4. Flat prompt dense rows | `BENCH=gemv_bench SHAPE="6144 2560" ROWS="512 2048" BENCH_BATCH=20 ON=2 tests/form_bench.sh G4R_WM_FLAT q4_K iq4_xs iq4_nl` | same bits; within the spread | within the spread: drop bit 2 |

A gain beyond the spread goes to a served A/B (step 3 of the run plan): padding as decode tok/s, paired; the flat forms as the time to the
first token of a long prompt, paired. One job on the card at a time, through `tools/card.sh` (form_bench takes its own turn).
