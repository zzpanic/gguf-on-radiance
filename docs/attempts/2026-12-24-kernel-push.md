# 24 December 2026: the kernel push, every candidate ranked, the zero-loss ones written

The maintainer's ask: the most the Coder can give within an acceptable accuracy budget, with every option on the table, the aiter wave-sum fix and SWMMAC first.
"Zero loss" means bit-identical output; anything else is lossy and priced against the budget, by where the error is spent. Branch
`claude/project-thread-w5umff` of the private repository, on `radiance-2.13-20261223` with the shortcut (`qvkuxs`) and injection (`q8ysus`) branches merged in.
Copies of the plan, the ranked list and the SWMMAC bench are in the shared folder's `kernel-push/`.

**Nothing here has run on a card.** What changed is that a cloud session can now compile the plugin's device code for gfx1201 (`tools/devcc.sh`: clang 20, ROCm 5.7's
HIP headers, stand-in Radiance headers; the whole of `g4r_kernels.hip` in 15 minutes on four cores) and read its instructions (`tools/profile/isa_rules.py`). Every kernel
change below compiled that way; the host side of `qwen4exp_gguf.cpp` (`G4R_GDN_F16`) and `g4r_ngram.h` did not, as they need the real ABI headers. The compiler is not
the SDK's, so register counts and loops are a first look.

## The ranked list (24 Dec, calculated)

Outcome: Realistic zero-loss gain 1-2.5 ms a step with one request (118 to about 130-140 tok/s); lossy adds about 1 ms more, most of it from two places; the budget is not what binds

The Coder with one request at two token rows a step, 15.53 ms against a floor of about 9.7 (the 23 Dec trace; `docs/SHORTCUTS.md`). Each candidate's most is held to its part's gap;
the gains are estimates, the classes are fact where the form is written. tok/s from 118.4 at 15.53 ms, as if acceptance stays the same.

| # | Candidate | Part (gap, ms) | Class | Expected, ms a step (one request; two) | Status | Next |
|---|---|---|---|---|---|---|
| 1 | Wave-sum result pinned before the one-lane store (aiter #9613) | all ours (correctness) | zero | 0 | **written**, no switch | build; same checksums |
| 2 | N-gram rows: scales in RAM, then a cache of whole rows | the card waits (0.8; 2.5 new text) | zero | 0.1-0.8 (best 0.4) | scales written; the cache measured first (`G4R_NGRAM_LOG=2`, `ngram_cache_sim.py`) | a served log, then decide |
| 3 | Hyper-connections in one launch, up loads before the wait, an epoch counter (aiter #9307) | hc, stock (0.9) | zero (its `dot2` form: order) | 0-0.9 (best 0.4) | open | trace stock 2.13.0's hc first: does it already do this? |
| 4 | Dense token values in registers, R rows a wave (`G4R_GV_HOLD`) | dense (2.0) | zero | -0.1-0.5 (best 0.2) | **no gain served**, up to 15 % on the bench | `form_bench.sh`; 200 VGPRs at two rows may lose |
| 5 | Shared expert inside the routed launch at its own type (ExLlamaV3 #627) | glue and dense small (1.0) | order | 0.1-0.5 | open: a mixed-type launch, days | after 3 |
| 6 | 16-wave dense blocks from two token rows (`G4R_GV_W16=2`) | dense (2.0) | zero | 0-0.3; two requests 0.67 | no gain served | |
| 7 | Uniform wave number in `gg_gemv_kernel` (`G4R_GV_UNI`) | dense at 3+ rows | zero | 0; two requests 0-0.5 | **written**, compiled | `form_bench.sh` at 3-4 rows |
| 8 | Router, top-k and plan in one launch (Strata 10818) | glue, stock (0.7) | zero | 0-0.2 | open | an upstream question first |
| 9 | One launch for matrices that share an input | dense (2.0) | order | 0-0.45 (best 0.1) | open | |
| 10 | Expert decode with no barrier in its loop (KTQ) | experts (1.7) | zero | 0-0.1 on the Coder | open | IQ2_XS, whose types are untuned |
| 11 | SWMMAC, bf16, dense rows | dense at 4-8 rows | order | 0; two requests 0-1.0 | **lost** below 8 rows | `tests/swmmac_bench.cpp` |
| 12 | `G4R_I8_BITS` on IQ2_XS | experts | zero | 0 on the Coder | written | one served test, or out |
| 13 | Server checks: the power level (`high` pins the card at 2,350 MHz: 14-17 % slower, hipfire), a second compute queue, a spinning profiler thread | whole step | zero | 0, or a large step if one is wrong | open, minutes | read them while serving |
| L1 | Int8 dense rows (`G4R_GV_I8`) | dense inputs | lossy, r 0.24 | 0.47; two requests 1.2 | won, off | the maintainer's call |
| L2 | SWMMAC, int8, dense rows | dense inputs | lossy as L1 | L1's, and more only from about 8 rows | level at 1-4 rows, 8 % at 8 | exact against an int8 form: the bench checks |
| L3 | Fewer experts: top 9 or 8 of 10 (`G4R_TOPK`) | the router's choice | lossy, r 2-7 (a guess) | 0.35 at 9, 0.7 at 8; IQ3_S 2.4-3.7 | written | `G4R_ROUTE_LOG` first |
| L4 | The linear attention's state in f16 (`G4R_GDN_F16`) | a kept state | lossy, r 0.01 (wide) | 0.1, or a loss in acceptance | **written** | served A/B before KL |
| L5 | Int8 prompt experts | prompts only | lossy as the served int8 experts | 0 decode; prompts +16-20 % (Strata's) | open | after L1 |

Rejected without a build, with the reason:

- **Persistent dense blocks (one staging a block for many row groups):** a grid capped at 256 blocks was slower and one of 64 clearly slower (the comment at the launch, 13 Dec). Not worth a third try without a new fact.
- **A 24-bit multiply in the served sign step (`gg_signw`):** the listing found 24 `v_mul_lo_u32` in the inner loop of the iq3_xxs, iq2_xxs and iq2_xs lean kernels with `G4R_I8_BITS` off, from
  `b1 * 0xFF`. Written as `(b1 << 8) - b1` the compiler folded it straight back into the multiply; behind an empty asm the multiplies went (50 to 2 in the kernel) but VALU went
  from 1,173 to 1,216 and iq2_xxs from 97 to 113 VGPRs, past the 96 that allow 16 waves. `G4R_I8_BITS` already has none (2) at 1,013 VALU and 97 VGPRs. Taken out (rule 8); `BITS` is the form.
- **Several wave sums at once (`TSUM`):** our sums are DPP already, so it saves about 4 instructions of a row's 300 or more.
- **Int8 iq4_xs and iq4_nl dense rows:** 203 MiB of the Coder's dense rows, about 0.05 ms: below rule 10.
- **Anything lossy in the output layer:** it is at its floor (0.02 ms gap) and is the costliest place for an error (A 3.7, beta 2.4).

## Where to spend the loss (24 Dec, calculated)

Outcome: Order-only and exact forms cost nothing above the floor; int8 dense inputs buy 2.9 ms a step per 0.001 KL, fewer experts 0.13-0.21: the router is the dearest place to spend

`tools/inject/budget.py allocate`: each candidate priced by the error model at its place (`tools/inject/model.toml`, r = A sigma^beta, KL about 0.0007 r on short texts), ranked by ms saved
per 0.001 KL, then filled greedily into a budget. Calculated, not measured: the gains above and the model's KL. By place:

- **Dense inputs (int8, L1, L2): 2.9 ms per 0.001 KL.** r 0.24 predicted, 0.18 measured; 0.0008 on WikiText-2. The model's conversion may read KL low by up to 5 times here, which
  still makes it the best-paying lossy step.
- **A kept state (L4): cheap in the model (11 ms per 0.001) but the least certain place** (A 0.2-3, nothing injected there yet), and it can lose speed through acceptance.
- **The router's choice (L3): 0.13-0.21 ms per 0.001.** An error before a choice swaps experts, and r may follow sigma rather than sigma squared. The dearest place, and the one guess
  (the weight dropped) the route study will replace.
- **Never: the output layer** (nothing after it softens an error) **and the KV cache** (data, its own account).

| Budget | Zero-loss and order-only | Lossy chosen | Gain, ms a step | KL spent | Coder, one request |
|---|---|---|---|---|---|
| 0.004 above today's build | 2 to 9 above, row 5 | L1, L4, `TOPK=9` | 2.62 (0.55-5.15) | 0.0019 | about 142 tok/s |
| 0.015 from zero (the served shortcuts' 0.0001 taken off) | the same | L1, L4, `TOPK=8` | 2.97 (0.80-5.60) | 0.0055 | about 146 tok/s |

With two requests (a 23.7 ms step from 156.2 tok/s at about 1.85 tokens a step each): 4.17 ms and about 190 tok/s within 0.004, 4.52 ms and about 193 within 0.015.
Of the first row, 1.62 ms is zero-loss (about 132 tok/s). **The budget hardly binds:** everything but fewer experts fits in 0.0002. The research report's 0.004 of headroom and the
served build's 0.011 against llama.cpp count the floor (0.0033) and the KV cache, which the calculation's account here leaves out.

## The wave-sum guard (aiter #9613) (24 Dec, written)

Outcome: Every sum of ours pinned before its one-lane store, the same bits; today's compiler sinks only the last plain add, so nothing is wrong today, and now nothing can be

On gfx1201 with ROCm 7.1 the compiler moved the last DPP step and the `v_permlanex16` of a wave sum into the caller's `if (lane == 0)`, where the lanes they read are off; a block sum
came out three quarters of the truth. Ours have the same shape (`r4d_wave_sum`, then `if (lane == 0) gg_put`). `g4r_wave.h` adds `g4r_wave_sum`, the sum with an empty asm on its
result; the dense, expert and hc kernels call it, and `r4d_common.h` stays Radiance's. `tests/wave_sum_sink.sh` compiles the shapes with and without it and has a control it must catch.

With clang 20 the plain sum keeps every exchange outside the branch and sinks only the final add, which reads no other lane. Across the whole plugin (`isa_rules.py --rule sunk`) the
exact dense kernel has no exchange under a narrowed exec; `gg_gemv_kernel` (366 forms) and the lean and plain int8 kernels show them, all under branches that are uniform in fact
(a wave number in a vector register, a scalar test copied into `vcc`): suspects, not faults. The SDK build should show the same counts; a change is where to read the listing.
Radiance's own kernels use the same sum: an upstream issue, with this test, is the maintainer's call.

## SWMMAC at 1 to 8 token rows (24 Dec, bench written)

Outcome: Lost at 1-4 token rows, wins only at 8 (the run of 25 Dec, below). It can't give today's dense bits either: bf16 SWMMAC is another order; int8 SWMMAC is exact against an int8 form

The sparse matrix core takes a 2:4 sparse A of 16 rows; each token row is two half-rows (positions 0, 1 and 2, 3 of every four), so up to 8 token rows fill one tile against 16 weight
rows and 32 values (vLLM #45559, #67341). Today's dense rows sum each eight products in a `v_dot2_f32_bf16` chain and then apply the group's scale; the matrix core sums 32 in its own
order, so the bits differ (the products are exact, the sums round differently). With int8 activations every sum is an integer and the order is free: the same bits as a `v_dot4`
form with the same split and epilogue, which is what the bench checks, along with the instruction's layout.

`tests/swmmac_bench.cpp` (no plugin): part 1 a layout probe of every B element, part 2 bits and errors against a double sum (bf16 and int8), part 3 times at 1, 2, 4 and 8 rows. Its own kernels,
compiled in the cloud, take per 1,024 weight values: dot 194, 274, 477 instructions in the loop at 2, 4, 8 rows, SWMMAC about 230, 246, 202. So the matrix core loses at two rows, breaks
even at four and wins at eight: it is for depth 3 with two requests, the drafting task's ground. Its weakest step is turning codes into bf16 for B (16 conversions a lane); the int8 form
needs only two masks a word.

## The compiled instructions, read in the cloud (24 Dec, static)

Outcome: The ideas that needed only a listing are answered: loads and waits in the served kernels are already clean; the slow multiplies are in the forms `BITS` replaces; `gg_gemv_kernel`'s wave number was not uniform

`tools/devcc.sh plugins/g4r_kernels/g4r_kernels.hip`, then `isa_rules.py` (innermost loop of each kernel):

- **Exec-mask regions and full load waits:** the exact dense kernel and the lean int8 kernels have one `s_wait_loadcnt 0` a loop and few regions; they already clamp loads and use
  `readfirstlane`. `gg_gemv_kernel`, which serves the K-quants at two token rows, takes its wave number as `tid >> 5`: 7 regions in its loop at one weight row a wave, 13 to 25 at two.
  `G4R_GV_UNI` makes it uniform: no change at one row a wave, and at two (three or more token rows) q6_K's loop goes from 1,131 instructions and 25 regions to 270 and none.
- **Quarter-rate multiplies:** 24 a loop in the iq3_xxs, iq2_xxs, iq2_xs lean kernels without `BITS`, none with it (above, rejected).
- **Registers:** `G4R_GV_HOLD` takes 199-202 VGPRs for q5_K at two rows (75-89 now), 137-140 at one.

## Dense rows with the token values in registers (`G4R_GV_HOLD`) (24 Dec, written)

Outcome: The same bits and up to 15 % faster on the bench, nothing when served (the run of 25 Dec, below)

At two token rows a wave of the pair form reads 12.8 KB of LDS for a weight row of 1.8 KB, and each block stages the rows behind a barrier first. The hold kernel reads a lane's three
units' token values from memory once, sums each eight as `gg_stage16` does, and runs 2 or 4 rows: no LDS for the token rows, no barrier. `gg_unit_exact`'s arithmetic is split out as
`gg_unit_exact_x`, so both forms run the same code. hipfire's LDS-free gate and up was the same move (22.7 to 21.6 us, bit-identical, R9700). The risk is waves: at 200 VGPRs a SIMD
holds 7 where it held 16.

## The n-gram row cache, measured first (24 Dec, written)

Outcome: `G4R_NGRAM_LOG=2` and `tools/profile/ngram_cache_sim.py` written; no cache until a served log says what it would hit

A cold n-gram row costs a 4 KiB page for each of its two parts; a cache of the rows' own 90 bytes holds about 45 times as many in the same RAM (llama.cpp #34015, ExLlamaV3 #660).
Level 2 of the log adds each gather's rows and which of their reads were cold; the simulator replays them through an LRU of each size and prices what it answers at the run's own
cost of a cold read (an upper bound: reads overlap). Exact either way; the only question is the speed.

## The PC run plan (24 Dec, planned)

Outcome: Steps 1 to 4 run on 25 December (the run of 25 Dec, below); the expected result of each was written before it ran

One job on the card at a time (`tools/card.sh`), in a worktree, a new build directory. Expected results first; anything outside them is a bug to find before going on.

| Step | Run | Expected | Stop or change course if |
|---|---|---|---|
| 0, no card | `tools/check.sh`; `tests/wave_sum_sink.sh` (cloud compiler, or `DEVCC_CXX` and `--hip-path` set for the SDK image); `python3 -I tools/profile/ngram_cache_sim.py --self-test` | all pass | |
| 1, build | the full release build (`-DG4R_I8`) of this branch; `tests/chain_check.sh`, `tests/so_tests.sh`, `tests/claims_check.sh` | every checksum with every new switch off equal to the 2.13.0 build's: the guard and the `gg_unit_exact` split are the same bits | any checksum moves |
| 1b | `isa_rules.py` on the built `.so` in the SDK image | `gg_gemv_exact_kernel` and `gg_gemv_hold_kernel` 0 suspects; others about the cloud's counts (366, 78, 40) | a kernel that had none has some: read its listing |
| 2, SWMMAC | `hipcc -O3 --offload-arch=gfx1201 -ffp-contract=off tests/swmmac_bench.cpp`; run at 8192 2560 and 2560 8192 | part 1 passes; bf16 not identical, both errors near 1e-7 of the rms; int8 identical; sw/dot about 1.0-1.2 at 1-2 rows, 0.8-1.0 at 4, 0.4-0.7 at 8 | part 1 fails: the map is wrong (fix `sw_a_k`, `sw_b_k`); int8 not identical: a layout bug |
| 3, same bits | `SO=... BENCH=gemv_bench tests/form_bench.sh G4R_GV_HOLD q5_K q6_K q4_K iq4_xs` and the same for `G4R_GV_UNI` at 1-4 rows | same bits for both. HOLD: -20 to +10 % at two rows (registers decide); UNI: 0 at 1-2 rows, -10 to -40 % for q6_K at 3-4 | bits differ: a bug |
| 4, served | `tools/ab/ab.sh`, one switch an arm against off, one and two requests: HOLD (if step 3 gained), UNI, `W16=2`, `NGRAM_SCALES=1`; power logged | HOLD 0-0.4 ms, UNI 0 (two requests 0-0.5), W16=2 0 (0.67 with two), SCALES 0.1-0.3 (0.6-0.8 new text) | a gain beyond its part's gap: a bug |
| 5, n-gram | one untimed served run with `G4R_NGRAM_LOG=2`, the standard texts and one long new text; `ngram_cache_sim.py LOG` | 20-60 % of cold reads answered at 256 MiB (a guess) | under 0.2 ms saved at 1 GiB: no cache |
| 6, lossy | after the injection stages (`attempts/2026-12-24-injection.md`): `G4R_ROUTE_LOG` and `route_study.py`, then `G4R_TOPK=9`, `8`; `G4R_GDN_F16=1` served first, then KL | TOPK as the model (KL 0.0017 at 9, 0.0052 at 8, both guesses); GDN_F16 0.1 ms or a loss | a predicted r out by more than its range: the place's law is wrong |
| 7, stacked | the winners together against all off, then everything with the lossy set | the zero-loss ones the same bits and their times adding; the lossy set's KL near the sum of its parts | not the same bits with only zero-loss on |

Not on this branch, and open in the list: hyper-connections in one launch (3), the shared expert in the routed launch (5), the router in one launch (8), shared-input launches (9),
no-barrier expert decode (10). Number 3 starts with a trace of stock 2.13.0's hc kernels, which this session can't read.

## The run (25 Dec)

Outcome: No single kernel form gained anything served; four exact extras together saved 0.6 ms a step with one request and 0.9 with two, and the matrix core loses below 8 token rows

The switches of the plan above, on the Coder with the switches served then. Written up on 27 December from the logs: until then other pages called these forms untimed.

**On the bench,** all with the same bits:

| Form | Result |
|---|---|
| `G4R_GV_HOLD`, 1 and 2 token rows | 10240 x 2560: `iq4_xs` -4.9 and -15.3 %, `iq4_nl` -1.9 and -7.4 %. 2560 x 2560: `iq4_xs` -13.1 and -5.9 %, `iq4_nl` -8.6 and -6.5 % |
| `G4R_GV_TIGHT=2`, 3 and 4 rows | nothing on `q4_K` to `q6_K`, because the 8-bit form was taking those rows. `iq4_xs` 10240 x 2560 at 4 rows 50.2 to 46.6 us, `iq4_nl` 2560 x 640 at 3 rows 8.7 to 7.3 |
| `G4R_GV_W16`, 3 and 4 rows | `iq4_xs` 10240 x 2560 at 4 rows 50.2 to 40.2 us; `q4_K` 5 % faster at 3 rows, `q6_K` 4 % slower |
| SWMMAC, 8192 x 2560 | bf16: 16 % slower than the dot form at 2 rows, 6 % at 4, 37 % faster at 8 (56.3 to 35.4 us). int8: level at 1 to 4 rows, 8 % faster at 8 |

**Served,** three boots an arm, 1,000 tokens, ms a step. Noise is about 0.05 with one request and 0.15 with two:

| Arm | One request | Two requests |
|---|---|---|
| as served then | 16.16 | 20.15 |
| `G4R_GV_HOLD=2` | 16.10 | 20.18 |
| `G4R_GV_W16=2` | 16.17 | 19.99 |
| `HOLD=2`, `TIGHT=2`, `TIGHT_RPW=1`, `UNI=1` and `G4R_NGRAM_SCALES=1` together | **15.59** | **19.26** |

- `HOLD` won 15 % on a launch and nothing served: those types are a small part of the Coder's dense rows, and the larger types gained nothing.
- The bundle's gain can't be split from this run. With one request `TIGHT` and `UNI` change nothing (they act from three rows), so there it is the n-gram scales. They were later served alone and
  gave 2.5 to 4.6 % ([record](2026-12-27-fast-set.md)).
- Deeper drafts with the bundle, 500 tokens, one request: 137 tok/s at one draft, 158 at two, 164 at three. At 1,000 tokens 122, 139 and 137; with two requests 194, 176 and 170.
