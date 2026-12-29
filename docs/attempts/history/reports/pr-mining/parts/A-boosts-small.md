# PR mining, part A: llama-cpp-rdna-boosts and six small repos (24 Dec)

Read through git only: every PR head was fetched (`refs/pull/*/head`), state taken from the default branch and from `refs/pull/*/merge`
(which exists only while a PR is open). All figures below are **theirs**, measured on their machines, not ours.

**How state reads in boosts:** the maintainer folds contributor PRs into numbered releases (rN) by hand and then closes them, so
"closed" there usually means *landed by hand*, not rejected. I checked each lead's switch name in `origin/main:patches/`: all the
ones named below are in the release tree. Only #622-#624 are still open. "Merged" = the PR branch is in `main`.

---

## stew675/llama-cpp-rdna-boosts (281 PRs, all from 31 Aug to 24 Dec 2026, so all inside 12 months)

Scanned: all 281 by title, state and commit body (bodies are mostly empty; the substance is each PR's `wip/<name>/README.md`).
**Read in part (first 30-80 lines of the README, more where it mattered):** #57, 63, 64, 74, 83, 91, 100, 110, 114, 121, 140, 141,
148, 159, 162, 171, 182, 205, 253, 266, 317, 335, 344, 386, 443, 477, 486, 495, 499, 501, 516, 517, 530, 550, 554, 573, 586, 589,
590, 617, 622, 623 (42). Also `INVARIANTS.md` r612-r618 on `main` (commits after our read point `1693a14`, up to `2b30c4f4`).
Skipped by title: Windows/WDDM (about 40), RDNA2/RDNA3-only, `-sm tensor`/all-reduce, server slots and prompt cache, FP8/NVFP4,
QSA/KV-rotation, gemma4, vision.

### Ideas

| # | Idea | Source, state, date | Their gain, hardware | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| 1 | **Count launches at each verify width.** Many small fusions were gated to one token, so a 5-token verify launched 2,171 kernels against 1,485 for one; the card was idle 13.8 % of a verify pass in ~3 us gaps. Lifting the gates (norm to int8, gate/beta, residual add into the norm, GLU writing the next int8 input, GDN concat, batched state copies) removed 144 + 127 launches a pass | [#63](https://github.com/stew675/llama-cpp-rdna-boosts/pull/63), [#64](https://github.com/stew675/llama-cpp-rdna-boosts/pull/64), [#100](https://github.com/stew675/llama-cpp-rdna-boosts/pull/100) merged, 28 Sep-4 Oct | Several % decode with drafts, R9700, 27B dense | exact | **New as a question for us**: our 2nd token row costs 4.0 ms against a 1.6 ms floor (STATUS, Later 1). Nobody has counted our launches at 1, 2 and 4 rows | **High**: a trace, no build; it either explains the 2.4 ms or rules launches out |
| 2 | **WMMA iu8 matvec for 2-16 verify columns** (dense Q4_K/Q5_K/Q6_K/IQ4_XS/Q8_0): activations as A, weights as B, each weight decoded once for all columns, so cost is nearly flat in columns. Min term from the sum of the *quantized* activations (one extra WMMA against ones); using the float sum instead moved outputs ~1 % and cost 6 points of draft acceptance, and the op tests didn't catch it | [#317](https://github.com/stew675/llama-cpp-rdna-boosts/pull/317) closed, landed opt-in (`--wmma-verify`), 3-15 Nov | Cycle 47.9 to 43.5 ms at 8 tokens, code 121 to 131 tok/s; at 8 columns Q6_K 248320x5120 608 GB/s, Q5_K 559-583 GB/s (ceiling ~615). ATT trace: 92.7 % of cycles waiting on memory at 1 column, 10.8 % at 7. R9700 | near-exact (2e-7 relative; greedy moved at a near tie, so kept off by default) | We have dot4 int8 dense rows up to 4 rows (`G4R_GV_I8=4`, `docs/attempts/2026-12-24-kernel-experiment.md`), with the sum-of-codes min term already right (`gg_stage_i8`). Nothing for 5-16 rows | **Medium-high**: it is what makes depth 3+ drafting cheap (Later 1 and 2); for us it rounds, so it goes through the accuracy budget |
| 3 | **Quarter-rate integer multiplies.** `sumi * scale` compiled to `v_mul_lo_u32` (quarter rate on RDNA): 64 of 574 instructions in the Q4_K 4-column loop, 16-80 an iteration in Q2_K and the IQ2/IQ3/IQ4_XS dots. `__mul24` (`v_mul_i32_i24`) is exact for such small operands | [#57](https://github.com/stew675/llama-cpp-rdna-boosts/pull/57) merged, 27 Sep | Part of a +4-8 % 1-column and +10-60 % multi-column kernel gain; not split out. R9700 | exact | Our int8 dots apply scales in float, so probably none in the dot itself; index arithmetic (`2 * gi`, `m * A.K`, row offsets) is not checked. **Not tried** (no attempt found for mul24 or v_mul_lo) | **High** for the arithmetic-bound `iq2_xxs`/`iq2_xs`/`iq1_m` experts: one `llvm-objdump` grep for `v_mul_lo_u32` in their loops |
| 4 | **Exact int8 WMMA prompt experts that match a reference bit for bit.** Activations quantized once per token for gate/up (not once per token and slot: 10x fewer writes), a flat quantizer for the down input, grid/sign/`v_perm` decode in registers with no weight LDS, and the reference's own scale order `((float)iacc * ws) * yda`. 84-120 VGPRs, 0 spills | [#499](https://github.com/stew675/llama-cpp-rdna-boosts/pull/499) closed, landed default-on, 14 Dec | Flash-Next IQ3_S prefill +24.7 % at ub 512 (1314 to 1638 tok/s), +1-6 % at ub 2048, mean KLD 0.000000 vs MMQ; 2x R9700 | exact (vs llama.cpp MMQ) | Our prompt experts are bf16 WMMA (exact products, bf16 activations, `g4r_wmma.hip`); int8 prompt experts are STATUS Next 6 | **Medium**: a measured template for that step, incl. how to quantize once per token |
| 5 | **J=64 token tile for 512-expert prefill:** at ~40 tokens an expert a 32-token tile splits 89 % of experts in two, reading their weights 1.89x; warps 0-3 do gate and 4-7 up for the same rows | [#495](https://github.com/stew675/llama-cpp-rdna-boosts/pull/495) closed, landed, 13 Dec | Routed MoE 286.8 to 186.0 ms a 2048 chunk (f16 form, KLD 0.013); 2x R9700 | the tile: exact | Ours: BM = 16 x MT rows, MT 3 best (tested 2-4, `NEW-KERNELS.md` "4 tiles of rows") | Low: already tuned; confirms 48 rows covers ~40 |
| 6 | **Router top-k on sorted 64-bit keys:** order-preserving float bits above the inverted expert id, sorted per lane once (bitonic in registers), then each of the 10 rounds is one u64 max; ties go to the lower id as before | [#141](https://github.com/stew675/llama-cpp-rdna-boosts/pull/141) merged, 12 Oct | 512x4, k 10: 7.1 to 3.8 us a call (~0.15 ms a step at 48 layers); not visible end to end. 2x R9700 | exact | Router top-k is Radiance's (`router_sigmoid_gemm_topk_scatter`); not timed alone in our table (inside "GDN, router, attention" 2.4 ms) | Low-medium: time the router first |
| 7 | **Router GEMV folded into top-k** (last block runs the selection) | [#253](https://github.com/stew675/llama-cpp-rdna-boosts/pull/253) closed, landed, 30 Oct | +2 % at 128 experts; **-1 % on R9700 at 256 experts**, so stepped aside above 128 | exact | - | Low: their own R9700 says no at our expert counts |
| 8 | **Short-K dense rows in a 1-warp block:** at K = 256 an 8-warp block had only 16 lanes of one warp working | [#516](https://github.com/stew675/llama-cpp-rdna-boosts/pull/516) closed, landed (RDNA3), 13 Dec; also [#83](https://github.com/stew675/llama-cpp-rdna-boosts/pull/83)'s one-warp-per-row `mmvf_vb` | 20.7 to 3.9 us a launch (gfx1100); hc up 10240x320 23.6 to 14.1 us (R9700) | exact | Our dense q4_K/iq4_xs/iq4_nl rows reach 213 GB/s (1.3 ms gap, step table 22 Dec); short-K shapes (hc rank 320, 512) not looked at for idle lanes | Medium: check lanes busy at our smallest K |
| 9 | **No fma in a weighted sum the reference doesn't fuse.** HIP clang contracts `a*b+c` by default; `__fmul_rn`/`__fadd_rn` don't stop it, only `#pragma clang fp contract(off)`. The MoE weighted reduction moved KLD 0.003-0.011 against the unfused graph until fixed | [#335](https://github.com/stew675/llama-cpp-rdna-boosts/pull/335) closed, landed, 19 Nov; same note in [#114](https://github.com/stew675/llama-cpp-rdna-boosts/pull/114) | KLD 0.0082 to 0 (35B-A3B), 0.0115 to 0 (Flash-Next UD-IQ4_XS), +2.3 % decode from the fold order | exact | **Have:** `-ffp-contract=off` for the whole plugin (`CMakeLists.txt`, `NEW-KERNELS.md` line 56) | Covered |
| 10 | **Subnormal amax guard** `amax >= 127 * FLT_MIN` keeps the quantizer exact for normal blocks | [#550](https://github.com/stew675/llama-cpp-rdna-boosts/pull/550) closed, landed, 17 Dec | no NaN/inf at 0 < amax < 127 FLT_MIN | exact | **Have:** `am >= 0x1p-121f` in `gg_stage_i8` and `g4r_i8_body.inc` | Covered |
| 11 | **More rows per block at verify widths, per type, with a fallback:** 1 row for NVFP4/Q1_0, 2 for IQ2_XXS/IQ2_XS/IQ3_XXS/Q2_0/Q5_1, 4 for the rest; one row when the launch would have under 512 blocks (48-row matrices were 26 % slower at 4) or rows don't divide | [#57](https://github.com/stew675/llama-cpp-rdna-boosts/pull/57) merged, 27 Sep | +9-30 % served with drafts; kernel +12-110 % at 2-8 columns. R9700 | exact | **Tried:** row-per-wave rules lost on 18 Dec (`2026-12-17-chaining-and-rows.md`). The 512-block floor and per-type table weren't part of that test | Low-medium |
| 12 | **8 rows per block for short-K expert matrices** (fewer than 8 K-blocks a row) | [#140](https://github.com/stew675/llama-cpp-rdna-boosts/pull/140) merged, 11 Oct | q2_0 down at K 320: 43.0 to 29.8 us; +1 % served | near-exact (lane order differs; same greedy over 100K tokens) | Our q2_0 down has K 640 (10 blocks), outside their range | Low |
| 13 | **DPP instead of `ds_bpermute` for warp butterflies** | [#110](https://github.com/stew675/llama-cpp-rdna-boosts/pull/110) closed, landed, 6 Oct | hc mixer 4 tokens 45 to 33 us; +3-11 % served Flash-Next. 2x R9700 | exact | **Have:** `r4d_common.h` DPP sums, `g4r_wm_body.inc` | Covered |
| 14 | **Q6_K -32 offset by one `v_perm_b32` lookup and an OR** (`16*h - 32` has a zero low nibble) | [#159](https://github.com/stew675/llama-cpp-rdna-boosts/pull/159) closed, landed, 14 Oct; [#386](https://github.com/stew675/llama-cpp-rdna-boosts/pull/386) VDR-4 dense Q6_K | Q6_K loop 213 to 160 instructions at 4 columns, kernels -7 to -10 % (gfx1100) | exact | Ours keeps codes 0..63 and folds -32 into the offset term (`Gg<GG_Q6_K>::fs`): no subtraction to remove | Covered |
| 15 | **Hyper-connection mixer: one block per row for all verify tokens** (the 3.5 MB down weight read once, not once a token) and the up/collapse as closed-form expressions | [#344](https://github.com/stew675/llama-cpp-rdna-boosts/pull/344) closed, landed, 21 Nov; [#148](https://github.com/stew675/llama-cpp-rdna-boosts/pull/148) merged | 4 tokens: down 13.5 to 9.9 us, up+collapse 18.5 to 8.9 us; +3.5-8 % decode | exact (vs their chain) | Our `hc` is to be retired for stock's (STATUS, Later) | Low, unless stock's `hc` is ever beaten again |
| 16 | **Host experts at decode: remap one call late, no sync a routed op; read a cold expert in place from the pinned pool** | [#266](https://github.com/stew675/llama-cpp-rdna-boosts/pull/266) closed, landed, 1 Nov | Flash-Next IQ3_S on one R9700, `-ncmoe 47`: pinned +2.7 %, pool +33 % (29.2 to 38.8 tok/s) | exact | Placement is Radiance's (`expert_tiered`, prefetch of 2 likeliest); in-place GEMV reads noted in `NEW-KERNELS.md` (21.9-28.4 GB/s) | Medium for a Radiance issue, not a plugin |
| 17 | **Disk misses read in parallel waves at queue depth 12** | [#617](https://github.com/stew675/llama-cpp-rdna-boosts/pull/617) closed, landed r618, 23 Dec | not split out (Windows NVMe) | exact | Our n-gram gather already asks for all a step's pages with `MADV_WILLNEED` before reading (`g4r_ngram.h`); depth reached not measured | Low: check the drive's queue depth in `G4R_NGRAM_LOG` |
| 18 | **Cumulative draft-probability cut:** stop where the product of draft top probabilities falls below 0.3 | [#590](https://github.com/stew675/llama-cpp-rdna-boosts/pull/590) closed, landed, 22 Dec | +6.5 % at n_max 7, +35 % at 15 (Qwen3.6 DFlash); neutral at 7 on Qwen3.8 DFlash2. RX 9070 | exact (greedy) | Radiance multiplies the chain's confidences already (STATUS, Later 2) | Confirms the sweep; their 0.3 is a first value to try |
| 19 | **Arbiter between n-gram *speculation* and MTP** by expected accepted tokens | [#586](https://github.com/stew675/llama-cpp-rdna-boosts/pull/586) closed, landed, 20 Dec | n-gram hits stealing steps cost up to -21.9 %; the arbiter recovered it. R9700, Flash-Next IQ3_S | exact | We have no prompt-lookup drafter ("n-gram" here is not our embedding table) | Low |
| 20 | **Exact hi/lo bf16 split for a chunked GDN prefill** (two bf16 WMMAs give ~1e-6 against f32 instead of 1e-3) | [#554](https://github.com/stew675/llama-cpp-rdna-boosts/pull/554) merged, 18 Dec | -0.9 % pp4096; an accuracy tool. RX 9070 | near-exact | GDN is Radiance's | Low; a known trick if a bf16 WMMA ever needs f32 accuracy |
| 21 | **LDS union reuse needs its barrier in every template branch** (see mistral5 #6 below for the same bug) | - | - | - | - | Review rule |

### Accuracy data worth keeping (theirs)

- **A 1-ulp change in the expert scale order** (`fmaf(iacc, ws*yda, acc)` against `(iacc*ws)*yda`, op NMSE 4e-15) gave **mean KLD
  0.0297** on Flash-Next IQ3_S (512 experts, top 10), prefill logits, 4 x 512 tokens ([#499](https://github.com/stew675/llama-cpp-rdna-boosts/pull/499)). f16 experts: 0.013-0.030, 92-95 % same top token ([#495](https://github.com/stew675/llama-cpp-rdna-boosts/pull/495), #499).
  bf16 rounding of both operands in dense IQ3_S prefill: 0.032 on a 27B ([#530](https://github.com/stew675/llama-cpp-rdna-boosts/pull/530)). Their gate is KLD <= 0.005 and same top >= 98 %.
- **Per-32 int8 rescaling has a floor of its own:** `v_cvt_f32_i32` isn't dual-issued; in a Q8_0 prefill GEMM the exact per-32 form ran at
  142 TFLOPS against 211 for per-256 ([#501](https://github.com/stew675/llama-cpp-rdna-boosts/pull/501)). Our `0x4B400000` note in `NEW-KERNELS.md` is the way round it within 32 products.
- **The test that compares widths was wrong, not the kernels:** a reference decoded at another batch width crosses a kernel change
  (MMVQ to MMQ above 8 columns, MMVF to BF16 above 32), so 64 rollback cases "failed" on plain releases ([#589](https://github.com/stew675/llama-cpp-rdna-boosts/pull/589)).

---

## GGZ14/saber-engine (17 PRs: 14 merged, #16 #18 #19 #20 open)

Scanned all 17; read the diffs of #16, #18, #19 (unchanged since we read them on 21 Dec: still open, `main` still `a95de6d`) and #20.
Merged #3-#15 are console, launcher and release changes (titles and stats only).

- **#20 (open, 15 Dec):** pins the HIP submission threads to one physical core and its SMT sibling, per CCD, from sysfs topology;
  stands down on one-L3 machines. No figures. *Ours:* not tried; with 4 host cores and serial drafting, a pinned submit thread could
  matter. **Fit low-medium** (a `taskset` test, no build).

## Chromadera/nib (15 PRs: 7 merged, #15 #23 #26 #29 #30 open, #9 #21 #24 closed)

Scanned all 15; read #9, #16, #20, #22, #29, #30 (commit messages and the gfx1201 notes in #9). nib is RDNA3-first.

- **sched_barrier in a WMMA fragment loop costs 5-7 % of matrix rate** (#20 merged, 30 Nov-2 Dec, gfx1100; their probe). *Ours:* one
  `sched_barrier(0)` in `g4r_wm_body.inc`, kept because hoisting spills the wide types. A `sched_group_barrier` that allows only the
  fragment reads to move is **not tried**. Fit medium (prompts only).
- **Dropping LDS staging of the down input in IQ MoE decode**: +18 % decode, 1 to several blocks a CU (#30 open, 14 Dec, RX 7900 XT,
  bit-identical). *Ours:* the lean downs already hold activations in registers (`g4r_i8_lean.inc`). Covered.
- **2x4 instead of 4x2 warp grid** in the IQ MoE prefill tiles: +3-4 % prefill at ub 512 (#29 open, 1 Dec, RX 7900 XT, exact). *Ours:*
  wave w owns 32 weight rows x the whole token tile; a different split is untested. Fit low.
- **Grid barriers deadlock when the occupancy query is at the hardware ceiling** (#16, #22 merged): keep a block a CU of headroom
  before an in-kernel grid barrier. *Ours:* no grid barriers (checked). Covered.
- **gfx1201 rejected list** (#9 closed, 26 Nov): MoE prefill tiles of 128 rows lose when experts average ~160 rows, 40 KB LDS drops to
  one block a CU, deeper NVFP4 prefetch +18 VGPRs lost. Prompt-side, NVFP4; low.

## jayleaton/qwen4-35b-a3b-tensorfold (24 PRs: 18 merged incl. squash, #1 and #14 open, #2 #6 #19 #22 #23 #25 closed)

Scanned all 24 by title and stat; read #1's patch list and the headers of its patches 0006, 0008, 0011, 0015, 0030, and #14.
`main` is still `d2c71fa`, which we read.

- **Route on bf16-rounded expert logits, as the original checkpoint does** (#1 open, patch 0008, 6 Dec): ranking on f32 logits picked
  other experts near ties on a third of image rows a layer, and the reply's first token flipped; with bf16 rounding it matched HF
  greedy to the end. *Ours:* the router's logits buffer is bf16 (`rad_block_moe_q.h`, `Wire::logits`), so probably already so;
  **check** that the fused router op ranks the rounded value, not an f32 it keeps in registers. Fit medium (accuracy, exact).
- 0006/0011: n-gram rows read past the page cache through a block cache, and the table kept resident unless RAM is needed (no
  figures in the headers). *Ours:* `G4R_NGRAM_SCALES` does the RAM side. Low.
- 0030: dependent launches (CUDA PDL), +1-2 %; sm_90 only. Not for us.
- #14: a control-vector projection (refusal ablation). Not relevant.

## jayleaton/mistral5-nano-r9700-tensorfold (6 PRs: #1-#4 merged, #5 #6 open)

Scanned all 6; read #6's two patches.

- **Two LDS races in int8 WMMA kernels** (#6 open, 23 Dec, R9700): (a) the 9-16-row variants write their result into an LDS union whose
  other member holds partial sums other waves are still reading; the barrier between was compiled out by `if constexpr (!IS_M16)`.
  20,000 launches of 12 rows: 45, 11 and 239 launches with wrong values before, 0 after. (b) a chunk's scales overwritten while other
  waves still read them; fixed by double-buffering. The symptom was greedy text changing from run to run. *Ours:* not audited for this
  pattern. **Apply as a review rule** for every LDS buffer reused inside one kernel, especially under template conditions; their test
  (many launches, count differing outputs) is cheap. Fit high as a check, no speed.
- #5: Pixtral RoPE frequencies. Not relevant.

## Morrowmake/fitq (41 PRs: 4 merged or squashed, 11 open, rest closed)

Scanned all 41 by title and body; nothing read in depth. fitq is a quantizer (encoders, calibration, distillation, memory bounds);
weights here are served as published, so none of it applies to serving. #25 (open-closed, 11 Dec) simulates int8 activations per
tensor-parallel shard for KL scoring; #22 adds a ROCm build of the encoders. No serving kernels.

## posidon16/redgum-inference (1 PR)

#1 merged (23 Dec): chat defaults for users upgrading from v0.3.0. Docs only.

---

## Lessons this contradicts or updates

- **LESSONS.md, Accuracy: "A harmless change moves the text too: KL about 0.003".** Boosts measured 0.0297 for a 1-ulp reordering on
  Flash-Next IQ3_S with 512 experts ([#499](https://github.com/stew675/llama-cpp-rdna-boosts/pull/499)), and 0.012-0.013 is already in our 24 Dec notes. Our 0.003 was measured on the Coder
  (256 experts). **Refine:** the floor depends on the pack, likely on its expert count; measure it again on IQ3_S before judging a
  shortcut there. Their figure is 4 chunks of prefill logits, so its spread is wide.
- **NEW-KERNELS.md: "Int8 activations and a big router amplify tiny reorderings."** Confirmed and sharpened by #499 (above): the size
  of the error barely matters (NMSE 4e-15 and 9e-5 gave similar KLD).
- **NEW-KERNELS.md: "K-quant decode rows are limited by arithmetic, not memory" and the 96-98 % cold matvec row.** #317's ATT trace
  splits it by width: 92.7 % of cycles waiting on memory at 1 column, 10.8 % at 7. One column is a memory problem, wide verify an
  arithmetic one. Consistent; worth adding the figures.
- **LESSONS.md, Kernels: "A launch costs 5-6 us before it moves a byte."** Their gfx1201 numbers under llama.cpp graphs: 2.6-3.2 us a
  dependent dispatch ([#91](https://github.com/stew675/llama-cpp-rdna-boosts/pull/91)), ~1-3 us kernel plus under 5 us gap (#63). Not a contradiction (different launch path), but our figure is
  not a card constant.
- **NEW-KERNELS.md: "IQ2/IQ3 signs by arithmetic ... Lost on our `iq2_s`".** Boosts gained with `apply_ksigns` for IQ2_S/IQ3_S
  (mmvq 19.6 to 17.7 us, [#83](https://github.com/stew675/llama-cpp-rdna-boosts/pull/83)) and uses `(grid ^ (lsb * 0xFF)) + lsb` for exact signed bytes ([#530](https://github.com/stew675/llama-cpp-rdna-boosts/pull/530)). Same lesson as ours (a trick is a guess per
  kernel); no change needed.
- **mined.toml, boosts `next`:** "INVARIANTS.md entries after r611" are read (r612-r618: MoE cache, `-sm tensor`, RDNA3 KV; nothing for
  one card). The read point can move to `2b30c4f4`. Add to `took` once acted on: launch counts at verify widths (#63/#64), the WMMA
  verify form (#317), the v_mul_lo audit (#57).
- **mined.toml, saber `next`:** #16, #18, #19 still open and unchanged; #20 is new. **nib `next`** ("docs/rx9070xt notes only") still
  holds. **qtf**: patch 0008's bf16 router rounding is a new lead.

## Not read

- Boosts: about 240 PRs only by title (Windows, RDNA2/3, multi-GPU, server, FP8/NVFP4, QSA, KV rotation, gemma4, vision); of the 42
  read, most only their first 30-80 README lines; no patch diffs were read line by line. No review comments or PR descriptions on
  GitHub (not reachable; no web search was run).
- qwen4 tensorfold #1: 33 patches, only five headers read. fitq: titles and bodies only. nib #29/#30 study folders not opened.
