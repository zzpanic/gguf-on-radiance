# D. Strata (Niko1221/Strata): pull requests and three unread files

Read on 24 December 2026, read only. Clone of commits only, plus a shallow copy of the default branch's `engine/` and `docs/` at `b931c30`
(23 Dec, engine 0.1.93). Every figure below is **theirs**, on their model, card and settings (often Qwen4-35B-A3B or NemoChonk, not Flash-Next):
a reason to test, not a result.

## What was scanned

- **5,565 pull request heads** (numbers 3 to 11,330, 26 Sep to 24 Dec 2026, so all within 12 months). By state: 492 merged (head on `main` or a
  `(#N)` squash), 390 open, 4,683 closed unmerged. **Most "closed" ones were merged by hand**: the maintainer integrates them in `integration:`
  or `[Engine] ... (PR #N)` commits, so "closed" here mostly does not mean "dropped". Where it matters, I checked whether the switch exists at the tip.
- **All 5,565 titles** filtered by topic (AMD/HIP/gfx12/R9700, IQ kernels, expert decode, MTP/drafting, PCIe/residency, KV, numerics):
  about 700 titles looked at.
- **Commit messages read in full: about 45 PRs** (7353, 9510, 7343, 3230, 2997, 262, 10584, 9492, 10787, 10818, 241, 3752, 7273, 8517, 10239,
  11157, 2492, 10269, 2058, 4856, 2529, 10192, 1038, 10506, 3553, 10861, 11025, 11156, 9519, 10512, 7247, 8067, 2226, and about 15 R9700 commits
  on PR branches, among them `9b1094550`, `10a25c305`, `497a16f1d`, `c06f44cad`, `5ab641481`, `f1dbf6055`, `8f14e42ef`).
- **Diffs read: 7353 (whole), 3230 (`native_mmvq.cu`), 10818 (router), 4856 (its DETAILS.md table).** The rest only by message.
- **The three files left unread at 112694e, read at the tip:** `kqp_amd.hpp` (whole), `moe_fused_iq.cu` (every comment line that names
  gfx12/R9700/WMMA/occupancy/exactness, and the header), `SETTINGS.md` (header and the AMD rows). Also read for context: `arch_defaults.cpp`
  (the gfx12 default table), `gfx12_extra.hpp`, `s26_tsum.cuh`, `grid_pad.hpp`, `r9700_suffix_sam.hpp`, and the R9700 kernel comments in
  `iq_kernels.cu` and `fused_gr.cu`.
- No web searches. None of the PRs I read looked promising enough to need one: their messages already carry the figures.

## What the three files say

- **`kqp_amd.hpp`:** one switch per card (`STRATA_KQP_R9700`, exact or fast). It turns on only on a discrete gfx1201 with 28 GiB or more and 64 CUs
  or 32 WGPs. Its sub-switches name the R9700 decode forms: cached activation half-sums for Q2_K, `LNT=8` (8 tokens per LDS chunk) dual-row
  16-lane sub-warp gate/up, a `HALO_SUB512` down, 0-ULP int8 WMMA for the dense, shared and hc rows at T 4-128, and int8 WMMA for grouped MoE.
  The MoE WMMA is **opt-in and needs 4 or more rows on an expert**: "LNT=8 + R97_SUB8 beats first-gen WMMA on R9700". In decode, dot4 sub-warp
  kernels beat matrix cores below about 4 rows an expert.
- **`moe_fused_iq.cu` (prompt experts):** the int32 result becomes a float with one add, by starting the accumulator at `0x4B400000`. Exact because
  |sum| < 2^22. This is the same trick as the boosts candidate in NEW-KERNELS §7, so it has a second source, and Strata uses it in production.
  Also:
  - The gfx12 int8 WMMA fragment layout differs from gfx11 (8 int8 a lane, no copy).
  - **The barrier writes the LDS wait out**, because of llvm-project#220357: in WGP mode the compiler may drop the wait before `s_barrier`.
  - **Persistent grids are sized by hand, because HIP's occupancy query counts 64 KB of LDS per multiprocessor on gfx12.** For IQ2_S and IQ2_XS
    gate/up they launch 3 blocks a WGP, 4 for the rest. On an R9700, one IQ2_S/IQ4_NL layer at 4K went from 8.80 to 8.18 ms (theirs).
  - Signed codebook values are kept as F16 in LDS, and int8 turns into F16 with a mantissa trick (flip the sign bit, permute the byte into the
    mantissa of 1024, subtract 1152).
- **`SETTINGS.md`:** 1,115 switch names in a generated table, with no descriptions (those are in DETAILS.md and the source). Nothing to take.
- **gfx12 default table (`arch_defaults.cpp`):** four decode switches were measured one at a time on an R9700 (Flash-Next IQ3_S, 8K): `ATTN_LANECELL`
  plus `ATTN_MERGE_V2` +1.9 %, `TSUM` +1.9 %, `EXPDEC` +0.6 %, `GDN_SPLIT` 0.0 %. The four together gave +3.5 % with the same answer md5.
  `HEAD_MIX_MULTI` (the final hc mixer for all verify tokens in one launch) gave +0.6 to +0.8 % on two of three prompt kinds.

## Ideas

| # | Idea | Source, state, date | Their gain, hardware | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| 1 | **Several wave sums at once (`TSUM`):** P values a lane become P sums in P-1+(5-log2 P) moves instead of 5P. At each xor stage a lane keeps half its values and adds its partner's copy of that half. Each pair is added in the butterfly's own order, so the bits stay the same | `s26_tsum.cuh`; on by default on gfx12 at the tip; PR 2997 (closed, 18 Oct) brought it to gfx12 | +1.9 % decode on an R9700, Flash-Next IQ3_S, engine 0.1.51, measured alone. Their HIP sums were `ds_bpermute` shuffles then; DPP came in Nov (PR 7353) | exact | **New.** Our `r4d_wave_sum` runs once per (row, token): a 2-row × 2-token tail is 20 DPP adds against 6 moves plus selects | **medium:** cuts the tail of every dense and expert kernel at 2-4 token rows. Part of their 1.9 % was bpermute, which we no longer use |
| 2 | **Pick the draft window by measured cost:** keep each window size's time and its committed tokens, and choose the size with the most expected tokens a ms (`STRATA_MTP_ADAPTIVE`). Same idea as `R9700LinearDinkelbach`: a cost-per-row curve against the drafts' confidences | PR 2529 closed unmerged, 15 Oct; Dinkelbach in `f69cf77d2` (23 Dec, PR branch) and the r9700-q4 commits of 13-14 Dec | +5 % on a steady stream, level on a shifting one (GTX 1080 Ti, IQ3_S, `--spec 4`, pinned text, ABBA). Dinkelbach: code 514 to 533 tok/s (+3.6 %, another model) | exact (only the window length changes) | **New as a rule.** STATUS Later #2 sweeps fixed `draft-depth-stop` values | **high:** our rows cost ~4 ms each and the step 15.6, so the right depth follows cost, not confidence alone. Strata's own warning: free-running text moved acceptance 31-81 %, so pin the text |
| 3 | **A depth-scheduled cumulative-probability cut (`STRATA_SPEC_PCUM`):** end the window where the product of the drafts' top-1 probabilities falls below a threshold that rises with context (0 below 16K, 0.22-0.3 by 48K), because a verify token costs more deep in the context | PR 4856 closed unmerged, 30 Oct (idea from Keoian/dual-p100) | Greedy: noise. Sampled: +1.5 %, drafts accepted 74 to 84 % (2x RX 5700 XT, Flash-Next Q2_0) | exact | Radiance multiplies the chain's confidences already; the **context-dependent threshold is new** | **medium:** a cheap extra arm for the STATUS sweep at 32K+ |
| 4 | **Split each layer's missing experts between CPU and PCIe by measured costs (`STRATA_PCIE_BALANCE`):** a least-squares fit, with forgetting, of CPU time (a + c·n_cpu + d·n_pcie) and GPU time (g0 + g·n_pcie); each layer takes the split that minimises the longer side | PR 1038 closed; merged as PR 1548, 8 Oct | One AVX2 worker: 16.8-17.2 to 12.8-13.0 ms a round (CPU 42-60 µs an expert, GPU 28 µs a PCIe expert; RTX 5090 + 9950X3D). 16 workers: nothing | CPU experts change bits (their KL 0.0013) | Our lead "the CPU computes missing experts" (attempts, 24 Dec) is **untested** | **medium:** it is the right shape for that lead, but see idea 17: on an R9700 with a fast link the CPU pool lost |
| 5 | **Router matvec, top-k and residency plan in one launch** (`router_gemv_and_plan_256x8`, opened to HIP wave32 for 1-8 token rows) | PR 10818 open, 22 Dec; `5ab641481` (8 Dec) | -0.19 ms a verify window (card not stated) | exact | Radiance's stock router; our "dense matrices that share an input" lead is near it | **medium:** 48 layers × a launch or two; with chaining a saved launch is worth ~0.04 ms here (NEW-KERNELS §6), so about 0.2 ms |
| 6 | **24-bit integer multiplies for the IQ scale products** (`__mul24`: `v_mul_i32_i24`, full rate, against quarter-rate `v_mul_lo_u32`; \|sumi\| < 2^23 makes it exact), and sign spreading by `__umul24(s4, 0x00204081)` + `v_perm_b32` (avoids the compiler's quarter-rate multiply for `(t<<8)-t`) | PR 7353 closed (27 Nov), then PR 9510 closed (12 Dec, behind an off-by-default CMake option, "compile-checked, no GPU run") | none measured | exact | Signs: **covered** by `G4R_I8_BITS` (`gg_signp`). Our scales go to float per unit, but `gg_signw`'s `b1 * 0xFF` and `(sg & 0xF) * 0x00810204u` may compile to `v_mul_lo_u32` | **medium-low:** look at the expert kernels' ISA for `v_mul_lo_u32`, and replace any whose operands fit 24 bits. Table-type expert decode waits for arithmetic |
| 7 | **Size persistent prompt grids by hand:** gfx12's occupancy query counts 64 KB of LDS per multiprocessor (37,120 B came out as 1 block). Run as many blocks as are resident at once, so there is no lopsided second wave | `moe_fused_iq.cu` comment at the tip | R9700, one IQ2_S/IQ4_NL layer, 4K: 8.80 to 8.18 ms at 3 blocks/WGP against 4; 16K -3 %; IQ3_S 2-3 % slower at 3 | exact | Not looked at here. NEW-KERNELS §7 notes only that `multiProcessorCount` counts WGPs | **low-medium:** prompts only, and only if one of our prompt kernels sizes its grid from the occupancy API |
| 8 | **Precompute per-column activation-side values once** for all rows of a multi-column matvec (`B6`: the K-quant min term's `dp4a(0x01010101, u)`, Q6_K codes unpacked once) | PR 3230 closed, 19 Oct (`STRATA_B6_MMVQ_ROWS`, per-shape table on gfx12 at the tip) | none stated | exact | **Covered:** `gg_stage_i8` stores `sc*s` with the staged activations; the bf16 forms don't need it | - |
| 9 | **Copy activations and codebooks into LDS 16 bytes at a time** in the IQ gate/up | PR 10584 open, 24 Dec | -12 % a call (RX 6700, gfx1031); served decode: no change | exact | Our staging is mostly `r4d_u32x4`; not checked kernel by kernel | low |
| 10 | **An extra token row cost ~60 % of a whole expert** until the group's q8_1 rows were staged in LDS (two 16-byte loads a call) and the IQ3 codebooks staged too | PR 2058 closed, 12 Oct (EXPDEC, on by default on gfx12) | gate/up kernel -11/-23 % at T 1-4 (RTX 2080 Ti), decode +1.1 %; +0.6 % on an R9700 | exact | **Covered** (activations and tables staged) | Data point for STATUS Later #1 (the second row's cost) |
| 11 | **Fixed-size grids for the n_ff 512 experts:** low-VGPR (48-76 against 161-181), one weight read for up to 16 or 32 tokens, `__launch_bounds__(256,4)`, 4 CTAs a CU, codebook and nibble masks in LDS, a fused atomic weighted combine into the output | `iq_kernels.cu` at the tip (`native_down_iq3s_r97_kernel`, `native_gu_iq3_r97_kernel`, `native_down_iq_r97_kernel`) | The comment gives 15.1 against 13.4 µs a layer where the new down lost (n_ff 512); no other figure | exact, except the atomic combine (adding order depends on timing) | Partly ours (tables in LDS, one decode for all rows); the VGPR-cap-to-4-CTAs angle is not measured here | low: their shape is Qwen4 (2048/512), not ours (2560/1280) |
| 12 | **Q3_K scale decode with no branch:** low nibble from byte `is & 7`, high bits from byte `8 + (is & 3)`, checked over all 16 × 65,536 inputs | PR 10239 closed, 18 Dec | none (it removed divergent branches on RDNA2) | exact | Ours (`Gg<GG_Q3_K>::sc`) uses `r[k >> 2]` with a run-time `k`: check the ISA for selects or `movrel` | low-medium: dense q3_K is 476 MiB a step on the Q2_0 pack, with no pair form |
| 13 | **Pageable `hipMemcpyAsync` is synchronous on HIP:** the host waited for the whole queued layer before launching its experts; a pinned, event-guarded ring fixed it | `f1dbf6055` (19 Dec, ncx branch) | NemoChonk on an R9700: decode 47.5 to 63.2 tok/s (with other changes in the same commit) | exact | Not ours to change directly; it applies to anything that copies n-gram rows or experts from pageable memory | **medium as a check:** STATUS Later #3 (the n-gram wait, 2.3 ms a step): see whether Radiance's row reads use pageable async copies |
| 14 | **`hipGraphLaunch` blocks until the AQL ring holds the whole graph;** a graph that waits on host doorbells served by the launching thread deadlocks once its packets pass `ROC_AQL_QUEUE_SIZE` (16,384 on Linux) | PR 8067 closed, 4 Dec | correctness | - | Radiance's replay, not ours | low: a gotcha for any deep draft or many-request graph |
| 15 | **Guard the int8 quantiser's inverse scale with `isfinite`** (a subnormal amax gives UB or NaN) | glimmer HIP commits, Dec | correctness | exact for normal inputs | Already an **Apply** in NEW-KERNELS §7 (boosts r549); a second source | apply (already listed) |
| 16 | **A drafter from a suffix index on the card:** 6 n-gram orders, a hash-chain recency ring, the longest match up to 64 tokens, 3 continuation branches, under 20 µs an update | `r9700_suffix_sam.hpp` at the tip (r9700-q4, opt-in) | none for this file alone | exact (it only proposes drafts) | New here; Radiance's own lookup drafting not checked | low-medium: helps copied text; our MTP head already gets 0.6+ |

**Negative results worth keeping (theirs):**

17. **On an R9700 with a fast link, the CPU expert pool lost:** NemoChonk decode 51.4 tok/s without it, 35.6 with 10 threads. Strata now keeps the pool
    off when its pinned host-to-card probe reads 20 GB/s or more (`9b1094550`, 18 Dec). Our link is PCIe 3.0, about half that, and we have 4
    host cores, so their rule would leave the pool on here. Time it before believing either way.
18. **Launching experts right after the router, from a residency table on the card, cost a lot:** decode 76.0 to 27.5 tok/s on an R9700 (`8f14e42ef`,
    19 Dec; off by default on HIP since then). It joins NEW-KERNELS §7's "Guessing ahead mostly lost".
19. **The one-kernel persistent hc read (`STRATA_HC_PERSIST`) was neutral to 1 % slower on an R9700**, against -4 to -7 % a window on gfx1030.
    It can't time itself on gfx12 (no `s_memrealtime`). This agrees with our HC2 loss.
20. **The grid pad for the gfx12 "fill stall"** (ROCm #6689; at 125-128 blocks of 512 threads a launch took 16.4 µs, at 124 or 129 it took 2.2 µs)
    gained 41 to 31 µs on one matvec **unchained, under hipGraph**. Ours was tested chained on 19 Dec: no gain. Both agree that chaining hides it.
21. **Adjacent draft tokens share 4.3-4.7 of their 8 experts** (Inkling on Metal, PR 7247). Its expert phase was 69 % of the verify cost at 28 % memory
    efficiency, and removing all of its arithmetic left the cost unchanged. That was instruction issue on Apple hardware, so it may not transfer.
22. **FMA contraction changed integer rounding in Q5_0 KV quantisation on an R9700** (ROCm 10.2): `x*id + 16.5` fused gave 1.9999 for 2.0
    (`10a25c305`). Our build already compiles with `-ffp-contract=off`.

## Lessons this contradicts or updates

- **attempts 2026-12-24, "Strata on this card", lead "the CPU computes most of the missing experts":** refined by ideas 4 and 17. Strata's own
  R9700 result with 10 threads was a loss (35.6 against 51.4 tok/s). Their current rule is a per-layer split from measured costs, switched off
  where the link reaches 20 GB/s. The lead should be tested as idea 4's balance, not as "most of the missing experts".
- **`mined.toml` "took: draft depth `--spec 4 --spec-min-p 0.5`":** still Strata's default, but they have since written three cost-aware rules,
  all opt-in: `MTP_ADAPTIVE` +5 %, Dinkelbach +3.6 % (another model) and `SPEC_PCUM` +1.5 % sampled. Add them to STATUS Later #2 as arms.
- **NEW-KERNELS §7, "HIP's `multiProcessorCount` counts WGPs":** add that the occupancy query also counts 64 KB of LDS per multiprocessor on gfx12,
  so it under-reports blocks for kernels with more than 32 KB of LDS (idea 7).
- **NEW-KERNELS §7, "An ordinary `__syncthreads()` waits for every load":** confirmed and given a cause. `__syncthreads()` on gfx12 is
  `s_wait_loadcnt_dscnt 0; s_barrier; global_inv scope:SCOPE_SE`, and llvm-project#220357 can drop the LDS wait in WGP mode. Our `lds_barrier()`
  already writes `s_wait_dscnt 0`; add the issue number to its comment.
- **LESSONS "A trick that won in another kernel of the same card is a guess here" (signs by arithmetic):** Strata's wave32 sign form (PR 7353 then
  9510) was never measured on a GPU and ships off. That is neither for nor against our `iq2_s` loss.
- **NEW-KERNELS §7, "WMMA tiles the token axis at 16":** sharpened by `kqp_amd.hpp`. On the R9700, Strata's int8 WMMA for grouped MoE decode is
  opt-in, needs 4 or more rows on an expert, and loses to its dot4 LNT=8 sub-warp kernel. This agrees with keeping dot4 for decode.

## Not read

- The diffs of 8893 and 8894 (9,852 and 4,738 lines of RDNA wave32 MoE and verify kernels, closed 9 Dec) and of 8889 (`rdna_mmvq.cu`, RDNA3
  dense matvecs); only their titles and the tip's `rdna_mmvq.cu` comments.
- 10787 and 11157 (open, no message body): only their titles.
- `AMD_HIP.md` (90 KB; read at 112694e last time; no change since).
- `qsa_*`, `dflash2.cu`, the DFlash2/DMTP/DSpark drafters (their own trained drafters, not usable with our MTP head), the `inkling2`, `glimmer`,
  `nemochonk` and `q4lite` engines beyond the commits named above, the Metal, SYCL and Vulkan paths, and the setup, TUI, GUI and serving PRs.
- The bench-result folders, among them the R9700 community reports of 3 Oct, 8 Oct and 6 Dec: only titles here; the 6 Dec report is already in
  NEW-KERNELS §7.
- No web search was made.
