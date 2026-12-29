# 28 December 2026: speedups in outside repositories' code

The maintainer's ask: a look at outside repositories for speedups we could use. The earlier passes (the 25, 27 and 28 December reviews in the shared folder's
`audits/`, [the reference mining](2026-12-28-reference-mining.md)) read pull-request titles, diffs and papers; this one read the **current code** of the
hot paths, in the cloud, with no card, no build and no model file. **Every figure here is the other project's, on its own model and machine, unless it
says "ours".** A figure is a reason to test, not a result. Our times are the Coder's B fastest trace of 26 December (13.6 ms a step, one request, two
token rows) and the step table of [kernel time left](2026-12-28-kernel-time-left.md).

## What was read, and how far

Outcome: 18 repositories at their newest commit, read by four readers in parallel, each against our plugin's source, SHORTCUTS.md and attempts/; Codeberg and Hugging Face were refused, so upstream Radiance was read through RadianceTP4-Lab's copy of 2.13

| Repository | Commit | What was read |
|---|---|---|
| llama.cpp (ggml-org) | `df263f8` | `ggml-cuda`: `mmvq.cu` (the MoE vector kernel), `mmvq-config-rdna4.cuh`, `mmq-few.cu`, `fusion.cu`, `topk-moe.cu`, `gated_delta_net.cu` |
| llama-cpp-rdna-boosts | `7ee9553` | its patch blocks (MoE, GDN, small kernels, fusion), `archive/work/rdna4-grid-stall-pad/`, ENVIRONMENT.md, INVARIANTS.md |
| ik_llama.cpp | `4502d8e` | fused up and gate, `delta-net.cu`, the iq dots, `mmq_id` |
| llama.cpp-rdna4-gfx1201 (tlee933) | `a6e76c6` | build scripts and benches only: no kernel changes |
| Strata | `464a7bd` | `iq_kernels.cu` (expert kernels, R9700 forms), `native_gdn.cu`, `megakernel_gdn.cu`, `verify_kernels.cu`, AMD_HIP.md |
| hipfire | `c1061ff` | the MoE "ninepath" kernels, `expert_residency.rs`, `mtp_spec.rs`, `docs/REDLINE.md` and its perf checkpoints |
| ExLlamaV3 | `a7c9ade` | `exl3_moe_coop*` (the two-launch MoE), `gdn.cu`, `doc/env_vars.md` |
| RadianceTP4-Lab (stock 2.13 with carried fixes) | `f49bf1f` | the GDN update, `r4d_ds41_ggml.hip`, `r4d_rows.cpp`, `rad_block_hc.h`, `rad_block_moe_q.h`, `core/config.cpp`, `aql.cpp` |
| RadianceQwen4 | `7ccd5c4` | README, `r4d_ar_entry.hip`, `r4d_hc_bf16.hip`, the GDN update with `RADIANCE_GDN_VS` |
| RadianceDARTree | `f10c218` | `core/sched/draft_depth.h`, `draft.h`, `r4d_moe_iqr.hip` |
| radiance-gguf-pack | `ef9237c` | its vendored kernels and README |
| RadianceMemory, Code000's Radiance | `4189546`, `ceff2ae` | KV residency; sampler changes only |
| project-maya | `db0d0a2` | `src/ik2/ik2_rdna_iq.inc`, `ik2_rdna_pf.inc` |
| flash-linear-attention | `5f3f99b` | `ops/gated_delta_rule/fused_recurrent.py` |
| vLLM, SGLang (sparse) | `7e8f855`, `c986253` | `csrc/gdn`, `csrc/rocm/moe_w4a8_decode_rdna3.cu`, `moe_align_sum_kernels.cu`; SGLang's fla and `moe_vec` |
| KTransformers | `ae67a6b` | `kt-kernel/python/experts_base.py`, `operators/moe-tp.hpp`, its docs |

- **Not reachable:** Codeberg (upstream Radiance, libr4d, radiance-ktq) and Hugging Face, refused by this session's network. Stock Radiance is
  RadianceTP4-Lab's 2.13.0 copy, so a setting named below may be TP4-Lab's own.
- **Checked against ours:** `plugins/g4r_kernels/` on branch `claude/project-thread-zn1p6f` (`9ac3831`), [SHORTCUTS.md](../SHORTCUTS.md), and
  `docs/attempts/` by search.
- vLLM's GGUF kernels have moved out to a separate plugin and weren't read; its decode GDN is now `csrc/gdn`.

## The new speedups, ranked

Outcome: Nothing big: the outside code holds about 0.3-0.7 ms a step of new exact work on all five packs in small pieces, an exact prompt change worth up to about 6 % of the prompt expert kernels, and two no-build checks that could explain the routed experts' missing millisecond, both with evidence against them already on file

Ranked by what each could give back against what it costs to find out. *Exact* = the same bits. "Step" is the Coder's 13.6 ms.

| # | Speedup | Where it was found | Class | Most, and how it was estimated | What it takes |
|---|---|---|---|---|---|
| 1 | **The experts' weighted sum done inside a neighbouring launch, not on its own.** Three forms: the last block of each column range to finish the down sums the slots in a fixed order, found by a counter (boosts' `mmvq-moe.cu` in patch block 0006, ExLlamaV3 `exl3_moe_coop_kernel.cuh` lines 3-22 and 648-661); one block per token and 32 columns walks every slot and writes once, no atomics (vLLM `moe_w4a8_decode_rdna3.cu`, `moe_w4a8_down_kernel`, line 305); or the sum folded into the hyper-connection write, which stock does only at 2, 4 and 6 cards (`rad_block_hc.h` `declare_gather`, line 390) and RadianceQwen4 does at one (`r4d_ar_entry.hip` line 437, `ar_gather_hc_write_1rank`, "byte-identical") | exact, if each slot keeps its bf16 rounding and the slots are added in the order `r4d_moe_gather.h` uses | Our sum is 0.18 ms and 48 launches a step: **0.1-0.25 ms, all five packs** | Not tried here: B3 put silu into the down and lost on registers, a different fold. A down form on `tests/form_bench.sh` with its register count first; then a new op in `qwen4exp_gguf`. The hc-write form needs a copy of stock's 8-bit `hc_write_read_e4m3`, since the faster path writes through it. Against it: hipfire's exact down-and-sum fold was level on an R9700 (`2026-07-12-redline-moe-down-combine-fusion.md`) |
| 2 | **Four 16-row tiles a block in the prompt expert kernels, where experts have the rows.** Stock takes four tiles (64 rows) for `iq2_xxs` when the experts' runs average 48 rows or more, because a block of four costs about a quarter more than three and decodes each weight fragment once for more rows (TP4-Lab `r4d_ds41_ggml.hip` lines 3748-3767, `gg_wm_mt`). Ours is fixed at three (`g4r_wmma.hip` line 694, `kWmMT`) | exact (each output keeps its K order; stock: "never changes the bits") | At best 4/3 the rows for 5/4 the cost, about 6 % of the prompt expert kernels: **up to about 0.8 s of 13.2 s at 135K on the Coder**, more on the packs with 4,096-token chunks; prompts only | A template value and `tests/form_bench.sh`: checksums equal, then time per type. Stock's own note limits it to the types whose cost is decoding, and stock's `iq2_xxs` at four tiles reached 256 VGPRs: expect some of our types to lose |
| 3 | **Dense rows at two or more token rows as one wave a block, one weight row a wave, no LDS and no barrier.** llama.cpp's table for gfx1201 picks this for every K-quant and iq type from two columns up; eight waves a block only at one column (`mmvq-config-rdna4.cuh`) | exact, if the lane-to-block order and the wave sum's order are ours | It is `G4R_GV_HOLD` (written, 199-202 VGPRs at two rows) with one weight row a wave instead of two or four, so it should need far fewer registers. Bounded by the dense gap (output projections 0.68, `qkv` 0.19, gate 0.10): **0.1-0.4 ms** | A form beside HOLD on `tests/form_bench.sh`. llama.cpp reads its int8 activations from cache inside the loop; ours are bf16 pairs in LDS today, so the form reads them from global memory each wave |
| 4 | **Two no-build checks on the routed experts' missing millisecond** (4.2 ms at two rows against a floor of 2.5-3.0, while the bench shows 91-100 % of memory speed) | | | | |
| 4a | *A launch of 256 blocks (65,536 work-items) stalls 6-11 us on gfx1201.* boosts measured 14.0 us at 256 blocks against 3.1 at 192 or 320 in a HIP graph, filed with AMD (ROCm/TheRock#8634), and pads one empty block (`archive/work/rdna4-grid-stall-pad/README.md`). Both our expert launches at two token rows hit 256 blocks: `g4r_kernels.hip` caps the grid at 256 (line 2584, about 260 items for gate and up, 440 for down) | exact (an empty block) | 96 launches x 6-11 us would be 0.6-1.0 ms. **Probably 0 here:** `G4R_GV_PAD` (ours, served) put the Coder's dense launches of 768, 1,280 and 1,536 blocks, all on the stall's sizes, one block off, and gained nothing ([fast set](2026-12-27-fast-set.md)); `G4R_MOE_SPLIT` (240 blocks) benched level ([2.12](2026-12-22-radiance-2.12.md)). Radiance's own launch path may not show it | In a saved trace: the experts' launches at 256 blocks against those at 230 (one row). If they differ by more than a few us, a one-line grid change (255 or 257) |
| 4b | *Address translation over a wide span.* ExLlamaV3 #813 measured 539 GB/s over a 4 GiB span against 625 over 256 MiB on an R9700 (theirs). Our `tests/moe_bench.cpp` draws experts from one layer's 256 in one buffer (about 270 MiB for `iq2_s` gate and up), while served experts sit in an 18 GiB arena | measurement; a fix would be exact | If their 14 % held, about 0.35-0.4 ms. **Evidence against:** the 19 December decoy test (scans of up to 6 GB before each launch) moved the expert kernel by at most 4.9 us of 67-72 ([levers](2026-12-19-levers.md)) | `moe_bench` with the expert set copied across a 4-16 GiB allocation. If it shows a cost: touch each expert's first line in the lean kernel's prologue (a build), or ask Radiance for 2 MB-aligned expert slots (upstream) |
| 5 | **Two small cuts in our copy of the linear-attention update** (`g4r_gdn_ru.hip`). (a) The state's address waits on three dependent loads: the slot list (line 460), the anchor marker (484), then the slot list again at the marker's column (495). Radiance's linear pool names one slot in all six columns, so when the six match, the state load can start after the first. (b) The replay loop (lines 513-530) loads each accepted token's 64 k values inside the loop; fetching the next token's ahead hides one load a token. Found by comparing with FLA's `fused_recurrent.py` and vLLM's `csrc/gdn` | exact | (a) 1-2 us x 36 launches, 0.03-0.07 ms; (b) about 0.85 accepted tokens x 36 x 0.5-2 us, 0.02-0.06 ms. **Together 0.05-0.13 ms, all packs**, where our copy serves | Edits under `plugins/`: batch them with the next build, then the op on the bench at 1-3 accepted tokens. Where stock's kernel serves instead, an upstream issue |
| 6 | **Silu inside the gate and up kernel, with a wave owning the same rows of both** (project-maya `ik2_rdna_iq.inc`, header) | exact | At most the silu's 0.11 ms and 48 launches | Our "step B" (SwiGLU at the end of gate and up, 12 Dec) gave the same bits and lost 1 % ([earlier write-offs](earlier-write-offs.md)) with blocks that didn't own both. Low: try only with #1, on the same bench |
| 7 | **The three-word iq types' weights read in whole 4-block chunks with 8-byte loads, handed out through LDS** (stock `r4d_ds41_ggml.hip` lines 2393-2496, `md_step_stg`; also in radiance-gguf-pack) | exact | `iq2_xxs` and `iq1_m` run at 86 % and 73 % of memory speed on the bench: IQ2_XS (and IQ3_XXS's 9 `iq2_xxs` layers), **0.1 ms or less** | With the open "2-byte grid entries" and "no barrier in the loop" rows for the untuned types |
| 8 | **Placement settings for IQ3_S never tried here:** `--expert-early-promote` (the placement tick before the next pipelined step, with a host wait) and `--expert-fast-adapt` (a short routing history) (TP4-Lab `core/config.cpp` lines 1155-1162; `planner.cpp` line 745) | exact (settings) | Part of IQ3_S's 8.5 ms of copies, unknown | Boot-only tests, in the area the maintainer parked. First: `radiance --help` in the stock image, to see whether they are stock or TP4-Lab's |
| 9 | **Deferred experts:** a token's lowest-weight experts run off the critical path and their output is added one layer later (KTransformers `experts_base.py` line 501, `select_deferred_experts`; the merge in `moe-tp.hpp` line 260). Their advice: 1-4 deferred, 5-7 "noticeable accuracy loss". Deferring only experts not on the card would give each copy a layer to land | **lossy** (each expert runs from its own bits, but a layer late) | The exposed share of IQ3_S's 8.5 ms, unknown until IQ3_S is traced | Radiance's residency map and a delayed add: a large change, in the parked area. Only KL can price it |
| 10 | **The router also writes a short list of live experts**, so the expert kernels don't scan the offsets (RadianceQwen4 README, `r4d_moe.hip`, `r4d_moe_sort.h`: 0.1 ms on two cards) | exact | Our lean kernel scans in one round with eight waves: **0.05 ms or less** | Below rule 10 alone |

**New together:** items 1, 3, 5, 6, 7 and 10 come to about 0.3-0.7 ms a step on the Coder if each reaches its middle figure, nearly all exact; item 2 is
prompts only; 4a and 4b are checks; 8 and 9 sit in the parked area of expert copies.

**4a on Hy4.1-flash's saved traces (29 Dec, Radiance 2.13.0):** all 32,964 int8 expert launches in the trace with 2 drafts, and all 59,389 in the first 900,000 launches of the one without, have exactly 256 blocks. With no other size to compare, a trace can't show the stall. It takes `moe_bench` with one block more or fewer.

## What the code changes in rows we already had

Outcome: Two workgroups a head for the linear-attention update probably gives nothing at our size; the router and its top-k are already one launch; DARTree's cheap extra row is two cards' floor, not a target for one

- **Two workgroups a head** (SHORTCUTS, open, "up to half the update's 0.6 ms"): RadianceQwen4 made the split exact and measured it on an R9700. Its
  default is two workgroups only at 16 sequence-heads or fewer, one at 32 or more (`RADIANCE_GDN_VS`, its README line 95); we launch 32 with one request
  and 64 with two. Stock 2.13's split runs only for rotated int8 output with an f32 state and at most 8 sequence-heads (line 1750). llama.cpp (8 blocks a
  head), FLA (16) and Strata (32) split further, but on other cards and batch sizes. **Expected now: about 0 with one request,** unless the f16 state
  changes the balance.
- **Router, top-k and plan in one launch** (Strata 10818, open): stock already issues `router_gemm_topk_scatter_bf16` as one launch on gfx1201
  (TP4-Lab `r4d_rows.cpp` line 5992, limits at 1889, issued by `rad_block_moe_q.h` line 2733), and vLLM's and SGLang's code has nothing beyond it. Check in
  a trace that this kernel is the one that runs; if a separate router and top-k show, find which condition failed.
- **An extra token row at 1.16 ms** (STATUS, Later 1, from RadianceDARTree's notes): the figure is `core/sched/draft_depth.h` lines 354-363, measured on
  Flash-Next IQR-V4 **on two R9700s**, each reading half the experts. Their floor is about 0.98 ms a row (about 0.63 GB a card at 639 GB/s), so 1.16 is
  their floor plus 0.2. Ours on one card: 979 MiB of experts a row is a floor of 1.53 ms, plus 0.3-0.5 of dense. **The fair target is about 2 ms a row,
  not 1.16;** our 4.0 is about 2 ms over it, about 1.2 in the experts and 0.9 in dense arithmetic.
- **Matrix cores for dense rows from 3 token rows** (open): llama.cpp's few-row int8 WMMA, "tuned on the Radeon RX 9070 XT (gfx1201)", takes over from
  its vector kernel at 3 columns for `q4_K` and `q5_K`, 5 for `q6_K`, 6 for `iq4_nl` (`mmq-few.cu` line 1440). DARTree's dense rows use matrix cores
  from one row. Where `G4R_GV_I8_WIDE` keeps int8 inputs (qkv, q, gate), an int8 matrix-core form can give today's bits exactly if it sums in int32 and
  applies the scales in the same order: so it is exact against the served set there, and worth a bench from two rows, not only three.
- **Expert tiles left part-full on prompts** (open, up to about 2.6 s at 135K): Strata runs the busiest experts first so the last blocks finish
  together (`STRATA_R9700_Q4_MOE_VSORT=2`, `verify_kernels.cu` line 5298, windows of 64 tokens or fewer). An exact order for that row.
- **Fewer launches by replaying a whole step as one command buffer** (hipfire `docs/REDLINE.md`: 1.159x over plain HIP launches on gfx1201, theirs):
  Radiance's own launch path already chains launches and trims cache flushes (`aql.cpp`), which is most of what hipfire gained. Nothing new to try.

## Read, and nothing new for us

Outcome: Most of the outside decode code is at or behind ours for these shapes; the int8 and f16 prompt forms are lossy and already listed

- **llama.cpp:** `topk-moe.cu` (one warp a token, as stock); the weighted reduction; `prefetch_dist` 0 on RDNA4; its GDN prologue fold (stock folds the
  same); PDL (CUDA only; our chaining is the equivalent); grouped same-input vector kernels (`fusion.cu` lines 2064-2175, NVIDIA only).
- **boosts:** the router-and-top-k co-launch and the shared expert's down in the same grid (`GGML_CUDA_ROUTER_TOPK`) are stock's one launch and the open
  shared-expert fold; the GDN projection fold is the open "`ssm_ab` inside another launch"; row concat for q, k, v is the open "one launch for matrices
  that share an input"; two items in flight for `iq2_xs` (-9 % on its kernel, about 0.04 ms for IQ3_XXS's 10 layers, below rule 10); its exact int8
  prompt path is already a SHORTCUTS row (#499); its f16 WMMA experts failed their own KL limit.
- **ik_llama.cpp:** fused up and gate launches once per token row (worse at two rows); its iq dots use the sign subtraction that `G4R_I8_BITS` covers;
  `mmq_id` is int8 prompts.
- **Strata:** its R9700 expert kernels handle only Qwen4-35B shapes; the GDN megakernel is opt-in, Q8_0 only, with no published gain; its one-launch
  hyper-connection read is gfx1030 and not bitwise; CPU compute of missed experts (`--pcie-frac 0.15` on gfx12, IQ3_S 86.1 to 94.6 tok/s at 8K on 12 cores,
  theirs) is the listed lossy row, and our host has four cores.
- **hipfire:** wave64 gate and up (lost 2.4 % or gave wrong text for them), router fusion (level), an 8-bit linear-attention state (lossy), adjacent
  dense rows paired (our pair forms and HOLD), buffer-resource weight loads (+1.0 % for them; our `G4R_I8_UNIP` scalar-base test gave nothing), in-place
  expert reads from host memory (listed), draft depth from a cost table (listed).
- **ExLlamaV3:** the shared expert on a second stream (we serve `G4R_OVERLAP`; a trace says whether it covers the router), graph-captured blocks,
  the CPU expert split, its int8 prompt experts from 49 rows (supports the open lossy row).
- **FLA, vLLM, SGLang:** each writes a full linear-attention state for every draft token; stock's anchor and replay writes one, so **stock is ahead on
  verify cost**. vLLM's split-V gated norm uses NVIDIA cluster memory. SGLang's ReplaySSM stores each token's `u` (exact only with an f32 state; under
  0.03 ms). Align, sort and top-k kernels: nothing beyond stock's one launch.
- **KTransformers:** CPU experts on AMX and AVX-512 hosts with many cores; static frequency placement (our served `expert-profile`); plain pinned double
  buffers.
- **radiance-gguf-pack:** serves dense llama and qwen3 models; its expert kernels are stock's; it reads bf16 activations widened to f32, at most four rows
  a run, no int8. Ours is ahead.
- **RadianceMemory** (KV residency), **Code000's Radiance** (sampler), **DARTree's** draft trees (ruled out, NEW-KERNELS) and weight prefetch (more than
  one card only), **tlee933** (no kernel changes).
- **Settings ruled out by stock's code:** `--copyless-residents` (the host pool must hold all 47 GiB of IQ3_S's experts), `RADIANCE_AQL_BATCH` (live
  launches only; a replayed step already rings once per 256 packets, `aql.cpp` line 1965), `RADIANCE_CPU_TAIL` (rotated int8 experts with AVX).

## For the PC, the maintainer decides

Outcome: Two trace readings and one bench run need no build; the exact kernel items go into the next build, smallest first

1. **No build, from a saved trace of the Coder at two rows:** the experts' launches at 256 blocks against the one-row launches at 230 (4a); which router
   kernel runs; whether `G4R_OVERLAP` puts the shared expert beside the router.
2. **No build, one bench:** `moe_bench` at two tokens with the experts spread over 4-16 GiB, against today's 270 MiB (4b).
3. **With the next build:** the two cuts in `g4r_gdn_ru.hip` (5); the prompt tiles as a template value (2); the one-row-a-wave dense form beside HOLD (3);
   the down form that sums the slots (1), register count first.
4. **Upstream or parked:** the one-card gather-into-hc-write fold (an issue, or our own op); the IQ3_S placement settings (8) and deferred experts (9),
   only if the maintainer reopens the copies.
