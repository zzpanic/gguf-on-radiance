# F: ik_llama.cpp, exllamav3, ktransformers (PRs, Dec 2025 to 24 Dec 2026)

Read on 24 Dec 2026 through git only (PR head refs, the default branch's squash and merge commits). All figures below are **theirs**, on their
hardware and models. "Read in full" means the commit messages and the diff; "body" means the commit messages only; "title" means only the title.

| Repo | PR refs fetched | Titles scanned | Bodies read | Diffs read |
|---|---|---|---|---|
| ikawrakow/ik_llama.cpp | 1,666 (#980-#3299; 1,511 merged, 155 open or closed) | ~650 (topic filter) + all 155 unmerged | ~45 | ~12 |
| turboderp-org/exllamav3 | 455 (#100-#840; 244 merged, 211 open or closed) | all | ~75 (every ROCm/RDNA PR) | ~6, plus 3 source files |
| kvcache-ai/ktransformers | 495 (#1580-#2379) | ~150 (topic filter) | 8 | 0 |

**The most important finding:** exllamav3 has, since October 2026, a ROCm/RDNA4 backend, and one contributor (Scorpoon, plus Dyluhn) has been tuning
it **on Radeon AI PRO R9700s (gfx1201) with Qwen3.8-Flash-Next itself** (4.18 and 2.05 bpw EXL3), PR after PR, each with a bit-identity
statement and measured figures. Its "GatedResidual / gr_mix" is the hyper-connection (`hc`) block, "PLE / NGramEmbedding / RowTable" the
n-gram tables, "MTP" our draft head. It is the closest outside work to ours found so far, and `mined.toml` has no entry for it (nor for the
other two). Suggest `tools/mined.py add` for all three, exllamav3 first.

## exllamav3 (turboderp-org)

States: M = merged, O/C = not merged (open or closed; `refs/pull/N/merge` not checked). Most December ROCm PRs (#791-#836) are not merged yet.

| # | Idea | Source and state | Their gain, hardware | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| X1 | **Cooperative launches run on a second hardware queue on ROCm; on gfx1201 a cross-queue wait slows every kernel on the device** (ROCm/TheRock#9297). Every process ended with two compute queues per GPU, even with `GPU_MAX_HW_QUEUES=1` (visible in `/sys/class/kfd/kfd/proc/*/queues/*/type`). Replaced `grid.sync()` by an arrival counter | [#626](https://github.com/turboderp-org/exllamav3/pull/626) `fc3eee8`, O/C, 25 Nov | decode **37.8 -> 56.0 it/s** (ROCm 10.0), 39.3 -> 60.0 (10.3), 3x R9700, Flash-Next 4.18 bpw | exact (same bytes) | **new.** We don't launch cooperatively; whether Radiance (expert copies, a second stream, a cooperative kernel) gives the process a second compute queue is unchecked | **high**: costs one `cat` of that sysfs path while serving; if there are two compute queues, this may be part of the 15.5 vs 8-10 ms gap |
| X2 | **HIP stream memops (`hipStreamWriteValue64`/`WaitValue64`) not reliably ordered against copies on gfx1200/1201**: the CPU-expert hand-off read stale inputs (decode KL 1e-2..7e-2, varying run to run). System-scope release/acquire flag kernels fixed it, no slower | `02bc4ce` M, 9 Dec | 77.6 -> 77.7 t/s, 1x R9700 | correctness | **new**; our plugin uses none; Radiance's host-pool hand-off unchecked | medium: a check (grep Radiance for the memops) and a lesson, not speed |
| X3 | `ROCPROFILER_REGISTER_ENABLED=0` by default: otherwise a "mystery thread" spins one host core at 100 % | `95de0ad` M, 6 Oct | none stated | exact | **new**; not in `serve/` or docs | **high** for a 4-core host that hashes n-gram ids and reads rows on the CPU: one `top -H` while serving |
| X4 | **Fold the shared expert into the routed expert decode launches at the shared expert's own bit width** (extra slots in gate-up and down; its sigmoid gate computed in the down block; merge kernel and post-MoE copy gone) | [#627](https://github.com/turboderp-org/exllamav3/pull/627) `9f5072a`, `0092e2c`, O/C, Nov-Dec | +6 % at one request over the unfolded route (79.9 vs 75.5 it/s), 3x R9700, Flash-Next; WikiText-2 PPL 3.7264 vs 3.7228 | not bit-identical, deterministic (another reduction order) | **tried, differently**: our "fused MoE step A" folded the shared expert *in int8* and failed the accuracy gate (`docs/attempts/earlier-write-offs.md`). Folding at its own type is untried | **high**: about 165 of our 299 dense launches are the shared expert's and other ~1 MB matrices at 5.6-7.1 us each |
| X5 | One `__threadfence` and one `atomicAdd(counter, tpb)` per block instead of one per tile in split-K GEMV and MoE decode epilogues | [#755](https://github.com/turboderp-org/exllamav3/pull/755) `f4f71be`, O/C, 18 Dec | **+2.0-3.1 %** decode, MTP spec 139.6 -> 142.4 t/s, 3x R9700 Flash-Next; +1.6-2.7 % RX 9060 XT | exact | have only 3 fence/atomic sites (`g4r_hc.hip`); stock's kernels unchecked | medium: only where a kernel ends with a counter |
| X6 | **Share an expensive per-block prologue across 2-4 column groups** (low-rank activations of the hc finalize rebuilt by 640 blocks = 23 MB of L2 reads for 6.5 MB of weights) | [#797](https://github.com/turboderp-org/exllamav3/pull/797) `7b7a8a8`, O/C, 18 Dec | hc finalize 29 us at 5-8 rows; forward 7 rows 20.89 -> 20.16 ms; MTP verify -2.8 %; but -5 % on gfx1200 at 1 row | exact | hc is stock Radiance now; our expert kernels have the same shape (each block re-stages the activation) | medium: count L2 bytes against weight bytes in our kernels at 2-4 rows: that is Later item 1's missing 2.4 ms |
| X7 | **RDNA4 L2 TLB reach cliff near 600 MiB**: a K=8 lm_head of 1.18 GB read in <=512 MiB slabs went 539 -> 625 GB/s | [#813](https://github.com/turboderp-org/exllamav3/pull/813) `dc323d5`, O/C, 19 Dec | -13.8 % on that GEMV, 1x R9700 | near-exact (fp32 partial carried between slabs) | **new**; our output layer is 417-497 MiB, under it. Unknown for the expert pool, which spans GBs a step | medium: `tests/vram_bw.sh` over 256 MiB, 1 GiB and 4 GiB spans would show whether 639 GB/s holds for scattered experts |
| X8 | Two adjacent N-tiles per wave sharing the activation loads (T=2) in the single-wave GEMV; 0 B of dead LDS reserved | #813, same | part of the above | exact | ours has 2-3 rows a wave (`G4R_I8_TRI`, W16 forms) | low: done |
| X9 | **gfx12 occupancy API bug**: `hipOccupancyMaxActiveBlocksPerMultiprocessor` reports 1 block/WGP for 177-184 VGPRs at 512 threads where the hardware fits 2 (allocation granule 24, 192 a wave for 169-192). Cutting spills to 180 VGPRs halved the grid, -35 % | `845219f` M, 19 Dec | -35 % avoided | exact | **new**; check whether Radiance or our launch code sizes grids from that API | medium |
| X10 | Higher VGPRs that halve occupancy lose: one block per N-tile (168 VGPRs) beat all tiles in one block (211-246) | `597ad21` M, 9 Dec | gr_mix 2.28 -> 2.14 ms | exact | agrees with our lesson | (confirms) |
| X11 | Don't issue a store right after the next tile's loads when one block a WGP: apply the update where the tile is staged | `9f6aac3` M, 9 Dec | folded kernel 4.41 -> 3.12 ms (it had been 2.5x the unfolded) | exact | our NEW-KERNELS conditional-prefetch line is related | low-medium: a pattern to look for at one block a WGP |
| X12 | 3-dword aligned 32-bit decoders with `v_alignbit_b32` instead of 64-bit shifts; removed spills (192 -> 180 VGPRs) | `b3179fa` M, 19 Dec | none stated for speed | exact | we use no 64-bit shifts in the kernels (grep) | low |
| X13 | Router (fp32 GEMV) and top-k: 16-byte LDS-staged loads, 4-warp variant for 2-8 rows, `fmaxf` xor butterfly + ballot/ffs for the top-k | [#798](https://github.com/turboderp-org/exllamav3/pull/798), O/C, 18 Dec | none stated | exact (same order and ties) | router is stock Radiance | low-medium |
| X14 | **Online calibrated draft cutoff**: map the head's confidence score to an observed acceptance rate (decayed bins of tested/accepted, burn-in, min count), cut the draft where the *product of calibrated* estimates falls below a target, keep a minimum | #641 `9d87b0d` M, 30 Nov | none stated | sampling unchanged (draft-side rule) | Radiance multiplies the *raw* confidences (STATUS Later 2) | **medium-high** for the deeper-draft item: calibrate before sweeping `draft-depth-stop` |
| X15 | n-gram (PLE) rows: async gather issued before block 0 for decode and for every verify row; prefetch shut off after 4 warm steps; **bounded 4-way TinyLFU row cache in RAM** (`EXL3_NGRAM_CACHE_MB`) | `5487ef0`, `0340fcf`, [#660](https://github.com/turboderp-org/exllamav3/pull/660) M, Dec; #776 M | none stated | exact | overlap with the first layers is ours already (2026-12-23 rows-and-ngram). The lock option pinned 24 GiB and was dropped; **a bounded LFU cache of hot rows is untried** | medium: hot n-gram rows are skewed; a few GiB may catch most |
| X16 | n-gram K=8 dequant at the memory roofline (four elements from three aligned u16 loads, Hadamard by shuffles) | [#606](https://github.com/turboderp-org/exllamav3/pull/606), O/C | 45 -> 17 us | exact | our rows are GGUF types, not trellis | low |
| X17 | fp16 MoE slot reduction overflowed when a running partial passed 65504 though the final sum was finite; accumulate in fp32, round once | [#837](https://github.com/turboderp-org/exllamav3/pull/837), O/C, 22 Dec | correctness | (fix) | ours accumulate in f32 (unchecked for every path) | low: a test idea (weights +2500, +2500, -1500, -1500 on one expert) |
| X18 | Graph replay on ROCm: each `hipGraphExecKernelNodeSetParams` takes ~4 KB of fresh kernarg memory, freed only with the exec (ROCm/rocm-systems#10713); a server died after ~1.6 M updates. Fix: re-instantiate periodically. Graphs off by default on ROCm | #455, #456 O/C, Oct; `96838c9` M | correctness/memory | (fix) | relevant to STATUS "kernel arguments in VRAM" and the upstream ask about replayed arguments | medium: check a long run's VRAM, and cite this when asking upstream |
| X19 | Prompts: MoE above 128 rows to a batched dequant + GEMM tier on gfx12; fp16 instead of fp32 GEMM output (hgemm fp32 out 12-24 % slower on R9700); dense prefill as TN not NN (rocBLAS NN fallbacks 3.2x slower on some shapes); sorted counts instead of atomic histograms; index_copy instead of atomic `index_add_` (25 GB/s on RDNA4) | #791 `1aad78c`, #793, #794, #796, all O/C, 18 Dec | PF 4k +30.8 % (A3B), +15.7 % (Flash-Next 3 cards); gather -44 %; dense -24.8 ms a chunk | #791 changes rounding (PPL equal), #794/#796 exact, #793 rel 2.5e-4 | our prompt path is int8 WMMA; atomics in prompt paths unchecked | medium: atomics-on-RDNA4 and NN-vs-TN are cheap checks for STATUS Later 5 |
| X20 | AMD clang (23, 24) miscompiles `__builtin_bit_cast(half2, v[i])` on `u32x4_t` elements: only `v[0]` loaded; and "unconditional loads keep the compiler's vmcnt bookkeeping exact" | source comments, `rocm/quant/exl3_moe_inner_i8_rdna.cuh` (master) | - | - | the second is our lesson already | low: a gotcha for NEW-KERNELS section 7 |
| X21 | Int8 GDN recurrent state with per-32 fp16 scales (int8: KL mean 7.7e-4, max 0.09 vs fp32), fp16 state (#477 M) | [#618](https://github.com/turboderp-org/exllamav3/pull/618) O/C | bsz4 81.6 -> 77.8 us; history 174 -> 117 us | lossy | state format is Radiance's; it counts as data, not calculation | low |

Not useful here: TP collectives, QLoRA, Turing/Volta paths, quantiser (trellis encoder) work on gfx1201 (#769, #770), Windows.

## ik_llama.cpp (ikawrakow)

Mostly CUDA and CPU. ik's HIP build only came back in #2339 (Aug); almost nothing is measured on AMD. It also runs Qwen3.8-Flash-Next (`qwen4exp`, #2365 on).

| # | Idea | Source and state | Their gain | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| I1 | **Integer scale multiply done in fp32 on AMD**: `sc * sumi` as float (exact while below 2^24); on RDNA2 it removed most `v_mul_lo_u32` (quarter rate) from the K-quant kernels | [#2876](https://github.com/ikawrakow/ik_llama.cpp/pull/2876) `766611c`, M, 9 Nov | none stated | **exact** | our int8 expert dots already scale in f32 (`g4r_kernels.hip` I8U); dense FACT and prompt kernels not checked | medium: grep the ISA of the arithmetic-bound kernels (table-type experts, prompts) for `v_mul_lo_u32` |
| I2 | **HIP `__vsub4` was mapped to the saturating `__vsubss4`**; CUDA's wraps per byte. Three ik kernels gave wrong results on AMD | [#2696](https://github.com/ikawrakow/ik_llama.cpp/pull/2696) M, 18 Oct; also `__vsub2` #2745 | correctness | - | we use no `__vsub*`/`__vcmpne4` (grep) | low; a line for NEW-KERNELS 7 before porting any CUDA iq code |
| I3 | Byte extraction by shift and mask instead of a `uint8_t*` alias of a register (an alias can force the value through scratch) in iq1_s/iq2_s/iq3_s | [#3155](https://github.com/ikawrakow/ik_llama.cpp/pull/3155) M, 13 Dec | none stated | exact | we already use `gg_byte` and no aliases (grep) | done |
| I4 | q8_1 block sums from the quantised values, not the floats | [#3101](https://github.com/ikawrakow/ik_llama.cpp/pull/3101) M | none stated | changes bits (more consistent) | ours (q2_0 `isum`) already sums the codes | done |
| I5 | **hc_post: sum the small comb terms first, add x*post (the large term) last**; rms error vs fp64 5.2e-8 -> 4.5e-8, same instruction count | [#2227](https://github.com/ikawrakow/ik_llama.cpp/pull/2227) `01da4f55`, **closed unmerged**, Aug | none (no slower) | near-exact, more accurate | hc is stock Radiance; unchecked which order it uses | medium for the accuracy budget: free accuracy that can be spent elsewhere |
| I6 | Register-cached RMS norm: all loads of a row up front, x and weight kept in registers (decode norm was latency-bound, 3.6 us for 5120 wide); fused with the preceding hc weighted sum, saving a launch | [#3087](https://github.com/ikawrakow/ik_llama.cpp/pull/3087), O/C, 8 Dec; #2297 rms->add->rms M | none stated | exact | Radiance's norms; our attempts list launches, not norms | medium: one launch a norm, ~2 x 48 a step |
| I7 | hc down and inject projections as one product at one token (they share the input) | [#3109](https://github.com/ikawrakow/ik_llama.cpp/pull/3109) M, 7 Dec; #2777 places hc_inject beside mix_down | none stated | exact | the open lead "one launch for dense matrices that share an input" (2026-12-24) | (adds one more instance, inside hc) |
| I8 | Tiny f32 GEMM (rows x cols <= CUs): one 1024-thread block per output | [#2373](https://github.com/ikawrakow/ik_llama.cpp/pull/2373) M, 28 Aug, "Qwen3.8-Flash-Next: faster TG" | none stated | reorders the sum | hc mixes are stock | low-medium |
| I9 | Row-interleaved repacks (`_R4`: 4 rows interleaved) for iq3_s, iq2_s, iq3_xxs, q3_K with GPU kernels | [#3057](https://github.com/ikawrakow/ik_llama.cpp/pull/3057), #3023 M, Dec | none stated (made for CPU repack) | exact (layout only) | related try: iq2_s two-block super-blocks lost on occupancy (B10, 2026-12-13) | low |
| I10 | Prompt tile loader requantises pairs of 16-blocks into one q8_0 block of 32 (q3_K exact, iq2_xs/iq2_s rounded) | [#2574](https://github.com/ikawrakow/ik_llama.cpp/pull/2574) M, 2 Oct | none stated; KL 0.95-2.4x a rerun's | lossy (q3_K exact) | new; would apply to iq2_xs prompts and dense q3_K (Q2_0 pack) | low-medium: q3_K exact case only |
| I11 | GPU and CPU experts of a layer run at once: the CPU's inputs copied right after the previous split, GPU computes its experts meanwhile; periodic refresh of GPU-resident experts; a small tuner | #3060, #3093, #2938, #3008 M, Nov-Dec; #2644 moe cache | none stated | the CPU part rounds differently | refines the open Strata lead "missing experts computed by the CPU" (2026-12-24): overlap, not wait | medium (4 host cores) |
| I12 | MTP: keep the sampler state after a rejected draft, sample the pending token only when needed, bound KV scans by `used_max`; recurrent state restore after rejection done in parallel (5.2 -> 2.2 ms, CPU) | #3149 M 12 Dec, #3006 M | none / theirs CPU | exact | Radiance's | low |
| I13 | Draft cut by the draft's own top-1 probability (`p_min`) | #2718 M, Oct | none stated | sampling unchanged | Radiance has a product rule; see X14 | (see X14) |
| I14 | Largest-expert-first chunk order at prefill (counting sort) | [#3000](https://github.com/ikawrakow/ik_llama.cpp/pull/3000), **closed unmerged** | +1.2 % pp512 Flash-Next IQ3_S, 64-thread CPU | exact | exl3 #357 found ascending ids already roughly largest-first (Zipf) | low |
| I15 | Graph cache keyed by structure plus weight addresses (else every call re-updated the graph and graphs switched off) | #3248, #3270 O/C, Dec | none stated | exact | Radiance's replay | low |

Not useful: CPU AVX/AMX kernels (most of the volume), Blackwell FP4/FP8, Pascal FA, split-mode graph for many GPUs, new quant types (IQ*_KS/KT/NT).

## ktransformers (kvcache-ai)

Almost all CPU (AMX, AVX-512, AVX2) and Ascend/SYCL. ROCm stream bridge added (#1918) and reverted the next day (#1925), no reason given.

| # | Idea | Source and state | Their gain | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| K1 | **Co-activation-aware placement**: choose the card's experts by whole-token set cover or co-firing clusters, not by marginal frequency; plus an online EMA hotness mask | [#2093](https://github.com/kvcache-ai/ktransformers/pull/2093) `8e91684`, O/C, Jul; #2064 score-aware O/C | none stated (adds hit-rate metrics) | exact (placement only) | pinning the hottest experts lost on boosts' measurement (2026-12-24): fixed slots starve the dynamic pool | low: matters only for a static split; ours is a cache |
| K2 | Skip host copies of card-resident experts (63 GB of RAM freed in their case) | [#2085](https://github.com/kvcache-ai/ktransformers/pull/2085) O/C | RAM | exact | Radiance's host pool | low (but a RAM question for IQ3_S/IQ3_XXS) |
| K3 | Group tokens per expert from 2 tokens on; set up buffers only for experts in use | #2242 O/C, #2233 M | none stated | exact | our int8 kernel takes slots of two rows | done |
| K4 | AVX2 IQ4_XS without int16 saturation (`vpmaddubsw` saturates) | #2237 O/C; same trap in exl3 #331 M (bit-exact pair-sum form, +7-67 %) | - | exact | only if we compute experts on the CPU (I11) | low |

## The five most promising, in order

1. **X1 + X3: count compute queues and spinning host threads while serving** (exl3 #626, `95de0ad`). Minutes, no build. #626 measured 1.5x
   on R9700s with this very model when a second queue existed.
2. **X4: fold the shared expert into the routed expert launches at its own type, not int8** (exl3 #627). +6 % at one request on their
   R9700s; our earlier fold failed only because it was int8.
3. **X14: calibrate the draft head's confidence against observed acceptance before choosing a depth-3 cutoff** (exl3 #641).
4. **X6/X7: L2 bytes per block prologue, and the 600 MiB TLB reach**, as part of the missing 2.4 ms a second token row costs (exl3 #797, #813).
5. **I1: look for `v_mul_lo_u32` in the arithmetic-bound kernels** and do exact small products in f32 or 24-bit (ik #2876), with X9's occupancy
   check in the same ISA pass.

## Lessons this contradicts or updates

- `docs/attempts/earlier-write-offs.md`, "Fused MoE step A ... failed the accuracy gate": **refined** by exl3 #627: the fold itself held
  perplexity (3.7264 vs 3.7228) when the shared expert kept its own width. What failed was the int8, not the fold.
- LESSONS "A form that needs more registers usually loses": **confirmed** (exl3 `597ad21`) and **refined** by `845219f`: on gfx12 the HIP
  occupancy API itself misreports 177-184 VGPRs at 512 threads; judge occupancy by the granule (24) and the hardware, not the API.
- STATUS "Kernel arguments in VRAM ... ask upstream to keep a replayed step's arguments in VRAM": **adds** exl3 #455/#456: patched graph nodes
  on ROCm allocate fresh kernarg memory each update and never free it (ROCm/rocm-systems#10713). Worth naming in that upstream issue.
- STATUS Later 2 ("Radiance multiplies the chain's confidences"): exl3 #641 multiplies **calibrated** acceptance estimates, a third option
  beside Radiance's raw product and Strata's per-draft threshold.
- LESSONS "the dense rows wait for memory ... 639 GB/s": exl3 #813 says the R9700 reads 539 GB/s over one 1.18 GB tensor and 625 GB/s in
  512 MiB slabs. If true here, the 639 GB/s floor may not hold for reads that span GBs. Unchecked.
- 2026-12-23 n-gram record (lock dropped at 24 GiB): exl3 keeps a **bounded** TinyLFU row cache instead of locking the whole table, a middle
  way not on our list.

## Not read

- No PR descriptions or review threads (no API; one web search found nothing). Squash-merged ik PRs mostly have empty bodies, so many ik rows
  above are judged by title and diff only, with no figures.
- ik: ~1,000 merged titles outside the topic filter (chat, server, CPU, new models) skipped; CPU kernel diffs not read.
- exllamav3: unmerged multi-commit PRs over 25 commits (QLoRA, layer-split, Gemma, Inkling, TP) skipped; #441-#443 (the first HIP port,
  superseded by the merged October work) titles only; the RDNA sources (`exllamav3_ext/rocm/`) only one file's comments. Reading
  `exl3_moe_inner_i8_rdna.cuh`, `exl3_gemv_tiles_rdna.cuh` and `routing_gemv_rdna.cuh` in full is the obvious next step.
- ktransformers: Ascend, SYCL, SFT and AMX PRs by title only.
- Merged or not for exllamav3 PRs after #790 is from the default branch only; open versus closed not checked.
- Clones are in `~/prm/` (commits and trees only, small); nothing deleted.
