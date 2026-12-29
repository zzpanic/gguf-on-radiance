# Ideas from other projects' pull requests (24 December 2026)

A second pass over the sources our lessons came from, this time through their pull requests: open, merged and closed without merging, newest first,
mostly from the last 12 months. Each idea is checked against what this repository already has or has tried (`docs/attempts/`, `docs/NEW-KERNELS.md`,
`plugins/`). **Every figure is the other project's, on its own model and machine. None was run here:** a figure is a reason to test, not a result.

The detailed notes behind this page, one file a group of repositories, are in [parts/](parts/): A (RDNA boosts and six small R9700 repos),
B (the Radiance forks), C (hipfire, project-maya), D (Strata), E (llama.cpp), F (ik_llama.cpp, ExLlamaV3, KTransformers), G (aiter, vLLM, SGLang).

## How it was read, and what it could not see

- **Through git only.** The GitHub API is not open to this session for other repositories, and github.com's pages refuse automated reading. Public
  repositories can still be cloned, and GitHub keeps every pull request's last commit under `refs/pull/N/head`, closed ones included. So each PR was read
  by its title, its own commits' messages, and, for the promising ones, its diff and the notes files it adds.
- **Not seen: PR descriptions, review threads and posted benchmarks.** Where a figure is quoted it comes from a commit message or a notes file in the PR.
  Some PRs whose figures live only in the description have none here.
- **Codeberg is blocked from this session,** so upstream Radiance, libr4d and radiance-ktq could not be read directly. Upstream Radiance PR numbers below
  come from the RadianceTP4-Lab fork's one-line summaries of them.
- **Coverage:** about 100,000 PR heads fetched and filtered by title across 31 repositories, about 300 read by message or diff. aiter is the one large gap:
  about 2,100 of its unmerged PRs from January to November were not fetched in time. Counts per repository are in each part.
- **"Closed" often means merged by hand.** RDNA boosts and Strata fold contributors' PRs into releases and then close them; where it mattered the switch was
  checked at the default branch's tip.

**Classes,** as in the shortcut inventory: **exact** = the same bits; **near-exact** = only the order of a sum changes; **lossy** = rounds or changes the
calculation. **Fit** is for one R9700 (gfx1201) and the five Flash-Next packs.

## The strongest new ideas

Ranked by what they could give back against what they cost to find out. "Cheap" means a trace, an ISA listing or a sysfs read, with no build.

| # | Idea | Source (state, date) | Their figure, hardware | Class | Ours | Fit |
|---|---|---|---|---|---|---|
| 1 | **SWMMAC: up to 8 token rows fill one 16-row matrix-core tile with no padding.** The sparse WMMA instruction takes a 2:4-sparse A; each token row is split into two half-rows (index patterns `0x44444444` and `0xEEEEEEEE`), both multiply the same weights, and the epilogue adds the halves. K is split over waves inside the block with an LDS reduce | [vLLM #45559](https://github.com/vllm-project/vllm/pull/45559) (merged 16 Nov, bf16/fp16); [#67341](https://github.com/vllm-project/vllm/pull/67341) (open, measured on gfx1201) | gfx1201, K=4096, N=4096: **19-20 us flat for 1 to 8 rows**, against 37-78 us for their plain GEMV; the MoE form reaches about 650 GB/s from 8 rows | int8 (`iu8`): exact against our int8 forms; float: near-exact | **New**: no mention anywhere in our docs, attempts or plugins. Dense rows stay on dot paths to 16 rows; an extra dense row costs 1.3 ms of arithmetic (attempts 23 Dec) | **High.** It goes straight at STATUS Later 1 (cheaper second and later rows, then deeper drafts). Fits `G4R_GV_I8` and the int8 expert kernels without new rounding |
| 2 | **Matrix cores from 3 token rows, dot paths only for 1-2.** Three independent sources found the same crossover on this card: dot work grows with every row, a WMMA tile stays flat to 16 | RadianceHy4Flash K-31 note (PR #312, merged 26 Nov); Code000 Radiance [#52](https://github.com/Code000-211/Radiance/pull/52) (closed unmerged, 25 Oct: dot path wins at 1-3 rows, loses at 4); llama.cpp `8d19519d` (#32224, merged 28 Nov, crossover table tuned on gfx1201); RDNA boosts [#317](https://github.com/stew675/llama-cpp-rdna-boosts/pull/317) (landed opt-in) | boosts: 8-token verify cycle 47.9 to 43.5 ms, code 121 to 131 tok/s, Q6_K 608 GB/s at 8 columns (R9700). llama.cpp: q4_K/q5_K win from 3 rows, q6_K from 5 | int8 activations: lossy like `G4R_GV_I8`; a bf16 WMMA form with exact small-integer codes would be near-exact (our suggestion, not theirs) | New. Strata's own R9700 table says the opposite for *expert* decode (dot4 wins below about 4 rows an expert), which agrees: dense rows share weights across token rows, experts rarely do | **High** for dense rows at 3+ rows (two requests, or depth 2-3). SWMMAC (row 1) may move the crossover down to 2 |
| 3 | **Count launches at 1, 2 and 4 token rows.** Many small fusions in their port only applied to one token; lifting the gates removed 144 + 127 launches a verify pass, and the card had sat idle 13.8 % of it | RDNA boosts [#63](https://github.com/stew675/llama-cpp-rdna-boosts/pull/63), [#64](https://github.com/stew675/llama-cpp-rdna-boosts/pull/64), [#100](https://github.com/stew675/llama-cpp-rdna-boosts/pull/100) (merged, Sep-Oct) | 5-token verify 2,171 kernels against 1,485 for one token; several per cent with drafts (R9700, 27B) | exact | New as a question: nobody has counted our launches by row count. Our extra row costs about 4.0 ms against a 1.6 ms floor, 2.4 ms unexplained | **High, cheap**: one trace at each width either explains part of the 2.4 ms or rules launches out |
| 4 | **Look for row counts that cost more than the next one up.** One wrong kernel choice made a 4-row verify slower than a 5-row one; a missing 2-row form took one projection from 15.6 to 38.1 us | hipfire [#1327](https://github.com/warpfront/hipfire/pull/1327) (open, 11 Dec), [#1347](https://github.com/warpfront/hipfire/pull/1347) (not merged, 13 Dec) | +1.3-1.6 % decode, same greedy text (R9700) | exact | Not checked | **High, cheap**: a sweep of step time over 1-8 rows on the trace |
| 5 | **A wave sum that the compiler sinks into `if (lane == 0)` gives wrong sums.** With ROCm 7.1 on gfx1201 the last DPP step and the `v_permlanex16` of a wave reduction were moved inside the caller's branch, where only some lanes run; a block sum came out three quarters of the truth. Fix: one empty `asm` on the result so it can't be sunk | [aiter #9613](https://github.com/ROCm/aiter/pull/9613) (merged 16 Dec) | correctness, gfx1201 | exact | **Same pattern as ours:** `r4d_wave_sum` (`plugins/g4r_kernels/r4d_common.h`, DPP `row_xmask` plus `swap16`), and callers then do `if (lane == 0)`. Our checksums pass on today's compiler | **High, cheap**: pin the result, and grep the ISA for `v_permlanex16` after `v_cmpx`/`s_and_saveexec`. radisa has a rule for this and hasn't been run here |
| 6 | **Loads inside `if` blocks make the compiler wait for all loads.** The compiler can't count loads issued in execz regions, so it emits `s_wait_loadcnt 0` before each group; a VGPR wave index (`tid >> 5`) turns even uniform checks into such regions. Fix: clamp indices so every load is unconditional, mask the result at the store, and make the wave index uniform with `readfirstlane` | vLLM [#67341](https://github.com/vllm-project/vllm/pull/67341) `4838409`, `e96d35d` (open, gfx1201) | MoE decode at 1 row 116 to 108 us; dense direct WMMA 50 to 66-73 TF/s; only 8 % while loads stayed conditional | exact | Partly ours: the int8 expert kernel clamps only in its wide form (`g4r_i8_body.inc`); other forms load under `if (V < UK)` and gate rows on `n < A.N`. NEW-KERNELS 7 has "a conditional prefetch makes the compiler wait" without this cause | **High, cheap**: count `s_and_saveexec` and `s_wait_loadcnt 0` per loop body in the expert, dense and WMMA kernels |
| 7 | **Quarter-rate integer multiplies (`v_mul_lo_u32`) in arithmetic-bound loops.** Small products done as `__mul24` (`v_mul_i32_i24`, full rate) or in f32 are exact | RDNA boosts [#57](https://github.com/stew675/llama-cpp-rdna-boosts/pull/57) (merged 27 Sep: 64 of 574 instructions in one Q4_K loop); ik_llama.cpp [#2876](https://github.com/ikawrakow/ik_llama.cpp/pull/2876) (merged 9 Nov); Strata PR 7353/9510 (`__umul24` sign spreading) | part of a +4-8 % one-column kernel gain (R9700); others not split out | exact | Not tried (no attempt mentions it). Our scales go to float, but sign spreading (`gg_signw`: `b1 * 0xFF`, `* 0x00810204u`) and index arithmetic may compile to it | **High, cheap** for `iq2_xxs`, `iq2_xs`, `iq1_m` expert decode, which waits on arithmetic: one grep of their ISA |
| 8 | **Count hardware queues and spinning host threads while serving.** On ROCm a cooperative launch gets a second compute queue, and on gfx1201 the cross-queue waits slow every kernel. Separately, `ROCPROFILER_REGISTER_ENABLED=0` stops a thread that otherwise spins one host core at 100 % | ExLlamaV3 [#626](https://github.com/turboderp-org/exllamav3/pull/626) (not merged, 25 Nov; ROCm/TheRock#9297); ExLlamaV3 `95de0ad` (merged 6 Oct) | **37.8 to 56-60 it/s, same output, 3 x R9700, Flash-Next itself** | exact | New. We don't launch cooperatively; whether Radiance's process holds two compute queues is unchecked (`/sys/class/kfd/kfd/proc/*/queues/*/type`). Not in `serve/` | **High, cheap**: one `cat` and one `top -H` while serving. Four host cores make a spinning thread costly |
| 9 | **The n-gram rows: a small RAM cache of whole hot rows, and real parallel reads.** llama.cpp names the cause as ours: each cold row faults in 4 KiB for about 90 bytes. Its fix sorts the step's row ids, drops duplicates and reads them with parallel `pread`; an open PR keeps hot rows in a 4-way cache of about 40 MiB. ExLlamaV3 keeps a bounded TinyLFU row cache (`EXL3_NGRAM_CACHE_MB`) | llama.cpp #28136, #30772 (closed), #33976, #34015 (open, 7 Dec); ExLlamaV3 [#660](https://github.com/turboderp-org/exllamav3/pull/660) (merged Dec) | cold, varied prompts 2.0-3.1x faster on a GB10, within 6 % of warm, same output | exact | Overlap with the first layers is ours; `G4R_NGRAM_SCALES` (3 GiB, written, not built) halves the reads. A bounded cache of whole hot rows is new. "More reading threads: no sign of a gain" (23 Dec) came from a rough script test | **High**: aimed at the 2.3 ms a step on new text. Our traces' row ids give a cache's hit rate offline before anything is built |
| 10 | **Choose the draft depth from what rows cost on this card.** hipfire's R9700 drafter had been using another card's cost table; with measured costs (1.33x, 1.32x, 1.66x a plain step for 1, 2, 3 drafts) it ran 7.1 % faster. Strata picks the window with most expected tokens a ms; project-maya fits the cost per row online (Dinkelbach) | hipfire [#1327](https://github.com/warpfront/hipfire/pull/1327) (open); Strata PR 2529 (closed unmerged, +5 % on a steady stream), `f69cf77d2`; project-maya `3ac98ae` (merged 21 Dec) | +7.1 % (149.8 to 160.4 tok/s, R9700, Qwen4-35B), greedy equal to plain decoding | exact (depth only) | New as a rule: Radiance's adaptive depth multiplies the drafts' confidences and knows nothing of cost | **High** for STATUS Later 2: measure our cost table (2, 3, 4 rows) first, then set the switches by it. Upstream code, so an issue if it needs a new rule |
| 11 | **Calibrate the draft head's confidence before cutting on it.** Map the head's score to the acceptance actually observed (decayed bins), and cut where the product of the calibrated estimates falls below a target | ExLlamaV3 #641 `9d87b0d` (merged 30 Nov) | none stated | exact | Radiance multiplies the raw confidences | **Medium-high**: a third arm beside Radiance's raw product and Strata's per-draft threshold. Logging score against accepted needs no build |
| 12 | **Fold the shared expert into the routed expert launches at its own weight type**, its sigmoid gate in the down block | ExLlamaV3 [#627](https://github.com/turboderp-org/exllamav3/pull/627) (not merged, Nov-Dec) | +6 % at one request (75.5 to 79.9 it/s), 3 x R9700, Flash-Next; perplexity 3.7264 against 3.7228 | near-exact (another reduction order) | **Tried differently:** our "fused MoE step A" folded the shared expert in int8 and failed the accuracy gate (`docs/attempts/earlier-write-offs.md`). At its own type it is untried | **Medium-high**: removes about two launches a layer. Flash-Next's shared expert is dense q*_K, routed are iq types, so it needs a mixed-type launch |
| 13 | **Host-memory stalls:** `MADV_NOHUGEPAGE` after the pinned pool is locked, so khugepaged can't stall every card for 0.1 s or more; lock ROCr's shared host ranges and set `vm.compact_unevictable_allowed=0` | upstream Radiance #1673, #1681 (both after 2.13.0, carried by RadianceTP4-Lab) | "prevents 0.1 s+ all-card stalls" | exact | `compact_unevictable` is a note in attempts 24 Dec; `MADV_NOHUGEPAGE` is new | **Medium-high, cheap**: look for 0.1 s step outliers in a long served run first. The sysctl is a host setting, the maintainer's call |
| 14 | **One launch for a hyper-connection site, with the up weights' loads issued before the wait,** a never-reset epoch counter, 16-byte bf16 slots, `v_dot2_f32_bf16` | aiter [#9307](https://github.com/ROCm/aiter/pull/9307) (merged 15 Dec), measured on an R9700; also Code000 RadianceQwen4 `pr/2` (fold one projection into tile 0 so 68 workgroups become 64, then a ticket-dispatched down + up grid, claimed 0-ULP) | aiter: 17.1/17.4/20.5 us at 1/2/4 rows against 22.6/26.7/30.7 for two kernels (reviewer saw only 1.07-1.23x) | the order and early loads: exact; `dot2`: near-exact | Our one-launch forms (`G4R_HC_ONE`, `UP2`, `DN2`, 22 Dec) won only at one row and lost from four; they had neither the early up loads nor the counter. Stock's hc is served now | **Medium**: hc is 1.46-2.85 ms a step in all five packs. First check whether stock 2.13.0 already has the tile-0 fold |
| 15 | **Every few-row kernel should give the one-row kernel's bits.** A multi-row IQ4_XS verify kernel summed differently and the text changed at token 57; running the one-row kernel per row fixed it at the same speed | project-maya [#1344](https://github.com/mw00/project-maya/pull/1344) (open); hipfire `changelog.d` gfx1201 verify-tile entries (merged) | same speed, plain decoding's text restored | exact | Not recorded for our 2-row dense, `hc` or expert rows. NEW-KERNELS 3 says the exact expert kernels above 4 rows give slightly different output | **Medium-high, as a check:** it explains text that differs between draft depths. `IQ4DOT` rows and the output layer first |
| 16 | **Read the quantised KV once for each KV head, not once for each query head** in decode attention | llama.cpp #30801, #30803, #32813 (closed, Oct-Dec) | **R9700:** Qwen3-30B-A3B q4_0 at 64K 32.1 to 71.7 tok/s; Qwen3.6-35B q8_0 at 128K 36.1 to 66.2 | near-exact | Attention is Radiance's; unknown whether its `i8` decode attention reuses K across a group's query heads | **Medium**: only at long context (the Coder goes from 18.8 to 29.6 ms a step at 246K). One trace at 128K, then an upstream issue if needed |
| 17 | **Grid order: blocks that run together should stream along rows.** With a 2-D grid, waves running together read rows a pitch apart; at a 16 KiB pitch bandwidth fell to 138 GB/s, column-fastest order gave 584-597 | aiter [#8924](https://github.com/ROCm/aiter/pull/8924) (open, gfx1201); SGLang #46327 (128-byte padding against cache-channel aliasing) | 138 against 584-597 GB/s on gfx1201 | exact | GGUF row strides are not powers of two (q6_K 2,100 bytes, iq4_xs 1,360 at K 2560). bf16 and f32 buffers may be | **Medium, cheap**: list each kernel's row pitch; anything at 2^k bytes is a suspect |
| 18 | **Split K inside the block where a small matrix leaves the card nearly empty** (under about 2 waves a CU), with an LDS reduce | hipfire [#1349](https://github.com/warpfront/hipfire/pull/1349) (not merged, 13 Dec); vLLM #67341 `fc8db56` | hipfire: 1.44x on draft GEMMs, +1.5-2.4 % served (R9700). vLLM: N=96 22.4 to 12.9 us (gfx1201) | near-exact unless the order is kept | NEW-KERNELS 7 says "don't split K for narrow int8 decode"; those losses were separate launches or a fully loaded grid | **Medium**: count blocks a launch for the narrow shapes (delta-net's small projections, 512- and 640-row matrices) |
| 19 | **Several wave sums at once (`TSUM`):** P values a lane become P sums in P-1+(5-log2 P) moves, each pair added in the butterfly's own order | Strata `s26_tsum.cuh`, PR 2997 (closed 18 Oct), on by default on gfx12 | +1.9 % decode alone on an R9700, Flash-Next IQ3_S (part of it from leaving `ds_bpermute`, which we don't use) | exact (theirs keeps the butterfly order) | **Partly ours:** `red16` in `r4d_common.h` does 16 sums in 47 instructions, but with a different rounding order; the 2-8 value tails of our dense and expert kernels at 2-4 rows still call `r4d_wave_sum` once per (row, token) | Medium: the 2-4 row tails only |
| 20 | **Sum integer dot products of a sub-block before one float multiply** | llama.cpp `2744e48d` (#30517, merged 17 Oct) | none stated | near-exact | `G4R_GV_I8`'s unit does two FMAs per group of 8; q4_K/q5_K could do one pair per 32 | Medium, only if `G4R_GV_I8` goes on, and only at 2+ rows |

## Other ideas worth a line, by part of the step

### Extra token rows and verify

- **Share an expensive per-block prologue across 2-4 column groups:** blocks rebuilding the same activations made 23 MB of L2 reads for 6.5 MB of weights
  (ExLlamaV3 [#797](https://github.com/turboderp-org/exllamav3/pull/797), open; MTP verify -2.8 %, R9700). Exact. Count L2 bytes against weight bytes in our
  kernels at 2-4 rows: a candidate for part of the missing 2.4 ms. Related: hipfire's no-LDS gate and up (each of 4,096 waves had copied the whole activation
  through LDS: 33 MB from L2 for 8.9 MB of weights; 22.7 to 21.6 us, bit-identical).
- **RDNA4's L2 TLB reach near 600 MiB:** one 1.18 GB read ran at 539 GB/s, the same in 512 MiB slabs at 625 (ExLlamaV3 [#813](https://github.com/turboderp-org/exllamav3/pull/813), open).
  Our output layer is under it; the expert pool spans GBs. Run `tests/vram_bw.sh` over 256 MiB, 1 GiB and 4 GiB spans to see whether 639 GB/s holds.
- **Upstream Radiance #1652** (GGML multi-row decode for 17-48 rows) and **#1672** (the GGUF matrix-core MoE walks only live experts, +4.4 % on their DeepSeek):
  not in 2.13.0. Re-time ours when they land; check now that our prompt expert kernels skip experts with no rows.
- **J=64 token tiles for 512-expert prompts** (boosts [#495](https://github.com/stew675/llama-cpp-rdna-boosts/pull/495)): at about 40 tokens an expert a 32-token
  tile splits most experts in two. Ours is 48 rows (MT=3, tuned): confirms, nothing to do.
- **Exact int8 WMMA prompt experts** (boosts [#499](https://github.com/stew675/llama-cpp-rdna-boosts/pull/499), landed default-on): Flash-Next IQ3_S prompt
  +24.7 % at 512-token batches, KL 0 against llama.cpp's MMQ, activations quantised once a token for gate and up. A measured template for STATUS Next 6.
- **Routed down, two column tiles a block** on prompts, reusing the staged activations (Hy4Flash K-54: down -4.5 % on a 70K prompt). Exact. Medium for `g4r_wmma.hip`.

### Launches and glue

- **One launch for matrices that share an input:** already our 24 Dec lead (boosts #607). New supporting figures: hipfire 1.26x on the shared gate and up pair,
  raw-bit equal, but projected about 1 % of the step (three R9700s, DeepSeek V4); project-maya [#1413](https://github.com/mw00/project-maya/pull/1413) +10 % (CUDA);
  llama.cpp `e251ff1f` (#34307) left it off on a GB10 for no decode gain, and doesn't build it for HIP. Expect about 1 %.
- **Router matvec, top-k and residency plan in one launch** (Strata PR 10818, open): -0.19 ms a verify window, exact. About 0.2 ms here at most.
  Boosts' sorted 64-bit top-k keys: 7.1 to 3.8 us a call ([#141](https://github.com/stew675/llama-cpp-rdna-boosts/pull/141)); their router fold lost 1 % on an R9700 at 256 experts ([#253](https://github.com/stew675/llama-cpp-rdna-boosts/pull/253)).
- **One fence and one atomic a block, not a tile,** in split-K and MoE epilogues (ExLlamaV3 [#755](https://github.com/turboderp-org/exllamav3/pull/755), open): +2.0-3.1 %
  decode, 3 x R9700, Flash-Next. We have three such sites (`g4r_hc.hip`); stock's kernels unchecked.
- **Register-cached RMS norm fused with the preceding hc sum** (ik_llama.cpp [#3087](https://github.com/ikawrakow/ik_llama.cpp/pull/3087), open): a launch a norm, about 96 a step. Stock's norms.
- **hipfire's own command buffer for the whole step** ("retained PM4", [#546](https://github.com/warpfront/hipfire/pull/546) and others): 1.15-1.19x over HIP graphs on
  gfx1201, from waits derived from buffers touched (+2.3 %), 201 redundant cache acquires removed (+1.2 %), trimmed flushes (+2.1-2.6 %). Radiance owns submission:
  an upstream question about which cache acquire and release each chained packet carries. The kernel-arguments-in-VRAM figure STATUS cites (3.0-3.3 %) is one part of it.
- **Batched host-device copies as blit kernels on the compute units** from HIP 7.16 on (vLLM [#65559](https://github.com/vllm-project/vllm/pull/65559)):
  look for `__amd_rocclr_copyBuffer*` in a long-context trace, where experts move most. `hipMemcpyFlagExtPreferCE` keeps them on SDMA.

### Experts in system RAM (IQ3_S, IQ3_XXS, the Coder at 256K)

- **Simulate the expert cache offline from a logged routing trace** (llama.cpp `scripts/moe-cache-tune.py`, `docs/moe-cache.md`) and a frequency-aware
  eviction (ClassLRU, `c4fb5796`, #31233 merged). Exact, no build. A better policy would go upstream with the replayed numbers.
- **Split each layer's missing experts between the CPU and the link by a fitted cost model** (Strata `STRATA_PCIE_BALANCE`, merged as PR 1548). This is the
  right shape to test the CPU-experts lead in; see the contradicted lessons below for why it may still lose here.
- **Host experts at decode, read in place from the pinned pool** (boosts [#266](https://github.com/stew675/llama-cpp-rdna-boosts/pull/266)): Flash-Next IQ3_S on one R9700,
  29.2 to 38.8 tok/s. Placement is Radiance's: an upstream question.
- **Pin the drafter's experts on the card** (RadianceTP4-Lab "Profundus" `1f1115e052`). Only if the MTP head routes to experts held in RAM. Not checked.

### Drafting

- **A context-dependent cumulative-probability cut** (Strata `SPEC_PCUM`, PR 4856, closed unmerged): 0 below 16K, 0.22-0.3 by 48K; +1.5 % sampled. A cheap extra
  arm for the depth sweep at 32K+. Boosts' cut at 0.3 ([#590](https://github.com/stew675/llama-cpp-rdna-boosts/pull/590)) gives a first value.
- **A history-based depth controller** (llama.cpp #27210, closed): reads only past rounds, so safe for sampling. The same PR found snapshot writes a rollback
  could never reach, about 2.6 % a round: check how many GDN states a depth-1 verify writes.
- **RadianceTP4-Lab serves Flash-Next with** `draft-depth: adaptive`, stop 0.88, lag 1, `draft-depth-load: on`, `weight-prefetch: off` (four cards). A starting point for the sweep.
- **Benchmark-only switches that fix the acceptance rate or pick experts at random** (llama.cpp `2bb9bdda`, `bba84088`): separate a step's cost from acceptance
  and caching, a clean way to time depth 2-3.
- Dropped by their own measurements: expert-aware verify depth pricing (Hy4 D-12, D-13: under 1 %); skipping draft rounds past the cut (Hy4 D-07: -9 %);
  lossy deferred verification (FLy: vLLM #53987, maya #1645) is outside a zero budget.

### Accuracy and correctness checks (no speed, but they guard the budget)

- **Two LDS races in int8 WMMA kernels,** one where a template condition compiled out the barrier between two uses of an LDS union (mistral5-nano tensorfold
  [#6](https://github.com/jayleaton/mistral5-nano-r9700-tensorfold/pull/6), open, R9700). Symptom: greedy text changing between runs. Their test: 20,000 launches,
  count differing outputs. A review rule for every reused LDS buffer, and a cheap test.
- **A never-taken runtime branch in a hot loop moved the schedule and cost 16-52 %** (Hy4Flash PR #365, open). Switches inside loops should be template parameters.
- **HIP stream memory operations not reliably ordered against copies on gfx1200/1201** (ExLlamaV3 `02bc4ce`, merged): stale inputs, KL 0.01-0.07 varying run to run.
  Our plugin uses none; check Radiance's host-pool hand-off.
- **Route on the bf16-rounded logits, as the original checkpoint does** (qwen4 tensorfold [#1](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold/pull/1), patch 0008):
  f32 ranking flipped experts near ties. Our logits buffer is bf16; check that the fused router ranks the rounded value.
- **An unordered top-k feeding sparse attention made greedy text unrepeatable** (llama.cpp `d521ac52`, #33007 merged). QSA is Radiance's: two identical single
  requests at 200K should match token for token.
- **The gfx12 occupancy query is wrong twice:** it counts 64 KB of LDS per multiprocessor (Strata, `moe_fused_iq.cu`: 8.80 to 8.18 ms on an R9700 prompt layer by
  sizing the grid by hand), and reports 1 block a WGP for 177-184 VGPRs where 2 fit (ExLlamaV3 `845219f`, -35 % avoided). Check any grid sized from that API.
- **`perf_level=high` holds the R9700 at 2,350 MHz** where auto reaches 2,838-3,260: 14-17 % slower decode (hipfire `3f882195f`). Check which level our server runs at.
- **Graph replay on ROCm leaks about 4 KB of kernel-argument memory per patched node** (ExLlamaV3 #455/#456, ROCm/rocm-systems#10713). Cite it in the upstream ask
  about replayed arguments; check a long run's VRAM.
- **A compiler hoists a WMMA chain's zero accumulator and spills** (vLLM #67226, #72230; llvm-project#216372). Our prompt kernels start chains from zero; compare
  spill counts at the next compiler move. Likewise hipfire found HIP 7.17's SLP vectorizer spilling few-row bf16 GEMVs.
- **An in-process clock probe for benches** (vLLM #67341 `1efb607`): the same binary read 84 or 55 TF/s from one process start to the next on gfx1201.
- **Power readings from eager launches read 12-28 % low** (aiter #7480): sample power inside a chained or replayed loop.

## Already ours, or not for us

| Idea | Source | Why not new |
|---|---|---|
| IQ2/IQ3 signs by `v_perm_b32`, SWAR | llama.cpp #34624, #33207, `f46bc30c`; boosts #530 | `G4R_I8_BITS` (`gg_signp`) |
| DPP and `permlanex16` sums in place of `ds_bpermute` | boosts #110; maya #1164; llama.cpp `8e821c72` | `r4d_wave_sum` |
| No FMA contraction; `-ffast-math` off | boosts #335, #114; llama.cpp `e79e4bf6`; Strata `10a25c305` | `-ffp-contract=off` for the whole plugin |
| Subnormal amax guard in the int8 quantiser | boosts #550; Strata; aiter #9995 (the exact power-of-two form) | `am >= 0x1p-121f` in `gg_stage_i8`; aiter's form is the exact way if it is ever widened |
| Q6_K -32 offset by one permute | boosts #159, #386 | folded into the offset term |
| Activations staged once with their sums; one weight decode for all rows | Strata PR 2058, 3230; maya #1465 | `gg_stage_i8`, `HOLD=3`, the lean kernels |
| Integer accumulator started at `0x4B400000` | Strata `moe_fused_iq.cu` (in production) | proven, judged not worth it (0-2 instructions of 80); Strata's use is a second source |
| Lane's own half of each WMMA operand row on gfx12 | maya `2589293`, #1758 | `g4r_wmma.hip` decodes straight into each half |
| Weights loaded before the chain wait; global pointers with SGPR bases | Ernie55 #16, #9 | from radiance-gguf-pack; `g4r_dev.h` |
| Non-temporal weight reads | Hy4 #366 (+0.57 % slower) | lost here too (B8, 13 Dec) |
| q2_K, q3_K, iq2_s, iq2_xs converted to q8_0 at load for prompts | llama.cpp `9a618ae3` and others; ik #2574 | not allowed: weights are served as published |
| hc weights in fp8 (`RADIANCE_HC_QUANT_E4M3=1`) | RadianceTP4-Lab default for Flash-Next | requantising: not allowed |
| Hottest experts pinned on the card | boosts (24 Dec record) | lost on their measurement; ktransformers' co-activation placement (#2093) is the same kind and has no figures |
| Draft coupled to the request's sample | vLLM #73077 (probabilistic drafts, 1.67 to 1.91 accepted) | ours is better: 66 to 76-79 % accepted |
| One norm per drafter stream | Strata | ours; but see the llama.cpp contradiction below |

## Lessons the pull requests contradict or update

Nothing here was re-measured on our card; each is a reason to re-check a line, not a correction made.

- **LESSONS, Accuracy, "a harmless change moves the text too: KL about 0.003".** Boosts measured **0.0297** for a 1-ulp change of the expert scale order on
  Flash-Next IQ3_S (512 experts), from 4 chunks of prompt logits ([#499](https://github.com/stew675/llama-cpp-rdna-boosts/pull/499)). Our 0.003 is the Coder's (256 experts).
  The floor may depend on the pack and its expert count: measure it again on IQ3_S before judging a shortcut there.
- **New accuracy lesson: an error feeding a discrete choice costs far more than its size.** An error 500 times below a bf16 step raised KL from 0.236 to 0.296
  through near-tie top-k flips that grew with context (Hy4Flash PR #165, closed). It fits our notes on router ties; the router is the place to spend least.
- **LESSONS, "a launch costs 5-6 us before it moves a byte".** Under llama.cpp's graphs the same card shows 2.6-3.2 us a dependent dispatch (boosts #91, #63),
  and hipfire's own command buffer goes further. It is a figure of Radiance's launch path, not of the card.
- **The 24 Dec lead "the CPU computes most of the missing experts" is weakened.** Strata's own R9700 run lost (51.4 tok/s without its CPU pool, 35.6 with 10 threads)
  and it now switches the pool off at 20 GB/s or more of link; hipfire's 16-thread host reached 49.2 tok/s against 64.3 over PCIe, bound by reading host memory at
  about 26 GB/s (#858). Our link is below Strata's line, but we have four cores. Time one expert, then test it as a per-layer split by cost, not as "most experts".
- **NEW-KERNELS 7, "don't split K for narrow int8 decode": narrow it** to grids that fill the card. Inside one block with an LDS reduce, K splits won where the grid
  was under about 2 waves a CU (hipfire #1349, vLLM #67341).
- **NEW-KERNELS 7, "WMMA tiles the token axis at 16, so at verify widths the tile is mostly padding": SWMMAC removes that padding** for up to 8 rows (idea 1).
- **NEW-KERNELS 7, "a conditional prefetch makes the compiler wait for every load": the cause is execz regions,** and a VGPR wave index makes them out of uniform
  checks; the fix is clamped loads and `readfirstlane` (idea 6).
- **NEW-KERNELS 7, staged activations as "part of a 14-30 % gain on sparse expert decode" (saber, ktq): it depends on how many waves copy the same vector.**
  On gfx1201 hipfire's no-LDS gate and up won bit-exact, its LDS-staged form lost 3.5 %, ZINC's lost 13.8 %.
- **LESSONS, "a form that needs more registers usually loses": confirmed** (Hy4 K-06, K-46; ExLlamaV3 `597ad21`; hipfire #505), **with two refinements:** at 96 VGPRs a
  wave32 kernel already has the 16 waves a SIMD the hardware allows, so cutting below 96 buys nothing (hipfire #502); and judge occupancy by the hardware's
  granule, not the HIP API, which misreports on gfx12.
- **LESSONS, "the table-type expert rows wait for arithmetic": refined.** A kernel turns arithmetic-bound as bits drop: Hy4's runs at 92-98 % of bandwidth at 4-bit,
  80-86 % at 3-bit. Boosts' trace splits dense rows by width: 92.7 % of cycles waiting on memory at 1 column, 10.8 % at 7.
- **The drafter norm (`rad_block_mtp_hc.h:216`, attempts 24 Dec "already ours").** llama.cpp moved to one norm over all four streams on 5 December (`0a069810`) and
  reports better acceptance at depth 3, on Qwen4-35B. Radiance issue #1469 measured the opposite on our model at depth 1. "Already ours" should say per model and
  depth, and it needs re-checking before drafting deeper.
- **attempts 23 Dec, "more reading threads: no sign of a gain"** for n-gram rows came from a rough script; llama.cpp's sorted, deduplicated parallel reads gave 2-3x on
  cold prompts. Retest at a real queue depth.
- **LESSONS, "only a single request's text is a gate":** a single request can be unrepeatable too, where an unordered top-k feeds sparse attention (llama.cpp `d521ac52`).
- **attempts 13 Dec / earlier write-offs, "fused MoE step A failed the accuracy gate": the int8 failed, not the fold** (ExLlamaV3 #627 held perplexity at the shared
  expert's own type).
- **attempts 22 Dec, "nobody has `dot2` in an hc kernel": stale** (aiter #9307, merged, gfx1201).
- **STATUS Later 4, kernel arguments in VRAM (hipfire 3.0-3.3 %):** hipfire's larger lever is replaying a whole step from its own command buffer, 1.15-1.19x over HIP graphs.
- **LESSONS, "GPU counters read 0 at `manual`": confirmed,** and `high` also under-clocks the R9700 (hipfire).
- **Confirmed, no change:** non-temporal weight loads lose (Hy4 K-32); grid padding is hidden by chaining (Strata); guessing ahead mostly lost (Strata: experts launched
  straight after the router, 76.0 to 27.5 tok/s on an R9700; vLLM #49321: cross-layer prefetch about 3.4 %); stock-first over one-kernel hc reads (Strata `HC_PERSIST`
  neutral on an R9700).

## `mined.toml`: what to change (not changed here; only `tools/mined.py` writes it)

- **New sources** (none is listed): ExLlamaV3 (`turboderp-org/exllamav3`) first: its ROCm backend has been tuned since October **on R9700s with Flash-Next itself**,
  each PR stating whether bits stay the same. Then llama.cpp (serves `qwen4exp`, our model, since 27 Aug, with MTP, the n-gram table and hc), vLLM (`csrc/rocm/` RDNA4
  kernels; its `Qwen4Exp` is our family), ik_llama.cpp and ktransformers.
- **Read points:** boosts to `2b30c4f4`; hipfire's work moved to its `beta` branch (`8c33317`, 2,186 commits past the `master` we read); RadianceTP4-Lab to `03e1141`.
- **`next` fields:** aiter's "nothing on launch cost" is stale (#9307); saber #16, #18, #19 still open and unchanged, #20 new (submit threads pinned to one core);
  TP4-Lab's list grows by upstream #1652, #1672, #1673, #1681, #1430 (n-gram gather-ahead, being split out), #1561 (prefill chunk chosen from host-tiered traffic).

## Not read

- Codeberg (upstream Radiance, libr4d, radiance-ktq): blocked. PR descriptions and review threads everywhere: not reachable.
- aiter: about 2,100 unmerged PRs from January to November not fetched.
- Large diffs only by title: Strata PRs 8893 and 8894 (RDNA wave32 MoE and verify kernels, 9,852 and 4,738 lines); ExLlamaV3's RDNA sources
  (`exl3_moe_inner_i8_rdna.cuh`, `exl3_gemv_tiles_rdna.cuh`, `routing_gemv_rdna.cuh`), the obvious next read.
- Most PRs in every repository by title only; the parts say which were read in full.
