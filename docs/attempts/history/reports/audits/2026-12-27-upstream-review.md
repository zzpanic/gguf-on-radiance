# Upstream and aligned projects: what changed since the 25 December review (27 December 2026)

Read only. Nothing was built, run, pushed or posted anywhere. Every figure below is the other project's, on its own model and machine; none was run here.

## What "since the last look" means

- The last look was `audits/2026-12-25-upstream-review.md` (PR heads and branch tips dated 24 December 00:00 UTC to 25 December about 11:30 UTC), on top of
  the 24 December mining (`pr-mining/ideas.md`, parts A-G).
- This pass covers every pull-request head and branch tip whose latest commit is dated **25 December 11:00 UTC or later, up to 26 December about 17:20 UTC**,
  in the same 33 repositories (the 25 December list plus every repository named in `mined.toml` or the mining parts that lives on GitHub). The half hour of
  overlap is deliberate.
- Method as before: git only. Commit-only clones (`refs/pull/*/head` and branches at depth 1, no trees), filtered by commit date: 1,913 refs moved
  (SGLang 746, vLLM 475, Strata 205, aiter 153, llama.cpp 121, project-maya 65, hipfire 61, the rest 1-26). In the four large repositories the titles were
  filtered for HIP, ROCm, RDNA, gfx12, R9700, Qwen4, Flash-Next, MTP, n-gram, delta-net, MoE, quant types and wave/LDS words; in the others every title was
  read. About 45 PRs were then read by commit message, and about a dozen by diff. No PR descriptions or review threads were read.
- "Ours" claims were checked against branch `radiance-2.13-20261223` of gguf-on-radiance-private (`a0e428d`) and the project files.

## Ranked findings

| # | Project, link | What it does | What it means for us | Cost to find out |
|---|---|---|---|---|
| 1 | aiter [#10299](https://github.com/ROCm/aiter/pull/10299), [#10298](https://github.com/ROCm/aiter/pull/10298) (open, 26 Dec); stock Radiance's `r4d_hc_bf16.hip` as RadianceTP4-Lab carries it | aiter: LDS stores were left in flight across a raw `s_barrier` on RDNA (non-deterministic sums on gfx1151); separately, hand-encoded `s_waitcnt` immediates used the GFX9 bit layout on gfx11/gfx120x and under-waited LDS | **A missing upstream fix in our copy.** Our `lds_barrier` (`r4d_common.h`) emits `s_wait_dscnt 0` before the barrier because "on gfx1201, LLVM omits s_wait_dscnt 0 for a local-only fence". Our `hc_lds_barrier` in `g4r_hc.hip` (copied from stock at 2.9.0) has the same fence pair **without** that wait. Stock's `hc_lds_barrier` has since gained it (seen in TP4-Lab's 2.13-based libr4d). Our hc rows are off by default (`G4R_HC=0`), so served text is not affected; `G4R_HC=1` and `2` test runs are. The `s_waitcnt` layout bug does not reach us: our waits are written as mnemonics, which the assembler encodes | None to fix: add the wait in the next batch of plugin edits, or take our hc rows out as STATUS Later already plans. One ISA listing confirms whether the wait is missing today. This is the first item of STATUS Later's "read what Radiance changed since 2.9.0 in `g4r_hc.hip`" |
| 2 | RDNA boosts r633 ([#636](https://github.com/stew675/llama-cpp-rdna-boosts/pull/636) integrated 25 Dec) | The occupancy-attribute change from the last review, now measured on **gfx1201**: the 9-16 column WMMA kernel at 9 waves a SIMD (6 for Q6_K) gained **14.7-15.2 %** at pp9/12/16, same bits. The **1-8 column dot kernel at 6 waves lost 2-8 % on gfx1201** and gfx1151, so it stays RDNA3-only | **Lowers last review's finding 3.** Our 2-4 row dense and expert kernels are dot kernels, the shape that lost on this card. The win is in matrix-core kernels at 9-16 rows; our dense decode kernel takes up to 48 token rows (`kGgDecodeRows`) before the WMMA kernel does, so no dense kernel of ours sits where it won | The `tests/quick.sh` try at 2-4 rows is still minutes, but expect a loss. Worth more: one try of `amdgpu_waves_per_eu` on `gg_wm_kernel` at prompt shapes, where the WMMA side won |
| 3 | RadianceTP4-Lab [#10](https://github.com/Pearcenator/RadianceTP4-Lab) (merged to its main 26 Dec), Radiance core `core/device/aql.cpp`; Strata [#11835](https://github.com/Niko1221/Strata/pull/11835) (open) | TP4-Lab: on gfx1201 the HDP flush is acknowledged by a read of a VRAM word on its own cache line instead of the HDP register (A01 is a separate IQR fix); on **replay**, packet headers are now published only after the HDP flush (A02); stale chain records in recycled slots are cleared (A03). Strata: on amdgpu older than 7.3.8 **with resizable BAR**, the GPU's TLB isn't flushed after `hipMemUnmap`, so a remap at the same address reads stale pages | Both matter only once kernel arguments sit in VRAM, which is what STATUS Next 2 (Above 4G Decoding, `RADIANCE_AQL_HOST_KARGS`) would turn on. Today the 256 MiB window keeps arguments in host memory and chaining off (SERVE.md). A replayed step reading arguments before they land would look like rare wrong text, not a crash | Before that boot: read stock 2.13's `aql.cpp` for the HDP readback and the replay header order (codeberg is closed to this session, so it was read only in TP4-Lab's copy), and note the host's amdgpu version. If stock lacks A02, an upstream issue with TP4-Lab's commit as the reference |
| 4 | project-maya [#2256](https://github.com/mw00/project-maya/pull/2256) (open, 26 Dec) | In a WMMA kernel the compiler decoded all 8 slices first and ran the 8 `v_wmma` last, so 128 VGPRs of operands were live at once; `sched_barrier` did not hold the order. An empty volatile `asm` on the accumulator after each matrix op keeps one slice's operands live at a time. Same bits | Our prompt kernel `gg_wm_kernel` (`g4r_wm_body.inc`) and the int8 expert kernels decode slabs ahead of their matrix ops. Lessons say "a form that needs more registers usually loses"; this is the compiler adding registers we didn't ask for. Fits STATUS Next 4 (a ceiling for prompt kernels) | Minutes: in the listing, look at where the `v_wmma` sit against their decodes and at the VGPR count per kernel. Only if they bunch up, one pinned form on the bench |
| 5 | Strata [#11698](https://github.com/Niko1221/Strata/pull/11698), [#11685](https://github.com/Niko1221/Strata/pull/11685) (open, 25 Dec; NemoChonk on HIP) | Expert GEMV forms existed for 1-4 token rows only, so 5 rows fell to a slower path: "T=4 to 5 latency cliff", fixed by MT=5 and MT=6 forms. #11685: a 128-thread verify grouper saved 1.04 ms a window | A third instance of mining idea 4 (a row count that costs more than the next one up). Our expert steps chain up to 8 rows (`G4R_MOE_CHAIN_ROWS`); which counts have their own form wasn't checked here | Already planned as the 1-8 row sweep of step time (mining idea 4); this adds 5 and 6 rows as the place to look first |
| 6 | RDNA boosts r635 ([#639](https://github.com/stew675/llama-cpp-rdna-boosts/pull/639), integrated, default on); Strata [#11696](https://github.com/Niko1221/Strata/pull/11696), [#11778](https://github.com/Niko1221/Strata/pull/11778); project-maya [#2260](https://github.com/mw00/project-maya/pull/2260); Strata [#11838](https://github.com/Niko1221/Strata/pull/11838) | The depth rule from earlier acceptance only (last review's finding 4) is now RDNA boosts' default. Strata guards its step-cost averages against one-time graph-capture spikes and can run on fixed cost estimates for reproducible schedules. maya logs score against acceptance and calibrates a draft temperature offline. Strata #11838 sharpens the draft distribution for sampled verification, which stays exact for any scale | All four are inputs to STATUS Later 2 (adaptive MTP up to depth 3): a cost table must skip capture spikes, and logging score against acceptance needs no build (same as mining idea 11) | No kernel work; settings and logging when that item starts |
| 7 | RDNA boosts r646 ([#651](https://github.com/stew675/llama-cpp-rdna-boosts/pull/651), integrated, default on for RDNA4) | The 512-expert router and the shared expert's down projection in one launch, now for IQ4_NL and Q5_0 down weights, bf16 routers and 1-4 token rows; measured on Qwen3.8-Flash-Next IQ3_S on two R9700s, same bits: +0.2 % at one row, +0.7 % with MTP-4 | Applies to our 512-expert IQ3_S pack only (the Coder has 256). Close to mining idea 12, but the gain is small | Low; an upstream note at most, since both ops are Radiance's |
| 8 | Strata [#11836](https://github.com/Niko1221/Strata/pull/11836) (open) | Text changed between 1-row and 2+-row steps because `-ffp-contract=fast` contracted the same sums differently in each kernel; fixed with explicit `fmaf` everywhere | **Already ours:** we build with `-ffp-contract=off` and write `__builtin_fmaf` by hand (`CMakeLists.txt`). Worth one line in the chain-of-kernels check (STATUS Next 7) for Radiance's own kernels, which we don't build | None |

## Smaller items

- **RadianceTP4-Lab:** `81ed2a9` measured `expert-fast-adapt: true` thrashing `expert_tiered` placement on four R9700s (+34.6 % with it off). Radiance leaves it off
  by default and our configs don't set it. `75965e6` reverted its own 8-wave delta-net prompt scan, a "same bits" LDS redesign that corrupted live decode: not stock
  code, but a reminder that a bench at one shape doesn't clear an LDS layout. #19, #17, #18: spill and LDS-staging work in kernels we don't use (all-reduce, MLA,
  MXFP4). #21: a non-blocking default for the n-gram (Engram) read-ahead wait, removing a 50 ms tail; DeepSeek-V4.1's path, not Flash-Next's.
- **vLLM** [#75734](https://github.com/vllm-project/vllm/pull/75734): a MoE kernel gave wrong output when another stream or process shared the GPU (one workspace
  per device). #77950: GQA verify attention sums the bf16-rounded weights in the softmax denominator, so the rounding cancels; attention is Radiance's, an
  accuracy-budget note. #77593: a tuned INT4 MoE table for Qwen4-35B on an R9700, not our format.
- **SGLang** #61804: KV rows padded on gfx115x to avoid cache-channel aliasing, the same family as mining idea 17 (row pitch at a power of two).
- **project-maya** #2268: dense IQ and K-quant matrices dequantised to bf16 at load, 4.6x prompt speed on two RTX 3090s. Ruled out here: weights are served as
  published (AGENTS.md).
- **hipfire:** #1464 (row-exact, last review's 7) moved only by a rebase. #1449 and #1456 are its own Qwen4 formats (Q8G256, sub-4-bit QTIP codecs on gfx1201).
  Its changelog's HIPF-1837 is our own lesson again: a positive control that matched by chance at one size could never fail.
- **ExLlamaV3** dev merged #797 (shared prologue across column groups at MTP verify, -2.8 % on an R9700), listed as open in the mining.
- **inference-optimisation-skill** #51: check driver and engine versions before tuning. Ours already starts with the memory-speed check.
- **Nothing for us:** llama.cpp (Vulkan, Metal, CUDA, CPU and quant-format work; #34121 is Vulkan IQ2/IQ3 on RDNA2), ik_llama.cpp (CPU and CUDA), the rest of
  aiter (gfx1250, gfx950, gfx942, and Triton attention tuning for gfx1201, which we don't run), KTransformers, fitq (converter), the second tensorfold repo (#8,
  a race in its own sparse attention), and Code000's forks, radiance-gguf-pack, nib, saber-engine, redgum, QualityBench, which didn't move.

## Last review's items, where they stand

- 1 (host pools capped at 4), 2 (shuffle inside a divergent branch), 5 (pinned memory and the TTM limit), 8, 9, 10: no new commits; still checks to run.
- 3 (occupancy attribute): now measured on gfx1201, see finding 2 above. 4 (depth from earlier acceptance): integrated by RDNA boosts. 6 (llama.cpp bf16
  activations, #33975): moved 25 Dec, still open. 7 (hipfire row-exact): rebased only.

## What couldn't be reached or checked

- **Codeberg** (upstream Radiance, libr4d, radiance-ktq) and **Hugging Face** are refused by this session's network settings. Stock Radiance was read only
  through RadianceTP4-Lab's copy, so "stock has the wait" (finding 1) and "stock may lack A02" (finding 3) are about that copy.
- PR descriptions, review threads and benchmark comments (git carries none of them). Figures come from commit messages and the notes files PRs add.
- In the four large repositories a relevant PR with a plain title could be missed by the title filter.
- None of the "ours" claims was tested on the card: the barrier wait (1), the WMMA order (4) and the row-count cliff (5) are listings and sweeps to run.

## For the PC's test queue (the maintainer decides)

1. **No card needed:** one ISA listing of the current build: `hc_lds_barrier` for `s_wait_dscnt` before `s_barrier` (finding 1), and the order of `v_wmma`
   against their decodes in `gg_wm_kernel` and the int8 expert kernels (finding 4).
2. **Before the resizable-BAR boot (STATUS Next 2):** read stock 2.13's `aql.cpp` for the HDP readback and replay header order, and note the host's amdgpu
   version (finding 3).
3. **When the 1-8 row sweep runs:** look at 5 and 6 rows first (finding 5), and drop the 2-4 row occupancy try down the list (finding 2).
