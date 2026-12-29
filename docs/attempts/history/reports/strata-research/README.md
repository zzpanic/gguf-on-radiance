# Strata and the fastest single-card speeds for Flash-Next Coder (research, 24 Dec 2026)

Research only: nothing was built or run on the card. Strata was read at commit `b931c3063` (23 Dec 2026) of
[Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT), cloned into an empty folder and read, not built. Every figure
below is someone else's, on their machine and their prompts, unless it says "ours". Our figures are from
`docs/RESULTS.md` and `/mnt/project-files/shortcuts/inventory.md` (the v0.1.5 trace of 23 Dec).

## The short answer

- **Strata is the right name.** It is an MIT engine by Niko1221 for running Flash-Next and other big MoE models on one
  consumer card plus system RAM, on NVIDIA, AMD, Intel and Apple. It runs the same ISTA-DASLab GSQ-RCO Coder IQ1_M file we serve.
- **The fastest public single-card figure for the Coder is Strata on an RTX 5090: 172.3 tok/s** (a community run on
  llm-bench.io, 26 Oct). The fastest for the full Flash-Next is also Strata on an RTX 5090: 171.7-181.2 tok/s (IQ3_XXS, greedy).
- **That speed is the card, not a shortcut.** An RTX 5090 moves memory about 2.8 times as fast as an R9700 (1,792 against our measured
  639 GB/s). Per unit of memory speed we are about twice as efficient: 118.4 tok/s on 639 GB/s against 172.3 on 1,792.
- **On an R9700, Strata is slower than us:** its Coder decode on an R9700 was about 51-60 tok/s (old versions, 0.1.30-0.1.31), its full
  Flash-Next 87-102 tok/s. Ours is 118.4. No faster public R9700 figure for this pack turned up.
- **Strata's main advantage is more tokens a step, not faster steps.** On greedy code it drafts up to 4 tokens with the model's own
  draft head, plus copies from the prompt, and checks up to 8 at once: about 2.5 tokens a step on the 5090, about 4 on an R9700 needle
  test, against our 1.84. Deep drafting pays there because each extra token row in a step is cheap (about 1 ms on an R9700, for a
  smaller model). Ours costs about 4 ms, which is why depth 2 and 3 lost here on 13 Dec.
- **Its lossy shortcuts are all off by default,** and the ones with a measured cost are over our remaining budget (about 0.004 KL of
  0.015). The two worth taking from it are exact or nearly so: cheaper extra rows (then deeper drafts), and an exact screen for the output layer.

## 1. Peak single-card speeds reported for this pack

Decode, one request unless marked. "Greedy" means temperature 0; most of Strata's own reports are greedy, with a 256-token cap and
code-explanation prompts that the prompt-copy drafter suits well. Our BetterBench figure is a weighted mix of eight kinds of text.

| Engine | Card | Pack | Decode, tok/s | Conditions | Source |
|---|---|---|---|---|---|
| Strata | RTX 5090 32 GB | Coder IQ1_M | **172.3** | 131K context, thinking on, the tool reported temperature 1, top_p 0.95, top_k 20; draft settings, prompt length and output length not given | llm-bench.io community run, 26 Oct ([run](https://llm-bench.io/benchmarks/cmvp6e3so000u01la94ncayf7)) |
| Strata | RTX 3090 24 GB | Coder IQ1_M | 137.7, 133.7 | 256K and 64K context, no settings given | llm-bench.io community runs, 23 Nov |
| Strata 0.1.31 | RTX PRO 4500 32 GB | full Flash-Next IQ3_S | 106-124 | greedy, 32-core host | Strata `docs/bench-results/2026-10-01-community-rtx-pro-4500` |
| Strata 0.1.39 | RTX 5090 32 GB | full Flash-Next IQ3_XXS | 171.7 / 181.2 / 178.3 at 4K / 32K / 128K prompts | greedy, 256 tokens, draft depth 4 plus prompt copies (window up to 8), 97-99 % of routed experts on the card, 155 of 220 drafts accepted | Strata `docs/bench-results/2026-10-04-community-rtx-5090-9700x` |
| Strata 0.1.39 | RTX 5090 32 GB | full Flash-Next IQ3_S | 161-171 | the same | `.../2026-10-05-community-rtx-5090-9700x-iq3s` |
| Strata 0.1.40 | **R9700** | full Flash-Next IQ3_S | 87.6-101.9 | two EPYC 9334, 503 GiB RAM | `.../2026-10-08-community-r9700-linux` |
| Strata 0.1.38 | **R9700** | full Flash-Next IQ2_XS | 87.5-99.8 | Windows, greedy | `.../2026-10-03-community-r9700-windows` |
| Strata 0.1.30-0.1.31 | **R9700** | Coder IQ1_M | about 51-60 | old versions | Strata `docs/AMD_HIP.md`, its speed history table |
| NInfer v3 (WaveCut's build) | L40S 48 GB | Coder IQ1_M, same blocks | 34.7-80.4 | no drafting | [model card](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M-NInfer-v3) |
| **Radiance + our plugins (ours)** | **R9700** | **Coder IQ1_M** | **118.4; 156.2 total with two requests** | BetterBench, MTP depth 1, coupled drafts | `docs/RESULTS.md` |

- A press piece calls Strata "100 tok/s on an RTX 4090" for the full model; it names no quant or settings, so it is left out.
- The llm-bench runs have no engine settings on their pages, so they can't be repeated. Strata's own docs say its draft head runs
  only for greedy requests unless coupled drafting is turned on, so a sampled run there may have had prompt-copy drafts only. Not checked.
- **What a figure means across cards:** the Coder reads about 6.2 GB a two-row step. That is a floor of 9.7 ms on our card and about
  3.5 ms on an RTX 5090. Strata's 5090 step (about 14.6 ms for 2.5 tokens) is four times its floor; ours (15.5 ms) is 1.6 times ours.

## 2. How Strata decodes

In plain words first: the card keeps the busiest experts and everything used for every token; all experts sit in system RAM; the
processor works out the experts the card doesn't hold, at the same time as the card works; the draft head guesses a few tokens
and the whole model checks them at once.

| Part | What Strata does | Exact? |
|---|---|---|
| Launches | Each "verify window" (1 to 8 token rows, up to 16 for prompt copies) is captured once as a CUDA or HIP graph per row count and replayed. On NVIDIA sm_90+ an opt-in adds programmatic launch overlap. A persistent per-layer kernel for the linear-attention chain exists for RDNA3/4 (`STRATA_MEGAKERNEL=1`, opt-in, no published gain) | exact |
| Dense rows | Wave32 GEMV forms with many small fusions, on by default on gfx12 after one-at-a-time served tests: attention scores one cell a thread, several wave sums in one butterfly (`TSUM`, +1.9 %), fused shared-expert and KV append launches, the q8 activation copy written by the producing kernel. `STRATA_HIP_FAST_DEC` (wave32 GEMVs, not bit-identical) is on for gfx12 Flash-Next | mostly exact |
| Experts on the card | One weight decode for all the window's rows that picked an expert; the rows' activations staged in LDS (`EXPDEC`, +0.6 % on an R9700); codebooks in LDS | exact |
| Experts not on the card | The CPU computes most of them in place, in RAM; part go over PCIe, the split refined from the measured CPU rate (`pcie_frac`). An expert cache keeps the most used, and swaps as the conversation goes | CPU rows round differently (KL 0.0013 on IQ3_S) |
| Hyper-connections | bf16 by default; opt-in int8 with a scale per 32 values (`STRATA_HC_REQ8`) | opt-in is lossy |
| Output layer | For greedy requests, in its R9700 Qwen4-35B path (extended to RDNA3.5/4 on 16 Dec), an exact screen: a 4-bit copy of the output layer scores every token with a strict upper limit for each 16-row tile (Cauchy-Schwarz on the leftover error); only tiles that could still win are computed from the real weights. On an R9700 (Qwen4-35B, 16-row windows) the head went from 2.78 to 0.77 ms. It adds about half the head's size in VRAM | exact for the argmax |
| KV and attention | int8 KV above 4K by default, the oldest part streamed from RAM past 64K; the model's own sparse attention block picker on matrix cores above 28K tokens (KL 0.0018, mean, on 30-96K prompts) | int8 KV lossy; picker lossy above 28K |
| Drafting | Model's draft head to depth 4, stopped at the first draft the head is under 50 % sure of (`--spec 4 --spec-min-p 0.5`); prompt-copy drafts (`lookup`) widen the window by up to 2, or to 12 on CUDA for file rewrites; an n-gram suffix index on the GPU and tree verification on the R9700 (Qwen4 only for now). Sampled requests: rejection sampling and coupled drafts exist but are opt-in | exact for greedy; sampled is exact in distribution |
| Prompt | int8 matrix-core expert kernels (+16-20 % on an R9700, IQ3 packs), the CPU takes experts few tokens route to, 32K chunks | lossy, prompt only |

The R9700 work on Strata in December went into Qwen4-35B-A3B, not Flash-Next. Its step times show what a cheap extra row looks like on
our card: 13.6 / 17.9 / 21.0 / 25.7 ms for 4 / 8 / 12 / 16 token rows, about 1.0 ms a row (commit `f76f043db`, 13 Dec). That model is
smaller, so the figure is a direction, not a target.

## 3. Each shortcut: speed, accuracy, and whether it carries over

Our numbers: step 15.53 ms at two rows, floor about 9.7; 1.84 tokens a step. Coder KL budget 0.015, about 0.011 used.

| Shortcut | Strata's measured gain | Accuracy cost | Exact? | Carries to Radiance on gfx1201? |
|---|---|---|---|---|
| **Deep drafts (4) with a confidence stop, on cheap extra rows** | the main reason for 2.5-4 tokens a step | none on greedy; sampled exact in distribution | exact (in Radiance depth also moves attention's last bits: near-exact) | **Yes, but only after rows get cheaper.** Our extra row costs about 4.0 ms against a 1.6 ms floor. Calculated, not measured: at 4.0 ms depth 3 gives about 104 tok/s (it lost on 13 Dec); at 2.5 ms about 128; at 1.6 ms about 148, **+25 %**. Assumes acceptance 0.77, then 0.65, then 0.6 for each further draft and 0.55 ms a draft pass. This is STATUS "Later" 1 and 2 and the drafting-push branch |
| **Exact screen for the output layer** (bit-plane head) | R9700: 2.78 to 0.77 ms for 16 rows (Qwen4) | none for the argmax | exact | **Yes, small.** Our head is at its full-read floor (0.84 against 0.82 ms), but a screen reads only about two thirds of the bytes: about 0.25 ms a step, **1.5 %**, for about 335 MiB of VRAM. Sampled requests need it for the top 20 rather than the top 1; our draft rescoring needs 8 exact rows more. Already noted as open in `attempts/2026-12-19-levers.md`. The extra copy is derived from the weights; whether that fits "weights served as published" is the maintainer's call |
| **Hyper-connections in 8 bits** (`STRATA_HC_REQ8`; stock Radiance's E4M3 `hc8m` is the same idea) | -0.2 / +2.2 % on two NVIDIA cards whose experts sit in RAM (the gain was more expert room) | "rounding level", no KL published | lossy | **Possible, needs the maintainer's yes** (`rewrites.toml`). Our hc tensors are 1.29 GB of bf16: in 8 bits about 0.57 GB fewer a step, at most about 0.9 ms, likely 0.5-0.9 (**3-6 %**), and stock's fast fused hc forms are written for E4M3 only. KL unknown: measure first |
| **Skip missed low-rank experts** (`STRATA_ROUTE_TAIL_SKIP=7`, off by default since 0.2.17) | +29 % decode (RTX 5090, UD-Q4_K_XL, experts in RAM) | **KL 0.0126** against exact routing, 97.3 % same top token | lossy | **No for the Coder:** about three times our remaining budget, and at short context nearly every Coder expert is on the card, so there is little to skip. Maybe IQ3_S at long context. Inventory row "Drop only experts in RAM, below a weight" |
| **Router prefers experts on the card** (`STRATA_ROUTE_PRIOR=1.5`, off by default) | +15 % prose, +37 % code on a 12 GB card | agent tasks 4.5 of 10 passed against 5.6, repetition; 2.0 broke code | lossy | **No:** it fails long agent work, which is what the Coder is for. Inventory row "Cache-Prior" |
| **CPU computes missing experts** | IQ3_S on an R9700: 86 to 95 tok/s at 8K, 67 to 84 at 32K (many-core hosts) | KL 0.0013 | lossy (other rounding) | **Little for the Coder:** nearly all its experts are on the card at short context, and our host has four cores. Inventory row already says: time one expert first |
| **Approximate late layers on long prompts** (`STRATA_KVA`, off by default) | prompt +12-28 % | decode -11 % after it; dropped facts at the wider setting | lossy | **No** |
| **Prompt-copy drafts up to 12 rows** | file rewrites +11-14 %, other text within 1 % | none | exact | **Small:** file edits are 0.1 of BetterBench's weight (about +1 % at best), and our history lookup lost on 13 Dec. Only after rows get cheaper |
| **int8 KV cache** | on by default above 4K | lossy | lossy | **Already ours** (`i8`) |
| **Coupled and rejection-sampled drafts** | "not faster in a way that holds up" on their cards | exact in distribution | exact | **Already ours** (`draft-coupling: on`, 76-79 % accepted) |
| **int8 matrix cores for prompt experts** | +16-20 % prompts, R9700, IQ3 packs | small (first-token KL "no worse") | lossy | Already in the inventory as open |
| **Many small exact fusions** (TSUM, EXPDEC, fused launches) | +0.6 to +1.9 % each on an R9700 | none | exact | Mostly already ours or tested here; `TSUM` rejected (our sums are DPP already) |

## 4. What this means for the speed-against-accuracy options

From this research alone, ranked by what each buys for what it costs:

1. **No accuracy cost, the biggest gain: make each extra token row cheaper, then draft to depth 2-3 with a confidence stop.**
   About +25 % if a row reaches its floor (calculated). Strata shows the shape on an R9700 (about 1 ms a row on a smaller model).
2. **No accuracy cost, small: the exact output-layer screen.** About 1.5 %, costs about 335 MiB of the card.
3. **Small, unmeasured accuracy cost: hyper-connections in 8 bits.** 3-6 %, needs the maintainer's yes and a KL score.
4. **Not worth it for the Coder:** skipping experts, biasing the router, CPU experts, approximate prompts. The two with a measured cost
   (0.0126 KL; lost agent tasks) are each larger than the whole budget left.

## What wasn't checked

- None of Strata's figures were repeated, and none of the llm-bench runs give settings.
- Strata's Flash-Next per-row step costs on an R9700 aren't published; the 1 ms a row is from Qwen4-35B-A3B.
- The acceptance rates for deeper drafts in section 3 are assumptions, not measurements on the Coder.
- Whether Strata's sampled runs used the draft head at all.
- Strata's source was read in its docs, defaults tables, commit notes and kernel headers; the kernels themselves were not read line by line.

## Sources

- Strata repository: https://github.com/Niko1221/Strata (read at `b931c3063`): `README.md`, `docs/DETAILS.md` (speed tables, "Speed settings",
  route tail skip, route prior, draft layer, sampling), `docs/HOW_IT_WORKS.md`, `docs/KVA.md`, `docs/EXPERTDEC.md`, `docs/AMD_HIP.md`,
  `docs/COMMUNITY_BENCHMARKS.md`, `docs/bench-results/*`, `engine/src/core/arch_defaults.cpp`, `engine/include/strata/core/gfx12_extra.hpp`,
  `engine/src/kernels/cuda/vhead_bitplane*.cu*`, `megakernel_gdn.cu`, `rdna_gr.cu`, `tree_verify_kernels.cu`, `r9700_suffix_sam.cu`;
  commits `f76f043db`, `40278954e`, `d31256b79`.
- llm-bench.io, Coder IQ1_M: https://llm-bench.io/models/qwen3-8-flash-next-coder-iq1-m and the RTX 5090 run https://llm-bench.io/benchmarks/cmvp6e3so000u01la94ncayf7
- NInfer Coder build: https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M-NInfer-v3
- Ours: `docs/RESULTS.md`, `docs/STATUS.md`, `docs/attempts/2026-12-13-kernel-switches.md`, `docs/attempts/2026-12-19-levers.md`,
  `docs/attempts/2026-12-24-kernel-experiment.md` (private repository); `/mnt/project-files/shortcuts/inventory.md`; `/mnt/project-files/drafting-push/README.md`.
