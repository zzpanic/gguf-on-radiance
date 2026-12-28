# 28 December 2026: speedups others found or shipped since the 27 December review

Patrick's ask: mine the references for speedups people have found or implemented that are new to us. Read in the cloud, with no card and no build.
**Every figure here is the other project's or paper's, on its own model and machine, unless it says otherwise.** None was run here: a figure is a reason
to test, not a result. Our own times are the PC's B fastest trace of 26 December (13.6 ms a step, one request, two token rows) and the step table of the
lossy-and-exact record of 27 December (`docs/attempts/2026-12-27-lossy-and-exact.md` on branch `claude/project-thread-fcky5r`).

## What was read, and how far

Outcome: About 1,550 pull-request heads and branch tips that moved between 26 December 17:00 UTC and 28 December 01:30 UTC in 33 repositories, about 45 of them read by message or diff, plus 12 papers and the six sources `mined.toml` lists as moved

- **The window** starts where the 27 December review (`audits/2026-12-27-upstream-review.md` in the project's shared folder) stopped, about 26 December
  17:20 UTC, with 20 minutes of overlap, and runs to about 28 December 01:30 UTC.
- **Repositories:** the same 33 as that review: every GitHub source in `mined.toml` and the mining parts, plus vLLM, SGLang, llama.cpp, ik_llama.cpp,
  ExLlamaV3, KTransformers and aiter. Git only: `refs/pull/*/head` and branches at depth 1, commits without trees, filtered by commit date. In the five
  largest (vLLM, SGLang, llama.cpp, aiter, Strata) only the newest 2,500-4,000 pull requests were fetched, so an old pull request updated in the window
  could be missed there; their titles were then filtered for AMD, RDNA, gfx12, Flash-Next, MTP, n-gram, delta-net, MoE, quant-type and kernel words.
  In the others every title was read.
- **The moved `mined.toml` sources** (fitq, RDNA boosts, project-maya, RadianceTP4-Lab, redgum, Strata) were read by their default branch's log in the
  window and their pull requests; QualityBench (never read) didn't move.
- **Papers:** searches for MoE speculative decoding, verification on hybrid delta-net models, lossless bf16 weight formats, hyper-connection kernels and
  RDNA4 kernels. Read by abstract or by a fetched summary of the paper's text, as each row says.
- **Checked against ours:** branch `final-20261226` (`67c2e66`): [SHORTCUTS.md](../SHORTCUTS.md), [NEW-KERNELS.md](../NEW-KERNELS.md),
  [REFERENCES.md](../REFERENCES.md), `docs/attempts/`, and the plugin's source where a claim needed it.
- **Not reachable:** Codeberg by git (upstream Radiance, libr4d, radiance-ktq) and Hugging Face refuse this session. A web fetch reached one
  radiance-ktq pull request page but not upstream Radiance's list, so stock Radiance was again read only through RadianceTP4-Lab's copy of 2.13.

## The new speedups, ranked

Outcome: One exact lead could give the 8-bit hyper-connections' speed with no loss, if a check of the Coder's own weights finds them on a 6-bit grid; the rest are an exact draft cut by expert count, a lossy expert reuse for IQ3_S, and three smaller exact forms

Ranked by what they could give back against what they cost to find out. *Exact* = the same bits; *lossy* = changes the calculation. "Step" is a
13.6 ms step of B fastest unless it says otherwise.

| # | Speedup | Where it was found | Exact or lossy | Gain against the Coder's trace | What it takes to try |
|---|---|---|---|---|---|
| 1 | **The hyper-connection weights stored as 6-bit integers with a scale per 16, used only where every value converts back to the same bf16 bits.** Strata found that Qwen4's bf16 hyper-connection up weights fit such a grid exactly, tensor by tensor (its packer refuses a tensor if one group of 16 fails, including the sign of zero), and reads 6.75 bits a weight instead of 16 | Strata [#11970](https://github.com/Niko1221/Strata/pull/11970) (open, 27 Dec), commit `c461a2d57`: `engine/sycl/src/qwen4_hc_up_q6.hpp`, `docs/INTEL.md` | **exact** (checked value by value at load) | The hyper-connections read 1.27 GB a step. With the 8-bit weights (lossy, waiting for the maintainer) they take 0.75 + 0.24 ms against a floor of 1.0; in bf16 the floor is 1.99. If the Coder's tensors fit, this gives about the 8-bit speed, **about 0.9 ms (6-7 %) over the exact set A, with none of the KL of 0.0027 that the 8-bit weights cost.** If only some fit, a share of that | **First, a CPU script over the pack's hyper-connection tensors** that counts the groups that round-trip (minutes on the PC, no card; the GGUF isn't in the cloud). Our 19 December exponent study (entropy 2.7-3.3 bits of 8, [levers](2026-12-19-levers.md)) is consistent with such a grid but doesn't prove it. Only if most fit: the maintainer's decision, since AGENTS.md lets an `exact` entry in `rewrites.toml` keep only the same width, and this is narrower; then a kernel (our `G4R_HC` rows or an upstream issue, since stock's are served) |
| 2 | **Cut a draft by the experts it would add.** Verification runs the first layer through its router for the extra draft token, and keeps the token only if it doesn't bring in too many new experts; only kept tokens go through the rest of the model. The output is the model's own (a token cut is only a shorter draft) | [HybridSpec](https://arxiv.org/abs/2611.04055), arXiv 2611.04055, on Qwen3.5/3.6-35B-A3B, which mix delta-net layers and experts as Flash-Next does (A100). Supported by [Routing the Speculation](https://arxiv.org/abs/2612.32635), arXiv 2612.32635: a verify step's cost follows the count of distinct experts, not of tokens (fit R² 0.78 to 0.92 on Qwen3-30B-A3B) | **exact** | Their routing cut alone: 1.06x. Here a second token row costs about 4 ms, mostly its new experts, and on IQ3_S each expert not on the card is a 0.18 ms copy, so the cut should pay more there. A guess: 2-5 % on the Coder with one request, more on IQ3_S | **No build first:** from a routed log (`G4R_ROUTE_LOG`, `tools/route_study.py`), how many new experts the second row brings in each layer, against whether its draft was accepted. If high counts go with rejections, the rule is Radiance's scheduler: an upstream issue, or a host change in `qwen4exp_gguf` |
| 3 | **Inside a verify window, give each token its core experts and reuse experts already fetched for the window** before taking new ones, weights renormalised ("CoPrune") | [LuckySpec](https://arxiv.org/abs/2612.19204), arXiv 2612.19204: Qwen3.8-125B (512 experts, top 10, as IQ3_S) on one RTX PRO 6000, +19-20 % with the same benchmark scores; Qwen4-35B-A3B in Strata on a 24 GB L4, +5.9-12.3 %, and 86 % fewer PCIe misses with a small expert cache | **lossy**: changes which experts run, so it is an *experts* error, a tolerant step by the 27 December map; it rests on the router's choice, which isn't | On the Coder, almost nothing: its experts are on the card. **On IQ3_S, the lever for its 8.5 ms of expert copies**, which no kernel can reach | No build first: simulate CoPrune on a logged route of IQ3_S with `tools/route_study.py`: the weight dropped (the error's size before renormalising) and the copies saved. Then priced as the 27 December record prices fewer experts |
| 4 | **The dense one-token rows that share an input in one persistent launch,** one block a compute unit, each lane's activations decoded once a launch and each block's scales once, every row's bits kept | project-maya [#1413](https://github.com/mw00/project-maya/pull/1413) (open, 28 Dec), `glm_dense_mv.cuh`: decode 40.8 to 45.4 tok/s, KL 0 (CUDA, GLM); Strata [#11941](https://github.com/Niko1221/Strata/pull/11941): two and three bf16 rows of 1-8 tokens sharing an input, and the norm folded into the next row, in one launch (no figure) | **exact** | Our "one launch for matrices that share an input" is open at 0.45 ms at most, 0.1 likely ([SHORTCUTS.md](../SHORTCUTS.md)). maya's form adds the persistent grid and the decode-once, closer to `G4R_GV_HOLD`. The dense rows have about 1 ms left above their floor (output projections 0.68, `qkv` 0.19, gate 0.10): **perhaps 0.2-0.5 ms** | A form on `tests/form_bench.sh` for the 12 same-type `qkv` pairs and the 16 shared-expert pairs, the ones that need no new type mix. Our lesson that folds lose when they add registers applies: count VGPRs first |
| 5 | **An exact output-layer screen from the weights' own bits:** bound each row's remaining contribution from the stored high bits of `q6_K`, finish only the rows that could still win, keep ties; full scores whenever a request needs them | Strata [#11966](https://github.com/Niko1221/Strata/pull/11966) (open, 27 Dec); a greedy argmax fused into the same launch: Strata [#11912](https://github.com/Niko1221/Strata/pull/11912) | **exact** (for greedy requests only) | Our screen is on file and was reopened when an exact bound turned up (NEW-KERNELS), but it needed a 4-bit copy of the output layer. This needs no copy, only a layout that puts the high bits together. At most 0.65 ms (19 December's sizing) of the output layer's 0.84, on greedy requests; nothing on sampled ones, which need every score for the coupled draft | Decide first whether greedy requests matter (BetterBench and LiveCodeBench sample). Then a bench of the bound's pass rate on the Coder's own last hidden states |
| 6 | **A fixed 12-bit lossless form for bf16 weights:** after a power-of-two scale per matrix, more than 99.7 % of values share their top four exponent bits; the rest go to a per-matrix list of verbatim values, with no space set aside in each group | [NyoomFloat12](https://neurips.cc/virtual/2026/poster/153072) (abstract only): up to 1.21x a memory-bound GEMV against bf16 | **exact** | The fallback if row 1 finds no grid. Our 19 December ceiling test of a 13.33-bit form: at best 0.27 ms. That form was dropped for want of an escape path; this is one | Only after row 1's check. It still needs a second copy of the hyper-connection weights or the weights laid out at load, the same objection as on 19 December |
| 7 | **Combine the experts' outputs with more blocks.** A combine of a 768-wide row in one small grid left the card nearly empty; three times the blocks. SGLang: a verify combine at one warp spilled and under-filled the card, 1.2-3.3x faster at eight | Strata [#11923](https://github.com/Niko1221/Strata/pull/11923); SGLang [#62131](https://github.com/sgl-project/sglang/pull/62131) | **exact** | Our expert sum is 0.18 ms against a floor near 0 (27 December). Under 0.1 ms, rule 10's limit | Cheap: count its blocks and waves in a trace. Only if it fills a fraction of the card |

**Two weaker signals for items already listed:**

- **Draft length from a cost curve and calibrated confidence:** HybridSpec 1.19x over a fixed length; vLLM [#77411](https://github.com/vllm-project/vllm/pull/77411)
  (open) adds a third choice, **skip drafting** for a step, and calibrates the head's probabilities online. Both fit STATUS Later 2 as it stands.
- **Int8 matrix cores for prompt dense rows** (SHORTCUTS, open): RDNA boosts r669 ([#675](https://github.com/stew675/llama-cpp-rdna-boosts), integrated 27 Dec)
  found its exact int8 WMMA form for `q4_K`, `q5_K` and `q6_K` 0.3-6.1 % **slower** than stock MMQ on gfx1201 at 128-2,048 tokens, and turned it off on RDNA4.
  A reason to expect less from that item.

## Already ours, or no use here

Outcome: The deferred delta-net update is already stock Radiance; the grid tables in LDS, the int8 staging inside the kernel and the 24-bit multiplies are ours already; tree drafts, multi-GPU work and other vendors' kernels don't apply

| Idea | Source | Why it isn't new here |
|---|---|---|
| Apply only the accepted rows to the delta-net state, at the next window (Strata "deferred GDN state"; ReplaySSM; [TreeWY](https://arxiv.org/abs/2608.20961), arXiv 2608.20961; HybridSpec's commit kernel) | Strata #11970; papers | **Stock Radiance already does it:** with drafting on it keeps one committed state and each token's rank-1 update factors, and the next step replays the accepted prefix (`core/mem/kv.cpp` and `r4d_gdn_recurrent_update_*` in RadianceTP4-Lab's 2.13 copy) |
| Grid tables of the iq types cached in LDS (Strata [#11932](https://github.com/Niko1221/Strata/pull/11932)) | Strata | Ours are in LDS (`gg_tab_bytes`, `g4r_kernels.hip`) |
| Per-32 int8 quantisation folded into the norm before it, 32 fewer launches a step (Strata [#11934](https://github.com/Niko1221/Strata/pull/11934), [#12037](https://github.com/Niko1221/Strata/pull/12037)) | Strata | Our int8 rows quantise inside each block (`gg_stage_i8`): there is no separate launch to remove |
| 24-bit scale multiplies in few-row WMMA kernels (RDNA boosts #667) | boosts | Rejected on 24 December: `G4R_I8_BITS` is the form |
| Norm, residual and next norm in one launch (boosts [#674](https://github.com/stew675/llama-cpp-rdna-boosts/pull/674), +2 %) | boosts | On Flash-Next the residual and its norms sit in the hyper-connection kernels (stock) |
| Pack HC inputs, batch the n-gram (PLE), `qkv` and index projections even for one row, share key reads across short QSA queries (Strata #11969, #11971) | Strata, Qwen4 on Intel | The n-gram rows wait on the drive, not on launches; QSA's index is Radiance's and under rule 10 (0.11 ms) |
| Calibrated 16-node draft trees (Strata [#12041](https://github.com/Niko1221/Strata/pull/12041), vLLM [#78331](https://github.com/vllm-project/vllm/pull/78331)) | Strata, vLLM | Each extra verify row costs about 4 ms here; TreeWY reports trees as correct but no throughput win |
| Shortlist draft proposals with 2-bit weights, rescore with `q6_K` (Strata #11967) | Strata | Ours: `G4R_DRAFT_RERANK`, served |
| Halved LDS for twice the waves, double buffering at one token row (radiance-ktq [#261](https://codeberg.org/keptn42/radiance-ktq/pulls/261), merged 11 Dec) | ktq | Ours, 19 December (LDS caps the waves, R6); flat at one request in their own figures |
| Lossless bf16 by Huffman-coded exponents ([Unweight](https://research.cloudflare.com/papers/unweight-2026.pdf)) | Cloudflare | 40.7 % slower at one request on an H100 |
| One-barrier draft release, 96-row fused bands, chained MXFP4 decode (TP4-Lab [#29](https://github.com/Pearcenator/RadianceTP4-Lab/pull/29), [#30](https://github.com/Pearcenator/RadianceTP4-Lab/pull/30)) | TP4-Lab | Four-card and DeepSeek-V4.1 work |

**Nothing for us in the window:** llama.cpp (Vulkan, SYCL, OpenCL, CUDA; its HIP items are gfx908 and gfx1011), aiter (Triton configurations for
gfx1201 we don't run, gfx9 and gfx1250), vLLM and SGLang beyond the rows above (NVIDIA, MI300/MI350, DeepSeek and their schedulers), hipfire (tests and its
own formats), project-maya beyond #1413 (NemoChonk, Hy4, DeepSeek), ik_llama.cpp (CPU and CUDA), ExLlamaV3 and KTransformers (fixes), fitq (converter
and calibration tools), redgum (v0.5.0 release notes), the tensorfold repositories (one patch to its own attention). Code000's repositories,
radiance-gguf-pack, nib, saber-engine, QualityBench and the others didn't move.

## For the PC, the maintainer decides

Outcome: One CPU script decides whether row 1 is worth anything; two route-log readings price rows 2 and 3; none needs the card

1. **No card:** count the Coder's hyper-connection groups of 16 that a 6-bit integer and one scale give back bit for bit (row 1). The script is Strata's
   `fit_hc_up_q6` in a few lines of Python over the GGUF's bf16 tensors. If most fit, the same over the other four packs, then the maintainer's decision.
2. **From a logged route, no build:** the second row's new experts against its acceptance (row 2), and CoPrune's dropped weight and saved copies on IQ3_S
   (row 3).
3. **When the dense forms are next on the bench:** the persistent shared-input launch (row 4), with its VGPR count first.
