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

## Lossless ways left to speed up experts read from RAM (Patrick's follow-up)

Outcome: Not quite exhausted: three exact levers are left, all in where experts sit and when they are copied (Radiance's code), none in our kernels; the first job is a trace of IQ3_S, whose 8.5 ms of copies is arithmetic, never traced

Patrick's question: is there any lossless way left to speed up the experts read from memory? Answered for the experts **copied from system RAM over
PCIe** (IQ3_S and the larger packs: about 8.5 ms of IQ3_S's 24.2 ms a step), with a line on the experts read from the card's own memory at the end.
"Lossless" here means the router's choice of experts is untouched and every expert is computed from its own published bits, so reusing experts
already on the card in place of the chosen ones (LuckySpec, row 3 above) doesn't count: it changes the choice, as fewer experts does.

**What we already have, tried or ruled out** (SHORTCUTS.md, NEW-KERNELS.md, the 19 and 21 December records): Radiance copies the next layer's two
likeliest experts ahead on the second DMA engine (on); `expert-profile` placement (served, won at every depth on 2.11.0); prompt chunks kept out of the
heat (`G4R_HEAT_DECODE=2`, served); hottest experts pinned (lost, 94.75 to 92.89 % hits); more prefetch slots (open, upstream); a cache replayed from
a logged route with frequency-aware eviction (open); in-place reads over the link (8-64 times slower elsewhere; decode already copies); guessing
ahead on other forks (mostly lost); CPU compute of missing experts (open, four cores); the pinned-memory limit check (open, from the 25 December review).

**Three exact levers that are new or sharper, ranked:**

| # | Lever | Where it was found | Gain on IQ3_S (rough) | What it takes |
|---|---|---|---|---|
| 1 | **Evict by predicted reuse, not by recency or a fixed profile.** A predictor over several future steps feeds a "probabilistic Belady" eviction; experts missed once go to a scratch frame instead of pushing a resident one out | [SeqMoE](https://arxiv.org/abs/2609.12978), arXiv 2609.12978: 96.97 % hits at 45 % of experts on the card against 88.50 % for LRU (RTX 4090/5090, batch 1, 85 % of full-load speed); [Ferry](https://arxiv.org/abs/2612.14885), arXiv 2612.14885: decayed scores, a next-step forecast and scratch frames, lossless, 1.52x llama.cpp at batch 1 (PCIe 4.0) | We sit near 94.75 % with about 38 % of IQ3_S's experts on the card. Each point of hits is about 1.6 ms a step here (8.5 ms over 5.25 points). **Up to about 3 ms if hits reach 97 %** | **No build first:** replay a logged IQ3_S route (`G4R_ROUTE_LOG`) through today's policy and through the ideal one that knows the future (Belady). The ideal is the most any policy can give; if it is under 1 ms, stop. Then an upstream issue, since placement is Radiance's |
| 2 | **Choose each step's draft length by the experts it would copy.** A draft token that brings in new experts costs copies, and a rejected one wastes them; the verify set is chosen to maximise accepted tokens a ms, with the router untouched | [SpecFit](https://arxiv.org/abs/2610.15417), arXiv 2610.15417: offloaded Qwen3-30B-A3B, 7.0-21.6 % faster than cached EAGLE-3, more as the cache shrinks (A100 PCIe, RTX 4090); HybridSpec (row 2 above) | A two-row step copies more distinct experts than one. **About 5-15 %** on IQ3_S if rejected drafts bring in a share of the copies | The same no-build reading as row 2 above: new experts per draft against its acceptance, from a route log. Then Radiance's depth rule: an upstream issue, or our host |
| 3 | **Give the experts more room on the card without changing a bit.** Every GiB freed holds about 490 more experts | Our own row 1 above (the 6-bit hyper-connection form, if the weights fit, frees about 0.7 GB) | Perhaps 0.5-1.5 points of hits, **about 1-2 ms**; the experts it adds are the colder ones | Depends on row 1's CPU check; then list what else sits in VRAM on IQ3_S at short context (draft head, prefix cache, snapshots) |

**Before any of them: trace IQ3_S.** Its 8.5 ms is two estimates that agree (arithmetic from another project's hit rate, and the difference to the
Coder's step), not a trace. A trace says how much copy time is exposed and how much already hides behind other work, and the hit rate on this host.
In the same boot, read the host's pinned-memory limit (`/sys/module/ttm/parameters/pages_limit`) against the IQ3_S host pool, since a pool that
falls back to pageable memory copies at about 2 GB/s instead of 11.9.

**Checked and not worth it:**

- **Compressing experts for the link** (Ferry's Huffman-coded exponents, 68 % of bf16): our experts are iq codes, close to random bits; only the small
  f16 scales would shrink. Expect a few per cent at most. One `zstd` pass over an expert's bytes on the PC would settle it.
- **More DMA engines or larger copies:** 11.9 GB/s is close to what PCIe 3.0 x16 carries, and a 2 MB expert is past the size where copies are slow.
- **The host's link:** the R9700 runs PCIe 5.0. A PCIe 4.0 host would halve each copy (about 4 ms on IQ3_S), 5.0 quarter it. It is the largest lossless
  lever left, and it is hardware.
- **CPU compute of missing experts** can be made exact (integer dots, then the same float steps in the same order as the card), but with four cores
  it is unlikely to beat a 0.18 ms copy; time one expert first, as the existing item says.

**Experts read from the card's own memory** (the Coder): they run at 86-100 % of memory speed, and the time left (1.1-1.6 ms) is latency and launch
shape. The exact items still open are the ones already listed: `G4R_I8_BITS` served on IQ2_XS, 2-byte grid entries, no barrier in the loop for the
untuned types, and `G4R_I8_NLP`. The references held nothing new there.

## For the PC, the maintainer decides

Outcome: One CPU script decides whether row 1 is worth anything; two route-log readings price rows 2 and 3; none needs the card

1. **No card:** count the Coder's hyper-connection groups of 16 that a 6-bit integer and one scale give back bit for bit (row 1). The script is Strata's
   `fit_hc_up_q6` in a few lines of Python over the GGUF's bf16 tensors. If most fit, the same over the other four packs, then the maintainer's decision.
2. **From a logged route, no build:** the second row's new experts against its acceptance (row 2), and CoPrune's dropped weight and saved copies on IQ3_S
   (row 3).
3. **When the dense forms are next on the bench:** the persistent shared-input launch (row 4), with its VGPR count first.
4. **For the experts read from RAM:** one traced IQ3_S boot with the pinned-memory limit read beside it, then the route log replayed through an ideal
   cache (the most a better eviction can give).
