# 28 December 2026: speedups others found or shipped since the 27 December review

The maintainer's ask: mine the references for speedups people have found or implemented that are new to us. Read in the cloud, with no card and no build.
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

Outcome: The exact 6-bit hyper-connection lead is closed (the PC found no group of the Coder's that fits); the rest are an exact draft cut by expert count, a lossy expert reuse for IQ3_S, and three smaller exact forms

Ranked by what they could give back against what they cost to find out. *Exact* = the same bits; *lossy* = changes the calculation. "Step" is a
13.6 ms step of B fastest unless it says otherwise.

| # | Speedup | Where it was found | Exact or lossy | Gain against the Coder's trace | What it takes to try |
|---|---|---|---|---|---|
| 1 | **The hyper-connection weights stored as 6-bit integers with a scale per 16, used only where every value converts back to the same bf16 bits.** Strata found that Qwen4's bf16 hyper-connection up weights fit such a grid exactly, tensor by tensor (its packer refuses a tensor if one group of 16 fails, including the sign of zero), and reads 6.75 bits a weight instead of 16 | Strata [#11970](https://github.com/Niko1221/Strata/pull/11970) (open, 27 Dec), commit `c461a2d57`: `engine/sycl/src/qwen4_hc_up_q6.hpp`, `docs/INTEL.md` | **exact** (checked value by value at load) | The hyper-connections read 1.27 GB a step. With the 8-bit weights (lossy, waiting for the maintainer) they take 0.75 + 0.24 ms against a floor of 1.0; in bf16 the floor is 1.99. If the Coder's tensors fit, this gives about the 8-bit speed, **about 0.9 ms (6-7 %) over the exact set A, with none of the KL of 0.0027 that the 8-bit weights cost.** If only some fit, a share of that. **Closed 28 Dec: the PC's check found no group of the Coder's hyper-connection weights that fits** | **First, a CPU script over the pack's hyper-connection tensors** that counts the groups that round-trip (minutes on the PC, no card; the GGUF isn't in the cloud). Our 19 December exponent study (entropy 2.7-3.3 bits of 8, [levers](2026-12-19-levers.md)) is consistent with such a grid but doesn't prove it. Only if most fit: the maintainer's decision, since AGENTS.md lets an `exact` entry in `rewrites.toml` keep only the same width, and this is narrower; then a kernel (our `G4R_HC` rows or an upstream issue, since stock's are served) |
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

## Lossless ways left to speed up experts read from RAM (the maintainer's follow-up)

Outcome: Not quite exhausted: three exact levers are left, all in where experts sit and when they are copied (Radiance's code), none in our kernels; the first job is a trace of IQ3_S, whose 8.5 ms of copies is arithmetic, never traced

The maintainer's question: is there any lossless way left to speed up the experts read from memory? Answered for the experts **copied from system RAM over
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

## Second run (29 December): experts from RAM, cold n-gram rows and draft checks

Outcome: Seven new items, five exact: the n-gram reads made parallel and a preloaded set of hot rows for the cold table, the experts already on the card computed before the copied ones and the draft count chosen by its copies for draft checks, and copied drafts on Hy4.1 skipping its 4.2 ms draft pass; AMD's own one-launch-a-layer Flash-Next decode is the big structural source

The maintainer's ask: another mining run, wider, weighted to the three costs both model families share (Flash-Next packs and Hy4.1-flash): **experts read
from system RAM**, the **lookup (n-gram) table read cold from the drive**, and **checking drafts**. Read in the cloud, no card, no build. Every figure
is the other project's or paper's unless it says *ours*.

**What was read.** The same 33 repositories, every pull request and branch that moved between 28 December 01:15 and 21:50 UTC (about 1,330; titles
filtered as before in the five largest, all read in the rest, about 25 read by message or diff); papers and preprints on offloaded experts with drafting,
Engram-style lookup tables on a drive, and decode megakernels; a blog post and a discussion on the R9700. Checked against: this record's first run, the
`2026-12-28-outside-code.md` record (branch `claude/project-thread-senlcq`), and on branch `hy41-20261228` the Hy4.1 record, the 28 December copies and
prompts record, the 23 December n-gram record, STATUS and the 29 December worklog (Radiance 2.14.0 read there). Codeberg and Hugging Face were still
refused, so 2.14.0 is known only from the PC's reading of it.

**Our own figures these items lean on** (all *ours*, from those records): Hy4.1's check of 3 tokens costs 30.9 ms against 20.5 for one, 8 of the 10.4
more in experts (12.59 against 4.55 ms), with 12.6 of its 34.7 GiB of experts in RAM; its draft pass is 4.2 ms. Its new text ran 16 tok/s with the lookup
rows read one at a time and 40 with `io_uring`, and a 16,000-token prompt reads at 883 tok/s the first time against 1,400 with the rows loaded. The
Coder's lookup gather (`G4R_NGRAM_SCALES`) asks for each cold page with `madvise` and then faults it in; a drive test on 23 December found **43 us a
page whether 32 or 64 were asked for together**, so the reads are served one after another. About 0.6 ms a step of that wait is left on new text.

| # | Speedup | Where it was found | Exact or lossy | Gain, and its basis | What it takes |
|---|---|---|---|---|---|
| 1 | **The lookup rows read in parallel, at queue depth.** (a) Allow `io_uring` for every pack, so stock's reader (prompts on Flash-Next; all of Hy4.1) reads at depth; (b) have our own decode gather read its cold pages the same way, through `io_uring` or a pool of threads into its own buffer, instead of `madvise` and a fault a page | Ours: Hy4.1 16 to 40 tok/s on new text with `io_uring`; the 23 Dec drive test. Others: a 128-thread reader reaches about 195,000 random 4 KiB reads a second on one NVMe drive ([dsv41 SSD Engram](https://github.com/yoloyash/dsv41-flash-1017-2x-rtx-pro-6000-ssd-engram)); NVIDIA hyperflare's `io_uring` reader ([#561, #566](https://github.com/NVIDIA/hyperflare-inference/pull/566)) | **exact** (the same rows) | (b) Coder on new text: most of the 0.6 ms a step left, **about 0.4 ms (3 %)**, more with drafts and two requests, if 20 cold pages at depth take one or two drive latencies instead of 20 x 43 us. (a) Flash-Next cold prompts: not measured with it; Hy4.1 shows the size it can have | (a) A setting: `G4R_IOURING=1` exists for tests; serving with it is the maintainer's call (the profile opens three system calls in the container). Then a cold-prompt A/B on one Flash-Next pack. (b) First, off the card, the PC's drive at depth 1 against 32 and 64 (a short script), then a change to `g4r_ngram.h` |
| 2 | **Load the hot lookup rows at start-up, in a compact buffer of their own.** Rows are chosen by hashed n-grams, so a small set of frequent n-grams covers much of all lookups; preload those rows from a logged corpus so new text starts warm | [Collision-free hot tier for Engram](https://arxiv.org/abs/2601.16531), arXiv 2601.16531: the top 100,000 2-grams cover about 55 % of queries, 3-grams about 23 % (their training data; a model change there, a cache here) | **exact** | If half the cold reads hit preloaded rows: Coder about 0.3 ms a step on new text; Hy4.1's first-time prompt penalty (883 against 1,400 tok/s) about halved. A row is 90 bytes in our gather's own buffer, not a 4 KiB page, so a million rows is about 90 MB | No build first: `G4R_NGRAM_LOG=2` over a few varied texts and `tools/profile/ngram_cache_sim.py` with a "preloaded top N" policy, for the hit rate on text not in the log. Then our gather (Flash-Next); for Hy4.1 the reader is stock's, so an upstream issue |
| 3 | **In each layer, compute the experts already on the card first and the copied ones as they arrive.** Today an expert launch starts and waits for the copy (ours: "waiting for copied experts" in the traces). Each expert's result goes to its own slot and the sum keeps its order, so the bits are the same | [Specter](https://arxiv.org/abs/2511.14102), arXiv 2511.14102: hits computed first, misses loaded over PCIe, 55-61 % of copy time hidden on two of three models (A100, PCIe 4.0, batch 1) | **exact** | At most the on-card experts' kernel time in each layer that waits: on Hy4.1's check of 3, about 0.3 ms of kernel a layer, so **perhaps 1-3 ms of the 8 ms** the experts add; part of IQ3_S's 8.5 ms. A guess until the waits are split out of a trace | First, from a trace of Hy4.1's check of 3: how much of the 12.59 ms is waiting for copies. Then Radiance's copier has to say when each expert has landed (an upstream issue), and our expert kernels wait per expert, not per launch |
| 4 | **Choose each step's draft count by the expert copies it would cause** (first run's row 2, now aimed at draft checks) | [SpecFit](https://arxiv.org/abs/2610.15417), [HybridSpec](https://arxiv.org/abs/2611.04055) (first run) | **exact** | Hy4.1: each further draft costs about 5 ms, mostly experts; acceptance falls by position (ours). Their figures: 7-22 % with offloaded experts | No build: from a route log, the new experts each draft brings in against whether it was accepted. Then Radiance's depth rule: an upstream issue |
| 5 | **Copied drafts on Hy4.1, skipping the draft model's pass when a copy qualifies,** and keeping a copy locked on through small edits | ExLlamaV3 [#856](https://github.com/turboderp-org/exllamav3/pull/856) (open, 28 Dec): the neural draft pass skipped when a copied continuation qualifies, and a 4-token resync near the last match. Ours on the Coder: a copied step's fixed part is 1.7 ms cheaper, agent turns +4 %, edits +7-12 %, rewrites +12-37 % | **exact** (drafts are only checked) | Hy4.1's draft pass is 4.2 ms of a 31 ms step, so a skipped pass saves more than on the Coder: **perhaps 5-15 % on agent and edit text**, nothing on chat | Settings first: `draft-suffix` beside the DFly2.1 drafter, once Hy4.1 runs on 2.14.0 or our plugin serves it, then whether the pass is skipped on a copied step (a trace) |
| 6 | **Copy the experts the next check will need while the draft pass runs,** by a predictor | Specter: a draft that shares the target's routers predicts the top-4 experts 90.8 % of the time (recall 0.93-0.96), copies overlap drafting; 1.50x a token on average at batch 1 (PCIe 4.0). [SeqMoE](https://arxiv.org/abs/2609.12978) (first run): a learned predictor several steps ahead | **exact** (only data moves) | Hy4.1's 4.2 ms draft pass could hide about 25 copies of 0.15 ms. But neither of our drafters runs the target's routers (Flash-Next's head has its own experts; DFly2.1 is a separate model), so it needs a separate predictor: **low odds, high cost** | Only with the eviction item of the first run (an ideal-cache replay of a route log); upstream |
| 7 | **One persistent launch per decoder layer, for Flash-Next itself.** AMD's vLLM "wide decode" runs each Qwen3.8-Flash-Next layer of a 1-128 row decode step as one launch on one MI350P or MI355X: phases hand data over in the launch, split sums folded by the last block to arrive, the next phase's weights loaded early, and a small-batch MoE path that spreads each expert's gate and up over the grid in pieces of 32 rows | vLLM [#77921](https://github.com/vllm-project/vllm/pull/77921) (open; `vllm/models/qwen4_exp/amd/specialized_decode/README.md`): its small-batch MoE path took a layer from 38.1 to 18.1 us at one row, 42.7 to 24.2 at four, on MI355X (theirs); a Qwen4-35B form runs 11 launches a step with MTP | the structure can be exact; theirs rounds differently (MXFP4 weights, hardware `exp2` and reciprocal) | Our launches and gaps: on Hy4.1 0.96 ms of small launches and 1.71 ms of nothing running in a 20.3 ms step (ours, 1,183 launches); the Coder about 1-1.5 ms. Not one of the three costs, but the largest structural source found | Radiance's step structure: months of work, upstream. Its small-batch MoE schedule and early loads of the next phase are the parts to read before our next expert-kernel pass |

**Checked, nothing new for the three:**

- **Reading the next prompt chunk's rows during the current one** (hyperflare #566, +59-75 % on cold long prompts; the dsv41 SSD reader, a chunk's
  gather from 1.2 s to 20 ms): Radiance already reads ahead (`AheadReader`); Hy4.1's remaining 0.7 s waits mostly on the first chunk, which item 1
  speeds up.
- **vLLM's disk-backed tables** ([docs](https://docs.vllm.ai/en/stable/features/engram/)): `preadv` into fixed buffers after the previous step, no
  row cache. Behind ours.
- **llama.cpp's MoE cache on ROCm with early routing** ([#36153](https://github.com/ggml-org/llama.cpp/pull/36153), open): the router run early to
  start copies, which Radiance does already.
- **Lossy:** project-maya's `HY4_RAM_SKIP_W` (skips experts in RAM below a weight, about 8 % of them, on Hy4.1) is the "drop experts in RAM below a
  weight" row in SHORTCUTS; LuckySpec (first run) the same family.
- **Draft trees** (vLLM #78331 and #77411, llama.cpp #36131, Strata #12062, ExLlamaV3 #860): each further row costs us 3.4-5 ms, as in the first run.
- **Short prompts reading experts in place over the link** (Radiance stages copies only above 1,024 tokens, unchanged in 2.14.0): copying every
  off-card expert a short prompt touches would cost about 1 s on Hy4.1, more than the in-place reads it replaces (0.33-0.75 s, ours). Not a lead.
- **Loading the pinned expert pool in file order, in slices** (Strata #12152, #12078): start-up time only.
- **Megakernels elsewhere** ([vLLM's FlyDSL MonoKernels](https://vllm.ai/blog/2026-11-18-flydsl-monokernels), 1.2-2.3x at concurrency 1 on MI355X;
  vLLM #78517 for CUDA): the same idea as item 7, on other cards.
- **The R9700 community:** a December post serving Qwen4-35B-A3B on one R9700 ([akougkas.io](https://akougkas.io/journal/2026/serving-qwen4-35b-a3b-on-a-radeon-ai-pro-r9700/))
  puts the n-gram table in RAM (`ngram-placement: ram`, 19 GiB pinned), which our 31 GB container can't hold beside the expert pool; llama.cpp's
  R9700 discussion (#21043) has nothing newer than August.
- **Radiance 2.14.0** (the PC's reading): a copy-ahead switch (`prefill-staging`), stock DFly2.1 drafting, the staging rule counting off-card experts
  first; staging still starts above 1,024 tokens. Nothing for the three beyond what item 5 needs.

**For the PC, the maintainer decides** (none needs the card unless it says so):

1. Item 1: the drive at queue depth 1, 32 and 64 (a short script, no card); then a cold-prompt A/B with `io_uring` allowed on one Flash-Next pack (card).
2. Item 2: `ngram_cache_sim.py` with a preloaded top-N set, on logged rows from texts it wasn't built on.
3. Items 3 and 4: from a trace and a route log of Hy4.1's check of 3, the time spent waiting for copies, and the new experts each draft brings in.
4. Item 5: `draft-suffix` with Hy4.1's drafter, when Hy4.1 moves to 2.14.0.

## Third run (29 December): meefik/redline

Outcome: Redline serves a Qwen4 MoE with our n-gram layer on one R9700, with every expert on the card. Two things are new to us: a draft count chosen by expected tokens a millisecond, which would let copied drafts go to 7 with one request and stay at 3 with two, and the drafter's weights in 8 bits, which leaves the text exact but needs the maintainer's say. Its n-gram answer is to read the whole table into RAM, which doesn't fit our 39 GiB host

The maintainer's ask: mine [meefik/redline](https://github.com/meefik/redline) (Apache-2.0, version 0.1.0, 11 commits, the newest `235e2e3` of 27 December), weighted
to the three shared costs. Read in the cloud from a clone: the README, `AGENTS.md`, and the source of the drafted loop (`src/engine/spec.c`,
`ngram_draft.h`), the n-gram layer (`src/models/qwen4-35b-a3b/ple.c`, `run.c`) and the Qwen4 MoE and hyper-connection kernels (`kernels/moe.hip`,
`exp.hip`, `hc.hip`). Nothing was run or copied. Every figure is redline's, on its own R9700 at 300 W, unless it says *ours*.

**What it is.** One C and HIP program serving four models on one R9700, written for `gfx1201`. Its weights are re-coded into its own trellis format
(3.5-6 bits, GPTQ-calibrated) with KV in fp8. That breaks our first rule, so none of its formats carry over. What does carry over is Qwen4-35B-A3B.
It has the same family as Flash-Next: hyper-connections over 4 streams, a hashed n-gram embedding read from the drive (160 M rows, 21 GB at 8 bits),
linear attention and an indexer. It differs in that its whole core (18.5 GB) is on the card, so **it has nothing on experts read from RAM.** It
decodes at 149 tok/s, and with DFlash2 drafts 144 on prose and 309 on code.

| # | Speedup | Where in redline | Exact or lossy | Gain, and its basis | What it takes |
|---|---|---|---|---|---|
| 1 | **Each step's draft count chosen by expected tokens a millisecond.** A table of a step's cost by its rows, measured once, with one table for each number of requests at once (1, 2, 4, 8). Each request learns its own acceptance at each draft position, a running average weighted 0.1 that starts at 0.7. A step keeps the count that maximises (1 + the products of the acceptances) / cost. Copied drafts go through the same choice | `src/engine/spec.c` `run_spec_rows`, about 20 lines; tables in each model's `run.c` (`SPEC_MS`), made by `scripts/perf.py rows` | **exact**: the rows change only how many tokens a step gives | The row is already on our list (SHORTCUTS, "draft depth chosen from a measured cost table", hipfire and Strata) but was never tried. Redline adds two parts that fit us. The first is a table for each number of requests. Our copied drafts at up to 7 gained 6.5 / 12.4 / 49.6 % with one request (agent turns, edits, rewrites) against 4.4 / 6.9 / 36.8 % at up to 3, but lost 4 and 29 % with two (*ours*, 28 Dec). A choice by request count keeps both: about +2, +5 and +13 points with one request, nothing lost with two. The second is acceptance learnt per text. Hy4.1's 2 drafts gain more on code and maths than on prose (*ours*: 67.8 and 71.3 against 59.6 tok/s), so a per-text count could take 3 on code and 1 on prose. Not priced | The choice of draft count is Radiance's (`draft-suffix-max`, `draft-depth`), so first see whether 2.14.0 has a setting by request count. If not, an upstream issue with redline's rule and our figures. A cost table by rows is cheap for both packs |
| 2 | **The draft model's weights in 8 bits.** Redline stores every drafter in 8 bits with a scale per 128, its output layer in 4 bits. It says its codebooks in 8 bits give "half the bytes of the bf16 and the same drafts" | `.red` format notes in `AGENTS.md`; `kernels/dhead.hip` | **The text stays exact** (every draft is checked by the full model), but it is a rewrite of published weights: `rewrites.toml`, the maintainer's call. Only acceptance can move | Hy4.1's draft pass is 4.2 ms, 2.8 of it its `bf16` weights near their floor (*ours*). Half the bytes is about 1.4 ms of a drafted step of about 35 ms, roughly 4 %, if acceptance holds. Not for the Coder, whose draft head is already a GGUF block | First look for an 8-bit drafter from the publisher (Q8_0): served as published, it needs no rewrite. Otherwise the maintainer decides; then measure acceptance on the 24 prompts used for copied drafts |
| 3 | **The whole n-gram table read into RAM at start, only where it fits.** A background thread reads it in order, 256 MiB at a time (`MADV_POPULATE_READ`, about 2 GB/s), then marks it random-access. It is skipped unless the table leaves 12 GiB of RAM free, and then the table is marked random-access only. Their cold row costs 80-100 us: 1.3 ms a token with readahead off, 2.5 with it on | `src/models/qwen4-35b-a3b/ple.c` `ngram_warm_start` | **exact** | On the test host, nothing: 39 GiB holds 19.4 pinned plus about 8 GiB of the Coder's 26.8 GiB table (*ours*), and Hy4.1's table is 118 GiB. On a machine with about 64 GB it would remove the Coder's remaining cold wait (about 0.6 ms a step on new text) after about 14 s. It is not the `mlock` tried on 13 December (B7.lock): nothing is pinned and no memory-lock limit changes | A note in SERVE.md for machines with the room, or a small start-up thread in our gather behind a switch. Not for this host. It also confirms our random-access setting for a table that doesn't fit |
| 4 | **Copied drafts used only where the draft model's first guess agrees with the copy.** A copy needs 3 matching tokens; a match of 5 or more may run past the drafter's block | `src/engine/ngram_draft.h` `copy_merge` | **exact** | 309 against 283 tok/s on a 20,000-token rework of a long conversation. Low odds here: our rule (12 tokens, score 0.8) is already right 87-98 % of the time (*ours*), and the gate needs the draft pass that a copied step now skips (about 1.7 ms on the Coder) | Nothing now. Look again only if copies go longer than 7 |
| 5 | **A cheaper sigmoid checked against all 65,536 bf16 inputs.** Where a function's input is a bf16 value, a fast form (`v_exp`, `v_rcp`, `__expf`, `__fdividef`) can be proven to give the IEEE result's bits over every input | `kernels/hc.hip` (`hc_upmix`, the sigmoid) | **exact**, checked once | 191 to 176 us on their prompt-sized hyper-connection kernel | Small: our sigmoids sit in stock's hyper-connections and the router, near their floors. Keep it in mind for a kernel where the arithmetic counts |

**Their row costs, for comparison.** A drafted step's cost by verify rows, one request: 2 rows 1.00, 1 row 0.86, 3 rows 1.08, 4 rows 1.12,
8 rows 1.28, 16 rows 1.67. So the second row adds 16 % of a step, the third 8 %, and later ones about 4 % each, with every expert on the card. Theirs
reads and decodes an expert's weights once for all of a step's tokens that chose it, with 16 at a time on the matrix cores (`expv` in `exp.hip`).
Ours adds about 3.4 ms a draft on the Coder (about 22 %) and about 5 ms on Hy4.1 (*ours*). Most of Hy4.1's is experts copied from RAM, which redline
never has. This doesn't change the leads above. It shows that row cost falls with rows when the experts are local.

**Checked, nothing new for us.**
- Prompt rows gathered on a thread a chunk ahead, and 8 threads for gathers of 4,096 rows or more. Radiance reads the next chunk ahead already, and its
  prompt gather works in parallel. This supports the "threads" form of the second run's row 1.
- A decode step's n-gram rows gathered on the host before a recorded launch graph. Our gather already overlaps the layers in front of the n-gram layer
  (about 310 us, *ours*), so theirs gains nothing over it.
- Routing fused into the experts' gate and up launch, and the sum into the down launch with the hyper-connection update and the next norm. These are
  fusions of the kind that mostly lost here (OPTIMISING.md, pass 5). The 0.7 ms router-and-glue gap is already on the list.
- Hyper-connection weights in 8 bits. That is a rewrite, and our lossy `RADIANCE_HC_QUANT_E4M3` covers it.
- Verify rows bit for bit equal to decode steps. That is a test discipline, not a speedup. KV kept in RAM between conversations is our prefix cache.
- Trellis weights, GPTQ calibration, the width search, fp8 KV and int8 vision. These are formats and rewrites that our rules exclude.

## Fourth run (29 December): radiance-ktq in depth

Outcome: Little of ktq's speed carries over. It comes from ktq's own weight format and from models whose experts all fit on the card. Two exact things fit the maintainer's three costs: an 11-bit lossless form of a bf16 lookup table, which the 29 December ruling against rewriting published weights probably rules out, and a faster sampler for verify rows. ktq's own test of its wave rule gained nothing served, so the 256-block expert launch is a short bench with low odds

The maintainer's ask: mine radiance-ktq (keptn42 and others, Apache-2.0) in depth, for the three shared costs and the 256-block stall on Hy4.1's expert
launches. **What could be read from here:** the Codeberg repository is archived since 24 December, and its new home (`git.radiance.stilldeadco.de`)
is refused by this session's network, for git and the web alike. On Codeberg only single pull-request and issue pages load; its files, commits and
lists are refused to the fetcher. So I read PRs #289, #281, #324, #110, #150, #227 and issues #29, #39, and the ktq work that RadianceTP4-Lab ported
from the new home in the last week, as code on GitHub (TP4-Lab `7b84ae3`, `0c18244`, `ecc1fb0`; KTQuant PRs #549, #550, #558, #611, #613, #617).
Our earlier readings of ktq (to `64d264c`, 22 December) are in `mined.toml` and NEW-KERNELS.md. Figures are ktq's, on its own R9700s, unless marked *ours*.

**What explains its speed.** ktq serves its own trellis format (KTQ, EXL3-like) at 2-6 bits with kernels written for it. Our first rule excludes
that, so none of those kernels carry over. The ballpark relayed today (one R9700, 5.45 bits a weight, 109.9 tok/s, 262.5 at 8 at once) doesn't name
its model. At 5.45 bits only about 47 billion weights fit in 32 GB, so it can't be Flash-Next or Hy4.1 on one card. It fits Qwen4-35B-A3B, which has
3 billion active weights and every expert on the card (inferred). So it is not the same model as our figures, and the gap isn't software on the same
work. On Hy4-flash ktq measured 46.6 tok/s on **two** R9700s with its 2-draft model and the table in RAM, and 30.6 with the table on a hard disk
(#39, 13 Dec). Ours is 66.8 on one card with the rows in RAM and 46.8 on new text (*ours*, Hy4.1, a newer model: not like for like).

| # | Speedup | Where | Exact or lossy | Gain, and its basis | What it takes |
|---|---|---|---|---|---|
| 1 | **A lossless 11-bit form of a bf16 lookup table** (`ktq_eblock`, "engram-block-v1"). A row is 11 bits a value, 132 bytes at width 96 against 192. Blocks of 16 rows carry a directory, a pool of shared digits and a check word, with exceptions stored apart. A row lookup is one small read, and every value decodes to its bf16 bits | KTQuant, ported to TP4-Lab 25 Dec (`7b84ae3`: `ktq_eblock.h`, `libavx/avx_eblock.cpp`) for Hy4-flash and DeepSeek-V4.1 | **exact** values, but a re-encoding of a published table: outside both cases of our rewrite rule (not the same width). The maintainer ruled on 29 December that published weights are not rewritten, which probably covers it: ask before any work | Only if Hy4.1's 118 GiB table is bf16 (to check in the pack): about 81 GiB, so about 45 % more rows fit in the same page cache, and fewer cold reads on new text, where 16 to 40 tok/s was the reading. Not for Flash-Next, whose table is GGUF blocks already (90 bytes a row) | First: the table's type and width in our Hy4.1 pack. Then the maintainer decides; if yes, the codec is Apache-2.0 and in stock's reader's layer (libavx), so an upstream question first |
| 2 | **The sampler for verify rows over many blocks.** Stock's `sample_topk_f32` gives each row one block and reads its scores up to five times, about 83-90 us at 1-8 rows. The new form cuts a row into slices of 8,192, one block each, then merges the winners. The output is the reference's bits, ties included | Hero422's KTQuant #549, ported fleet-wide in TP4-Lab `ecc1fb0` (`libr4d/r4d_sample_topk.hip`) | **exact** | At most about 0.08 ms a sampled step, about 0.5 % on the Coder and more on Hy4.1's drafted steps. Written for vocabularies up to 131,072; Flash-Next's is larger, so it needs more slices | Cheap check first: the sampler's time in one of our traces. If it is near their 83-90 us, an upstream issue pointing at this form |
| 3 | **Hy4.1's sparse-attention score kernel chained,** so its decode and verify launches stop waiting on the host | Keptn's KTQuant #550, ported in TP4-Lab `0c18244` (`libr4d/r4d_dsa.hip`) | **exact** | Unpriced. Hy4.1's step has 1.6-1.7 ms with nothing running (*ours*), and this is one of the launches in it | It is stock's kernel: see whether Radiance 2.14.0 has it, else an upstream issue. One trace of Hy4.1 shows whether its launches are among the gaps |

**The 256-block question.** ktq's "2,048-wave cliff" (#289, 12 Dec) is about a grid that, rounded up, goes past 512 workgroups of 4 waves, which is
2,048 waves or one full round of the card, and so starts a second round. ktq steps such a grid down one slice (`down` 13 to 12 slices, 1,920 waves).
That gave 1-12 % on single launches in a cold bench, and **nothing served**: Qwen4 one card 368.0 against 367.6 tok/s, Qwen3.8 dense +2 % on two cards.
Our expert launches at two rows are 256 blocks of 8 waves, exactly 2,048 waves: one full round, which ktq's rule allows. The stall others name for
256 blocks (65,536 work-items, 14.0 against 3.1 us a launch in a HIP graph; SHORTCUTS) is a different claim, and our padding of dense launches off
multiples of 2,048 gained nothing on 27 December. So one bench of the expert launch at two rows, padded and not, is still worth minutes. It is the one
place we sit exactly on 2,048, but ktq's evidence points to nothing served.

**Checked, nothing new for us.**
- #110 and #227, MoE: dispatch thresholds, a K split when a decode grid has under 64 workgroups (slices summed in a fixed order, so different bits from
  today's), and fused prompt prep and gather. These are for ktq's format and prompts; our expert grids aren't that small.
- #150: three loads a tile for fractional rates, a fence to keep prefetches (we have it, `G4R_GV_FENCE`), plain loads where non-temporal loses (a
  NEW-KERNELS line), int8 verify at five waves where four spilled, and no weight prefetch beside an all-reduce (two cards only).
- #29 for Hy4-flash on stock's lookup reader: read-ahead on by default when the table is on disk, keys deduplicated in a gather, and `io_uring`
  errors drained. That is stock's reader, which we use for Hy4.1 with `io_uring` allowed.
- #281 and #324: format claims and documentation. The FlashAttention prompt kernels (#611, #613, #617) are prompt attention, not one of the three costs.

**Where more can be read.** The new home's pull requests (about #400 to #620 since 24 December) are where the current work is. This session can't
reach that host. It can be allowed for this session, or the PC can clone it. Until then, RadianceTP4-Lab's commits are the readable copy of what it
takes from ktq.

## Fifth run (29 December): radiance-ktq's own repository

Outcome: Their 109.9 tok/s is Muse Glimmer 1.5 30B, a model we don't serve, so it says nothing about our kernels. No kernel speedup carries over, but reading how their Hy4 plugin handles experts in RAM showed that ours never asks for the next layer's experts early, which Radiance offers and Flash-Next uses: to be wired and timed. Two crash fixes were checked against our release and don't touch what we serve

The repository was cloned from its new home (`git.stilldeadco.de/ktquant/radiance-ktq`, no sign-in) and read from `d264ef9` to `ba42621`: 444 commits, the changelog's
four newest releases, the pull-request titles from #480 to #692, and the diffs named below. Nothing was built or run on the card, and nothing was copied. Figures are theirs unless marked *ours*.

**The figure, settled.** Release 0.7.13 lists the run: Muse Glimmer 1.5 30B, 5.45 bits, one R9700 at 230 W, BetterBench 26.12.2.2: 109.9 tok/s decode, 262.5 in total at 8 requests, prompts 2,459 to 2,684. The fourth
run's guess of Qwen4-35B-A3B was wrong. No figure for Flash-Next or Hy4.1-flash on one card was found.

| Topic | What they did | For us |
|---|---|---|
| Hy4.1 attention | `dsa_query_i8` and `dsa_score` can follow the launch before them without a wait on the host (`833914e`) | **closed, from a saved trace.** Stock 2.14.0 has no chained form, but these run only with `RADIANCE_HY4_INDEXER=int8`; we serve the exact scores (`idx_score_tile_kernel`). That ran 57 times in 1,235,005 launches (28 December, two 16,000-token prompts and the decode after them), with 13 us of waiting each: nothing to save. This closes row 3 of the fourth run too |
| Hy4.1 attention | weights asked for before the wait in `r4d_mla_kv_bf16` (`52763c5`) | stock 2.14.0 has it already |
| Lookup table | a lossless 11-bit form of the bf16 table, read by the card itself from card memory or RAM (`dd915c7`, `b42b01a`) | a re-encoding of published weights, which the maintainer has ruled out; the table doesn't fit our RAM either way |
| Experts read from RAM | Radiance's own machinery, switched on in every plugin; see below | **one lead:** our Hy4.1 plugin leaves the early copies unconnected |
| Draft checks | an int8 pass for 18 to 128 rows of Muse Glimmer at 8 requests | our checks have 2 to 4 rows; no lead |
| Sampler for draft checks | a row's scores cut into 16 slices (#549) | that pull request isn't merged as it stands; still at most 0.08 ms, as the fourth run says |

**Experts across the PCIe bus on one card** (the maintainer's question). ktq has published no test of it: no bench, no A/B and no figure for a one-card model whose experts spill into RAM, in any of 434 pull requests, their
commit messages or their old performance page. For one card it aims at packs that fit whole. What it does have:

| Method | Whose, and what was measured | Us |
|---|---|---|
| The next layer's router runs early and a DMA engine copies its 2 likeliest experts (`xp_next`) | Radiance's. ktq connects it in its Hy4 plugin; a wrong data type there had 5.1 % of guesses right on NemoChonk-Nano, 84.7 % after the fix (one card, a user's report; no speed given) | on for Flash-Next (29.0 to 28.0 ms a step when Radiance measured it). **Not connected in `hyv4flash_gguf`,** nor in stock's `hyv4flash`: the log says "expert prefetch on" because the ring is made, but no layer makes a guess |
| Hottest experts pinned from a profile (`expert-pin-top: 0.72`, 18.5 GiB in RAM) | ktq, two cards, Hy4-flash; the 25.6 % gain in that entry mixes several changes | pinning lost for us (94.75 to 92.89 % hits); the profile alone is served |
| The CPU computes the experts in RAM (`RADIANCE_CPU_TAIL=1`) | Radiance's, not ktq's: Flash-Next on two cards at PCIe 5.0 x8 with a 16-core Ryzen 9 9950X, 99.9 to 125.1 tok/s. Not bit-identical | has no kernel for GGUF blocks, and our host has 4 cores: still open, unlikely |

**The lead's size:** Hy4.1-flash's wait for experts was estimated at 0.98 ms a one-row step, so that is about the most it can save. It is a few lines in the model plugin, no kernel; results can't change, as a copy holds the same bytes. Its limits
(512 experts, 16 chosen) are exactly Hy4.1's. The saved traces can't confirm it: the Coder's, where it is connected, shows no prefetch kernel either.

**Two crash fixes, checked on our release build.**

- **The second launch dimension** (`902d60f`; stock 2.12.1 and 2.14.0 say the same): after the driver interrupts a kernel, the register with the block's second index can hold stray upper bits. Our kernels read it through
  `g4r_block_y()`, which masks them. **Four lines of `g4r_hc.hip` don't** (`g4r_hcg_down_kernel`, `g4r_hcg_write_kernel`). Only `G4R_HC=4` and `5` use those two, and no served setting does. Mask them in the next kernel build, with a check that fails on a bare `blockIdx.y`.
- **More than 192 registers** (`d7bbaff`, `c46fe72`): they blame interrupted kernels of that size for page faults and removed theirs. 155 of our 1,641 kernels are over, and so are 5,238 of stock 2.14.0's 23,626, so the size alone can't be the cause. This machine's
  kernel log holds no card fault in 30 days. If one appears, look here first.

## For the PC, the maintainer decides

Outcome: One CPU script decides whether row 1 is worth anything; two route-log readings price rows 2 and 3; none needs the card

1. **No card:** count the Coder's hyper-connection groups of 16 that a 6-bit integer and one scale give back bit for bit (row 1). The script is Strata's
   `fit_hc_up_q6` in a few lines of Python over the GGUF's bf16 tensors. If most fit, the same over the other four packs, then the maintainer's decision.
2. **From a logged route, no build:** the second row's new experts against its acceptance (row 2), and CoPrune's dropped weight and saved copies on IQ3_S
   (row 3).
3. **When the dense forms are next on the bench:** the persistent shared-input launch (row 4), with its VGPR count first.
4. **For the experts read from RAM:** one traced IQ3_S boot with the pinned-memory limit read beside it, then the route log replayed through an ideal
   cache (the most a better eviction can give).
5. **For redline's rows 1 and 2:** whether Radiance 2.14.0 can set the copied-draft count by number of requests, and whether Hy4.1's publisher ships an
   8-bit drafter. Both are reading, not card time.
6. **For ktq's rows 1-3:** the type and width of Hy4.1's lookup table in our pack; the sampler's time in a trace; whether 2.14.0 chains the
   sparse-attention score kernel. Reading and one existing trace, no new card run.
