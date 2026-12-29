# Upstream and aligned projects: what changed since the 24 December mining (25 December 2026)

Read only. Nothing was built, run, pushed or posted anywhere. Every figure below is the other project's, on its own model and machine; none was run here.

## What "since the last look" means

- The last look was the pull-request mining of 24 December (`pr-mining/ideas.md` and parts A-G, written about 03:30-04:00 UTC that day), plus the Strata read at
  `b931c3063` and the `mined.toml` reads of 24 December (RDNA boosts at `1693a14`/`2b30c4f`, nib, radiance-gguf-pack, Strata).
- This pass covers every pull-request head and branch tip whose latest commit is dated 24 December 00:00 UTC or later, up to 25 December about 11:30 UTC, and the
  default branches' commits in that window. Overlap with the first hours of 24 December is deliberate.
- Method: git only (bare clones with no trees, `refs/pull/*/head` at depth 1, then the PR's own commits and diff where it mattered). No PR descriptions or review
  threads were read, so figures come from commit messages and the notes files a PR adds.

## Ranked findings

| # | Project, link | What it does | What it means for us | Cost to find out |
|---|---|---|---|---|
| 1 | RadianceTP4-Lab `36455ad` ([#71](https://github.com/Pearcenator/RadianceTP4-Lab)), Radiance core | `core/runtime/xprefetch.h` and `cputail.h` held at most **4 host pools** (`kXpMaxPools`, `kCtMaxPools`); `core/place/mover.h` emitted pools in a fixed order and cut the rest. Raised to 16 and sorted largest-first, "so rank-0 RAM slabs cannot evict routed-expert host pools" | The Coder serves `placement: expert_tiered` with an 8 GiB host pool, and Radiance's decode prefetch copies the two likeliest pool-only experts ahead (NEW-KERNELS row on "What Radiance already does"). The Coder's experts come in six weight types (gate/up iq2_s, iq3_xxs, iq3_s, iq4_xs; down iq4_nl, q2_0). If stock 2.13.0 keeps a pool per type, the prefetcher sees only four and never helps the other layers. TP4-Lab's pre-fix tree sits on its 2.13.0 merge, so stock 2.13.0 probably has the cap; codeberg itself was not readable | Cheap: count the host pools the serve log names on the 2.13.0 boot. If more than 4, an upstream issue with the count |
| 2 | Strata [#11448](https://github.com/Niko1221/Strata/pull/11448) (open, 24 Dec) | A WMMA score kernel read each query's count with a **lane shuffle inside a branch that differs per lane**; on the R9700 the source lanes had left the branch, so the value was undefined, 256 of 1,024 queries kept old scratch, and the prompt attention page-faulted. Fix: read once before the loop while every lane is active | Same family as aiter #9613, which `g4r_wave.h` now guards. Our plugin has about 38 shuffle, DPP, readlane and permlane sites (22 in `r4d_common.h`, 3 each in `g4r_wm_body.inc` and `g4r_i8_lean.inc`). None was checked for this pattern | Cheap: read each call site's enclosing branch; the radisa rule for it has never been run here |
| 3 | RDNA boosts [#636](https://github.com/stew675/llama-cpp-rdna-boosts/pull/636) (open, 24 Dec) | The verify-width MMQ and MMVQ kernels compiled for **fewer waves a SIMD** (more VGPRs) through an occupancy attribute. Bit-identical. Step time −2 to −10 % at 2-8 columns, −15 % at 9-16 (gfx1100, 7900 XTX); served +6 to +11 %. The best limit is not smooth: 9-10 waves won, 8 and 11 half as much; small matrices lost | Only `g4r_hc.hip` sets `amdgpu_waves_per_eu`; our dense and expert kernels at 2-4 token rows set none. Our lesson that "a form that needs more registers usually loses" is about forms, not the compiler's occupancy target. Aimed at STATUS Later 1 (the extra 2.4 ms a row) | Minutes on `tests/quick.sh`: one attribute, 2-4 rows, same bits by construction. Not tried on gfx1201 by anyone |
| 4 | RDNA boosts [#639](https://github.com/stew675/llama-cpp-rdna-boosts/pull/639) (open, 25 Dec); project-maya [#2200](https://github.com/mw00/project-maya/pull/2200); Strata `1080bd0` (#11211, merged) | Draft depth chosen **before** each block from earlier blocks' acceptance only (score +2 for 3+ accepted, −1 for 1 or fewer; depth 3 below 3, 7 above), so sampling stays unbiased: +22.7 % against fixed 3 on short code, +6.6 % long decode (Glimmer 30B, two AMD cards). maya replaced its linear cost fit by a convex one after a regression; Strata retries a window size that cold first rounds over-priced | A concrete, measured form of STATUS Later 2's rule ("may only read earlier drafts"), and two notes that cost models need guarding against cold-start and convex costs | A rule to sweep beside Radiance's confidence product; no kernel work |
| 5 | Strata `f7ab8eb` ([#11266](https://github.com/Niko1221/Strata/pull/11266), merged 24 Dec); project-maya [#2208](https://github.com/mw00/project-maya/pull/2208) | On Linux ROCm, pinned host memory counts against amdgpu's TTM `pages_limit` (about 15 GiB on a 32 GB host); past it, pins fail or fall back. maya: a `MADV_HUGEPAGE` mapping made a first touch compact memory on the spot, 4-10 s for a 9 GiB pinned area instead of about 1 s | SERVE.md says the Coder pins about 19.4 GiB in a 31 GB container. Whether all of it is really pinned, and on which limit, is unchecked. Pairs with upstream #1673 (`MADV_NOHUGEPAGE`), already in SHORTCUTS.md | Cheap: read `/sys/module/ttm/parameters/pages_limit` on the host and look for refused or fallback pins in the serve log. Host settings are the maintainer's |
| 6 | llama.cpp [#33975](https://github.com/ggml-org/llama.cpp/pull/33975) (open, 24-25 Dec) | BF16 activations for `qwen4exp`, opt-in `--act-type`, keeping the gated delta net's gates and state, QSA selection, the n-gram (PLE) path and the MTP head in F32, the expert sum in F32, and the last FFN writing F32 | Two uses. STATUS Next 7 (llama.cpp against us layer by layer) must pin `--act-type f32` if this lands, or the reference moves. And it is another engine's map of where Flash-Next tolerates bf16, input to the accuracy budget (KL.md); claimed, not scored by them in the commits read | None now; a line in TESTS.md when it merges |
| 7 | hipfire [#1464](https://github.com/warpfront/hipfire/pull/1464), [#1465](https://github.com/warpfront/hipfire/pull/1465) (open, 25 Dec) | "Row-exact" batched forms: few-row router, expert and attention kernels built so every row is bitwise the one-row kernel's, proved stage by stage at n = 1, 2, 3, 4, 8, 16, 17, 32, 64, 65; the batched expert launches were still faster than per-row launches from 2 rows (gfx1151) | Supports idea 15 of the mining (text that changes with draft depth) and our exact mode. Their stage-by-stage probe is a test pattern for our 2-4 row dense and expert forms | A test, not a kernel |
| 8 | RadianceTP4-Lab `84928fa` (#70) | A **missing `r4d_chain_wait()`** in stock `r4d_mla_sink.hip`, and a NaN/−inf guard | One more stock kernel without its chain wait. We don't use MLA, but our chain checks only look at our own kernels | Low: worth one line in the claims or chain check that stock kernels we take are covered |
| 9 | llama.cpp [#35807](https://github.com/ggml-org/llama.cpp/pull/35807) (open, 24 Dec) | HIP allocates new kernel-argument memory on every graph-executable update and frees it only when the executable is destroyed; they re-instantiate instead | Only matters if Radiance updates HIP graph executables; it dispatches through its own AQL path, so probably not | Low: one grep of Radiance for `hipGraphExecUpdate` when codeberg is readable |
| 10 | Strata [#11453](https://github.com/Niko1221/Strata/pull/11453) (open) | Unrolling a loop removed dynamic indexing into a register array ("VGPR muxing", 65 to 64 VGPRs) in an IQ expert kernel | A cheap ISA check for our arithmetic-bound `iq2_xs`, `iq2_xxs`, `iq1_m` expert decode: look for `s_set_gpr_idx`/`v_movrel` | Minutes, from a listing |

## Smaller items

- **RDNA boosts r619-r632** (main `2b30c4f`..`5a3b146`): r621 exact per-32 int8 WMMA for dense k-quants on gfx1151, exact against MMQ (which itself rounds activations to
  q8_1, so not exact against float); r625 gfx1100 Q8_0 row concat at verify width, the same bits; r626 the `qwen4exp` sparse MTP draft attention gave higher acceptance than a
  windowed dense one (0.57 against 0.39, Qwen4-35B-A3B, one short prompt); r630 a stale pinned mirror of spilled KV served the previous prompt's bytes until invalidated on write. The rest is
  llama.cpp server, KV-window and multi-GPU plumbing.
- **RadianceTP4-Lab** 24 Dec (`03e1141`..`ae0f79e`): upstream #1702 decodes MXFP4 to fp8 by bit shifts and uses `v_dot4_f32_fp8_fp8` with no LDS and no barrier
  (+4 % Nano TP4); #1715 SDSA row-shard; additive ABI exports with no version change (`rad_buf_host_ptr`, ops `silu_mul_split`, `logits_gemm_k128_scale_add_topk`). None
  touches our ops.
- **hipfire** #1448: DFlash2 without per-window host round trips, +3.5 % prose on an R9700 (Qwen4-35B).
- **Strata** #11333/#11335 (SYCL, Flash-Next): query heads share selected KV rows in QSA prompt attention; HC up projection fused with the residual mix; Q8_1
  activations packed directly in verify. Radiance-side ops; noted for an upstream issue only.
- **ExLlamaV3**: #851 split-K slices summed in a fixed order; #843 FP8 n-gram tables with one scalar scale (Qwen4-35B-A3B-FP8); #847 host experts placed by long-run
  routing counts (70 % long, 30 % recent). The R9700 PRs listed in the mining (#626, #627, #755, #797, #813) have not moved.
- **vLLM** #77723: RDNA's `multiProcessorCount` counts WGPs. Already in our comments (`g4r_hc.hip`, `r4d_common.h`). #74854 and #74856: gfx1201 Triton GEMM and MXFP4
  tile limits; not our formats.
- **Nothing for us:** aiter, SGLang and vLLM merges in the window (all gfx1250 or CUDA); ik_llama.cpp; KTransformers; saber-engine, nib, the two tensorfold repos
  (PRs #6-#7 are docs and seeding), fitq (converter fixes), redgum; Code000's forks (Radiance, Hy4Flash, Swap, Ernie55, Memory, isa-suite, R9700Training, Qwen4,
  DARTree, NemoArch) and radiance-gguf-pack, none of which moved.

## What couldn't be reached or checked

- **Codeberg** (upstream Radiance, libr4d, radiance-ktq) and **Hugging Face** (ISTA-DASLab packs, AtomicChat, APEX quants, strata-engine) are refused by this session's
  network settings. Upstream Radiance was seen only through RadianceTP4-Lab's copy, so finding 1's claim about stock 2.13.0 is inferred, not read.
- PR descriptions, review threads and benchmark comments (git carries none of them).
- In the large repositories (llama.cpp, vLLM, SGLang, aiter, about 19,800 to 55,000 PR refs each) only the PR heads that moved in the window were listed, and those were
  filtered by title for HIP, RDNA, gfx12, R9700, Flash-Next, MTP and n-gram topics. A relevant PR with a plain title could be missed.
- None of the "ours" claims was tested on the card: the shuffle sites (2), the occupancy attribute (3) and the pin limit (5) are checks to run, not results.
