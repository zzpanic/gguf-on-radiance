# E. ggml-org/llama.cpp: pull requests mined, 24 December 2026

Read only, through git: `git clone --filter=tree:0`, then the heads of every PR from #18200 (20 Dec 2025) that is not on master as a squash commit.
Every figure below is theirs, on their model and machine: a reason to test, not a result.

**Scanned:**
- Master: 6,157 squash commits from 24 Dec 2025 to 24 Dec 2026 (to #35691), read by subject. About 180 are HIP/AMD and about 330 are CUDA kernel, MoE,
  fusion or speculative work. Of those, 40 commits were read with their message, and the diff where it mattered.
- PRs not merged: 4,832 heads in the range (2,120 open, 2,712 closed), each fetched with `--filter=tree:0 --depth=20` and its own commit subjects listed.
  About 1,260 match the topics by subject and about 220 are HIP/AMD; those were read by title.
- Messages, and diffs where needed, read for about 30 of them: 30801, 32813, 35190, 35430, 34624, 33207, 26301, 28178, 28414, 32066, 33429, 27210,
  33976, 34015, 28136, 30772, 29536, 30593, 30763, 33434, 34217 and others.
- "Closed" means closed without its number reaching master; a few may have landed under another number.

**Something to know first:** llama.cpp now serves our model. `qwen4exp` (Qwen3.8-Flash-Next) was added on 27 August 2026 (#27742), with MTP, the
n-gram (PLE) table, QSA and hyper-connections. So its qwen4exp commits are about the same graph as ours. One figure for orientation (#28123, machine not
stated, UD-Q4_K_XL, MTP with up to 3 drafts): 183 tok/s on code and 144 on prose, against 108 with no draft.

## Ideas, most promising first

### 1. n-gram rows: read only what a step needs, in parallel, and keep the hot rows whole in RAM
- **Source:** #28136 (closed, 2 Sep 2026; commits `90fde1f7f`, `c6a9e5c9a`, "direct reads for the lazy PLE table"); #30772 (closed, 18 Oct,
  `2809a0897`, a direct row reader for the PLE tensors); #33976 (open, 7 Dec, `fe7cd6eee`, "cache hot PLE rows in RAM"); #34015 (open, 7 Dec,
  `2c84ccb4b`, "defer PLE gather to first PLE layer").
- **What they do:**
  - They give the cause plainly: "each cold PLE row demand-faults a 4 KiB page for ~90 bytes of data".
  - All row ids of a batch are known on the host before the graph runs. They are sorted, the duplicates are dropped, and they are read with parallel
    `pread()` calls; the table stays on disk.
  - #33976 adds a 4-way set-associative LRU cache of hot rows in RAM: 2^17 sets, about 524K rows, about 38.5 MiB for IQ4_NL.
  - #34015 starts the page prefetch when the inputs are set and gathers only at the first PLE layer, so the read overlaps the layers before it.
- **Their figure:** cold, varied prompts on Qwen3.8-Flash-Next went from 218-360 tok/s to 542-741 on a GB10 (2.0-3.1x), within about 6 % of warm.
  Warm, decode and greedy outputs were the same, bit for bit. #33976 states no figure.
- **Output:** exact.
- **Ours:**
  - The overlap with the layers in front is already ours: about 310 us, `attempts/2026-12-23-rows-and-ngram.md`.
  - The scales in RAM are `G4R_NGRAM_SCALES` (written, not built).
  - Rows stored whole in the pack were "considered", and "more reading threads: no sign of a gain" (a rough test whose own overhead may be in it).
  - **New:** a small cache of whole hot rows (codes and scales together, 90 bytes each), keyed by row id. A hit costs no read at all, where
    `G4R_NGRAM_SCALES` takes 3 GiB to save half the reads. Also new: `pread`/`O_DIRECT` at a real queue depth, against faulting pages one after another.
- **Fit: high.** The measured wait is 2.3 ms a step on a reply's first run. Repeated trigrams (code syntax, boilerplate) should hit a 40 MiB cache
  often; the row ids in our traces can give the hit rate offline before anything is built.

### 2. Matrix cores for 3 to 16 token rows of the dense K-quants, tuned on gfx1201
- **Source:** `8d19519d` (#32224, merged 28 Nov 2026, "few-row MMQ with WMMA", RDNA3.5 then RDNA4); master's `mmq_few_wmma_ncols_range` in `mmq-few.cu`.
  The CUDA form is `0fb8f157` (#31533) and `8777c0c8` (#32065, `MUL_MAT_ID`).
- **What it does:** 16x16x16 int8 WMMA with the token rows as the A operand, so a weight row's scales stay in one lane. Q4_K, Q5_K, Q6_K and IQ4_NL.
- **Their figure:** master's crossover table, "tuned on the Radeon RX 9070 XT (gfx1201)". It beats their int8 mat-vec from 3 token rows for q4_K and q5_K,
  from 5 for q6_K and from 6 for iq4_nl, up to 16. Their mat-vec is slower than ours, so for us the crossover will be later.
- **Output:** lossy (activations in q8_1), the same kind of rounding as our `G4R_GV_I8`.
  A near-exact form of our own: bf16 WMMA with the codes (small integers, exact in bf16) against the bf16 activations, f32 sums, the scales applied
  after. That one is not from llama.cpp.
- **Ours:** new. Dense rows stay on `v_dot` and plain arithmetic up to 16 rows (`attempts/2026-12-16`, `BAND`). `G4R_GV_I8` is `sudot4`. An extra token
  row costs 1.3 ms of dense arithmetic with no bytes to read (`attempts/2026-12-23`).
- **Fit: medium.** It applies at 4 rows (two requests at depth 1, or a draft of depth 3) and at depth 2 (3 rows). Not at 2 rows.

### 3. One RMS norm over the whole `hc*n_embd` stream before the MTP head (contradicts us)
- **Source:** `0a069810` (#33778, merged 5 Dec 2026; still on master on 24 Dec).
- **What it does:** it replaces a norm for each hc stream with one norm over all four. The commit says vLLM's and SGLang's Qwen4 MTP do it that way,
  and the GGUF stores the gain as `[hc*n_embd]`.
- **Their figure:** draft acceptance improves on self-fed draft steps (Qwen4-35B-A3B Q4_K_M, MTP depth 3, GB10); no number given. Target output unchanged.
- **Output:** exact for the target; it changes only the drafts.
- **Ours:** the opposite on our model. `plugins/qwen4exp_gguf/rad_block_mtp_hc.h:216` keeps one norm for each stream: Radiance issue #1469 measured the flat
  norm at 63.6 to 55.2 % acceptance overall (61.1 to 38.1 % on JSON) on qwen3.8-next-flash.
- **Fit: medium.** The two may simply differ by model (Qwen4-35B against Qwen3.8 Flash-Next), but ours was measured at depth 1 and theirs at depth 3.
  Re-check before drafting deeper (STATUS, Later 1-2).

### 4. A history-based controller for the draft depth
- **Source:** #27210 (closed, 18 Oct 2026; `d47d31c20`, `97f26b5b8`, `ec917da94`).
- **What it does:** a state machine with a climb counter. Consecutive fully accepted drafts raise the depth one step, from a table that rises fast to 3,
  bars 3 to 4 until 10 full accepts in a row, then climbs fast. A drop-pressure budget, the sum of `n_draft - n_accepted` against
  `max(depth*5, 20)`, lowers it. It reads only the outcomes of past rounds.
  The same PR found dead work: the recurrent snapshot loop wrote `n_rs_seq + 1` conv-state copies a round where a rollback can reach only
  `n_seq_tokens - 1`, about 2.6 % a round at `n_rs_seq` = 10.
- **Their figure:** tested on Qwen3.8-27B; the figures are in the PR review, which could not be read.
- **Output:** exact for greedy text. Sampling is safe because the rule never reads the draft it admits, which meets our own rule (STATUS, Later 2).
- **Ours:** new. Radiance's adaptive depth multiplies the chain's confidences inside the step.
- **Fit: medium.** It goes with STATUS Later 1-2, and it can sit beside the confidence stop. Also check how many GDN snapshots a depth-1 verify writes.

### 5. Simulate the expert cache offline from a logged routing trace; frequency-aware eviction
- **Source:**
  - `c4fb5796` (#31233, merged 6 Nov 2026, "ClassLRU": one LRU list for each frequency class, recency and frequency decayed with a 128-token half-life,
    victim the slot with the largest age/2^class);
  - `33d6135c` (#30637, a 50/50 SLRU, which it replaced);
  - `ade31000` (#33963: the lookup and the copy of missing experts run on the card, in the graph, with no round trip to the host each layer);
  - `f8b2ea0b` (#33473: the prompt's large scratch serves as expert cache during decode);
  - `docs/moe-cache.md` and `scripts/moe-cache-tune.py`.
- **What it does:**
  - The tuner logs the routing (`LLAMA_MOE_CACHE_TRACE`), fits the machine's upload and CPU speeds from 6 short runs, then replays the trace through a
    copy of the cache logic to predict tok/s for other cache sizes and CPU shares.
  - Misses are filled in expert order, so neighbouring experts land in neighbouring slots and go up in one copy.
- **Their figure:** none stated in the commits.
- **Output:** exact.
- **Ours:** placement and eviction are Radiance's (`expert_tiered`, the prefetch DMA ring; `attempts/2026-12-21-radiance-2.11.md`). We have no offline
  simulator. Pinning hot experts was dropped on another project's measurement (`attempts/2026-12-24`); a frequency class with decay is different from a
  fixed pin.
- **Fit: medium.** It matters for IQ3_S and IQ3_XXS (experts in RAM) and the Coder at 256K. The replay method is cheap and needs no build. A better
  policy would go upstream as an issue with the replayed numbers.

### 6. Read the quantized KV cache once for each KV head, not once for each query head (decode, RDNA4)
- **Source:** #30801 and #30803 (closed, 16 Oct 2026, `dbfa857dd`); #32813 (closed, 15 Dec, "Reduce KV cache reads in RDNA flash attention");
  master's `fattn.cu` now groups query heads for RDNA4 in its tile and MMA paths.
- **What it does:** the decode attention kernel read a q8_0/q4_0 K block once for each query head (up to 8 times). The fix puts one 32-value K block in
  one lane and dots it against every query head of its KV head in the same pass.
- **Their figure:** **on an R9700** (ROCm 10.1): Qwen3-30B-A3B q4_0 at 64K from 32.1 to 71.7 tok/s; Qwen3.6-35B-A3B q8_0 at 128K from 36.1 to 66.2.
- **Output:** near-exact (reordered sums; FLASH_ATTN_EXT 4030/4030).
- **Ours:** attention is Radiance's. Unknown whether its `i8` decode attention reuses K/V across the query heads of a KV head.
- **Fit: medium.** Only at long context, where the Coder goes from 18.8 to 29.6 ms a step at 246K. One trace at 128K settles it; if not, an upstream issue.

### 7. Sum fewer times in float: add the integer dot products of a sub-block before scaling them
- **Source:** `2744e48d` (#30517, merged 17 Oct 2026, "faster MMVQ for low-bit types").
- **What it does:** raises the values a lane holds from 1 to 2 words and accumulates `dp4a` results in `int` across the values that share one scale,
  then does one float multiply.
- **Their figure:** none stated.
- **Output:** near-exact (fewer roundings, not the same last bits).
- **Ours:** in `gg_unit_exact_i8` (`plugins/g4r_kernels/g4r_kernels.hip`, about line 1100, the `G4R_GV_I8` form) each group of 8 values gets its own two
  FMAs. For q4_K and q5_K the 4 groups of a 32-value sub-block share the weight's scale and the activation's (per 32), so one FMA pair a sub-block would
  do: 4 times fewer, 2 times fewer for q6_K's 16-value scales. Their other trick, an offset by a second `dp4a` against `0xE0E0E0E0`, is already beaten here
  by the activation sums staged once.
- **Fit: medium.** It counts only where the dense rows are limited by arithmetic, which is 2 rows and more, and only if `G4R_GV_I8` is turned on.

### 8. A sparse-attention top-k with a fixed order, or greedy text isn't reproducible
- **Source:** `d521ac52` (#33007, merged 10 Dec 2026, qwen4exp QSA through K/V row lists).
- **What it does:** "the CUDA radix top_k writes [indices] through an atomicAdd, so the set is the same on every run but its order is not". The
  attention sums then run in another order on each run, and greedy decoding differed between runs. Fixed by placing each pick at its rank.
  #32813 (closed) also notes padded attention tiles that "made the output depend on earlier requests (cause not found)".
- **Output:** the fix makes the output deterministic.
- **Ours:** QSA is Radiance's (`qsa_score_mx`, `qsa_merge`, from 128K). Unknown whether its selection order is fixed.
- **Fit: medium,** as a test: two identical single-request replies at 200K should match token for token.

### 9. GDN rollback by replay instead of state snapshots
- **Source:** `d35dc4d9` (#31669, merged 24 Nov 2026).
- **What it does:** keeps the tiny pending q/k/v/gate rows of the drafted tokens. The next step's GDN kernel first replays the accepted ones from the
  committed state (no output), then runs the new tokens. Only one state is written, not one snapshot for each draft position.
- **Their figure:** none; "logits match snapshots bit for bit with random rollbacks". On `sm_89` the two loops at first rounded `expf` differently;
  the fix computes it once in registers.
- **Output:** exact.
- **Ours:** Radiance's GDN keeps "its own state and accepted count" (`attempts/2026-12-16`), which may already be this.
- **Fit: medium-low.** GDN is 0.68 ms a step all told. Check how many states a verify writes.

### 10. Mat-vecs that share an input in one launch
- **Source:** `e251ff1f` (#34307, merged 22 Dec 2026).
- **What it does:** consecutive MUL_MATs on the same activation: the activation is quantised once and each weight type runs in one launch. A reorder
  pass pulls group members up to 80 nodes forward.
- **Their figure:** none in the commit. It is built only for NVIDIA Volta and newer, and is left out on GB10 because there was "no decode gain there".
  HIP doesn't build it.
- **Output:** exact.
- **Ours:** already our lead (boosts r601, `attempts/2026-12-24`).
- **Fit: medium,** and no proof for AMD. The GB10 exclusion is a warning: on a device short of memory speed, saving the launch did not pay.

## Already ours, or not for us (llama.cpp's form is weaker or doesn't apply)

| Source | What | Ours |
|---|---|---|
| #34624 (closed), #33207 (open), `f46bc30c` (#27962), #28616 (open) | IQ2/IQ3 signs by `v_perm_b32`, SWAR `__vsub4`/`__vcmpne4` | `G4R_I8_BITS` (`gg_signp`); served on the Coder, no gain |
| `27b93cbd` (#19624) | iq2_xxs/xs, iq3_xxs: 8 grid bytes in one load, sign parity by popcount, broadcast signs | `gg_sign7` (popcount parity), `I8U<>` |
| #34534 (open) | iq4 table lookups by byte permute | `I8U<GG_IQ4_NL>::cv` |
| `e4221480` (#26753) | q2_0 dot by permute on gfx1201 | weights in plane order, the "-1" from activation sums staged once (`I8U<GG_Q2_0>`) |
| `8e821c72`, #26466, #33375, #32839 | DPP and readlane reductions | `r4d_wave_sum` (row_xmask DPP), `red16` |
| `ec16a072` (#20905) | MoE mat-vec for 2-8 tokens, a warp each token, no reuse | ours reuses each weight row across the token rows |
| #35190 (open), #35430 (closed), `617db241`, `10e2aca0` | R9700 MMVQ warps by row length, 2 rows a block at 2-8 columns, a branchless tail (odd row count reloads the last row), dense batch capped at 4 | the same tail trick (`kI8Wide`), our own forms (W16, FACT) |
| #26301 (closed) | float dequant mat-vec for K-quants (no q8_1 step), RDNA3.5 | our FACT forms |
| `bed0a856` (#29184) | the shared expert as one more slot of the routed launch | needs the same type and shape; Flash-Next's shared expert is dense, its routed experts are iq |
| `3466812d` (#25952) | weighted MoE combine in one kernel, k 2-15, "not claimed bit-identical" | Radiance's gather; small |
| `e4a2ac75`, `ff5a2337`, `a8fd0643` | qwen4exp's hc sigmoid/scale/post chains fused | Radiance's hc kernels are already fused (`g4r_hc.hip`) |
| `9a618ae3`, `18e1bd7e`, `ca6e2e46`, `f863e431` | iq2_s, iq2_xs, q3_K, q2_K converted to q8_0 at load for prompts | not allowed: weights are served as published, and the conversion is not exact |
| #28414, #32066 (open) | prompt: next layer's RAM experts copied while this one computes (-11 to -22 % time to first token) | Radiance's prefetch ring; our lead "prompts read RAM experts in place" |
| `e79e4bf6` (#26870), `91f8c9c5` | `-funsafe-math` and `-ffast-math` removed on HIP: reassociation flipped greedy argmax, so MTP diverged from the plain run | `-ffp-contract=off` (CMakeLists.txt:72) |
| #29536 (closed) | `#pragma unroll 1` on WMMA k-loops: unrolled, they spill on RDNA4 at J >= 80 | check `g4r_wm_body.inc` with `kernel_resources.sh` at the next prompt-kernel round |

**Methods worth copying (cheap):**
- **Benchmark-only switches** that fix the acceptance rate (`2bb9bdda`, #27711) or pick experts at random (`bba84088`, #29539). They separate a step's cost
  from how many drafts are accepted and from what is cached: a clean way to time depth 2-3.
- **Bitwise-equal re-layout** (`1f073164`, #34392): a BF16 mat-vec moved to one warp a row, with lane 0 replaying the old kernel's reduction order, so
  the output is the same bit for bit. A way to change a kernel's shape within an accuracy budget of zero.
- **#28178** (open): on ROCm, small device-to-device `hipMemcpyAsync` copies go to the SDMA engine, which doesn't overlap compute and flushes L2. A copy
  kernel gave +14 to +195 % on recurrent models (Radeon 780M). Worth knowing if any per-step state copy of ours or Radiance's goes through SDMA.

## Lessons this contradicts or updates

- **`attempts/2026-12-24-kernel-experiment.md` line 54, and `rad_block_mtp_hc.h:216`** ("one norm for each of the drafter's four streams"):
  llama.cpp moved to one flat norm on 5 December (`0a069810`) and reports better acceptance at depth 3 on another qwen4exp model. Not a refutation of
  #1469 on ours, but "already ours" should say per model and per depth.
- **`attempts/2026-12-23-rows-and-ngram.md`, "More reading threads: no sign of a gain":** llama.cpp got 2-3x on cold n-gram reads from sorted,
  deduplicated, parallel `pread` (#28136). Their reads were for prompts, many rows at once. Ours was a rough script test. Retest with direct reads at a
  queue depth before ruling it out.
- **LESSONS.md, "Two requests at once share different steps each boot, so only a single request's text is a gate":** llama.cpp found single requests
  that weren't reproducible either, from an unordered top-k feeding sparse attention (`d521ac52`). Add a long-context single-request gate where QSA is on.
- **STATUS, Later 1, "Other engines run this model best at depth 3":** supported. llama.cpp on Flash-Next: 108 tok/s with no draft, 144-183 with MTP up
  to 3 (#28123).
- **NEW-KERNELS §6, "Merging ... -0.3 to -0.8 %":** not contradicted. llama.cpp's grouped mat-vec is left off where the device is short of memory speed
  (GB10) and isn't built for HIP.

## Not read

- PR descriptions, review threads and posted benchmarks. The GitHub API and pages were not used, and a web search didn't index these PRs, so most figures
  above are only what commit messages state.
- PRs before #18200; the Vulkan, Metal, SYCL, OpenCL and CPU backends; the server and UI.
- Of the ~1,260 topical PRs not merged, all but about 30 were read by title only.
- No figure here was checked on our card.
