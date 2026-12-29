# G: ROCm/aiter, vllm-project/vllm, sgl-project/sglang (ROCm and RDNA work only)

Mined 24 Dec 2026. These are three very large repos, and most of their AMD work targets MI300/MI355/MI450 (CDNA3/4 and gfx1250).
CDNA has MFMA, wave64, a bigger LDS and an fp8 MFMA path, and gfx1250 has TDM, clusters and its own WMMA forms. None of that
carries to the R9700, and those items are skipped below unless the idea itself carries over. Figures are the authors' own, not ours.
Nothing here has been tested on our kernels.

How it was read:

- Commits only (`--filter=tree:0`). I mined squash subjects on each default branch from 20 Dec 2025: aiter 4,093, vLLM 15,963, sglang 17,818.
- PR heads were fetched with `--depth=20`. vLLM: all 37,711 PRs numbered 30282 or above (Dec 2025 on). sglang: all 40,633 PRs
  numbered 14764 or above. aiter: PRs 1600-2698 plus the newest unmerged ones, about 2201 of its 7,749 PRs since Dec 2025 (newest unmerged first) by the
  time of writing. The fetch of the other unmerged aiter PRs was stopped for time, so they were not searched.
- Grep over subjects and bodies: gfx12/gfx1201/RDNA/R9700/wave32/WMMA/SWMMAC, skinny/GEMV/split-K, MoE decode, int8/dot4,
  waitcnt/execz/spill, offload/SDMA, MTP/verify.
- **Read in full** (commit bodies and the key diff hunks): aiter #9307, #9513, #9613, #9075, #8708, #7480, #8394, #9995;
  vLLM #45559, #67341 (all 20 commits), #74287, #57286, #49321, #65559, #67226, #72230, #73077, #53987, plus the design comments of
  `csrc/rocm/skinny_gemms_int4.cuh`, `skinny_gemms_int8.cuh`, `mxfp4_w4a8_gemv_rdna3.cu` and `moe_w4a8_decode_rdna3.cu`;
  sglang #46327, #50686, #55190, #55191, #46808.
- Everything else was read **by title only**.

## ROCm/aiter

aiter's gfx1201 work is attention (FlyDSL/Triton Sage and Sol attention for diffusion), tuned Triton configs, FP8 GEMMs, and one
hyper-connection kernel. Its MoE and GEMV work is MI300/MI355/gfx1250. `mined.toml`'s earlier note (tuned MoE tables and the small-M
bf16 MoE, #4740) still stands.

| Idea | Source | What it does | Their gain, hardware | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| **A1. One persistent launch for a hyper-connection site, measured on an R9700** | [#9307](https://github.com/ROCm/aiter/pull/9307) `c297ece`, merged 15 Dec | The down GEMV, SiLU and up GEMV run in one launch of 130 resident blocks. Each block streams a slice of the down weight, sums the streams in LDS, and publishes one 16-byte bf16 slot. It then does a release add on a counter that is never reset (each launch adds 128, so the epoch is the value at entry). **Before waiting, every wave issues the loads of its up rows**, so the second weight stream overlaps the first. Up dots use `v_dot2_f32_bf16` and a reduce-scatter (16 shuffles instead of 80). Co-residency is bounded by WGPs x 6 blocks. Also: a wave owns one stream's 512-byte weight row, because per-channel 2-byte stores ran 1.5-2.5x slower on gfx1201 | Qwen4 shape (hidden 8192, lowrank 256), cold weights, graph, us a layer: M=1 27.5 Triton / 22.6 two kernels / **17.1** one; M=2 28.0/26.7/**17.4**; M=4 29.0/30.7/**20.5**. Its reviewer measured only 1.07-1.23x on another R9700. At M=8 the accumulators spill, so it stops at M=7 | dot2 changes the last bits | Our one-launch forms (`G4R_HC_ONE`, `UP2`, `DN2`, 22 Dec) won only at 1 row (16.5 against stock's 19.3 us) and lost from 4 rows; they had neither the up loads issued before the wait nor the epoch counter. Stock is 19.3/19.3/20.5/22.0 at 1/2/4/8 | **medium**: hc is 2.83 ms against a 2.0 floor. Their gain holds at 2-4 rows, where ours lost. Only the bits-preserving parts (early up loads, epoch counter, 16-byte slots) avoid a KL test |
| A2. Keep every load ahead of the gate math | [#9513](https://github.com/ROCm/aiter/pull/9513) `28f49a4`, merged 21 Dec | The scheduler hoisted the sigmoid above most weight loads. Injection loads were issued with the others and fenced with `sched_barrier(0)`, so all 26 loads go out before the first wait. Also: FMA accumulation in half-width vectors | -0.0 to -0.82 us a down kernel on gfx950 (Flash-Next TP2 shapes) | same bits for the fence; FMA changes them | Matches ktq's scheduling-fence row (section 7, candidate) | medium: a second source for the fence; check our hc and dense loops for loads sunk below math |
| **A3. A wave32 reduction sunk into the caller's branch gives wrong sums** | [#9613](https://github.com/ROCm/aiter/pull/9613) `9f4fc73`, merged 16 Dec | With ROCm 7.1's compiler for gfx1201, the last DPP `row_xmask` step and the `v_permlanex16` of a wave reduction were moved inside `if (lane == 0)`, where only some lanes run. A block sum came out 3/4 of the true one, and an argmax picked the wrong token. ROCm 7.2 was right. Fix: end the reduction with an empty `asm` on the result (`aiter_dpp::pin`), which emits nothing but cannot be sunk | correctness, gfx1201 | exact | **Our `r4d_wave_sum` (`r4d_common.h:196`) is the same DPP + `v_permlanex16` chain, with fetch-inactive off (`false, false`), and every caller then does `if (lane == 0) gg_put(...)`** (`g4r_gemv_body.inc`, `g4r_i8_body.inc:233`). Our checksums pass with today's compiler | **high, cheap**: pin the result (or set fetch-inactive), and check the ISA for `v_permlanex16` after `v_cmpx`. radisa has this rule, and it has not been run here |
| A4. Graph replay for power samples | [#7480](https://github.com/ROCm/aiter/pull/7480) `e7d4441`, merged 3 Dec | Their tuner ranks kernels by energy. Eager launches left the GPU idle between calls and read 12-28 % low in watts, so it now replays a CUDA graph holding about 1 ms of work and ranks eager samples below graph samples | (method) | - | Rule 12 says to count power. Our benches launch eagerly | medium: if we log power for a kernel A/B (STATUS Next 3), sample inside a chained or replayed loop, not between launches |
| A5. An exact fix for a tiny-amax row | [#9995](https://github.com/ROCm/aiter/pull/9995) `5a92a0f`, open | When the quantiser's scale would be subnormal, scale the row and its peak by the same power of two first; zero rows get a unit denominator | correctness | exact | NEW-KERNELS section 7 already has "apply: ours guards only amax 0, not a denormal amax" (boosts) | medium: this is the exact way to apply that row |
| A6. A fused spec-verify pick | [#8708](https://github.com/ROCm/aiter/pull/8708) `8b6b4b4`, merged 29 Nov | The target draw of every verify row plus the bonus pick in one launch: greedy rows by `topk(1, tie=low)`, sampled rows by a Gumbel-max race on caller noise | none stated against one card | exact for the given noise | Radiance's sampler, not ours | low: only if a trace shows the sampler's launches |
| **A8. Grid order: blocks that run together should stream along rows** | [#8924](https://github.com/ROCm/aiter/pull/8924) `a72fabe`, `0af2b18`, open | A (row blocks, column blocks) grid made programs that run together cover one 256-column stripe of many rows. On gfx1201 that loses bandwidth at every row pitch and collapses it at large power-of-two pitches. A 1-D grid with the column block fastest fixes it | **gfx1201**: N=8192 (16 KiB bf16 pitch) 138 GB/s; column-fastest 584-597 GB/s at every shape, M=16384 | exact | Our dense and expert rows give each wave a whole row, so waves that run together read rows a pitch apart. GGUF pitches are not powers of two; bf16 and f32 buffers (hc, activations, the PLE table) may be | medium: list each kernel's row pitch and block order; anything at a 2^k pitch is a suspect |
| A7. A wide tile gives wrong accumulators | [#8394](https://github.com/ROCm/aiter/pull/8394) `a1291d0`, merged 25 Nov | A gfx1250 tile needing 521-762 VGPRs, with heavy spills, computed rows 0-31 of each tile wrong, deterministically; the cause was never found | gsm8k 0.95 to 0.12 | - | Our kernels report 0 spills | low: one more reason to keep the spill gate |

Skipped: gfx1250 MegaMoE, MLA, TDM and all-reduce work, gfx942/gfx950 tuned rows (~400 PRs); gfx1201 attention for diffusion;
GDN kernels (#7239, #9318; Radiance owns ours); small-M bf16 hgemm policies (#9075, gfx942/gfx950 only, 3-22 % at M=1-5).

## vllm-project/vllm

vLLM has its own RDNA kernels in `csrc/rocm/`: skinny GEMMs (bf16, int4, int8, SWMMAC), RDNA3 W4A8 MXFP4 GEMV and MoE decode,
Octave 3-bit KV, and RDNA attention. Its `Qwen4Exp` model is our Flash-Next family (hyper-connections, PLE n-gram tables, QSA).
The richest find is an open RDNA4 MXFP4 series, measured on gfx1201 with commit-by-commit figures.

| Idea | Source | What it does | Their gain, hardware | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| **V1. SWMMAC: 8 token rows fill a 16-row matrix-core tile** | [#45559](https://github.com/vllm-project/vllm/pull/45559) `f5dd110`, merged 16 Nov (bf16/fp16, N=5-8 rows); [#67341](https://github.com/vllm-project/vllm/pull/67341) `8ecbd1d`, open (fp8, M ≤ 8) | `v_swmmac_f32_16x16x32_*` takes a 2:4-sparse 16x32 A stored as 16x16 plus an index. Each token row r becomes two sparse rows. Row 2r keeps K pairs {0,1} of each quad (index `0x44444444`), and row 2r+1 keeps pairs {2,3} (`0xEEEEEEEE`). Both rows multiply the same dense B, and the epilogue adds the two partial rows. So 8 rows cover a full K=32 step with no padding, and one instruction does the work of a padded WMMA on 16 rows. KW waves split K inside the block and reduce through LDS (KW=8; 16 below N=1024), each with 4 groups of loads in flight | gfx1201, K=4096: N=4096 **19-20 us flat for M=1..8** (fp32 GEMV 37-78 us); N=11008 36-44 us (72-168). The MoE form reaches the weight-stream roofline from M=8 (265 MB in 408 us, about 650 GB/s) | integer forms (`swmmac_i32_16x16x64_iu8`) exact; float forms add the two halves in another order | **New**: nothing in `docs/`, `attempts/` or `plugins/` mentions SWMMAC. Our dense rows cost +12-16 us a row past the first (arithmetic-bound), and the int8 expert kernels stop at 4 rows | **high**: it is STATUS Later 1 ("make the second and later token rows cheaper; then draft deeper"). It fits the int8 dense rows (`G4R_GV_I8`) and the int8 experts directly, exactly. For exact float rows it applies only where the activation is already bf16 |
| **V2. Make loads unconditional: clamp the index, mask the result** | #67341 `4838409` and `e96d35d`, open | Loads under `if (n_ok)` / `if (a_ok)` sat in execz regions, which the compiler cannot count, so it emitted `s_wait_loadcnt 0` before nearly every group. `wave = tid >> 5` was a VGPR, so even uniform checks became `v_cmp` + execz. Fix: padding rows read row 0, out-of-range columns read column N-1 (dropped at the store), tail refills re-read the last group, the wave index goes through `readfirstlane`, and a ring of raw loads is refilled right after use | MoE pair M=1 116 to 108 us, M=256 1056 to 980; dense direct WMMA 50 to 66-73 TF/s (with a 4-group ring); only an 8 % gain while the loads stayed conditional | exact | Partly ours: `g4r_i8_body.inc:202` clamps `Vc` for `kWide` only. Other forms load under `if (V < UK)`, and `n >= A.N` / `n0 < A.N` gate whole rows. Not checked for execz in the ISA | **high, cheap**: count `s_and_saveexec` and `s_wait_loadcnt 0` per loop body in our expert, dense and WMMA kernels (`kernel_resources.sh` could report it) |
| V3. Buffer-resource loads: out-of-bounds reads return 0 | #67341 `ca89b0c`, open | One descriptor per expert. 32-bit offsets replace per-lane 64-bit address arithmetic, and K-tail clamps go away because out-of-range groups read 0 | VALU/WMMA 0.84 to 0.63 a loop body; gate_up 108 to 111 TF/s (prompt) | exact | hipfire's "one descriptor per expert" row (section 7, candidate); ktq: a negative offset returns 0 | medium: prompt kernels; a second measured source on gfx1201 |
| V4. Measure in one process, with a clock probe | #67341 `1efb607`, open | The same binary read about 84 or about 55 TF/s from one process start to the next. They now alternate the two forms inside one process and time a fixed bf16 matmul each round as a clock probe | (method) | - | Our rules: interleave boots, one build, one power level | medium: add a fixed clock-probe kernel to `form_bench` / `moe_bench` runs |
| V5. A small-N grid needs more waves on K | #67341 `fc8db56`, `8edfa1b`, open | Skinny kernels launch ceil(N/16) blocks x KW waves. They double KW while blocks x KW < 512, capped at 16. Qwen3.8-27B's delta-net `in_proj_ba` (N=96) at M=1: KW 8 22.4 us, **KW 16 12.9 us** | gfx1201 | exact up to the order of the LDS reduce | Ours: a wave owns a row over all of K. Section 7 says fewer than about 64 blocks can't fill the card. Splitting K lost when served (ktq) and as separate launches (ds41) | medium: count blocks a launch for our narrow dense shapes (the delta net's small projections); in-block K split with an LDS reduce is the untried form |
| V6. Batched host-device copies may run on the compute units | [#65559](https://github.com/vllm-project/vllm/pull/65559) `f86a3e2`, merged 9 Nov | From HIP 7.16 on, `hipMemcpyBatchAsync` host-device runs as a blit kernel (`__amd_rocclr_copyBufferBatch`) on the CUs and slows decode beside it. The flag `hipMemcpyFlagExtPreferCE` (0x100) keeps it on SDMA | none stated | exact | Radiance copies experts on the second DMA engine. Not checked which HIP call it uses or which HIP is in our 2.13 image | **medium, cheap**: look for `__amd_rocclr_copyBuffer*` kernels in a long-context trace, where experts move most |
| V7. A compiler hoists a zero accumulator and spills | [#67226](https://github.com/vllm-project/vllm/pull/67226) `77eca0d`, merged 12 Nov; [#72230](https://github.com/vllm-project/vllm/pull/72230), merged 8 Dec | Since llvm-project#216372, MachineLICM hoists the all-zero accumulator that starts a WMMA chain out of the loop, pinning 8 VGPRs: 288 of 1,344 gfx1151 builds spill, and decode goes from 75 to 123 us. Fix: take the zero from an empty `asm`. Separately, scratch spills produced NaN output on gfx11, and clang 23 (ROCm 10) spilled kernels that clang 22 did not | gfx1151, gfx11 | exact | Our WMMA prompt kernels start chains from zero; 0 spills today | medium: apply at the next compiler move (ABI-REBASE: compare spill counts before and after) |
| V8. LDS: 16-byte pieces laid out by lane collide on banks | `csrc/rocm/skinny_gemms_int4.cuh` (comments, merged) | Lane i's first 16-byte piece lands on banks 8i..8i+3, so every fourth lane collides and LDS read bandwidth halves. Store piece-major: piece p of lane i at p x 32 + i. Also: signed indices with shift and mask (unsigned `row/8`, `row%8` cost 256 VGPRs and 68 bytes of scratch instead of 239), and an unchecked loop for whole K steps so the weight loads issue together | gfx115x | exact | Our staged tiles are padded by an eighth (section 7). `gg_stage16` / `W16` read layout not checked | medium: check the W16 staged reads for this pattern |
| V9. An exact 8-row output layer in one launch | [#57286](https://github.com/vllm-project/vllm/pull/57286) `b6b1fc9`, open | Two M4 groups interleaved across adjacent workgroups write one 8-row output, keeping the M4 sum order | R9700, bf16 vocabulary head: 8.06 ms for two M4 calls to 4.06 ms | exact | ds41's "read each block once for all rows" | low: covered |
| V10. Sampled drafts with p/q acceptance | [#73077](https://github.com/vllm-project/vllm/pull/73077), merged 17 Dec (MI355X recipe) | `draft_sample_method: probabilistic`: MTP samples its drafts and verification uses the probability ratio | accepted tokens per draft 1.67 to 1.91 on sampled traffic | distribution-preserving | **Covered and better**: our draft coupling ties the draft to the request's own sample (66 to 76-79 % accepted) | low |
| V11. FLy: lossy deferred verification | [#53987](https://github.com/vllm-project/vllm/pull/53987), merged 19 Oct | It may defer a rejection at a high-entropy position if the following drafts agree. It needs depth 2 or more | none stated | **lossy** (not distribution-preserving) | - | low: breaks the output distribution |
| V12. Demand-gathered cold experts | [#49321](https://github.com/vllm-project/vllm/pull/49321), open | Experts in pinned RAM, a fixed hot set copied each forward. "Routing is flat and cross-layer prefetch is dead (~3.4 %), so demand gather beats prediction" | Qwen3.5-122B on 2 x 24 GB RDNA3 | exact | Matches ds41/hy4 ("guessing ahead mostly lost") | low: a third source for that lesson |

Read but not carried: the RDNA4 Qwen4 hc as two Triton kernels (#74287, open: hidden 2048, a last-arriver reduction, no figures);
folding an E8M0 scale into an E5M2 exponent (#67341 `44d2616`). It is lossless only for power-of-two scales, which GGUF blocks don't have.
Also: the RDNA3 W4A8 GEMV and MoE (activations permuted 0,2,4,6,1,3,5,7 to match nibble order; GGUF already lays nibbles out contiguously);
the int8 and int4 lm_head (lossy requantising); Octave 3-bit KV (our KV is fixed `i8`).

## sgl-project/sglang

sglang's RDNA work is mostly enabling things (build arches, Triton defaults). Its Qwen4/Qwen3.8 kernels are gfx950. Three ideas carry over:

| Idea | Source | What it does | Their gain, hardware | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| S1. Split-K sparse decode and verify over the selection, KV read in place | [#55190](https://github.com/sgl-project/sglang/pull/55190) `aa22511`, merged 9 Dec | The path packed each row's 2K-token selection into scratch and ran one program per row and head. Now each row's selection is split over programs, K/V are read through the token table, and the splits are merged by log-sum-exp | 90-130 to 7-27 us a layer at 1-32 rows (MI355X, graph) | near-exact (LSE merge order) | QSA costs us 1.04 ms a step at 246K (13 launches; `attempts/2026-12-21-radiance-2.11.md`); stock Radiance's kernel | medium: only at 128K and past, and it is stock's code; time `qsa_merge`/`qsa_local` against their per-row structure first |
| S2. Top-p without sorting | [#46808](https://github.com/sgl-project/sglang/pull/46808) `af31aa6`, `d3d6331`, merged | Finds the top-p pivot by searching on fp32 bit patterns (non-negative floats order like int32), not a full sort. Fix for small top_p: sum the kept mass directly | the sort alone was 3.6 ms of a 36 ms step (384 rows x 154,880 vocab) | exact set; row sums to 1.4e-7 | Not looked at: Radiance's sampler on our sampled requests | medium, cheap to check: does a sampled trace show a sort? |
| S3. Row-stride padding against cache-channel aliasing | [#46327](https://github.com/sgl-project/sglang/pull/46327) `a470d74`, merged 2 Nov (vLLM's `cache_aliasing_pad_elems`) | A row stride that is a multiple of 2 KiB puts the rows a skinny GEMM reads together on one L2/MALL channel; 128 bytes of padding spreads them | gfx1151, figures not stated; aiter #8924 (A8) measured the same effect on **gfx1201** (138 against 590 GB/s at a 16 KiB pitch) | exact (layout only) | Our GGUF row strides (1,360-2,100 bytes at K=2560, e.g. q6_K 2,100, iq4_xs 1,360) are not multiples of 2 KiB | low: checked by arithmetic, but check any K whose row bytes are |

Skipped: the K-start rotation for bf16 small-M (#50686, gfx950; rotation lost on short K there); hc combine fused with the next
norm (#55191, 3.1 against 5.4-6.0 us on MI355X; whether stock's `hc_write_read` already folds the next norm was not checked); MegaMoE, DSA, NPU and diffusion work.

## Ideas, ranked for gfx1201 and these packs

1. **SWMMAC for 2-8 token rows** (V1): exact in int8, and flat time from 1 to 8 rows on gfx1201. That makes MTP depth 2-3 and two requests
   cheap on dense and expert rows. New here.
2. **Pin the wave reduction** (A3): cheap, exact, a latent wrong-sum bug pattern in our `r4d_wave_sum` + `if (lane == 0)` code.
3. **Unconditional clamped loads plus `readfirstlane` wave index** (V2): check our loops for execz drains; exact.
4. **hc in one persistent launch with the up loads before the wait** (A1): measured on an R9700 at 1-4 rows, where our form lost.
5. **Small-N in-block K split** (V5), **power-of-two pitches against block order** (A8, measured on gfx1201), and the **SDMA flag / blit-copy check** (V6). Each is a trace, a block count or a pitch list away from a yes or no.

## Lessons this contradicts or updates

- NEW-KERNELS section 7, "WMMA tiles the token axis at 16, so at draft-verify widths the tile is mostly padding" (hipfire,
  dartree): **SWMMAC removes that padding** for up to 8 rows on gfx1201 (V1). The row should say so.
- NEW-KERNELS section 7, "A conditional prefetch makes the compiler wait for every load": **refined.** The mechanism is execz regions,
  whose loads the compiler can't count, and a VGPR wave index turns uniform checks into execz too. The fix is clamped unconditional
  loads plus `readfirstlane` (V2, #67341 `4838409`).
- NEW-KERNELS section 7, "Splitting K into more slices for narrow weights: nothing served. Don't split K for narrow int8 decode":
  **qualified.** An in-block K split with an LDS reduce gave 22.4 to 12.9 us at N=96 on gfx1201 (V5). The losses were separate
  launches (ds41) and a bench-only gain (ktq).
- NEW-KERNELS section 7, `v_permlanex16` row (maya) and radisa's "`v_permlanex16` right after `v_cmpx`": now a **known
  compiler-version bug on gfx1201** (ROCm 7.1 vs 7.2, #9613), and our helper has fetch-inactive off (A3).
- `attempts/2026-12-22-radiance-2.12.md`, "Nobody has it: no `dot2` in stock's hc files…": **stale.** aiter #9307 uses
  `v_dot2_f32_bf16` in a gfx1201 hc kernel, and it is merged.
- `mined.toml` `aiter.next` ("nothing on launch cost"): the epoch counter and co-resident single-launch protocol in #9307 is
  launch-cost work on gfx1201.
- LESSONS, "Compare times only within one build and one power level": add the **in-process clock probe** (V4). The same binary
  varied 84 against 55 TF/s between process starts on gfx1201.

## Not read

- About 2,100 unmerged aiter PRs, mostly from Jan-Nov 2026, were not fetched (the fetch was stopped for time; about 6 minutes a batch of 400). They were seen by squash title only
  where merged; unmerged ones were not searched.
- vLLM's terse squash commits (#63835, #66444, #73256, #57199, #57015, #66133 and other W4A16 skinny tuning for gfx115x): titles
  only. Most are gfx1151 tile tuning.
- sglang's RDNA enablement PRs: titles only. No WebSearch figures were gathered for V1 (one search, nothing new).
