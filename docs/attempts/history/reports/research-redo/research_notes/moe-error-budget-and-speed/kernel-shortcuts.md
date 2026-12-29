# Kernel-level speed shortcuts for low-bit quantised LLM decode and prefill on consumer GPUs (worked example: RDNA4 gfx1201, R9700)

Scope note. Sources marked **[full]** were read whole through the fetch tool (which summarises long pages; very long pages were cut at 100,000 characters where noted). **[summary-only]** means only the abstract or a partial page could be read. **[local]** means the gguf-on-radiance repository's own docs (read only); figures there marked "theirs" come from other projects and were not re-measured by this researcher. Error classes used throughout:

- **E0 exact**: same bits as the reference kernel.
- **E1 reordered**: exact in real arithmetic, different floating-point rounding (sum order, FMA contraction, scale applied once per sub-block, split-K, fusion). Small, but can flip greedy tokens and, through an int8 quantiser or a large router, grow.
- **E2 reduced precision**: an intermediate is held in fewer bits (int8 activations, fp16 accumulation, bf16 intermediates, polynomial transcendentals, 8-bit KV).
- **E3 skipped work**: computation dropped (fewer experts, sparse attention, approximated softmax tails).

The maintainer's class (2) "engine calculation method" is E1+E2+E3; E0 shortcuts cost nothing in the error budget.

## Catalogue: which shortcuts exist, with gain, error class, error cost and conditions

### Takeaway
On a memory-bound consumer card the shortcuts that pay most are E0/E1 (fewer instructions per byte, fewer launches, fewer spills, split work to fill the card, no slow fallback path); E2 int8 activations are the main reduced-precision win and must be scored per layer type by KL, because the same trick that cost nothing on one type cost 0.055 KL on another. Most E2/E3 tricks on transcendentals and softmax give single-digit per-cent at model level.

### Cited Findings

Catalogue table (gains are the source's, on its hardware; "here" = gguf-on-radiance on one R9700):

| # | Shortcut | Class | Speed gain (evidence) | Error cost (evidence) | Applies when |
|---|---|---|---|---|---|
| 1 | Int8 activations + packed int8 dot (llama.cpp Q8_1 + `dp4a`; RDNA `v_dot4`) for decode GEMV | E2 | Experts ~3x faster a step than exact kernels at 6 token rows here ([local NEW-KERNELS.md §3](docs/NEW-KERNELS.md)); llama.cpp's W4A8 dp4a GEMV reaches ~63 % of peak bandwidth vs 50 % for an fp16-hfma2 GEMV on Ada ([nxrt #1758](https://github.com/justinchuby/nxrt/issues/1758)); but a copy of it ran 0.64 ms/token *slower* because each of 320 GEMVs had its own activation-quantise launch (~2 µs each) ([nxrt #1758](https://github.com/justinchuby/nxrt/issues/1758)) | ~0.4 % relative error per expert output here ([local KL.md](docs/KL.md)); ledger 1.2x a harmless change (brief); `G4R_I8_XS` (int8 on `iq4_xs` experts) failed: 0.055 KL from one layer ([local attempts README](docs/attempts/README.md)); W8A8-INT dynamic per-token on Llama-3.1: ~99.75 % benchmark recovery, but 70B needed SmoothQuant ([2411.02355](https://arxiv.org/html/2411.02355v3)) | weight type has an int8 dot; quantise activations once per layer and share them; outlier-heavy activations (large dense models) need smoothing |
| 2 | Apply each sub-block scale once to the integer sum (`d1*sum(x*q) - m1*sum(x)`) instead of rebuilding every weight as a float | E1 | Stock rebuild ~9 vector ops a value; once-per-sub-block 1 FMA a value: Mistral-7B Q4_K_M 84→114 tok/s, Llama-3.2-1B 369→442 on R9700 (theirs, gguf-pack) ([local NEW-KERNELS.md §7](docs/NEW-KERNELS.md)); here `G4R_GV_FACT=2` ~1 ms a step ([local attempts](docs/attempts/README.md)) | KL vs llama.cpp 0.00029→0.00027 (theirs); here "no measurable KL loss" | K-quants (q4_K/q5_K/q6_K) whose stock kernel is arithmetic-bound |
| 3 | Small codebook/LUT in registers or LDS (IQ4_NL/IQ4_XS 16 entries; IQK 4-64 int8 entries via byte shuffle) | E0 | ik_llama: 16-entry table "negligible overhead"; tables "fit into 1 or 2 SIMD registers"; codebooks of 256-2048 entries (IQ2/IQ3 lattice) "massive performance penalty" on CPUs and older GPUs, "modern GPUs handle them fine" ([ik_llama #8](https://github.com/ikawrakow/ik_llama.cpp/discussions/8)) | none (exact decode) | any LUT format; table size vs LDS/bank conflicts decides |
| 4 | Vectorised LUT (pairs of values per lookup) duplicated across LDS banks; offline weight reorder to MMA layout; Stream-K | E0 (E1 for Stream-K partial sums reduced in fp16) | FLUTE 2-4x vs fp16 GEMM at batch <32, group 128; Llama-3-8B A6000 44.8→98.1 tok/s (4-bit) and 108.1 (3-bit); 4-bit pair table 2^8 x 32-bit ≈1 KB with up to 8-way bank conflicts without duplication ([FLUTE 2407.10960](https://arxiv.org/html/2407.10960)) [full] | accumulation fp32 in registers, partial sums fp16 in global memory | LUT-quantised (non-uniform) 3-4 bit weights, small batch |
| 5 | Sign bits by multiply-and-mask instead of a sign table (IQ2/IQ3) | E0 | 9-35 % on gfx1100; IQ3_XXS down regressed on gfx1151; gfx1201 untuned (theirs, project-maya) ([local NEW-KERNELS.md §7](docs/NEW-KERNELS.md)) | none | IQ2/IQ3 grids; per kernel and arch |
| 6 | Integer-to-float by magic number: seed an int8 WMMA accumulator with `0x4B400000` so the int32 result reads as a float with no `v_cvt_f32_i32` | E0 within range | saves a convert per accumulator (theirs, boosts) | exact after up to 32 int8 products (bit-identical); over longer sums drifts 6.8e-4 relative RMS ([local NEW-KERNELS.md §7](docs/NEW-KERNELS.md)) | int8 matrix kernels, only inside the exact range |
| 7 | Int8 WMMA for prompt GEMMs (MMQ) on RDNA4 | E2 (int8 activations) | llama.cpp PR #17156 on RX 9060 XT pp2048: IQ1_S 179→1275 tok/s at microbatch 64 (7.1x), Q4_0 6.5-8.2x, Q6_K 3.5-5.2x, Q2_K 2.6-2.7x at large batch; ~1.00x at batch 1-8; IQ2_S 0.88x at 16 ([PR 17156](https://github.com/ggml-org/llama.cpp/pull/17156), [runaihome summary](https://runaihome.com/blog/llama-cpp-amd-rocm-q2k-speedup-2026/)) | same int8-activation error as #1; no numeric analysis in the PR | many token rows (≥16, really ≥64); 16-row tile wastes rows at draft-verify widths |
| 8 | Wide-K int8 WMMA: two `v_wmma_i32_16x16x16_iu8` fused to act as 16x16x32 so each 128-bit load carries 16 int8 values | E0 | doubles operand supply per load (8 int8 = only 64-bit loads otherwise) ([GPUOpen WMMA guide part 2](https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-2/)) | matches hipBLAS int32 exactly; adopted in llama.cpp | int8/fp8 WMMA prefill on RDNA4 |
| 9 | Fix compiler spills and unrolls in quantised GEMM (RDNA4 Q2_K, Q6_K MMQ) | E0 (Q6_K reorders a convert: possibly E1) | Q2_K n=512 2.51→70.78 TFLOPS (28.2x), Q6_K 1.90x; R9700 pp512 Qwen3.6-27B Q6_K 684→935 (+36.7 %); tg within ±0.5 % ([PR 25940](https://github.com/ggml-org/llama.cpp/pull/25940)) | no correctness numbers posted | any kernel the compiler spills; check scratch and spills per build |
| 10 | Fusion (GEMV+add, gate/up sharing activation, top-k MoE softmax+select, RMSnorm+mul) | E0 or E1 | llama.cpp CUDA tg128 combined with concurrent streams: Qwen3-30B-A3B Q4_K_M RTX 5090 247→352 (+43 %), RTX 4090 198→271 (+37 %); "none of these PRs increase TG by more than 10 %" alone ([llama.cpp #17621](https://github.com/ggml-org/llama.cpp/discussions/17621)); Vulkan fusion off on R9700: -18.5 % MoE, -5.1 % dense ([#21043](https://github.com/ggml-org/llama.cpp/discussions/21043)); here merging lost (-0.3 to -0.8 %) because chaining already removed the launch ([local](docs/NEW-KERNELS.md)) | where the fused order changes sums: one fork saw an int8 quantiser amplify the reorder, greedy text diverging after 29-42 tokens, logprobs up to 0.40 apart (theirs, ds41) | the engine is launch-bound; little left once launches are chained/graphed |
| 11 | Graph replay / launch chaining | E0 | CUDA Graphs H100 1.259x (CI 1.253-1.267), L4 1.028x; batch-4 H100 1.036-1.110x ([2605.30571](https://arxiv.org/pdf/2605.30571v1)) [full]; here a launch costs 4.5 µs unchained, 2.9 µs chained, ~5-6 µs before a dense launch moves a byte, ~1.5 ms a step ([local](docs/NEW-KERNELS.md), [attempts](docs/attempts/README.md)) | none | many small kernels; fast GPUs |
| 12 | Split-KV (flash-decoding) attention so a long-context decode fills the card | E1 (merge of partial softmaxes, fp32) | vLLM on R9700 Qwen3.8-27B at 32K: per-layer 4.37 ms (2 workgroups, 1.2 % of bandwidth) → 0.070-0.099 ms split; TPOT 108.4→38.0 ms ([vLLM Radeon attention](https://vllm.ai/blog/2026-12-14-radeon-attention)) [full] | not quantified; one backend checks partials for Inf/NaN and recomputes | long context, few KV heads per GPU, batch 1 |
| 13 | FMA contraction (`-ffp-contract=fast`) | E1 | 1-5 % a call at 1-2 rows here, refused for changing bits ([local](docs/NEW-KERNELS.md)) | changes output bits; KL not recorded | any |
| 14 | fp16 accumulation / fp16 GEMM output | E2 | dequant+cuBLAS fp16 compute for IQ1_M at batch >8; switching to fp32 output cost n=512 -6.2 % kernel, while llama-bench pp512 read +8.7 % (overlapping ranges) on A10 ([PR 31345](https://github.com/ggml-org/llama.cpp/pull/31345)) | values above 65504 become inf → NaN in next projection; IQ1_M results ~1.3e5 overflowed; PPL 105.99 vs 106.05 when it didn't overflow ([PR 31345](https://github.com/ggml-org/llama.cpp/pull/31345)) | never for low-bit packs whose activations reach >6.5e4; keep fp32 accumulation |
| 15 | Polynomial transcendentals (SiLU, sigmoid, tanh, exp2) | E2 | isolated FP16 SiLU fwd 1.54x (L2) / 1.27x (HBM); end-to-end training step +2.7 % (dense SiLU), +8.0 % (MoE routed SwiGLU, DeepSeek-V3 27A4B); FA4 exp2 D2 core 1.9x alone but full kernel 1.01x, "negligible" at model scope ([2610.00049](https://arxiv.org/pdf/2610.00049)) [full] | Qwen3-30B-A3B PPL 7.648→7.655, Kimi Linear 48B-A3B 7.102→7.101 (tolerant); Qwen2.5-7B dense PPL 8.73→197.7 with one fit and 298,700 with another ([2610.00049](https://arxiv.org/pdf/2610.00049)) | GB200 only; model-specific; decode on a memory-bound card gains ~nothing |
| 16 | Softmax approximation (power-of-two / grid weights) | E2/E3 | FA4 FP8 causal +7.1 to +12.5 % at 4-32K, negative at 2K; BF16 causal 8K +5.4 % (B200) ([2609.33586](https://arxiv.org/pdf/2609.33586)) | +0.09 to +0.49 % PPL (BF16 kernel, five models); rowmax-PoT top-1 agreement 92.1-97.6 %; Llama-3.1-70B +1.51 % ([2609.33586](https://arxiv.org/pdf/2609.33586)) | prefill-heavy attention; little for decode |
| 17 | Low-bit KV (fp8, int8/q8_0, 3-4-bit rotated) | E2 | Octave k3v4 248 B/token/head vs 512 fp8; TPOT 38.9 vs 38.1 ms (no speed gain, 1.86x capacity on R9700) ([vLLM Radeon attention](https://vllm.ai/blog/2026-12-14-radeon-attention)); llama.cpp q8_0 KV cost ~0.5 % MoE decode on RADV ([#21043](https://github.com/ggml-org/llama.cpp/discussions/21043)) | Octave: GSM8K 91.4 vs 91.8, NLL +0.00086 nats over 380K tokens (theirs, cited in the blog); here 8-bit KV ledger 3.8x a harmless change (brief) | speed only where KV bytes are a large share (long context, attention-heavy); otherwise it buys capacity, which buys experts on card |
| 18 | Bit-exact / batch-invariant execution (the price of E0 across configurations) | — | certified rounding 1.6x (H100) / 2.2x (MI300X) linear-layer cost in small-batch decode, 5.5-6.3x prefill; exact accumulation 6-7x slower again ([Certunda 2612.12468](https://arxiv.org/pdf/2612.12468)); batch-invariant kernels 0.55x throughput (2611.12634, brief) | removes E1: production BF16 changes greedy text in 46-50 % of generations from batch 1 to 32 ([Certunda](https://arxiv.org/pdf/2612.12468)) | only where bit-identity matters |

### Inferences
- E0 shortcuts (3, 4, 5, 6, 8, 9, 11) are free in the error budget and should always be tried first; the cheapest are dispatch/compiler issues (9), which gave the largest single numbers in this survey (28x, 1.9x) because a slow fallback path was being taken.
- E1 shortcuts (2, 10, 12, 13) cost roughly a "reduction-order floor"; on this repo FACT and IQ4DOT showed no measurable KL. The danger is amplification: int8 activation quantisers and large routers turn E1 into visible changes (row 10's evidence). Score every E1 change by KL, never by perplexity alone.
- E2 int8 activations (1, 7) are the one reduced-precision shortcut with a large decode gain on consumer GPUs, because they cut instruction count per weight byte in arithmetic-bound kernels (many token rows, codebook decodes). Their error depends on the weight type and layer (0.4 % per expert output generally, but 0.055 KL from one `iq4_xs` layer), so the rule is: per type, per layer class, measure KL alone against the build before.
- Transcendental and softmax approximations (15, 16) are prefill/training tools on datacentre GPUs; for batch-1 decode on a memory-bound card their gain is at most a few per cent of a small kernel. Low priority.

### Gaps
- ExLlamaV3's EXL3 doc (trellis/QTIP procedural codebook) could not be fetched (client error); no numbers on computed-codebook decode cost.
- Marlin ([2408.11743](https://arxiv.org/abs/2408.11743)) [summary-only]: only "close to 4x up to batch 16-32, up to 2.8x end-to-end in vLLM" from the abstract; its fp16 exponent/`lop3` dequant tricks not verified from the paper.
- SageAttention2 ([2411.10958](https://arxiv.org/abs/2411.10958)) [summary-only]: only abstract (INT4 QK, FP8 PV, two-level accumulation, ~3x FA2 on RTX 4090); its FP22-accumulator finding not confirmed here.
- No source measured the KL cost of fp16 vs fp32 accumulation in a decode GEMV directly; only overflow failures and PPL.
- T-MAC ([2407.00088](https://arxiv.org/html/2407.00088v2)) read to 100,000 of 120,000 characters; CPU-only (kernel up to 6.6x, avg 3.6x vs llama.cpp; BitNet-3B 71 tok/s on 8 M2-Ultra cores); its GPU comparison section was not read. bitnet.cpp and LUT-GEMM not read.

## Exact bit tricks for dequantising IQ / K-quant / Q2 codebooks on RDNA4

### Takeaway
Exact tricks work by cutting vector instructions per weight byte: keep small tables in registers/LDS, compute signs arithmetically, apply scales once per sub-block, read integers as floats by bias, and feed int8 matrix/dot instructions at full load width. On RDNA4 the instructions are `v_dot4`-class packed int8 dots for decode and `v_wmma_i32_16x16x16_iu8` (int8) / fp8 WMMA for prefill.

### Cited Findings
- RDNA4 WMMA operands are K-major, 8 contiguous elements a lane: fp16 fills a 128-bit load, int8/fp8 only 64-bit, int4 only 32-bit; fusing two int8 WMMAs as 16x16x32 doubles supply; bit-identical to hipBLAS int32 — [GPUOpen part 2](https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-2/) (no TOPS or latency numbers on that page).
- R9700 peak (AMD): FP16 matrix 191 TFLOPS dense / 383 sparse; FP8 383 / 766; INT8 383 / 766 TOPS; INT4 766 / 1531; FP32 and FP16 vector 47.8 TFLOPS; 640 GB/s; 64 MB Infinity Cache; 64 CUs, 128 AI accelerators; boost 2920 MHz, game 2350 MHz; 300 W — [AMD R9700 page](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html).
- Measured here at 300 W: fp8/int8 330-350 T/s, bf16/f16 170-180; one fp8 matrix instruction costs ~12.9 plain ones and plain ones don't hide under it; LDS gives 64 B a clock a CU (256 B per fp8 WMMA, 512 per bf16); no packed float→bf16 convert; no 32-deep dense fp8 instruction; constant inputs read up to 28 % fast — [local NEW-KERNELS.md §2](docs/NEW-KERNELS.md).
- IQ2_XXS WMMA prompt kernel was LDS-limited: two selector-table reads + A operand ≈ 600 B per WMMA vs 512 supplied (theirs, ds41) — [local NEW-KERNELS.md §7](docs/NEW-KERNELS.md).
- IQK quants use 4/8/16/32-entry int8 tables (2-5 bit) looked up by byte shuffle; IQ4_XS/NL 16-entry table negligible; 16-weight blocks ~20-25 % slower in prompt than 32-weight blocks; "token generation is memory-bound, so speed depends mainly on bits per weight" — [ik_llama #8](https://github.com/ikawrakow/ik_llama.cpp/discussions/8).
- llama.cpp's decode GEMV: activations quantised once to q8_1 (32-value blocks, d = amax/127, stores d and sum so a weight zero-point is applied without re-reading activations), nibble unpack by shift/AND, `dp4a`, int32 accumulate, fp32 scale once per 32-weight sub-block; 4 warps a block, one row a block, no LDS staging; short K packs rows per warp — [nxrt #1758](https://github.com/justinchuby/nxrt/issues/1758).
- Read and decode each block once for all token rows: 4 % faster at 1 row, 36 % at 8 (Q8_0, theirs, ds41); one lane per 32-value unit leaves 25-50 % of lanes idle at K 768/512 — [local](docs/NEW-KERNELS.md).
- llama-cpp-rdna-boosts lists, for RDNA4: mmvq VDR and short-K item-split (rows per block 2/4/8, K<4096, one column), fused MoE gate+up+GLU MMQ, Q6_K MMQ, grid padding; its K-split decode reorder gives max logit diff 0.184 (vs 0.203 for flash-attn on/off) and is not bit-identical to stock — [boosts README](https://github.com/martino2k6/llama-cpp-rdna-boosts) (the repo's own README has no GB/s figures; the 617-630 GB/s, 96-98 % single-matvec figures are from its INVARIANTS file as recorded in [local NEW-KERNELS.md §7](docs/NEW-KERNELS.md), commit `f31236c` under stew675's name; repo owner name differs between the two records).
- Here, what already won: int8 experts with exact weights; holding activations in registers (+5.0 %); three rows a wave for short K (+0.7 %); joint row loads (+0.3 %); scalar row addresses (0.3-0.5 %); FACT=2; IQ4DOT; DOTX on Q2_0 (11 % at 1K) — [local NEW-KERNELS.md §3](docs/NEW-KERNELS.md), [attempts](docs/attempts/README.md). Lost: next-row loads (-3.3 %), merging, non-temporal reads, wave64, VOPD, smaller staging.

### Inferences
- Rule (trait: memory-bound GEMV with few token rows): count vector instructions per weight byte. At 640 GB/s and ~64 CUs x 2.35-2.9 GHz, a decode kernel that spends more than a handful of VALU ops per byte becomes arithmetic-bound; this is why stock K-quant rows (≈9 ops/value) read only 320-463 GB/s and why int8 dots, FACT and LUT-in-register tricks help. Trait to re-measure: hardware counters (memory units vs VALU busy; here 71-89 % vs 23-36 % after the wins).
- For codebook types (IQ2/IQ3 lattices, 256-2048 entries), the cost is table bandwidth (LDS bytes per WMMA, bank conflicts), not arithmetic; FLUTE's duplicated-table and pair-lookup ideas are the transferable fix; untested on RDNA4.
- WMMA has a 16-row minimum tile; below ~16 token rows use dot-product (`v_dot4`) kernels, from ~64 rows use WMMA (llama.cpp's crossover: ~1.0x at 1-8, 1.17-1.25x at 16-32, 3-8x at ≥64).

### Gaps
- No RDNA4 ISA throughput table was read (the AMD ISA PDF was listed by search, not fetched): issue rate and latency of `v_dot4_i32_iu8`, `v_dot8` (int4), sudot (mixed sign) and `v_wmma_*_iu4` on gfx1201 are not in these notes.
- Int4 WMMA (766 TOPS dense) could serve 2-4-bit codes without widening to int8; no source measured it for GGUF types.

## Reduced-precision arithmetic: error vs speed

### Takeaway
Int8 activations (per-block dynamic scale) are the main reduced-precision lever and are usually near-lossless (≈99.75 % benchmark recovery at 8 bits; 0.4 % relative per expert output here), but they fail on specific layers/types and on outlier-heavy large dense models; fp16 accumulation is a correctness hazard for low-bit packs (overflow), not a speed lever worth taking; transcendental/softmax approximations are model-specific and small at model level.

### Cited Findings
- W8A8-INT (dynamic per-token) / W8A8-FP8 / W4A16 on Llama-3.1 8B/70B/405B: Open LLM v1 averages 74.06 BF16 → 74.29 INT8 / 73.55 FP8 / 73.11 W4A16 (8B); 8-bit ≈99.75 % recovery; 70B INT8 needed SmoothQuant; greedy text similarity ROUGE-L ≈0.46-0.56 vs full precision — [2411.02355](https://arxiv.org/html/2411.02355v3).
- Same source: single-query latency favours W4A16 (1.5-2.5x lower latency at 8B/70B); throughput favours W8A8 — i.e. weight bytes dominate decode, activation precision dominates compute-bound regimes — [2411.02355](https://arxiv.org/html/2411.02355v3).
- Int8 activation quantiser edge case: `127/amax` infinite below amax ≈3.7e-37 (denormal), `x*inf` → undefined int8; this repo guards only amax 0 (theirs, boosts r549) — [local](docs/NEW-KERNELS.md).
- An f16 expert path on Flash-Next IQ3_S read mean KL 0.023 (96.2 % same top token) with equal perplexity (theirs, boosts r505-516) — [local](docs/NEW-KERNELS.md).
- fp16 GEMM compute/result in dequant+cuBLAS fallback: overflow to inf at >65504 for IQ1_M (results ~1.3e5); fp32 output fixed it with PPL change within error bars — [PR 31345](https://github.com/ggml-org/llama.cpp/pull/31345).
- Tensor-core arithmetic isn't IEEE: each step aligns to the largest term and truncates; an FP16 dot gives 0 on L40S and 0.0020 on A100; production BF16 linear outputs misrounded 0.09-0.44 % (H100), 0.01-0.04 % (MI300X) — [Certunda](https://arxiv.org/pdf/2612.12468).
- Polynomial activations: tolerant in MoE (Qwen3-30B-A3B, Kimi Linear, GLM-4.7 Flash: <0.3 point task change), catastrophic on one dense model (Qwen2.5-7B PPL 8.7 → 198 or 298,700 by coefficient choice) — [2610.00049](https://arxiv.org/pdf/2610.00049).
- Softmax approximations: per-element error far above one BF16 ulp yet +0.09-0.49 % PPL; "Choosing a softmax approximation therefore requires measuring how its errors affect the frozen model" — [2609.33586](https://arxiv.org/pdf/2609.33586).
- FMA: this repo keeps `-ffp-contract=off` to match llama.cpp rounding; fused would be 1-5 % a call — [local](docs/NEW-KERNELS.md).

### Inferences
- The error per element is a poor predictor of model damage (softmax: many ulps → <0.5 % PPL; f16 expert path: tiny per element → 0.023 KL with flat PPL). Every reduced-precision shortcut must be scored as model KL, by layer class, alone against the build before (matches this repo's rule).
- MoE models appear more tolerant of smooth elementwise approximations (polynomial SwiGLU), but more sensitive to reorderings that move router inputs (f16 path, int8 amplification). Trait: router width (here 256-512 experts, top-10).
- bf16 intermediates: no source here measured bf16 vs fp32 intermediates for decode quality directly; the brief's RouteLens note (bf16 compute creates ~1e-4 nat KL floor) is the only number.

### Gaps
- No measured KL for fast `exp`/`rsqrt` intrinsics in decode softmax/RMSnorm on AMD (`__expf`, `v_exp_f32`, `v_rsq_f32` accuracy) was found.
- No direct comparison of Q8_1 (per-32 block) vs per-token int8 activation error on the same model.

## Speed vs hardware limit: bandwidth fractions and why engines differ

### Takeaway
Best decode kernels reach 75-98 % of bandwidth on a single large matvec, but whole models reach 25-80 % depending on how much fixed per-launch cost a step carries relative to its bytes: the faster the memory, the lower the fraction. On R9700, llama.cpp reaches ~71-81 % for a dense 27B and ~56-61 % for a 35B-A3B MoE; this repo's Coder step is ~63 % of its byte floor (9.7 vs 15.5 ms). Engines differ on the same pack mainly through launches/fusion/graphs, per-architecture kernel tuning, compiler spills, and dispatch rules that silently pick a slow path.

### Cited Findings
- 2605.30571 [full] (NVIDIA only, bf16, batch 1, 7-8B GQA): floor = (weights + KV)/peak; median fraction of floor H100 0.260, A100 0.275, L40S 0.516, L4 0.694 (best 0.810, Qwen-7B 2K on L4); fraction falls with context; ~281-323 launches a step (~10 per block); launch band ≈8.4 ms (57 % of step) on H100 vs 1.7 ms (3 %) on L4; CUDA Graphs 1.259x H100 vs 1.028x L4; HBM-bound prediction overstates H100 speed-up ~3x; on L4, int4 paths: bnb-nf4 0.220 of floor, AWQ+Marlin 0.289 (Marlin tuned for SM80), GPTQ+ExLlamaV2 0.754 (Ada-tuned), i.e. 59.4 / 45.2 / 17.4 ms vs bf16 62.3 ms; default SDPA beat FA2/FA3/FlashInfer at batch 1 on H100; profiler inflated H100 step 3.2x — [2605.30571](https://arxiv.org/pdf/2605.30571v1). Paper notes internal inconsistencies (e.g. H100 eager 14.83 vs 16.97 ms).
- llama.cpp CUDA: gpt-oss-20B RTX 5090 ~419 tok/s ≈75-80 % of speed of light; DGX Spark ~97 % — [#17621](https://github.com/ggml-org/llama.cpp/discussions/17621).
- R9700 llama.cpp (Vulkan): Qwen3.5-27B Q4_K_M 29.1→32.5-33.2 tok/s = 71-81 % of 640 GB/s (456-517 GB/s); 35B-A3B MoE 147.8-163.7 tok/s = 56-61 % (359-393 GB/s); AMDVLK vs RADV differ 3.7 % MoE decode and ~4x dense prefill; one-line VGPR change `rm_kq=1` +13 % dense decode on AMDVLK; PCIe ASPM `performance` +10.8 % dense decode on RADV — [#21043](https://github.com/ggml-org/llama.cpp/discussions/21043) (author's own estimates; some commenters cite 576 GB/s as the card's bandwidth, conflicting with AMD's 640).
- vLLM's 512 MiB probe on R9700: 623.5 GB/s (97.4 % of spec); this repo measured ~639 GB/s — [vLLM blog](https://vllm.ai/blog/2026-12-14-radeon-attention), [local](docs/OPTIMISING.md).
- vLLM's head-size gate: `ROCM_ATTN` native split kernel only for head 128; Qwen3.8-27B (head 256) silently fell back to an unsplit kernel using 2 of 64 CUs (1.2 % of bandwidth), 2.85x slower decode at 32K — [vLLM blog](https://vllm.ai/blog/2026-12-14-radeon-attention).
- Forcing the wrong FA tile kernel on a head-256 model on gfx1201: 2104 → 710 tok/s at 98K depth — [boosts README](https://github.com/martino2k6/llama-cpp-rdna-boosts).
- Here: output layer 77 % of bandwidth, 2-bit draft head 95 %, dense rows 51-64 %; a cold single matvec elsewhere 96-98 % (theirs); speed not smooth in block count (65 vs 81 blocks: 50 % slower; waves in the last 32 before a multiple of 2,048: ~5x slower, theirs) — [local NEW-KERNELS.md](docs/NEW-KERNELS.md).
- llama.cpp int8 dp4a GEMV 63 % vs a plain fp16 GEMV 50 % of peak on Ada — [nxrt #1758](https://github.com/justinchuby/nxrt/issues/1758).

### Inferences
- Rule (traits: bandwidth B, step bytes W, launches L, fixed cost c per launch): step ≈ W/(η·B) + L·c. The fraction of floor falls as B rises or W falls (small active-parameter MoE, low-bit packs), so a low-bit MoE on a fast card is launch-bound before it is bandwidth-bound. For the Coder: ~300-ish dense launches × 5-6 µs ≈1.5 ms of a 15.5 ms step (local), consistent.
- MoE packs reach lower fractions than dense at the same engine (R9700: 56-61 % vs 71-81 %), because each expert matrix is small (here 640 wide), giving short kernels, partial waves and per-expert launch/setup cost. Trait: expert width and top-k.
- The biggest engine-to-engine gaps come from paths, not peaks: a fallback kernel (head-size gate, fp16 overflow path, spill) costs 2-28x; tuning within a correct path costs 1-15 %. A skill should first list which kernel each op actually ran (this repo: `tests/claims_check.sh`).

### Gaps
- No Chips and Cheese RDNA4 compute microbenchmarks (WMMA rates, LDS bandwidth) were found; the Hot Chips article read gives only L2 8 MB, Infinity Cache 64 MB (16 x 4 MB), >50 ns over L2, ~2.5 TB/s theoretical fabric, a dynamic register allocation mode and split `s_barrier_signal`/`s_barrier_wait` — [Chips and Cheese Hot Chips 2025](https://old.chipsandcheese.com/?p=37225).
- No Blackwell consumer (RTX 5090) per-kernel bandwidth fractions beyond the whole-model ~75-80 %.

## Prompt (prefill) speed against compute limit for low-bit MoE

### Takeaway
Prefill on RDNA4 runs far below its int8 WMMA peak (383 TOPS dense) once dequantisation, scale steps and expert routing are included: llama.cpp's best R9700 MoE prefill corresponds to roughly 6 % of int8 peak, dense ~12 %. The levers are int8/fp8 WMMA instead of fp16, decoding each expert block once for several tiles, weights pre-laid for the instruction, and avoiding compiler spills.

### Cited Findings
- Measured int8/fp8 WMMA ceiling here 330-350 T/s at 300 W (86-91 % of AMD's 383) — [local](docs/NEW-KERNELS.md), [AMD](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html).
- Strix Halo int8 matrix kernels 38-42 of ~55 TOPS, held back by the scale step, not memory (theirs, RadianceMemory) — [local STATUS.md](docs/STATUS.md).
- R9700 llama.cpp Vulkan prefill: Qwen3.5-35B-A3B (≈3.5B active) pp2048 2381 → 3075 tok/s with `-ub 2048` (+29 %), custom Mesa ~+48 %; Qwen3.5-27B dense pp2048 799-823 (≈993 best) — [#21043](https://github.com/ggml-org/llama.cpp/discussions/21043).
- llama.cpp HIP on R9700 (PR 25940): pp512 Qwen3.6-27B Q6_K 684 → 935; Ornith 35B Q6_K 2153 → 2757 — [PR 25940](https://github.com/ggml-org/llama.cpp/pull/25940).
- Weights stored in the instruction's order: hc kernels 38 % less time in int8; reading the weight straight as the A operand +12 % (staging both capped the loop at 73 % of WMMA rate) (theirs) — [local](docs/NEW-KERNELS.md).
- Here: decoding an expert's weights once for 3 tiles of rows best (2/3/4 tested); 3,072 prompt batch slower than 2,048 on the Coder; a 128K prompt's time is experts and dense a third each, up to 13 % waiting — [local](docs/NEW-KERNELS.md), [attempts](docs/attempts/README.md).
- Prefill is the clock-sensitive phase: +7-52 % prefill latency at 180 vs 2842 MHz on an RTX PRO 6000 Blackwell while decode moved ±1 % — [2501.08219](https://arxiv.org/html/2501.08219) [full].

### Inferences
- Arithmetic (this researcher's, not a source's): 3,075 tok/s × 2 × 3.5e9 FLOP ≈ 21.5 TOPS ≈ 5.6 % of 383 TOPS int8; 27B dense at 823 tok/s × 2 × 27e9 ≈ 44 TOPS ≈ 11.6 % of int8 peak (23 % of fp16). So prefill on consumer RDNA4 has large headroom in principle, much more than decode; for MoE the routed GEMMs are small and skewed, so tile occupancy, not the matrix core, limits.
- For MoE prefill, real routing (skewed) must be used in benches: uniform routing favoured a tiling that served 1.5x slower (theirs, ds41) — [local](docs/NEW-KERNELS.md).

### Gaps
- No source gave a measured fraction of int8 WMMA peak for a low-bit MoE prefill on RDNA4 kernel by kernel; the figures above are whole-model estimates.
- Int4 WMMA (766 TOPS) for prefill of ≤4-bit codes: no measurement found.

## Power and clocks: do fewer instructions or fewer bytes raise throughput?

### Takeaway
Decode is memory-bound and runs well below the power limit on datacentre GPUs, so clocks and caps barely matter and fewer *bytes* is what speeds it up; fewer *instructions* help decode only where a kernel is arithmetic-bound. Prefill and matrix-core work run at the power limit, where throughput depends on data-dependent power (constant inputs 28 % fast here) and on clocks. On consumer RDNA4 the power-profile results conflict, so settings must be measured per workload.

### Cited Findings
- H200 (700 W), vLLM eager, ~4B models (GQA, MLA, Gated DeltaNet, Mamba2): decode draws 147-292 W; caps 280-700 W leave the SM clock at ~1830 MHz in 13 of 15 cells and throughput within <2-3 %; cap engages only at large batch and long generation (280 W cap then cuts attention-model throughput up to 44 %, GDN keeps it); kernels run less than half the time at 1K output tokens (idle between launches); locking SM clock to 780 MHz saves 20-32 % decode energy at ~1 % throughput loss; GDN holds throughput even at 390 MHz ("compute-light"); 5x clock cut → only ~1.5x less power; GEMMs 65-72 % of decode GPU time — [2605.11999](https://arxiv.org/html/2605.11999) [full].
- RTX PRO 6000 Blackwell, 1B-32B: SM clock 2842 → 180 MHz changes decode latency −0.7 % to +1.2 %, prefill +0.5 % to +52.4 % (smaller models more sensitive), energy −40 to −44 %; decode 72-91 % of request time; no wattage reported, no power-limit tests — [2501.08219](https://arxiv.org/html/2501.08219) [full].
- R9700 here: long prompts run at the 300 W limit, 67 → 92 °C in ~3 min with 3-4 % loss; COMPUTE power profile +1-2 % over stock; pinning level `high` cost 7 % of decode (vLLM); matrix-core rates are set by the power limit and read up to 28 % fast with constant inputs — [local NEW-KERNELS.md §2](docs/NEW-KERNELS.md).
- R9700 llama.cpp users: `high` performance level on a qwen3next 80B MoE TG 88.2 → 100.2 (+14 %) but pp2048 3110 → 2589 (−17 %); LACT 330 W limit + COMPUTE profile on two cards PP 4800 → 5100, TG 102 → 110; `auto` level beat `high` for another user (idle 20 vs 50 W; 298 W at 3017 MHz under load); PCIe ASPM `performance` +10.8 % dense decode; a memory clock overclock caused instability (theirs: 1,385 MHz memory clock gave wrong tokens silently, 1,340 passed) — [#21043](https://github.com/ggml-org/llama.cpp/discussions/21043), [local](docs/NEW-KERNELS.md).

### Inferences
- Rule: classify each kernel by counters (memory busy vs VALU busy). Memory-bound decode kernels gain from fewer bytes only; their clock is irrelevant within a few per cent (two independent NVIDIA studies; consistent with this repo's ~1 % gain from fewer instructions in a memory-waiting kernel). Power-limited prefill/matrix kernels gain from fewer instructions *and* from lower switching activity (fewer toggles), because at the cap fewer joules per op raise the sustained clock; this repo's 28 % data-dependence is the evidence that power, not issue rate, sets the matrix ceiling.
- The R9700 user results (+14 % TG at `high`, but −7 % decode at `high` here under vLLM) conflict; likely depend on whether memory clock and fabric DVFS ramp at the default level for short bursty kernels, and on host link power state (ASPM). Record power level, profile and ASPM with every result (this repo already requires it).
- Linear-attention layers (Gated DeltaNet) are "compute-light" in decode: on a hybrid model like Flash-Next (36 GDN + 12 attention) the decode step is even less clock-sensitive than a pure transformer.

### Gaps
- No measurement of R9700 board power during batch-1 MoE decode was found; whether decode on this card ever reaches 300 W is unknown.
- No paper tested "fewer instructions at a power cap raise clocks" directly on any GPU; the inference above rests on this repo's data-dependence measurement and the general DVFS evidence.
- AMD power-profile documentation (COMPUTE vs default heuristics on RDNA4) was not read.

## AMD documentation: RDNA4 ISA, ROCm/HIP guides, rocWMMA, Composable Kernel on gfx12

### Takeaway
The only AMD document read in full was GPUOpen's WMMA part 2 (operand layout, wide-K trick); the RDNA4 ISA PDF, rocWMMA and CK gfx12 notes were found but not read, so instruction latencies and throughputs remain to be taken from the ISA guide or measured with this repo's `tests/wmma_peak.cpp`.

### Cited Findings
- GPUOpen WMMA guide part 2: K-major operands, 8 contiguous elements a lane; int8 only fills 64-bit loads unless two WMMAs are fused along K; sample uses `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12`, wave32, per-wave 2x3x2 blocks; exact vs `hipblasGemmEx`; adopted in llama.cpp — [GPUOpen](https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-2/).
- RDNA4 ISA guide location — [AMD RDNA4 ISA PDF](https://amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna4-instruction-set-architecture.pdf) (not read).
- RDNA4 traits from Chips and Cheese: scalar unit gains FP32 add/mul (4-cycle latency), basic vector ops 5-cycle latency, no false memory dependencies between waves, dynamic VGPR allocation mode, split barrier — [Chips and Cheese](https://old.chipsandcheese.com/?p=37225).
- HIP's `multiProcessorCount` reports WGPs (32) not CUs on RDNA4; `grid.y` above 65,535 is refused; a buffer load with a negative offset returns 0 silently (theirs) — [local](docs/NEW-KERNELS.md).

### Inferences
- For the skill: treat AMD peak numbers (383 int8 TOPS, 640 GB/s) as upper bounds and measure the card's own ceilings first (here 639 GB/s, 330-350 T/s), at a stated power level.

### Gaps
- Not read: RDNA4 ISA PDF (dot4/dot8/sudot issue rates, WMMA latencies, iu4 WMMA, swmmac sparse), ROCm HIP performance guidelines for gfx12, rocWMMA gfx12 notes, Composable Kernel gfx12 support. These would close the instruction-cost gaps above.
