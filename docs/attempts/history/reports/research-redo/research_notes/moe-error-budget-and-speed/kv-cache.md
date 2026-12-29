# KV cache (and recurrent state) quantization: accuracy cost and speed, for hybrid linear-attention MoE models

Scope: error class 4 in the maintainer's budget (the KV cache), plus the recurrent state of linear-attention layers, which is a separate memory with very different behaviour. Worked example: Flash-Next, 36 Gated DeltaNet (GDN) layers + 12 sparse-attention layers, so only 12 layers hold a KV cache. Served with `kv-cache-dtype: i8` (13.9 KiB a token), `i6r` (10.7) and `i4r` (7.4) available, contexts up to 262,144 tokens (repo `docs/SERVE.md`).

How each source was read: **full** = the paper's results were read (html/pdf); **partial** = some sections; **summary** = abstract, search snippet or a secondary page only.

## 1. What does int8 / fp8 / 4-bit KV cost, and does K differ from V, per-channel from per-token, and what do outliers do?

### Takeaway
8-bit KV is close to free in mean loss on almost every model tested, but it is *not* zero in KL: llama.cpp's q8_0 KV measures 0.013-0.04 KL on modern models (0.1-0.38 on Gemma 4), the same order as Q8_0 weight error. Keys are the sensitive half: they carry fixed outlier channels, so they want per-channel (and pre-RoPE) scales, while values want per-token scales. 4-bit is usable only with outlier-aware schemes (per-channel K, rotation, or block scales like NVFP4); naive 4-bit keys can collapse a sensitive model.

### Cited Findings
**llama.cpp cache types (KLD against f16 KV, same weights)**
- PR #33511 (NVFP4 KV cache, closed without merging; model Inkling-2-Mini-NVFP4 weights, wikitext-2, `-c 512`, 24 chunks = 6,144 tokens, RTX 5090). Mean KLD / 99 % KLD / top-1: q8_0/q8_0 0.01320 / 0.1240 / 95.21 %; f8_e4m3/f8_e4m3 0.01560 / 0.1156 / 95.00 %; q8_0/nvfp4 0.01714 / 0.1398 / 94.72 %; q8_0/q4_0 0.01739 / 0.1523 / 94.33 %; f8_e4m3/nvfp4 0.01866; q4_0/q4_0 0.01974 / 0.1633 / 94.09 %; nvfp4/nvfp4 0.02178 / 0.1802 / 93.50 %. Baseline f16 PPL 7.3908; all cache types gave PPL 7.34-7.40, i.e. PPL hides what KLD shows. No K-only or V-only ablation. Author's reading (not measured): keys are "more sensitive to the 3-bit UE4M3 scale mantissa than values". A reviewer asked for 99 % KLD as the better metric and for more repeats (high variance) — [llama.cpp PR #33511](https://github.com/ggml-org/llama.cpp/pull/33511) (full)
- Note from that table: making only V 4-bit (q8_0/q4_0, 0.0174) costs about as much as dropping both to q4_0 (0.0197); the 8-bit-to-4-bit step on V costs +0.004 KLD over q8_0/q8_0 — same source.
- localbench (BF16 weights, f16 KV reference, top-40 KL, about 250,000 tokens over six categories, patched llama.cpp with its automatic attention rotation on): q8_0 KV KL Gemma 4 31B dense 0.108, Gemma 4 26B-A4B MoE 0.377, Qwen 3.6 27B dense 0.024, Qwen 3.6 35B-A3B MoE 0.039; q4_0: Gemma 4 26B-A4B 1.088 (top-1 68.0 %), the two Qwen models 0.087-0.117. Qwen's damage concentrates in long documents (0.581 at q4_0) and tool calling (0.086); other categories "near zero". The author's conclusion: "q8_0 is practically lossless" is false for Gemma; Qwen handles q8_0 well. K and V not separated; no context sweep — [localbench substack](https://localbench.substack.com/p/kv-cache-quantization-benchmark) (full; table image not readable)

**ExLlamaV2 (perplexity, The Pile, 10 x 512 tokens)**
- Q4 cache with Hadamard rotation is within 0.00-0.07 PPL of FP16 cache at every weight width; FP8 (ExLlamaV2's own FP8) is worse than Q4: Llama2-7B FP16 weights 10.91 (FP16 KV) / 11.24 (FP8) / 11.16 (Q4 old) / 11.05 (Q4 Hadamard); Mixtral 8x7B 4.0 bpw 10.09 / 10.26 / 10.23 / 10.19. HumanEval pass@1 differences with Q4 cache are within -2.2 to +2.2 points (noise). Conclusion: "Q4 is, perhaps surprisingly, more accurate than FP8". No Q6/Q8 results on this page — [ExLlamaV2 qcache_eval.md](https://github.com/turboderp-org/exllamav2/blob/master/doc/qcache_eval.md) (full)

**KVQuant (LLaMA-7B, wikitext-2, fp16 PPL 5.68)** — where the error comes from, ablated step by step at 3 bits:
- int3 per-token K and V 10.87 -> per-channel K, per-token V 7.05 -> + pre-RoPE K 6.23 -> + non-uniform nuq3 5.94 -> + 1 % dense-and-sparse outliers 5.75. Per-channel V instead of per-token: PPL 223. Keeping the first token (attention sink) in fp16: 2-bit 8.47 -> 7.23 on LLaMA-7B, 23.34 -> 9.59 on Llama-2-13B.
- 4-bit: int 5.98, nf 5.87, ATOM 5.77, FlexGen 5.73, KVQuant 5.72, +1 % outliers 5.69. 3-bit: int 10.87 vs KVQuant-1 % 5.75. 2-bit: int 11,779 vs KVQuant-1 % 6.01 — [KVQuant, arXiv 2401.18079](https://arxiv.org/html/2401.18079) (full)
- Reason given: keys have persistent outlier channels (so per-channel scales); RoPE mixes channel pairs of different magnitude (so quantize before RoPE); value errors concentrate per output, so values stay per-token — same source.

**KVTuner (layer- and K/V-wise sensitivity)**
- Qwen2.5-7B-Instruct wikitext PPL: KV8 9.56, K4V8 220.83, KV4 235.03 — 4-bit keys alone break it; uniform KV4 takes it to ~0 % on math. Llama-3.1-8B relative attention-output error: K8V2 0.401, K4V2 0.453, K2V8 0.882; key 8->4 bits raises attention-score error ~13.9x, 4->2 bits ~4.6x. Sensitivity is a property of the model and layer, not the prompt. Heads with sparse, concentrated attention are robust; retrieval heads with spread attention are the most affected (their Lemma 1). Headlines: near-lossless at 3.25 effective bits on Llama-3.1-8B, 4.0 bits needed for Qwen2.5-7B; a 4.91-bit mixed setting beats uniform KV8 — [KVTuner, arXiv 2502.04420](https://arxiv.org/html/2502.04420) (partial: main tables after Table 5 truncated)
- A single sign flip from KIVI-2 turned a correct GSM8K answer (60 %) into 14 % — same source (Table 1), an example that one-token KV error can derail reasoning.

**FP8 and NVFP4**
- NVIDIA: on Qwen3-480B-A35B, BF16 / FP8 KV / NVFP4 KV: MMLU-PRO 78.2 / 78.1 / 77.4; MBPP 80.8 / 79.7 / 79.9; RULER 64K 95.6 / 95.5 / 94.6; LiveCodeBench ~58 for all. Llama 3.3 70B MMLU FP8 ~82.5, NVFP4 ~81.9, MXFP4 ~77.8 (the block-scale precision matters: E4M3 scales beat MXFP4's power-of-two scales). NVFP4 is dequantized to FP8 before the attention math — [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/) (full; values read off charts)
- vLLM: `fp8`, `fp8_e4m3`, `fp8_e5m2`; scales per tensor (default 1.0 without calibration) or per KV head (Flash Attention backend, calibrated with llm-compressor); `nvfp4` for MLA (latent in NVFP4, RoPE dims in FP8, 352 vs 576 bytes a token a layer); `nvfp4_swa_fp8` for hybrids (NVFP4 on full-attention layers, FP8 on sliding-window layers); `--kv-cache-dtype-skip-layers` to keep sensitive layer types unquantized. The page gives no accuracy numbers — [vLLM quantized KV cache docs](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html) (full)

**KIVI** (2-bit, keys per-channel, values per-token, recent window kept in full precision): +0.03 to 0.3 PPL, LongBench ≈ baseline, as quoted by a survey that says its figures are "not cross-comparable"; the same survey calls 8-bit storage "free" — [The KV Cache Is the New Memory Wall, arXiv 2609.30854](https://arxiv.org/pdf/2609.30854) (full, but a survey; KIVI itself summary-only)

### Inferences
- **Rule (general):** 8-bit KV with per-token or per-32-block scales costs ~0 in mean loss but 0.01-0.04 KL on Qwen-type models, more on models with outlier-heavy keys (Gemma 4: 0.1-0.38). The trait that decides it is the key-outlier structure (and whether the engine rotates or scales per channel), not parameter count. Re-measure per model: a KV-only A/B on the model's own text, scored by KL and 99 % KL, not PPL.
- Repo fact consistent with this: on the Coder, the i8 KV cache moved output about three times as far as a kernel change (KL between builds 0.016 vs 0.005, 48-token greedy texts, short context; `docs/attempts/2026-12-22-radiance-2.12.md`). 0.016 sits in the range llama.cpp's q8_0 shows (0.013-0.039). Which of i8 and bf16 is nearer llama.cpp was not scored.
- If `i4r`/`i6r` are per-token-group RTN with no rotation or per-channel key scales, KVTuner and KVQuant predict that keys, not values, set their quality; a K8/V4 split would be the cheaper first step below 8 bits (localbench and PR #33511 both show q8_0 K with 4-bit V costs less than 4-bit both).
- FP8 (e4m3/e5m2) is not automatically better than a well-scaled int8 or even a rotated 4-bit form: ExLlamaV2's FP8 lost to its Q4, and PR #33511's f8_e4m3 KLD (0.0156) was above q8_0 (0.0132).

### Gaps
- No llama.cpp table with K-only vs V-only quantization at 8 bits was found; no KLD for q5_0/q5_1/iq4_nl cache types.
- Not read in full (summary or not found in this pass): KIVI paper itself, SQuat, MixKVQ, AnTKV, KVarN, QServe (QServe's KV4 with SmoothAttention), ExLlamaV3's cache tests (only ExLlamaV2's page found), NVIDIA's NVFP4 block size (not stated on the blog).
- What `i8`, `i6r`, `i4r` are inside Radiance (scale granularity, symmetric/asymmetric, pre/post-RoPE keys, rotation) was not checked in Radiance's source; it decides which of the above applies.

## 2. How does KV quantization error grow with context length, and is there evidence beyond 28-32K tokens?

### Takeaway
KV error is written once per token and never changes, so it does not compound through time the way recurrent-state error does; its damage shows up when a long input has to be retrieved from (long documents, retrieval heads). Evidence past 32K exists only at 64K-128K, mostly for 4-bit KV or for weights, and mostly as retrieval scores; no source measures KL against context length for 8-bit KV.

### Cited Findings
- Mechanism: "KV errors are committed once and never change. They enter only through later attention weights"; state errors are damped by decay and replenished every token — [Joint KV-Cache and Recurrent-State Quantization, arXiv 2611.38968](https://arxiv.org/pdf/2611.38968) (full)
- Same paper, KV4 at decode horizon 256 vs 1,024 tokens: +0.028 vs +0.027 nats (0.8B), +0.001 vs +0.001 (4B) — no growth with horizon for KV, while 4-bit state grew +1.049 -> +1.488 (0.8B). NIAH: KV4 1.00 at 4k and 16k; KV2 0.94 / 0.92 (4B) and 0.32 / 0.54 (0.8B). No loss measured at 32K (the 32K frontier reuses the 512-token loss) — [arXiv 2611.38968](https://arxiv.org/pdf/2611.38968) (full)
- RULER 64K: BF16 95.6, FP8 KV 95.5, NVFP4 KV 94.6 on Qwen3-480B-A35B — [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/) (full)
- KVQuant: passkey nuq3-1 % 0.98-1.0 from 2K to 32K (LLaMA-2-7B-32K); RULER average FP16 56.40, KVQuant-3bit-1 % 53.65 (3.33 bits), KIVI 39.78 (3.05 bits), KVQuant-2bit-1 % 36.54; LLaMA-7B run at 1M (one A100-80GB) and 10M context with nuq2 — [KVQuant](https://arxiv.org/html/2401.18079) (full; LongBench table garbled in extraction)
- localbench: Qwen 3.6's q4_0-KV KL is 0.581 on long documents vs near zero elsewhere — the long-input category is where KV error shows — [localbench](https://localbench.substack.com/p/kv-cache-quantization-benchmark) (full)
- Weights (not KV) at long context: 8-bit weights lose ~0.8 % on average at 64K-128K; 4-bit lose 1.8 % (AWQ) to 6.9 % (nf4), with retrieval dropping "up to 23 %" at 128K and up to 59 % in one case (Llama-3.1-70B nf4, ONERULER); at 8K all methods ≈ BF16; long-input retrieval is the most sensitive, long output much less. KV quantization not tested — [Does quantization affect models' performance on long-context tasks?, arXiv 2505.20276](https://arxiv.org/html/2505.20276v3) (partial; internal inconsistencies in the paper's own figures noted there)
- Survey: eviction (not quantization) fails discontinuously for position-sensitive retrieval; "8-bit storage is free"; no accuracy-vs-length curves for quantization exist in its sources — [arXiv 2609.30854](https://arxiv.org/pdf/2609.30854) (full, survey)
- Repo: all three Radiance formats (i8, i6r, i4r) found a hidden code in 216K and 245K-token prompts on the Coder; their effect on quality "hasn't been measured"; the KL comparison "not covered: long context" — `docs/SERVE.md`, `docs/attempts/2026-12-22-radiance-2.12.md` (local, read)

### Inferences
- A passed needle at 245K is weak evidence: 2610.15139 shows perfect NIAH recall can coexist with severe language-modelling damage (for state quantization; nothing suggests KV is different). A long-context gate for KV needs KL on real long documents at 64K-256K, not only a needle.
- Expected shape (from the write-once mechanism): KV error per attention read is roughly constant in context length, but the number of keys competing in the softmax grows, so a fixed key error flips more near-ties as the context grows; retrieval of one far token from a 256K context is the worst case. This is reasoned, not measured.
- No source tested 8-bit KV generation beyond 28-32K with a KL score. The maintainer's own tests would be first.

### Gaps
- No KL-vs-context curve for int8/fp8 KV at 64K-256K was found for any model.
- No KV-quantization test on a sparse (top-k) attention model at long context was found.

## 3. How does KV error combine with low-bit weights: independent and additive, or interacting? Is 8-bit KV measurable on top of a 1-2 bit pack?

### Takeaway
Evidence points to "roughly additive, mildly super-additive at the low-bit corner of small models, additive at larger sizes". 8-bit KV adds 0.01-0.04 KL on Qwen-type models against weight error of 0.2-0.4 KL for 1-2 bit Flash-Next packs, so it should be hard to see on top of a 1-2 bit pack — but nobody has tested exactly that, and the repo's own result (i8 KV "added nothing measurable" on a 27B IQ4R pack) is one model at short context.

### Cited Findings
- KVQuant joint weight + KV (LLaMA-7B PPL): fp16 weights 5.68 -> 5.69 with nuq4-1 % KV (+0.01); w4 5.77 -> 5.79 (+0.02); fp16 -> 5.75 with nuq3-1 % (+0.07); w3 6.13 -> 6.23 (+0.10). KV cost grows slightly as weights get coarser — [KVQuant](https://arxiv.org/html/2401.18079) (full)
- ExLlamaV2, Q4-Hadamard KV cost by weight width (Mistral 7B): +0.04 at 3.0 bpw, +0.02 at 3.5, 0.00 at 4.0, +0.02 at 5.0, +0.01 at 6.0, 0.00 at FP16; its FP8 KV cost on Mixtral was +0.14-0.17 at every width; on Llama2-7B +0.49 at 4.0 bpw, +0.27 at 5.0, +0.33 at FP16 — no consistent trend with weight width — [ExLlamaV2 qcache_eval.md](https://github.com/turboderp-org/exllamav2/blob/master/doc/qcache_eval.md) (full)
- KV x state interaction (not weights): additivity index (joint minus sum of singles) for KV4+S4: +0.029 [+0.009, +0.049] (0.8B), +0.040 on a second corpus, +0.047 (2B), -0.002 [-0.009, +0.005] (9B); KV4+S6 at 4B +0.003. "Allocate the two memories roughly independently." Weights kept bf16; weight quantization explicitly out of scope — [arXiv 2611.38968](https://arxiv.org/pdf/2611.38968) (full)
- localbench states cache and weight error are independent and stack, but its page reports only cache results on BF16 weights (the mapping to weight quants is in an unreadable image) — [localbench](https://localbench.substack.com/p/kv-cache-quantization-benchmark) (full; claim not shown by its own numbers)
- For comparison of size: Flash-Next weight KLD (Unsloth) UD-IQ1_M 0.315, UD-Q2_K_XL 0.225, Q8_0 0.0266 (from the first-pass brief, `00-first-pass-and-brief.md`); repo Coder server-vs-llama.cpp KL 0.0110-0.0117 (served form, i8 KV against llama.cpp's f16 KV) — `docs/attempts/2026-12-22-radiance-2.12.md` (local)
- Saturation model from the first pass (arXiv 2607.12266): combined quantization loss is *less* than the sum of isolated losses for weight layers (first-pass brief) — a different direction from the mild super-additivity of KV x state above.

### Inferences
- Working rule for the budget: treat KV error as its own class, measured with weights fixed (same pack, KV i8 vs bf16), and add it to the weight class in KL. On a 1-2 bit pack its share is likely ~3-15 % of the weight KL (0.01-0.04 against 0.2-0.4), i.e. near or under the noise of a 264-text KL run. On a near-lossless pack (Q8/IQ4 at 0.03-0.05 KL) the same KV error is comparable to the weight error and must be counted.
- The interaction most likely to break additivity is at the low-bit corner and on small models (2611.38968's +0.03-0.05 at 0.8B-2B) and where an error already near a "cliff" (2607.12266's ~0.45 nats) is pushed over it. A 1-bit pack at KL 0.3 is closer to that cliff than a 4-bit pack.
- The repo's "KL between builds 0.016" (i8 vs bf16 KV on the Coder) is larger than the server's whole KL to llama.cpp (0.0117). That only makes sense if the two errors partly cancel or point in different directions on these texts, or if llama.cpp's own f16 KV path differs from Radiance's bf16; worth scoring bf16-KV Radiance against llama.cpp directly before attributing.

### Gaps
- No published test of 8-bit (or 4-bit) KV on top of 1-2 bit weights for any model; no test of KV x weight additivity with a CI.
- No test of KV quantization interacting with MoE routing (does KV error flip experts downstream?).

## 4. What changes for hybrid linear-attention models (GDN, Mamba, RWKV): the KV of the attention layers and the recurrent state

### Takeaway
In a GDN hybrid the KV cache of the few attention layers tolerates 4 bits (≤0.03 nats), but the recurrent state does not: 4-bit state costs ~0.3-1.8 nats, 8-bit round-to-nearest still costs measurable loss that grows with decode length and halved GSM8K on Qwen3.5-4B, and only error feedback or higher precision makes 8-bit safe. Delta-rule (GDN) states are far more fragile than Mamba-2 states. The first GDN layer carries most of the damage. So the rule "int8 wherever you can" is right for the attention KV and wrong for the GDN state unless error feedback or fp16/fp32 is used.

### Cited Findings
- **arXiv 2611.38968** (Qwen3.5 0.8B-9B, GDN:attention ≈ 3:1; 4B has 8 attention + 24 GDN layers, 4 KV heads, head dim 256, GDN 32 heads of 128x128; fake-quant, asymmetric RTN, KV groups per token of 128 following KIVI, state grouped along d_v):
  - KV-only: KV8 -0.000 (0.8B); KV4 +0.028 / +0.011 / +0.001 / +0.006 nats (0.8B / 2B / 4B / 9B); KV3 +0.135, KV2 +0.439 (0.8B).
  - State-only, RTN / with error feedback: S8 +0.015 / +0.001 (0.8B), +0.010 / +0.002 (2B), +0.004 / -0.000 (4B), +0.003 / +0.003 (9B); S6 +0.068-0.135 RTN; S4 +0.283 to +1.808 RTN, +0.156 to +0.577 EF.
  - GSM8K (4B, thinking, 200 problems): bf16 0.600; KV4 0.595; **S8 RTN 0.345** (67 lost, 16 gained, p = 1.4e-8); S8 EF 0.600; S6 RTN 0.105 (99.5 % hit the token budget: looping); S6 EF 0.560; KV4+S6 EF 0.555. Reasoning is bounded by state bits, retrieval by KV bits.
  - Longer decode (1,024 vs 256 tokens): S8 RTN +0.015 -> +0.051 (0.8B), +0.004 -> +0.011 (4B); KV4 unchanged.
  - Layer 0 alone carries 38 % (0.8B) and 80 % (4B) of summed single-layer state sensitivity; decay half-life does not predict it (Spearman -0.08, +0.13).
  - Mamba-2 control (Falcon-H1-1.5B): 4-bit state costs ~0 (+0.004 RTN); attributed to GDN's delta-rule erasure term, not isolated.
  - Gaussian noise matched to the 4-bit state error costs +10.03 nats vs +1.105 for real rounding (RTN is idempotent, so re-storing an already-rounded state adds no new error); for KV, matched noise +1.061 vs +1.105.
  - Crossover: state is the larger memory below T* = 768 tokens (4B); KV dominates above.
  - Recipe: KV4 + S8 + EF lossless at 40 % of bf16 memory; KV4 + S6 + EF +0.044 nats at 32 %. Limitations: simulated quantization, 256-1,024 decode tokens, one GDN family — [arXiv 2611.38968](https://arxiv.org/pdf/2611.38968) (full)
- **When Dynamic Scaling Fails** (GDN 0.8B, 2B; Mamba-2-1.3B): per-token dynamic scales on the state create a feedback loop (scale computed from the quantized state); at 2,048 decode steps dynamic INT4 inflated the GDN-0.8B state norm from ~17 to 3.9x10^3; clipping 0.02 % of elements or static scales prevents it. GDN: INT8 safe for recall at every horizon measured, INT5 degrades, INT4 collapses. **INT8 state, natural continuation (GDN-0.8B): 0.26 nats at 2,048 steps, 0.62 nats at 32,768** (PPL x1.30 -> x1.85) — the cost grows with length. Mamba-2 INT8 recall fell to 0.08 at 4,096 (unquantized 0.75). First GDN layer = 63-78 % of single-layer damage. Report a bit width together with its decode horizon; NIAH alone hides damage — [arXiv 2610.15139](https://arxiv.org/html/2610.15139v2) (partial: survival and practitioner sections truncated)
- **STEPQuant** (Qwen3.8-27B GDN hybrid; Kimi-Linear-48B-A3B): uniform INT8 state still shows "a clear gap" to FP32; errors persist in heads with gate retention near 1 (Spearman ≈ 0.80 between half-life and error over 2,304 heads), contradicting 2611.38968's null half-life result at small sizes; outliers in both key rows and value columns, persistent through decoding; 6-bit STEPQuant ≈ FP32; FP32 state pool exceeds the BF16 weights at 70 concurrent requests in SGLang — [STEPQuant, arXiv 2609.38169](https://arxiv.org/html/2609.38169) (partial: per-task tables truncated)
- Other recurrent-state papers seen only by title in search: DAMP (decay-aware mixed precision, arXiv 2608.27513), Preserving Updates in Low-Bit Recurrent State Quantization (2610.15709), Quantizing Recurrent Language Models Is Easier Than You Think (2611.01864), Quamba — [search results](https://arxiv.org/html/2608.27513v1) (summary only)
- vLLM's hybrid KV types quantize attention layers only (`nvfp4_swa_fp8`), and the KV-cache page says nothing about the Mamba/linear state dtype — [vLLM docs](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html) (full)
- Repo: each Flash-Next context carries its GDN state (219 MiB, in the KV pool) and 20 GDN snapshots in system RAM (111 MiB each, 2.2 GiB) — `docs/SERVE.md` (local). The dtype of state and snapshots is not stated there. A snapshot is about half the live state's size (111 vs 219 MiB), which would fit an fp32 live state saved as bf16/fp16, or a snapshot that leaves part of the state out — unverified.
- First-pass note from fitq (brief): batch 1 vs N in BF16 gives KL 0.001-0.002 on dense transformers but 0.006-0.023 on recurrent models with multi-stream hyper-connections — recurrent hybrids are more sensitive to small numeric changes generally.

### Inferences
- **Rule (depends on attention type):** in a hybrid, split the cache budget into (a) attention KV, where int8 and even well-scaled 4-bit are safe for loss and retrieval, and (b) recurrent state, where 8-bit RTN is a real error class that grows with decode length and hits multi-step reasoning first. Delta-rule states (GDN, KDA) are the fragile kind; Mamba-2 states much less so. The first linear layer deserves the most bits.
- **Check for Flash-Next:** confirm that Radiance's `i8` applies only to the 12 attention layers and that the GDN state and its 20 snapshots stay bf16/fp32. The half-size snapshots suggest they may be stored lower than the live state; if so, every restore (a conversation resumed from a snapshot) rounds the state once; RTN is idempotent so one restore adds one rounding, not a compounding one, but it is an unscored error source.
- With 36 GDN layers of state at 219 MiB a context and KV at 13.9 KiB a token, the KV is the larger memory above ~16K tokens (219 MiB / 13.9 KiB ≈ 16,100 tokens), so the memory win from quantizing the state is small at the maintainer's long contexts — the same conclusion 2611.38968 reaches (6-bit state vs 16-bit is 1.4-5 % of total memory at 32K). The state is the wrong place to look for memory.
- For error budgets: the 12-of-48 attention layers mean the KV class should be roughly a quarter of what an all-attention model of the same width shows for the same format (fewer layers carry KV error), but this is a scaling guess, not measured; the brief's ledger figure (8-bit KV 3.8x a harmless change on the Coder) shows it is still the largest single served-change class there.

### Gaps
- No source quantized the KV of a *sparse* (top-k) attention layer inside a GDN hybrid.
- No paper tested state or KV quantization together with low-bit weights in a hybrid.
- Radiance's state/snapshot dtype not verified (would need its source or the maintainer).

## 5. Speed: KV bytes read per step at long context, when KV reading dominates decode, KV memory displacing experts, and sparse-attention top-k sensitivity

### Takeaway
KV reading dominates decode only past a crossover context s* where KV bytes a step equal weight bytes a step; a hybrid with 12 of 48 layers carrying KV, plus top-k sparse attention, pushes s* far beyond 256K for a single request, so on one 32 GB card the cost of KV is the VRAM it takes from experts (pushing them over PCIe), not the bytes it reads. That makes smaller KV formats a placement lever (more experts resident), whose speed must be measured at long context; their quality cost is the open question.

### Cited Findings
- Crossover formula: per-step KV traffic equals weight traffic at s*(b) = P·w_p / (2·b·L·n_kv·d_h·w_kv) (P parameters read, w_p bytes per weight, b batch, L layers with KV, n_kv KV heads, d_h head dim, w_kv bytes per KV element). BF16 crossovers at batch 1: Llama-3-8B 122.5K, Llama-3-70B 427.2K, 405B 1.57M; at batch 32: 3.8K / 13.4K / 49.0K. Below s*, KV compression gives speed-ups near 1; above it, it approaches the byte-reduction factor. Derived (not measured) Llama-3-70B on B200 batch 1: at 128K INT8 KV 1.13x, INT4 1.21x; at 512K INT8 1.37x, INT4 1.69x — [arXiv 2609.30854](https://arxiv.org/pdf/2609.30854) (full, survey)
- llama.cpp PR #33511, RTX 5090: tg128 at depth 0 f16 116.75 t/s, q8_0/q8_0 113.06, q4_0/q4_0 114.39, nvfp4/nvfp4 115.40 — at short context quantized KV is the same speed or slightly slower (dequant cost); FLASH_ATTN_EXT at kv=16,384: f16 44.42 us, q8_0 42.69, q4_0 43.61, nvfp4 42.48 — [PR #33511](https://github.com/ggml-org/llama.cpp/pull/33511) (full)
- KVQuant kernel (A6000, nuq4-1 %, batch 1): key 2K 33.3 -> 25.6 us, 16K 219.4 -> 126.3 us; value 16K 203.7 -> 124.5 us — [KVQuant](https://arxiv.org/html/2401.18079) (full)
- NVIDIA NVFP4 KV: ~50 % smaller than FP8, up to 20 % higher prefix-cache hit rate and up to 3x lower TTFT than FP8 on Qwen3-Coder-480B-A35B; decode gain not quantified — [NVIDIA blog](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/) (full)
- Repo (local, `docs/SERVE.md`): i8 1.33 GiB per 100,000 tokens (75,400 tokens a GiB), i6r 1.02 (+30 % tokens), i4r 0.71 (+88 % tokens); "every GiB of it pushes a GiB of experts out to system RAM"; KV pool up to 524,352 tokens (7.39 GiB); decode about a third slower near 262,144 tokens than at short context. Brief: 1K 18.8 ms/step, 128K 25.5 ms (4.8 % experts off card), 246K 29.6 ms (11 % off card); a 2.09 MB expert costs ~0.18 ms over PCIe 3.0.
- Repo: a decoy-scan test refuted "the KV scan evicts expert weights from cache/TLB" as the cause of the slowdown (at most 0.4 ms a step of 6.2); the likely cause is experts read from host RAM — `docs/attempts/2026-12-19-levers.md` (local)
- Repo candidate: "KV window residency" (sink and tail on the card, middle in pinned host memory), 90-97 % of a long sequence's KV VRAM saved for 3-15 % of decode (fp8 at 128K 85 -> 72 tok/s), needs the model's sparse attention — `docs/NEW-KERNELS.md` (local; another fork's figure)
- Sparse attention selection: DeepSeek-V3.2's DSA picks 2,048 KV tokens per query with a lightning indexer that "can be implemented in FP8"; the paper does not discuss how quantization affects top-k selection — [DeepSeek-V3.2, arXiv 2512.02556](https://arxiv.org/pdf/2512.02556) (full for these points). Repo: NemoChonk's sparse attention starts past 2,048 tokens (top-2,048 over 8 layers) — `docs/NEW-KERNELS.md`.
- Analogy only: MoE top-k routing under INT4 experts flips 37.7-59 % of selections, mostly benign (median dNLL 0.0000), damage a tail event (first-pass brief, arXiv 2612.13752); KVTuner says heads with sparse, concentrated attention are robust to low-precision keys, spread retrieval heads are not — [KVTuner](https://arxiv.org/html/2502.04420)

### Inferences (arithmetic on the cited figures; not measured)
- Flash-Next bytes: i8 at 262,144 tokens = 13.9 KiB x 262,144 ≈ 3.48 GiB (3.73 GB) a context. Read in full every step it would take ~5.8 ms at 639 GB/s; with top-k sparse attention the step reads the indexer keys for all tokens plus ~2K selected tokens' KV, far less. The per-step weight floor is ~9.7 ms x 639 GB/s ≈ 6.2 GB, so even a full read would sit below the crossover (s* ≈ 6.2 GB / 14.2 KB ≈ 437K tokens for one request). Conclusion: for one request on this model, KV *reading* does not dominate within 256K; at 2-4 requests at once the crossover falls proportionally (≈ 220K, 110K).
- Displacement is the larger effect: going from i8 to i4r frees 6.5 KiB a token, 1.63 GiB per 256K context (3.25 GiB at 2 x 256K). At 2.09 MB an expert that is ~830 more experts per 256K context kept on the card. With 11 % of experts off card at 246K costing several ms a step (the 1K->246K step grew +10.8 ms), a format that frees 1.6 GiB could plausibly recover a large share of that, which is the one speed case where sub-8-bit KV pays on this hardware. This must be measured; the repo says all three formats ran "at about the same speed" on the needle prompts, which may be because those runs did not displace experts.
- General rule (traits: number of KV layers L, KV heads x head dim, batch, VRAM vs weight size): compute s* first. If s* is beyond the served context (hybrids, MLA, sparse attention, batch 1), KV format choice is a *placement* decision (VRAM for experts) and a quality decision, not a bandwidth one. If the weights don't fit the card, every GiB of KV saved is a GiB of experts not read over PCIe, which at ~12 GB/s costs ~50x a VRAM read.
- Top-k sensitivity: KV (or indexer-key) quantization error can flip borderline top-k selections, as int8 experts flip MoE routes. By analogy with routing, most flips should be benign and damage a tail event; but no measurement exists. A cheap test: log the selected-token sets with bf16 vs i8 keys on the same long prompt and count overlap per layer.

### Gaps
- No source measures how KV or indexer-key quantization changes a sparse-attention top-k set or its accuracy.
- Which Flash-Next sparse-attention tensors (main KV vs indexer keys) the 13.9 KiB a token covers, and what is read per step, was not checked in Radiance's source.
- No measured decode speed by KV format at 128K-256K on this card when it displaces experts.
- ExLlamaV3, QServe, SQuat, MixKVQ, AnTKV, KVarN speed or accuracy figures were not read in this pass.
