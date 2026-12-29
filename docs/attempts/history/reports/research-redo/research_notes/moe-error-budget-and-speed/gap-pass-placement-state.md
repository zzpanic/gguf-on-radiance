# Gap pass: expert placement, recurrent-state precision and MoE routing statistics (second pass)

Scope: closes the gaps left by `expert-placement.md`, `kv-cache.md` and `drafting-moe.md`. Nothing they already cite is repeated, except where a new source contradicts or sharpens it. Worked example: Flash-Next Coder on one R9700 (top-10 of 256 experts in the pruned Coder, 512 in the base; 36 GDN + 12 sparse-attention layers), PCIe 3.0 at 11.9 GB/s, a VM with few vCPUs.

How each source was read:
- **Full (source):** I read the source code myself, with curl from raw GitHub: llama.cpp `src/llama-model.cpp` and `src/llama-memory-recurrent.cpp` (master on 24 Dec 2026); vLLM `vllm/config/cache.py`, `vllm/model_executor/models/config.py` and `vllm/model_executor/layers/mamba/mamba_utils.py` (main); flash-linear-attention `fla/ops/gated_delta_rule/fused_recurrent.py`, `fla/ops/gated_delta_rule/chunk.py` and `fla/ops/common/chunk_delta_h.py` (main).
- **Summary:** everything else came through a fetch tool that returns a model-written summary. Numbers are as that summary gave them, and figures were not visible. Several pages were cut at 100K characters, and I mark this where it matters.
- **Not readable:** the INT8-vs-FP8 DSA indexer study repository (`hamzak-27/deepseek-v32-gtx1650`). The fetch service's rate limit refused it twice, and the session has no GitHub access to it. arXiv itself refused curl (proxy 403), so I could fetch arXiv only through the summary tool.

## 1. Routing statistics for many-expert models (256-512 experts, top-8 to top-10)

### Takeaway
Three new measurement sets cover Flash-Next-class routing. Qwen3-Next-80B (512 experts, top-10) misses 12.4 % of routed experts with 99 of 512 resident, against 80.7 % if access were uniform, so routing is concentrated about 6.5x. On Flash-Next itself, simulated LRU per layer gives about 69 % hits at 32 slots, 87 % at 96, 90 % at 128, 95.6 % at 216 and 98.5 % at 384 slots of 512. Popularity is strongly workload-dependent: a frozen "popular set" loses 28-53 points of hit rate on other text, and plain LRU sits within 5 % of the smarter policies, except where admission is gated. The big-model traces (DeepSeek-V3/R1, Kimi-K2, Qwen3-235B) show the top 20 % of next-token candidates carrying only 47-62 % of the probability mass. Their routing is less predictable than a 30B model's.

### Cited Findings
- **SGLang Paged Experts (LMSYS, 2 Dec 2026).** Batch-1 decode, RTX 5070 Ti 16 GB, PCIe 5.0 (measured 52.8 GB/s against 843 GB/s VRAM).
  - Miss rate a routed expert, with the uniform miss `1 - K/E` in brackets:
    - Qwen3-30B GPTQ with 91 of 128 resident: 0.80 % (28.9 %), concentration 36x.
    - Qwen3-30B FP8 with 44 of 128: 9.9 % (65.6 %), 6.6x.
    - Qwen3-Next-80B NVFP4 with 99 of 512 (top-10): 12.4 % (80.7 %), 6.5x.
  - With the previous layer's predicted experts pre-copied, Qwen3-Next at K = 20 went from 40.9 % miss to 20.4 % copied on demand, and at K = 100 from 13.2 % to 5.4 %.
  - Three prose prompts touched 169 of 512 Qwen3-Next experts a layer, and twelve mixed prompts touched 450. A frozen popular set lost 28 points of hit rate on its own fitting trace and 53 on other data. The median expert came back after 22 accesses, the 99th percentile after 4,723.
  - At 96 resident Qwen3-Next experts, a simulation put LRU-2, decayed LFU and router-score averaging all within 5 % of LRU's copy count. Adding 32 slots cut copies by 25 %.
  - Pre-copy made decode faster by 2.4 % (GPTQ), 9.5 % (FP8) and 12.4 % (Qwen3-Next).
  - Qwen3-Next step at K = 99 (ms): copies 1.964, decide 0.086, routed GEMMs 1.304, rest 6.357. Decode 116.2 tok/s.
  - The output was bit-identical to unpaged for bf16, FP8 and INT8 experts. Qwen3.8-Flash-Next-FP8 with 10 of 512 resident plus an NVMe tier ran 14.9 tok/s.
  - Summary only. — [LMSYS Paged Experts](https://www.lmsys.org/blog/2026-12-02-paged-experts)
- **llama.cpp PR #27861 (GPU-resident LRU expert cache, draft), measured on Flash-Next:**
  - The author (Qwen3.8-Flash-Next UD-Q4_K_XL, 512 experts, top-10, 2x RTX 3090) found per-layer LRU-64 about 67 % hits and LRU-128 about 81 %. A static top-32 hot list covered about 10 % of the other half of the workload, against 6.2 % uniform. Decode went from 18.4 to 24.2 tok/s at 48 slots a layer (4.1 GiB), with 2 uploads a layer a step.
  - Another user (a 176.94B-parameter model, 104 GB UD-Q4_K_XL, 262K context) simulated LRU: 32 slots 69.3 %, 64 81.5 %, 96 86.9 %, 128 90.2 %, 216 95.6 %, 384 98.5 %. Tuned decode went from 16.83 to 41.31 tok/s.
  - **R9700 (sdroege, DDR5-3600, Flash-Next UD-Q4_K_XL):** 12.8 to 14.8 tok/s (+15 %) at 48 slots and 2 inserts. 12.8 to 18.0 (+40 %) at 84 slots, 4 inserts, `-c 131072 -cmoe`.
  - 2x RX 6950 XT over OCuLink Gen4 x4, Flash-Next UD-Q2_K_XL: 128 slots about 85 %, 256 about 92 %, 280 about 93 %. Decode 8.2 to 12-13, 17.4-17.8 and 18.9-19.1 tok/s.
  - **Admission gating (pjsgsy, RTX 3060, Flash-Next IQ3_XXS):**
    - Ungated LRU churned: 74,482 uploads against 73,074 evictions in 384 steps, 37-43 % hits.
    - Admitting an expert only after N sightings in a short window (window 16, admit 3) cut uploads about 5x, raised hits 8 points (48-51 %), and gave 6.6-7.0x "yield" against 1.4-1.7x.
    - All-time LFU was -16 % yield against LRU. A 16-step half-life gave +164 % yield, all-time counting +38 %.
    - Decode 5.6 to 10.0 tok/s (+78 %).
  - **On PCIe 3.0 x16 (RTX 3090, GLM-5.3-Flash IQ4_XS):** 2 inserts a step was slower than off (6.03 against 6.78 tok/s). One insert gave 7.47. A staging slot gave 7.96 and 8.07.
  - The `n_tokens == 1` guard leaves multi-token decode (draft verify) outside the cache.
  - Summary only (page cut at 100K). — [llama.cpp PR #27861](https://github.com/ggml-org/llama.cpp/pull/27861)
- **Patterns behind Chaos / Orders in Chaos (arXiv 2510.05497).** Over 24,000 requests and over 70,000 traces (150 GB JSON) on DeepSeek-V3/R1, Llama4-Maverick, Qwen3-235B and Kimi-K2.
  - Share of conditional probability mass in the top 20 % of next-layer candidates: DeepSeek-V3 50 %, Qwen3 65 %, Llama 4 77 %, Kimi K2 56 %.
  - The same share for next-token candidates (averaged over layers): 47 %, 62 %, 80 %, 53 %.
  - The top 10 % of expert pairs carry 60-80 % of activations (DeepSeek, Qwen). Frequent pairs co-occur 20-40x more often than at random.
  - Overlap between prefill and decode top experts: about 60 % at top-5, 75 % at top-10, 90 % at top-20. Spearman ρ ≥ 0.7 in most layers.
  - For Chinese MMLU-Pro, only 2 of the 5-6 popular experts are the English ones.
  - Summary only; sections V-VII not read (page cut). — [arXiv 2510.05497](https://arxiv.org/html/2510.05497v5)
- **Published trace dataset:** `core12345/MoE_expert_selection_trace` (199 GB, gated). It covers DeepSeek-R1 AWQ, Kimi-K2-Thinking, Llama-4-Maverick and Qwen3-235B FP8 on MMLU, MMLU-ZH, HellaSwag, LiveCodeBench and others. Each record maps a layer to its selected expert IDs: one row per input token for prefill, then one row a decode step. Decode is capped at 128 tokens and no gate weights are stored. Summary only. — [HF dataset](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace)
- **Adjacent-token union for verify rows.** The union of experts touched by n rows is `U(n) = m Σ_{j=1..n} (1 - ρ(j))`, which is `N(1 - (1 - m/N)^n)` under uniform routing.
  - Measured layer-mean reuse at n = 2: OLMoE 0.363, Qwen3-30B 0.480, gpt-oss 0.492. So U(2) is about 13.1, 12.2 and 6.0 experts, against 2m = 16, 16 and 8.
  - Reuse at n = 9: 0.762, 0.780, 0.856.
  - Deduplicating kernels ran at only 0.32-0.75 of per-slot kernels' bandwidth (RTX 4070 Ti SUPER, M4 Max). Dedup pays only from 5-8 tokens a pass, "or never".
  - Summary only. — [arXiv 2610.34440](https://arxiv.org/pdf/2610.34440)
- **Cache-aware routing bias on Flash-Next (training-free).** Router probabilities of resident experts are multiplied by f, and the J strongest original picks are always kept.
  - At a 14.8 GiB budget, 4-bit experts with bias 4:2 read 34.2 MiB a token at KL 0.111. 2-bit experts with original routing read 49.8 MiB at KL 0.208.
  - At matched traffic, the KL ratio was 0.436 [0.418, 0.455].
  - On the model's own answers: GSM8K KLD 0.0107 against 0.0181, HumanEval 0.0049 against 0.0125.
  - Models with a shared expert benefit (ratio 0.33-0.64); models without one do not (0.91-1.09).
  - Simulated cache, nothing timed. Summary only. — [chiumiento.com](https://chiumiento.com/moe-offloading-cache-prior/)

### Inferences
- **Flash-Next hit-rate curve.** Two independent Flash-Next measurements agree: about 81 % at 64-128 slots and about 90 % at 128. Their slot units differ (the second user's model is not Flash-Next, so its curve is an analogue). With the R9700 IQ1_M points from the first pass (33 % resident gave 85 %, 67 % gave 94.6 %), the curve is concave. Above about 75 % of experts resident, the remaining misses are a few percent. At Coder 246K, 89 % resident should give roughly 97-99 % hits if eviction follows recency. That fits the repo's 21.8 slow launches a step out of 480 expert calls (4.5 %). This is my inference, not a measurement.
- **Rule R3 (gate admission, not just eviction).** On a slow link, admission gating (insert only after repeated sightings in a short window) and one or two staging slots matter more than the eviction formula. Evidence: on PCIe 3.0, 2 inserts a step lost to off, and gating cut uploads 5x. It depends on link speed relative to step time, and on how often experts recur (a median of 22 accesses).
  - Re-measure: count uploads against evictions a step and the share of uploads later used ("yield"), at 128K and 246K.
- **Rule R4 (big-model traces are not small-model traces).** Locality (the top-20 % mass) falls from 62-80 % on Qwen3-235B and Llama 4 to 47-56 % on DeepSeek-V3 and Kimi K2. Flash-Next sits in between (6.5x concentration on Qwen3-Next). Measure each model's own trace. Never carry a hit-rate curve over from another family.
- **Rule R5 (verify rows).** With measured reuse of about 0.45-0.5 at n = 2, a depth-1 MTP step touches about 1.5m experts a layer, not 2m. A missed expert that only the second row needs is a pure extra miss, unless the cache serves draft rows. llama.cpp's cache does not serve them (the `n_tokens == 1` guard).

### Gaps
- No published Flash-Next (256- or 512-expert) adjacent-token overlap ρ(2), and no hit-rate curve at long context on one card. Both need our own routing dump.
- The DeepSeek/Kimi trace dataset has no gate weights, so a rank-based skip cannot be replayed from it.

## 2. Pre-gated MoE, ExpertFlow, AdapMoE, MoE-Infinity, Eliseev & Mazur: what prediction or prefetch adds on top of a cache at 1-2 rows over a slow link

### Takeaway
Published prefetch gains on top of a cache are small and come from top-1 or top-2 models on PCIe 4.0 or faster. AdapMoE's prefetch alone gives 1.22x and adds nothing once gating plus cache are in place (1.29x to 1.36x for everything together). Pre-gated MoE's 1.5-1.9x over on-demand is for top-1 Switch models and needs fine-tuning. ExpertFlow reports no batch-1 numbers and no quality metric. The best comparable number is SGLang's pre-copy on Qwen3-Next top-10: +12.4 % at 99 of 512 resident on PCIe 5.0. On PCIe 3.0, where the link already carries demand misses, expect less.

### Cited Findings
- **Pre-gated MoE (ISCA 2024):** a pre-gate selects the next block's experts and is fine-tuned for 2,048 steps on the pretrained weights.
  - Switch Transformer, top-1, 8-128 experts, A100 with PCIe Gen4 (32 GB/s), batch 1.
  - Latency a block: 1.7x lower than on-demand on average (1.9x at most) and 42x lower than fetching all next-block experts. 19 % above GPU-only.
  - Accuracy change on fine-tuned tasks within ±0.8 EM on SQuAD, but CB Web QA EM fell 27.4 to 25.8.
  - Top-2 was not evaluated. The advantage narrows as more experts are activated.
  - Summary only. — [arXiv 2308.12066](https://arxiv.org/html/2308.12066v3)
- **AdapMoE results** (Mixtral-8x7B 4-bit, RTX 4090, 128 cached experts):

  | Configuration | Latency (s) | Speedup |
  |---|---|---|
  | Baseline | 0.392 | — |
  | + Gating | 0.313 | 1.25x |
  | + Prefetch | 0.322 | 1.22x |
  | + Gating + Cache | 0.305 | 1.29x |
  | + Prefetch + Cache | 0.321 | 1.22x |
  | All | 0.288 | 1.36x |

  - 1.35x over Mixtral-Offloading, about equal to Pre-gated MoE.
  - Prediction about 90 % in most layers.
  - Adaptive gating was set to 24 % single-expert tokens. Its accuracy appears only in a figure: no number is in the text, so "no degradation" is unverified.
  - PCIe not stated. Summary only. — [arXiv 2408.10284](https://arxiv.org/html/2408.10284)
- **ExpertFlow (He et al., 2410.17954):**
  - A routing-path predictor reached up to 95 % accuracy (Qwen1.5 above 95 %, cross-domain 5-10 % lower).
  - Cache hits 91.96 %, 15-36 points above LRU.
  - Batches 4-32 only, no batch-1 decode numbers, no model-quality metric. A40.
  - Summary only. — [arXiv 2410.17954](https://arxiv.org/html/2410.17954v2)
- **ExpertFlow (Shen et al., 2510.26730), a different system with the same name:**
  - A random-forest predictor with adaptive prefetch depth: asymptotic accuracy 60-65 % against 26-33 % for a pre-gate-style guess.
  - Their own tables contradict their abstract's "<0.1 % of baseline stall". H20 Qwen2 stalled 88 % of baseline.
  - Summary only. — [arXiv 2510.26730](https://arxiv.org/html/2510.26730v1)
- **MoE-Infinity and Eliseev & Mazur:** the first pass covered both, and this pass found nothing new beyond their stated figures.

### Inferences
- **Rule F4 (prefetch is worth at most the cache's residual misses x the link's free share).** In AdapMoE, prefetch and cache are substitutes: 1.22x with or without the cache. SGLang's +12.4 % came where copies were 21 % of the step on a link 4.4x faster than ours. On our link, Radiance's 2-slot next-layer prefetch already uses most of the free bandwidth (first pass, rule F1).
  - Re-test it only at long context with its use counter. Only in pass 2 (placement), after counting host reads.
  - Depends on: top-k (top-1 and top-2 papers overstate it), link speed, and the share of the step spent on copies.
- **Pre-gating needs fine-tuning.** It changes the model, so it is out of scope for "weights served as published".

### Gaps
- No prefetch study uses top-10 routing over PCIe 3.0 at batch 1.
- Pre-gated MoE's page was cut at 100K characters, so the last 20K (likely the discussion) is unread.

## 3. CPU expert computation speed on a few cores for low-bit GGUF experts

### Takeaway
A few desktop cores reach about 20-23 GB/s of weight bytes on dual-channel DDR4 (i7-8700, 6 threads). That is about 55-60 % of theoretical peak, and it is the same whether the model is dense or MoE. By the first pass's break-even, about 12 GB/s for one token row (2.09 MB expert, 11.9 GB/s link), 6 desktop cores clear one row, but not two, and only if the VM's vCPUs reach the host's DRAM bandwidth. Server numbers (EPYC 9355 FP8 GEMV at 947 GB/s, MoE about 450 µs a layer on DeepSeek-R1) do not transfer. KTransformers' AVX2 backend has no published numbers.

### Cited Findings
- **i7-8700** (6 cores and 12 threads, DDR4-2400 dual-channel, 6 threads, CPU-only, Q4_K_M):
  - Qwen3-30B-A3B 10.6 tok/s; dense 1.5B 22.4, 3B 11.8, 7B 4.9, 8B 4.2 tok/s.
  - The summary's own arithmetic gives about 21-23 GB/s of weights streamed, against a 38.4 GB/s peak. That arithmetic is the summary model's, not the article's. I checked it: 4.9 x 4.683 GB = 22.9 GB/s.
  - Summary only. — [InventiveHQ](https://inventivehq.com/blog/moe-on-cpu-benchmark)
- **Dual EPYC 9355** (24 channels of DDR5-6400, 1,228 GB/s theoretical):
  - A tuned FP8 GEMV reached 947 GB/s (77 %), against AOCL BF16 422 GB/s.
  - The routed experts of DeepSeek-R1 on the CPU took about 450 µs a layer against about 350 µs for attention on the GPU. The step was about 50 ms over 61 layers, about 60 % of it on the CPU.
  - Q4_K_M R1 ran 28 tok/s against KTransformers' 22 (1K-8K context).
  - The quant mix was Q4_K gate and up, Q6_K down, Q8_K activations and F32 accumulation.
  - Summary only. — [arXiv 2606.10493](https://arxiv.org/html/2606.10493)
- **KTransformers AVX2 backend (v0.5.3):** BF16, FP8, GPTQ_INT4 and RAWINT4 only, not GGUF i-quants. The guidance is `--kt-cpuinfer` = physical cores and `--kt-threadpool-count` = NUMA nodes, and "memory bandwidth is often the bottleneck". No speed figures. Full (doc). — [KTransformers AVX2 tutorial](https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/kt-kernel/AVX2-Tutorial.md); [Phoronix](https://www.phoronix.com/news/KTransformers-0.5.3) (no numbers)
- **ik_llama.cpp SER on CPU:** 5-7 % token-generation gain on a Ryzen 7950X at `-ser 4,0.2` or `5,0.4`, against about 12 % on an RTX 4080 (DeepSeek-Lite IQ4_NL). This is the expert-reduction lever, not CPU speed itself. Summary only. — [ik_llama.cpp PR #239](https://github.com/ikawrakow/ik_llama.cpp/pull/239)

### Inferences
- **Rule C3 (the pool rate R1 is DRAM-bound on a desktop and vCPU-bound in a VM).** Four to eight cores on dual-channel DDR4 or DDR5 give roughly 20-40 GB/s. On those figures one row clears our 12 GB/s break-even, and two rows (24 GB/s) are marginal.
  - IQ1_M/IQ2 unpacking costs more ALU work a byte than Q4_K. ik_llama's 2-thread Zen4 table (first pass) puts IQ3_S at about two thirds of Q4_0's speed, so R1 on IQ types may be ALU-bound before DRAM-bound on 4 vCPUs.
  - Re-measure: run llama-bench on the pack's own expert types inside the VM at 1, 2, 4 and all vCPUs, and STREAM in the VM. R1 = tok/s x expert bytes a token.

### Gaps
- No published i-quant (IQ1_M/IQ2_XXS/IQ3_XXS) CPU expert throughput in GB/s per core, and no VM measurement.
- No published per-layer GPU-to-CPU-to-GPU round trip on HIP.

## 4. Recurrent-state precision for Gated DeltaNet and Qwen3-Next in engines, and its accuracy

### Takeaway
The engines differ, and the difference is measurable:
- llama.cpp keeps the recurrent state, the conv state and all rollback snapshots in **F32**, hard-coded.
- flash-linear-attention accumulates in fp32 and allocates the final state as fp32. In the chunked prefill, though, it casts the carried state to bf16 for the inter-chunk matmul and stores per-chunk states in the input dtype.
- SGLang defaults to **fp32** state.
- vLLM's GDN state defaults to the **model dtype (bf16)**, unless the HF config sets `mamba_ssm_dtype`. vLLM's NemotronH and KDA (Kimi-Linear) default to fp32.

A bf16 round-to-nearest state makes hybrid reasoning models think longer and fail more. Qwen3.5-9B lost 14.8 points (85.6 to 70.8 %) and Qwen3-Next-80B-A3B 1.3 points (95.9 to 94.6 %, p = 0.10, lengths x1.07). Stochastic rounding in bf16 storage removes most of it at no memory cost. KL alone ranked the sensitive heads wrongly.

### Cited Findings
- **llama.cpp (source).** Every hybrid memory constructor passes `GGML_TYPE_F32` for the recurrent tensors (`recurrent_type_r/s` or `_k/_v`), whatever the attention KV type (`params.type_k/v`).
  - The rollback snapshots are extra rows of the same F32 tensors: `n_rows = mem_size * (1 + n_rs_seq)`.
  - With `rs_replay`, the pending GDN k, v, gate and beta of up to n_pend tokens are kept in the state type, so rollback replays inputs instead of restoring copies.
  - There is no user switch for state type in these constructors.
  - Full (source). — [llama-model.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-model.cpp); [llama-memory-recurrent.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-memory-recurrent.cpp)
- **vLLM (source).**
  - `mamba_cache_dtype` defaults to "auto" (inferred from the model). `mamba_ssm_cache_dtype` defaults to "auto", which follows `mamba_cache_dtype`.
  - `gated_delta_net_state_dtype` resolves "auto" to the conv dtype, i.e. the model dtype.
  - For Qwen3.5 the HF config's `mamba_ssm_dtype` overrides "auto" when present.
  - NemotronH's default is `float32`, with the comment "Only `float32` is known to have no accuracy issues by default". KDA's "auto" resolves to float32.
  - int8/fp8 state (with one fp32 scale a row) exists only for Mamba2 with the ReplaySSM backends.
  - Prefix-cache checkpoints are the same cache blocks, so they have the same dtype as the live state.
  - The DeepSeek indexer's logits default to BF16 on SM100 (where the MQA logits kernels reduce in BF16) and FP32 elsewhere.
  - Full (source). — [vllm/config/cache.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/cache.py); [models/config.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/config.py); [mamba_utils.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/mamba/mamba_utils.py)
- **flash-linear-attention (source).**
  - `fused_recurrent_gated_delta_rule_fwd` allocates `final_state` as `torch.float32`, or writes in place into the caller's `initial_state`, keeping its dtype.
  - The chunk path's `chunk_gated_delta_rule_fwd_h` carries `b_h` in fp32 registers and returns `final_state` as float32.
  - Per-chunk states `h` are stored in `k.dtype`, and the inter-chunk correction is `b_v = tl.dot(b_w, b_h1.to(b_w.dtype))`, so the state is rounded to bf16 for that matmul at every chunk.
  - Full (source). — [fused_recurrent.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/fused_recurrent.py); [chunk_delta_h.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_delta_h.py)
- **SGLang:** the Qwen3-Next docs say "use `bfloat16` to save mamba cache size and `float32` to get more accurate results. The default setting is `float32`." MambaRadixCache does prefix caching of state. `extra_buffer` keeps two extra state copies a request for ping-pong and branching, and is needed for overlap scheduling and speculative decoding. Summary only. — [SGLang Qwen3-Next usage](https://docs.sglang.io/docs/basic_usage/qwen3.md)
- **"Lost in Rounding: bf16 recurrent state makes hybrid reasoning models think longer" (arXiv 2611.12127).**
  - Engine defaults: SGLang 0.5.21 FP32; vLLM 0.33 the model dtype (bf16) for Qwen3.5 configs without `mamba_ssm_dtype`.
  - Sampling, n = 590, 32K cap; bf16 RTN against FP32 gave:

    | Model | Length ratio | Capped runs (FP32 → bf16) | Accuracy (FP32 → bf16) | p |
    |---|---|---|---|---|
    | Qwen3.5-9B (GDN) | x1.265 | 118 → 223 | 85.6 → 70.8 % | 2e-14 |
    | Qwen3-Next-80B-A3B (GDN) | x1.070 | 16 → 24 | 95.9 → 94.6 % | 0.10 |
    | Nemotron-3-Nano-30B-A3B (Mamba-2 MoE) | x1.081 | 36 → 81 | 92.5 → 87.3 % | 3e-7 |
    | Nemotron-Nano-9B-v2 (Mamba-2) | x1.197 | 1 → 31 | 89.3 → 88.8 % | 0.74 |
    | Falcon-H1R-7B (parallel Mamba-2) | x1.008 | — | no effect | — |

  - LiveCodeBench pass@1: Qwen3.5-9B 46.3 → 32.9; Nemotron-9B 58.3 → 45.7.
  - Mechanism (toy model): bf16 RTN freezes decay for rates below about u = 2^-9 and biases it up to about 4u, so lost small updates make errors coherent.
  - Stochastic rounding with bf16 storage restored accuracy: Qwen3.5-9B 87.6 %, Qwen3-Next 96.1 %, Nemotron-3 92.2 %. On GDN, Triton's Philox RNG cost 30-85 % of throughput, while an integer-hash RNG cost x1.01 kernel time (x1.02 end to end).
  - FP16 RTN on Nemotron-9B: x1.017 overall, x1.25 on HMMT.
  - Teacher-forced KL ranked heads differently from the closed-loop effect. The authors recommend validating precision changes with generation, not KL alone, and reporting the cap rate and output length.
  - They cite LeapQuant: bf16 state lowered Qwen3.5-9B AIME from 87.9 to 72.1 %.
  - Summary only. — [arXiv 2611.12127](https://arxiv.org/pdf/2611.12127)
- **ReplaySSM (arXiv 2610.13778):**
  - Caches a checkpoint plus the last L = 16 steps' inputs (GDN: k, the correction u and the gate), writing the full state only on flush.
  - All four models (Qwen3.5-4B, Qwen3.5-122B-A10B, Nemotron-3) default to FP32 state.
  - Qwen3.5-4B KL at 128K: shared NVFP4 checkpoint 0.136, NVFP4 read copy with FP32 recurrence 0.0038. Shared FP16 and FP8 checkpoints stayed within benchmark noise. Losses concentrate in long generations.
  - Speed gains (1.20-1.47x a step) appear at batch 256. At batch 1 it is about 1.0x (latency-bound).
  - Verification of T = 8 drafts costs 0.89-1.21x a normal step, against 4.66x with per-token snapshots.
  - Summary only (cut at 100K). — [arXiv 2610.13778](https://arxiv.org/pdf/2610.13778)
- **arXiv 2610.15139, later sections (GDN-0.8B, horizon 2,048):**
  - Excess NLL: INT8 0.31, INT6 1.56, INT5 2.96, INT4 3.57, INT3 4.82 nats.
  - At INT4, per-token dynamic scales lost more than throwing the state away (5.39 against 3.05 for a zero state).
  - Keeping the first three recurrent layers at INT8 and the rest at INT2 beat uniform INT3.
  - Stochastic rounding did not rescue INT4: it added 6.71 nats. That is the opposite of its effect at bf16 (above), because at 4 bits the error is variance, not bias.
  - No bf16 or fp16 state results. Fake quantization on an RTX 3090.
  - Summary only. — [arXiv 2610.15139](https://arxiv.org/html/2610.15139v2)
- **STEPQuant, further sections:**
  - Spearman ≈ 0.80 between gate half-life and accumulated INT6 error over the heads of Qwen3.8-27B (C4).
  - Max-to-median RMS contrast 10.3x along key rows and 19.4x along value columns, above 3x in 98.6 % of states, and still there after 2,048 decode steps.
  - Its per-task tables, engine and throughput sections were not in the readable part. Summary only (partial). — [arXiv 2609.38169](https://arxiv.org/html/2609.38169)

### Inferences
- **Rule S1 (state in fp32, or bf16 only with stochastic rounding).** In a GDN or Mamba hybrid, store the carried state in fp32. A 16-bit store is acceptable only with unbiased (stochastic) rounding, validated by generation length and cap rate, not KL.
  - This depends on the mixer type: delta-rule and Mamba-2 are hit, while Falcon's parallel Mamba-2 is not. It also depends on decay rates near 1 (long half-life heads), and on whether the model is used for long reasoning.
  - Its effect on Qwen3-Next-80B is the smallest measured (x1.07 length, -1.3 points, not significant). So Flash-Next, a Qwen3-Next descendant, may be less sensitive than Qwen3.5-9B. That still has to be measured.
- **Check for Radiance and the Coder (this repo).** Find the dtype of the live GDN state (219 MiB a context), of the 20 snapshots (111 MiB each, about half the live size), and of the chunk solve's carried state.
  - If the live state is fp32 and the snapshots are bf16, each snapshot restore rounds the state once with RTN. That is a bias source on resumed conversations, not compounding a step.
  - If the live state is bf16 RTN, this is a likely contributor to the "x1.07 length" class of damage, and invisible to a 48-token KL.
  - Re-measure: run long sampled reasoning (math or code, 8-32K output) with the state forced to fp32 against the default, and compare output length, cap rate and pass@1, as 2611.12127 does.
- **The bf16 chunk solve the PC session found (0.6 %) has a counterpart in fla.** fla also rounds the state to bf16 inside the chunked prefill, at the `w·h` matmul, while keeping the carry in fp32. So the reference implementation that Qwen trains and evaluates with has the same rounding. A deviation of this size against an fp32 oracle is "reference-like", not an engine bug. It is error class 2, against the theoretical reference (class 3), and the trained model has seen it.
- **ReplaySSM-style input replay** (llama.cpp's `rs_replay`, vLLM's `use_replayssm`) avoids per-token state snapshots for draft rollback. At batch 1 its speed gain is about nil, but it removes snapshot copies from verify steps.

### Gaps
- Radiance's state and snapshot dtypes are not public in anything I could read. They need its source or the maintainer.
- Qwen3-Next's HF config `mamba_ssm_dtype` value was not checked, so vLLM's resolved dtype for Qwen3-Next specifically is unconfirmed. The paper names only Qwen3.5 configs.
- No study combines low-bit weights (1-2 bit packs) with state precision.

## 5. Sparse-attention token selection (DSA lightning indexer, NSA, Qwen sparse) and quantised keys or indexer precision

### Takeaway
No source measures how quantising the indexer's keys or logits changes the selected top-k set or task accuracy. The only number: DeepSeek-V3.2's own FP8 indexer agrees with exact attention's top-2048 only about 60 % of the time on HELMET 128K, and the model still works. So selection is already approximate by design, and the extra flips from int8 or fp8 keys are probably small next to that. Engines choose indexer precision for speed: vLLM uses BF16 logits on SM100 and FP32 elsewhere; NVIDIA uses an FP16 epilogue and accumulation for 1.31-1.45x decode.

### Cited Findings
- **Native top-k sparse attention study (2512.03494):** on DeepSeek-V3.2-Exp, the lightning indexer's precision (overlap with exact top-W, W = 2048 a head) averages about 60 % on HELMET 128K. Accuracy rises with precision "until saturation" (curve values only in a figure). The paper says the indexer uses FP8 for cost but gives no FP8-versus-higher-precision comparison. Summary only. — [arXiv 2512.03494](https://arxiv.org/html/2512.03494)
- **NVIDIA:** an FP16 epilogue in the FP8 indexer gave 1.31x decode, and FP16 epilogue plus FP16 accumulation 1.45x. This holds "as long as the indexer's QK scaling keeps the matmul outputs within FP16 range". Guess-Verify-Refine top-k is 2.1-2.4x faster than radix select. No recall or accuracy figures. Summary only. — [NVIDIA blog](https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/)
- **vLLM:** the DeepSeek indexer logits are BF16 where the MQA logits kernels reduce in BF16 (SM100) and FP32 elsewhere. Full (source). — [vllm models/config.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/config.py)
- **The one direct study** (an INT8-vs-FP8 indexer comparison on a GTX 1650) could not be read; see the header. — [hamzak-27/deepseek-v32-gtx1650](https://github.com/hamzak-27/deepseek-v32-gtx1650) (unread)

### Inferences
- **Rule A1 (selection error is a routing-flip analogue).** As with MoE routing flips (first pass: 37-59 % flips, mostly benign), top-k token selection tolerates large disagreement: about 40 % of the exact top-2048 is missed by design. Quantised indexer keys add flips at the boundary, where the scores are nearly tied, so the attention mass lost is small.
  - Depends on: k relative to context (k = 2048 at 128K is 1.6 %), score spread at the boundary, and the overflow range in FP16 accumulation.
  - Re-measure on Flash-Next: log the selected-token sets for its 12 sparse layers with the indexer keys as served against bf16, on one long prompt. Report the Jaccard overlap and the attention mass of the swapped tokens, then KL on the same prompt.

### Gaps
- No measurement anywhere of indexer-key quantisation's effect on overlap or accuracy. Whether Radiance's i8 KV quantises the Flash-Next indexer keys is not checked.

## 6. Dynamic or adaptive top-k and expert skipping: measured speed against cost, and which need no retraining

### Takeaway
A controlled 2026 comparison found that no calibrated or learned skipping method (NAEE, DiEP, MoDES, Ada-K) beats a plain static reduction of k at the same measured experts per token. So "adaptive" mostly buys nothing over a static cut. The exception that matters here is skipping only experts that would have to be fetched (Strata's tail skip, first pass), because that removes link time rather than compute. On GPUs with everything resident, cutting experts gives small batch-1 gains: 1.22x for k 8 to 1 on Qwen3-30B in vLLM; DeepSeek-V3 1.01-1.09x at low concurrency for k 8 to 3-6. Quality falls off a cliff below about 2 experts a token. ik_llama's SER is training-free and gave about 12 % on GPU at about 1.6 % perplexity, on a 6-expert model.

### Cited Findings
- **"Don't Skip the Baseline" (2610.28369):**
  - "None of the calibrated or learned skipping methods consistently outperform a static reduction of k at matched measured K_eff."
  - Calibration time: NAEE and DiEP about 0.5 h, MoDES about 20 h, Ada-K PPO training about 2.5 h.
  - vLLM on an A100, Qwen3-30B-A3B, K_eff 8 to 1: batch 1, ITL -18 % (111 to 135 tok/s, 1.22x); batch 256, 1.39x.
  - Qwen3 GSM8K collapses below K_eff about 2. Per-modality k_text = 6 cost 2.7 points on GSM8K.
  - Calibrated thresholds missed their target K_eff badly: a 0.85 skip target gave K_eff 7.96 on text-only GSM8K.
  - Summary only. — [arXiv 2610.28369](https://arxiv.org/pdf/2610.28369)
- **Expert reduction on DeepSeek-V3 (2505.03531, SGLang 8x H200):**
  - k 8 to 6, 4 and 3 gave 1.01x, 1.02x and 1.04x throughput at concurrency 2, and up to 1.27-1.42x at 16-32.
  - Layer-wise average score: (8,8,8) 73.0, (6,6,6) 72.9, (4,4,4) 70.6, (2,2,2) 60.8.
  - DeepSeek-V2-Lite k 6 to 4: 1.14x at concurrency 2, score 66.0 to 65.2.
  - No retraining. Summary only. — [arXiv 2505.03531](https://arxiv.org/html/2505.03531v1)
- **ik_llama.cpp SER (`-ser Kmin,t`):**
  - Always keeps the top Kmin experts, and keeps experts ranked up to K only if their probability is at least t x the top expert's.
  - DeepSeek-Lite IQ4_NL: token generation about +12 % on an RTX 4080 at `-ser 4,0.4`, for a perplexity ratio error of about 1.6 % (base quant error 0.8 %). CPU (7950X) +5-7 %.
  - Users saw garbled output on DeepSeek-R1 Q2_K with `-ser 7,1` and `6,1`, i.e. fixed reduced k.
  - Training-free. No KLD reported. Summary only. — [ik_llama.cpp PR #239](https://github.com/ikawrakow/ik_llama.cpp/pull/239)
- **Elbow routing (2608.04401, training-free):** per-token k from the knee of the sorted router probabilities. On OLMoE (64 experts, top-8): K_eff 7.6, accuracy within 0.33 points, MoE-block latency -5.3 % on an H200. Not tested on larger models. Summary only. — [arXiv 2608.04401](https://arxiv.org/pdf/2608.04401)
- **Ada-K needs a trained (PPO) allocator.** At matched K_eff it did not beat static k in the controlled study above. — [arXiv 2610.28369](https://arxiv.org/pdf/2610.28369); [Ada-K 2410.10456](https://arxiv.org/pdf/2410.10456) (not read)

### Inferences
- **Rule E5 (cut by cost, not by score).** At batch 1 with experts resident, an expert costs its bytes at memory speed (Flash-Next: 2.09 MB at 639 GB/s is about 3.3 µs plus a share of launch). Dropping 30 % of experts saves at most about 30 % of the expert part of the step.
  - For a missed expert the saving is about 180 µs of link time. So skip, defer or bias only experts that miss: Strata's tail skip, or a training-free cache-aware bias like the cache-prior rule in section 1, kept to models with a shared expert.
  - Do not adapt k globally: published adaptive methods do not beat a static cut, and static cuts below about half of k fall off a cliff.
  - Depends on: miss rate (zero at short context), link speed, the presence of a shared expert (it absorbs the loss), and top-k (top-10 has more low-weight tail than top-8).
- **Every such method is an algorithm change.** It needs a KL score on the served text and a served A/B, in its own commit (OPTIMISING.md rule 4). Add a long sampled-generation check as well, since state and routing errors show up as length and loops, not as KL.

### Gaps
- No training-free routing shortcut has been measured on a 256- or 512-expert top-10 model with timing, except Strata's tail skip (first pass) and the cache-prior study (simulated, untimed).
- No KL figures for SER or for static k reduction on the Qwen3-Next family.
