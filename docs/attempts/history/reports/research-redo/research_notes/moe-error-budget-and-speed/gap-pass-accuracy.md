# Gap pass: accuracy and error-attribution evidence for low-bit MoE inference (second pass, 24 Dec 2026)

Closes gaps listed in 00-first-pass-and-brief.md, accuracy-tolerance-perplexity.md, error-classes-propagation.md and metrology-injection.md; does not repeat what they read. How each source was read: every web page went through a fetch tool that returns a model-written extract of the page, capped at 100-120k characters. Downloads by curl to arxiv.org and bipm.org are refused by this session's network settings, so no PDF was read locally. "Extract" means that tool's reading; "summary-only" means only an abstract or overview page was reached. Nothing was posted, commented or changed anywhere.

## 1. arXiv 2607.12266 v1 ("Saturation Makes Quantization Error Additive") against v2 ("SaturQ"): which figures survive, and does "extra loss costs less on an already-compressed pack" hold?

### Takeaway
The first-pass figures are real, but they are **v1 only**. v1 (html read to the end, two extracts) holds 71-376 %, Table 8, 85-99 % order-1 share, gpt-oss-120B 90.7 % and the 0.45-nat termination cliff. v2 (SaturQ) drops all of them and keeps a weaker, re-measured version. **Both versions agree that saturation (sub-additivity, "the next loss costs less") is a property of *activation* quantization, and that weight-only error is close to additive.** So for a weight-only GGUF pack, "extra loss costs less on an already-compressed pack" is **not** supported by this paper. Its evidence is W4A4 NVFP4, where the activations are quantized.

### Cited Findings
**v1, as published (html v1, read in two extracts: 0-100k and 100k-120k characters)**
- Title: "Saturation Makes Quantization Error Additive: A Coverage Model with a Certificate", Joshua Hill (Baseten Labs; Waterloo). Coverage model, Eq. 1: f(S) = c(1 − ∏_{i∈S}(1 − a_i)), with a_i the per-layer "break-rate" and c the ceiling. Each quantized layer takes a fixed fraction a_i of the remaining headroom — [arXiv html v1](https://arxiv.org/html/2607.12266v1) (extract)
- Abstract: "Sensitivities measured in isolation, including a Hessian-trace HAWQ-v2, mis-price a configuration's loss by 71–376%". Section 5: on whole-layer FP4 lattices the sum "overstates the measured loss by 71–346%". On full networks, isolate-and-sum's median relative error is 51 % on Qwen3-8B and 203 % on Qwen3-30B-A3B — [arXiv html v1](https://arxiv.org/html/2607.12266v1)
- Table 8, mean marginal damage by the number of layers already quantized (|S| = 0…7). Qwen3-30B-A3B per-block: .060, .027, .024, .023, .022, .016, .021, .021. Qwen3-8B fp32 per-block: .023, .006, .006, .006, .006, .007, .003, .009. **Correction to the first pass:** the 30B value after .060 is .027, not .022 (.022 is at |S| = 4) — [arXiv html v1](https://arxiv.org/html/2607.12266v1)
- Order-1 (additive) share: 85-93 % of the variance of f explained by per-layer effects on sampled configurations; 97-99 % on exact lattices of dense models from 0.6B to Qwen2.5-72B (Figure 1 caption: 96.9-99.7 %); 90.7 % on gpt-oss-120B — [arXiv html v1](https://arxiv.org/html/2607.12266v1)
- Section 7.4, termination cliff: "the boundary sits near 0.45 nats (rf-alloc at KL 0.449 collapses on AIME-2025 while the additive configuration at 0.415 continues to score". Above a model-specific calibration KL, a configuration "stops emitting its end-of-sequence token" — [arXiv html v1](https://arxiv.org/html/2607.12266v1)
- Section 8: with per-tensor activation scales ("a coarse setting that is not deployed"), the higher-order share reaches 0.67 on the 0.6B certification lattice (0.81 on a separately measured per-tensor lattice, Table 11) — [arXiv html v1](https://arxiv.org/html/2607.12266v1)
- **Section 8, weight against activation:** "the weight channel is non-saturating (isolate-and-sum error ≈ 0.10...) while the activation channel saturates strongly (isolate-and-sum 2.80 against coverage's 0.098 on the 3B W16A4 cell, Table 16)… The saturation therefore lives in the activation channel." — [arXiv html v1](https://arxiv.org/html/2607.12266v1)
- Below 4 bits (weight-only GPTQ ladder): all-units GPTQ-4 calibration KL 0.054 against NVFP4 RTN 0.047. At 2 bits "RTN gives 7.0 against GPTQ's 13.6, so 2 bits is unusable as a uniform level under either quantizer". All-units GPTQ-3 on 235B: 0.115. Table 12 (Qwen3-30B AIME-2025, bf16 anchor 73.3): no method ordering is significant at any budget. Table 13 (Qwen3-235B): every cell is within seed noise of the anchor. The coverage model's "lone breakdown is quantizing a single layer" (misses by about 95 %) — [arXiv html v1](https://arxiv.org/html/2607.12266v1) (extract of the last 20k characters)
- Main regime W4A4 NVFP4 per-block; allocation alphabet {bf16, FP8, NVFP4}; lattice study with integer RTN at 8/6/5/4/3 bits and FP4 — [arXiv html v1](https://arxiv.org/html/2607.12266v1)

**v2 (SaturQ, html v2 read)**
- Title "SaturQ: Saturation-Aware Mixed-Precision Quantization". Damage form, by Aczél-Ling: f(S) = g(Σ b_i) with g concave; chosen g(u) = c(1 − e^−u), the same noisy-OR coverage form with a_i = 1 − e^−b_i. Fitted by one Aumann-Shapley path integral; formats chosen by an integer LP — [arXiv html v2](https://arxiv.org/html/2607.12266v2) (extract)
- **Weight-only "close to additive":** summed isolated sensitivities give a median relative error of 0.07-0.21 for W4A16 against 0.35-2.83 for W16A4, on Qwen3-0.6B, Qwen2.5-3B and Qwen3-8B. "Weight-only damage is therefore close to additive, so the coverage model offers little over summed sensitivities there." "Saturation is a property of activation quantization." — [arXiv html v2](https://arxiv.org/html/2607.12266v2)
- v2's over-pricing figures: isolated sensitivities sum to 5.87x (Qwen3-30B-A3B) and 3.50x (Qwen3-32B) their Shapley values (Table 5, 24 units). Figure 1's "roughly 160 %" is an illustration, not a measurement. The sum of path attributions under-predicts damage by a median 17-41 % (30B-A3B) and 26-37 % (235B-A22B) — [arXiv html v2](https://arxiv.org/html/2607.12266v2)
- v2 Table 4 (marginal damage by |S| on an 8-layer mid-depth block, NVFP4 W4A4, garbled in the extract): Qwen3-0.6B .183 then about .022; Qwen3-8B .023 then .006 (as in v1); Llama-3.2-3B .016, .013, .010, .009…; the Qwen3-30B-A3B row is unreadable. The |S| = 0 marginal exceeds the mean at |S| ≥ 1 "by a factor of 2.2–8.3" on three models, and 1.2 on Llama-3.2-3B — [arXiv html v2](https://arxiv.org/html/2607.12266v2)
- **Not in v2:** 71-376 %, 85-93 %, 97-99 %, 90.7 %, 0.45 nats, the termination cliff, the GPTQ ladder, and "Table 8" (v2 has Tables 1-6). v2 says only that lower KL has not been shown to change served accuracy at 4 bits and above — [arXiv html v2](https://arxiv.org/html/2607.12266v2)
- Version metadata conflict: a stored copy of the abs page fetched as "v1" (retrieved 2026-12-01) showed the SaturQ title and listed only v1, submitted 2026-07-15. The earlier pass found v2 dated 2026-11-23. The abs page seems to show the current title. Treat the html v1 text as the v1 record — [arXiv abs v1](https://arxiv.org/abs/2607.12266v1)

### Inferences
- **For the maintainer's weight-only packs, both versions point the other way from "extra loss costs less".** Weight error adds about linearly (median error of summed sensitivities 0.07-0.21). The concave, saturating behaviour that would make the next increment cheaper comes from activation quantization. So int8 *activation* paths (the int8 expert inputs, the int8 dense rows) are the class where saturation might apply. But that is W16A4/W4A4 evidence, not int8, and int8 activation error is far smaller.
- The marginal-damage tables say "the *first* quantized layer costs most, later ones about the same". That is a flat marginal after |S| = 1, not a steadily falling one. Even in the activation regime, the saving is a one-off drop, not "cheaper the more compressed".
- The 0.45-nat termination cliff (v1 only, one 30B grid, AIME) was withdrawn or left out in v2. Use it only as a warning that a sudden EOS-emission failure exists, not as a threshold. Section 1's "check the stop/EOS probability" gate in accuracy-tolerance-perplexity.md still stands.
- The maintainer's own ledger (8-bit KV 3.8, int8 experts 1.2, all served 3.9 movement units) is consistent with sub-additive *combination across classes*. That is not what 2607.12266 tests: it tests many units of one class.

### Gaps
- No v2 figure for the Qwen3-30B-A3B marginal row (garbled), and no v2 replacement for the termination observation.
- Why v2 dropped the v1 numbers (re-measurement, new protocol or error) is not stated in what was read.

## 2. arXiv 2609.33923 ("Quantization Error Is Spectrally Flat: one random probe"): calibration, Spearman −0.01, dose-response, failures

### Takeaway
The arXiv html was rate-limited by the fetch service on two tries (the site did not refuse), so this rests on the **alphaXiv overview page** (a detailed summary of the full text, not the text itself). The probe is calibrated only against the **exact closed-form isolated error** (a computed quantity) and, by rank, against the GPTQ layer objective. It is never compared with end-to-end damage from real quantization. The local-against-propagated Spearman of −0.01 on the MoE says isolated tensor error does not rank end-to-end importance. Its "dose-response" is model size against PPL/MMLU, not a noise-scale sweep. It shows PPL and MMLU disagreeing at tight budgets.

### Cited Findings
- Isolated probe: one random Gaussian input through a linear layer's rounding error; the squared output change is an unbiased estimate of ‖ΔW‖_F². No text is needed — [alphaXiv overview 2609.33923](https://www.alphaxiv.org/overview/2609.33923) (summary-only)
- Propagated probe (the method, "RAM"): 50 Gaussian sequences through the reference layer outputs; each eligible tensor quantized at 2, 3, 4, 5, 6 and 8 bits; the change in layer output scored by cosine distance; bytes allocated by a greedy multiple-choice knapsack with guardrails against catastrophic 2-bit picks; one probe pass of 188 s serves every budget — [alphaXiv overview](https://www.alphaxiv.org/overview/2609.33923)
- Spectral flatness: effective dimensionality 0.93-0.96x that of i.i.d. noise of the same shape across 1,683 tensors (1,317 from the 35B MoE, 366 from the 9B dense); on the MoE the median does not change from 2 to 8 bits; the probe's coefficient of variation is predictable from the tensor's shape — [alphaXiv overview](https://www.alphaxiv.org/overview/2609.33923)
- Calibration against the exact isolated value: relative MAE 6.2 % (35B) / 5.5 % (9B) with one probe; 1.4 % / 1.3 % with 20; rank correlation at 20 probes 0.938 / 0.957. **No direct calibration against real RTN/GPTQ-quantized outputs is reported** — [alphaXiv overview](https://www.alphaxiv.org/overview/2609.33923)
- Propagated noise: on Qwen3-8B, 50 sequences give a median 19 % error against a 200-sequence reference, while tensor rankings still correlate 0.967 — [alphaXiv overview](https://www.alphaxiv.org/overview/2609.33923)
- Local against propagated: Spearman −0.01 on Qwen3.5-35B-A3B; "the body text repeats this without further explanation". The isolated estimate is also uncorrelated with the GPTQ objective. The propagated probe matches the real-activation GPTQ layer objective at 0.83 (Qwen3-8B), 0.81 (Qwen3.5-9B) and 0.83 (Qwen3.8-27B, with the adaptation rule off only) — [alphaXiv overview](https://www.alphaxiv.org/overview/2609.33923)
- Qwen3.8-27B, WikiText-2 PPL over 40 × 2,048-token chunks: vendor IQ3_M 12.58 GB 6.336 ± 0.073; block cosine 12.72 GB 6.041; block cosine + isolated CKA 12.79 GB 5.991 ± 0.071; oracle (real-activation GPTQ objective) 12.80 GB 6.087 ± 0.073. The combined score beats IQ3_M on 37 of 40 chunks and the oracle on 35 of 40. On Qwen3-8B the propagated probe ties HAWQ-V2 (paired p = 0.96) — [alphaXiv overview](https://www.alphaxiv.org/overview/2609.33923)
- Size ladder on Qwen3.5-35B-A3B (median PPL of 128 sequences / MMLU 5-shot): BF16 69.3 GB 6.494 / 0.721; uniform 8-bit 34.3 GB 6.517 / 0.720; RAM 33.6 GB 6.504 / 0.731; uniform 4-bit 17.4 GB 6.764 / 0.704; RAM 22.9 GB 6.584 / 0.713; RAM 21.2 GB 6.525 / **0.683**; RAM 19.5 GB 6.585 / 0.657; 19.5 GB with attention forced to 8-bit 6.598 / 0.645; 19.5 GB with MLP/experts forced to 4-bit 6.622 / 0.589 — [alphaXiv overview](https://www.alphaxiv.org/overview/2609.33923)
- Failures and limits: a 4 GB target on Qwen3-8B produced 5.7-5.8 GB builds, worse than smaller uniform 4-bit (embeddings and head under-reserved). At 21.2 GB, PPL beats uniform 4-bit while MMLU falls below it; the authors' explanation (3-bit routed experts favour next-token prediction over factual recall) is untested. Quality is shown on WikiText-2 and MMLU for one family only; no KL is reported — [alphaXiv overview](https://www.alphaxiv.org/overview/2609.33923)

### Inferences
- For error injection: a random Gaussian probe is a good **magnitude** stand-in for isolated RTN weight error, because that error really is near-i.i.d. That makes it a sound way to inject a *weight-like* error of known size. It says nothing about bias, or about structured arithmetic error such as shared-scale or accumulation-order error.
- The −0.01 Spearman is the strongest outside evidence that a kernel's *local* error (per-op relative error, e.g. the 0.4 % int8-expert figure or the 0.6 % chunk solve) can't be ranked into an end-to-end budget without propagating it. Rank by propagated block-output change or by KL.
- The PPL-against-MMLU split at 21.2 GB on a MoE (PPL 6.525, better than uniform 4-bit's 6.764; MMLU 0.683, worse than 0.704) is a second example of PPL hiding damage that matters (after 2407.09141). It supports KL plus a task gate over PPL alone.

### Gaps
- The full arXiv text was not read (rate-limited twice; per the rule, not retried). Not available: the probe variance formula against tensor shape, any injection-against-real check, and the reason given for −0.01 (e.g. whether it is driven by expert tensors or by depth).

## 3. arXiv 2612.31670 (StaVER): does it add anything on engine or state error?

### Takeaway
Little. StaVER is a **training-time** Bayesian router (sampling experts from a variational posterior so that expected selection frequencies vary smoothly under perturbation). It does not measure inference-time numerical, engine or state error. Read from the abstract only (summary-only).

### Cited Findings
- "StaVER: A Probabilistic Formulation for Stable Routing in Mixture-of-Experts", Liang, Zhang, Li, Yang; v1 18 Dec 2026 (5,151 KB), CC BY 4.0. It treats hard top-k as the source of instability ("small perturbations can abruptly change which experts are chosen"). ELBO objective combining LM and load balancing; MoE 1.8B-6.6B; up to +2.6 points average over eight downstream tasks; lowest pre-training PPL; about 18 % fewer estimated training FLOPs — [arXiv abs 2612.31670](https://arxiv.org/abs/2612.31670) (summary-only)

### Inferences
- It is relevant only as a statement of the mechanism already in error-classes-propagation.md: top-k is discontinuous, so engine noise shows up as route flips. It gives no flip-rate or KL figures for served quantized models. Drop it as a source for the budget.

### Gaps
- Full text not read. Whether it reports routing stability under injected logit noise (which would serve as a dose-response for flips) is unknown.

## 4. JCGM 101:2008 clause 8 (validating the GUM framework by Monte Carlo) and GUM Annex G

### Takeaway
Clause 8 **could not be reached** this pass either. The BIPM PDF extract stops early in 8.1.1 (the tool's 120k-character cap). Direct downloads of bipm.org are blocked here. The BSI and Scribd copies returned no text, the IFIP paper returned "not found", and NIST's "Coverage Intervals" and the R metRology `GUM.validate` page don't state the criterion. What was confirmed is how δ is set (7.9.2) and the adaptive stopping test (7.9.4), which clause 8 reuses.

### Cited Findings
- Numerical tolerance δ (7.9.2, formula 18): express the quantity z "in the form c × 10^ℓ, where c is an ndig decimal digit integer", then δ = ½ × 10^ℓ. Examples: u(y) = 0.000 35 g with ndig = 2 gives δ = 0.000 005 g; u(y) = 0.000 4 g with ndig = 1 gives δ = 0.000 05 g; u(y) = 2 K with ndig = 1 gives δ = 0.5 K — [JCGM 101:2008, BIPM PDF](https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf) (extract, characters 100k-120k)
- Adaptive MCM stopping (7.9.4, steps j and k): compute δ for u(y); "if any of 2s_y, 2s_u(y), 2s_ylow and 2s_yhigh exceeds δ, increase h by one and return to step d)" — [JCGM 101:2008](https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf)
- Definition 3.20, numerical tolerance: "semi-width of the shortest interval containing all numbers" expressible to a specified number of significant decimal digits — [JCGM 101:2008](https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf)
- Searched without success: [BSI copy](https://www.bsigroup.com/contentassets/fb7f1499fa6f43c6b9084be8c2378bc9/iso_iec_guide_98-3_2008_suppl_1_2008e---propagation-of-distributions-using-a-monte-carlo-method.pdf) (returned a home page), [Scribd](https://www.scribd.com/document/492491650/JCGM-101-2008-E) (metadata only), [NIST JRes 126.004, Stoudt, Pintar, Possolo 2021](https://nvlpubs.nist.gov/nistpubs/jres/126/jres.126.004.pdf) (says only that MCM "requires supplementary criteria"), [metRology GUM.validate](https://search.r-project.org/CRAN/refmans/metRology/html/GUM.validate.html) (checks attained coverage by 1,000 simulated data sets, a different method)

### Inferences
- **Unverified, from recollection, not from a page read:** clause 8 compares the GUM interval y ± U_p with the MCM interval [y_low, y_high] through d_low = |y − U_p − y_low| and d_high = |y + U_p − y_high|. The GUM framework is "validated" when both are no larger than δ, with δ set as in 7.9.2 for u(y) (ndig usually 1 or 2). If it fails, the MCM result is used. Mark it as unverified in any skill text until clause 8 is read.
- An analogue for an error budget: δ is half a unit in the last digit you intend to report. If the budget is reported as KL to 2 significant digits (e.g. 0.011), δ = 0.0005. The linear "sum of class KLs" prediction counts as validated against measured joint KL only if its interval ends fall within 0.0005 of the measured interval's ends. This follows by analogy; the standard gives no such rule.

### Gaps
- Clause 8 wording, clause 9 worked examples (additive-model and other validation results) and GUM Annex G (Welch-Satterthwaite) are still unread. A copy reachable without the 120k cap (e.g. a clause-only html, or the PDF opened locally by the maintainer) is needed.

## 5. Measured engine floors on linear-attention / hybrid / hyper-connection models

### Takeaway
**No published measured floor was found.** The GitHub threads that set out to measure train-against-rollout mismatch on Qwen3-Next / Qwen3.5 (GDN) state the cause and contain no figures. The search did turn up a distinct and more dangerous class on hybrids: **state-handling bugs** (recurrent state not rolled back after rejected drafts, state leaking across packed samples, MTP output corrupted at concurrency ≥ 4). These produce large, discrete errors, not a noise floor. The fitq 0.006-0.023 figure stays without a second source.

### Cited Findings
- prime-rl PR #3214: the trainer uses FLA's chunked GatedDeltaNet kernel, while vLLM decode uses a fused recurrent kernel; they are "two different algorithms for the same function", and their outputs "diverge in the low bits and the divergence compounds through the recurrent state". It plans an fp32 SSM cache (`mamba_ssm_cache_dtype = "float32"`). No numbers: "The Triton path has not executed yet". The success metric `mismatch_kl/all/mean` is not yet run — [prime-rl PR #3214](https://github.com/PrimeIntellect-ai/prime-rl/pull/3214) (extract)
- RL-Kernel RFC #428 (Qwen3-Next-80B-A3B, CUDA/ROCm): no measured mismatch. It names GDN prompt-prefill against recurrent decode as the critical path, and split reductions, MoE combine order, LSE and TP all-reduce as risks. Planned gates: a 0.0 threshold (byte-equal) for strict CI, the existing "<1e-6" metric for the fast profile, ≥ 100 repeated runs, concurrency 1-64. It cites vLLM#51187 ("high-concurrency logprob mismatches") without magnitudes — [RL-Kernel #428](https://github.com/RL-Align/RL-Kernel/issues/428) (extract)
- vLLM #35288, Qwen3-Next-80B with MTP (2 speculative tokens): mean output 253 / 261 / 1,883 tokens at concurrency 1 / 2 / 4. At c = 4, 88 % of requests hit max_tokens; SGLang at c = 4 gives mean 253, 0 % at max. Attributed to a CUDA illegal memory access in the MTP path; no fix — [vLLM #35288](https://github.com/vllm-project/vllm/issues/35288) (extract)
- Titles of state bugs found by search (not read): DFlash "not lossless on Gated-DeltaNet hybrid targets (Qwen3-Next / Qwen3.5): Cache.crop leaves rejected draft tokens in the recurrent state" — [z-lab/dflash #172](https://github.com/z-lab/dflash/issues/172); OpenRLHF packing "leaks gated-DeltaNet state across packed samples on Qwen3.5 (wrong log-probs, no warning)" — [OpenRLHF #1421](https://github.com/OpenRLHF/OpenRLHF/issues/1421); the same in TRL's AsyncDistillation — [TRL #8499](https://github.com/huggingface/trl/issues/8499); Qwen3-Next HF conversion mismatch at TP > 1 — [Megatron-Bridge #1690](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/1690) (search titles only)
- llama.cpp #19345 (Qwen3-Coder-Next Q8_0, 40 % slower than vLLM) has no accuracy figures. The slowdown comes from a non-constant graph topology that disables CUDA graphs — [llama.cpp #19345](https://github.com/ggml-org/llama.cpp/issues/19345) (extract)

### Inferences
- For a hybrid with drafting, split the engine class in two: (a) a continuous **numerical floor** (chunked against recurrent GDN, bf16 state, reduction order), measured as reference against itself at batch 1 against N and chunk size against chunk size; (b) a **state-integrity** check that the recurrent state after a rejected draft, a prompt split or a second request is bit-equal to a run without it. Class (b) is pass/fail, not a budget item. A failure there looks like a large KL on a minority of sequences, which would sit in the heavy tail (top 5 % of sequences carrying up to 24 % of KL, per 2611.12634).
- The maintainer's worst per-step difference against the op oracle being the 64-token chunk solve (inverse in bf16, about 0.6 %) matches the one mechanism these threads name: chunked against recurrent GDN.

### Gaps
- No published KL or logprob figure for BF16 against itself (batch 1 against N, or chunked against recurrent) on any GDN, Mamba or hyper-connection model. vLLM#51187 was named but not found by search.

## 6. Adding the SAME extra error to one model quantized at several bit widths (tolerance by pack size)

### Takeaway
Only one direct test was found: KVQuant's Table 1 against Table 5 (LLaMA-7B/13B, SqueezeLLM weights). There, **the same KV quantization costs more, not less, in absolute log-perplexity on the 3-bit pack than on fp16 weights: about 1.3x**. Relative to the pack's own loss, it is about 21 % of that loss. Weight and KV error add slightly super-additively. This contradicts "an extra error costs less on a compressed pack" in absolute terms, for the KV class on dense models. The evidence is thin: two old dense models, PPL to 2 decimals.

### Cited Findings
- KVQuant Table 1 (fp16 weights, WikiText-2 PPL), LLaMA-7B / 13B: fp16 KV 5.68 / 5.09; nuq4-1 % 5.69 / 5.10; nuq3-1 % 5.75 / 5.14; nuq2-1 % 6.01 / 5.36 (no-outlier nuq4 5.72 / 5.13, nuq3 5.87 / 5.25, nuq2 7.23 / 5.82) — [KVQuant, NeurIPS 2024 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf) (extract)
- KVQuant Table 5 (SqueezeLLM dense-and-sparse weights): w4-s45 / fp16 KV 5.77 / 5.17; w4-s45 / nuq4-1 % 5.79 / 5.18; w3-s45 / fp16 KV 6.13 / 5.45; w3-s45 / nuq3-1 % 6.23 / 5.52. The authors say only that the method "is compatible with existing weight-only quantization methods", with "minimal perplexity degradation" — [KVQuant, NeurIPS 2024 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf)
- Computed here from those tables (ln PPL increments, nats per token):
  - nuq3-1 % KV on fp16 weights against on 3-bit weights: 7B 0.0122 against 0.0162 (**1.32x**); 13B 0.0098 against 0.0128 (**1.31x**).
  - Joint against sum (weights + KV): 7B 0.0924 against 0.0885; 13B 0.0811 against 0.0781 (joint 4 % above the sum).
  - The 3-bit pack's own loss is 0.0762 (7B) and 0.0683 (13B), so KV adds about 21 % and 19 % of it.
  - nuq4-1 %: 7B 0.0018 against 0.0035, 13B 0.0020 against 0.0019. Not resolvable: PPL is reported to ±0.005, so each increment carries about ±0.0017 nats.
- Extra searches for llama.cpp-style KV q8_0/q4_0 KLD measured on several weight quants of one model found only blog-level speed pages without such tables (e.g. [mrsaynothing.dev](https://mrsaynothing.dev/en/space/2026-11-04-kv-cache-quantization-the-bill-your-context-hides): no KV quality figures) — searched 24 Dec 2026

### Inferences
- With the cross-class additivity of error-classes-propagation.md (joint within 0-6 % of the sum) and SaturQ's "weight-only is close to additive", the evidence for the maintainer's framing now reads:
  - **In absolute KL/log-PPL, an extra engine or KV error costs about the same or somewhat more on a low-bit pack** (KVQuant: 1.3x at 3-bit weights).
  - **Relative to the pack's own error it is a smaller fraction**, because the pack's error is large. "Minor relative to the pack" holds; "cheaper because the pack is already compressed" does not.
  - Set a budget as an **absolute** KL increment measured on the pack itself, not on a higher-bit build, because increments measured on a higher-bit build under-state the cost by about 1.3x or more.
- A mechanism consistent with this (an inference, not tested here): a low-bit pack has thinner logit margins, so the same perturbation flips more tokens, which is the margin argument in accuracy-tolerance-perplexity.md. A 1.5-2 bpw MoE sits further down that curve than LLaMA w3, so expect at least 1.3x.
- The cheap direct test for the skill, on any model: run one engine shortcut (e.g. 8-bit KV) on two or more packs of the same model (e.g. a ~4-bit and a ~2-bit GGUF) with the same text and mask. Report ΔKL(shortcut | pack) and its ratio across packs, with paired bootstrap intervals.

### Gaps
- No MoE, no hybrid and no sub-3-bit test of "same extra error at several bit widths". No KL version (only PPL). No test of arithmetic or engine noise (as opposed to KV quantization) added at several weight bit widths.
- QuaRot, QServe and Atom-style W/A/KV ablation tables could add data points; not read in this pass.
