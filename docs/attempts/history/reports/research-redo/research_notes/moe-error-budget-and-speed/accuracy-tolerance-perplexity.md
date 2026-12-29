# Accuracy tolerance on already-compressed packs: perplexity, KL and task quality

Scope: how much extra (engine / KV / activation) error a low-bit, mostly-MoE pack can take before quality drops; how PPL, KL and task quality relate; bias vs random error; which score predicts long agentic work; sample sizes. Builds on `00-first-pass-and-brief.md` (not repeated except where a claim was re-checked). Read status is given per source: "full text" = arXiv html read through the main text; "summary" = abstract / overview / partial page only.

**Correction to the first pass (important).** The first pass attributed to arXiv 2607.12266 (Hill, Baseten) the figures "isolate-and-sum overstates 71-376 %", "Table 8: Qwen3-30B-A3B .060 then ~.022", "order-1 share 85-99 %, gpt-oss-120B 90.7 %" and "a cliff above ~0.45 nats calibration KL; 0.449 collapsed on AIME, 0.415 kept scoring". The live version of that paper is now titled **"SaturQ: Saturation-Aware Mixed-Precision Quantization"**, v2 dated 2026-11-23, and none of those figures appear in its v2 html or abstract. What v2 does say: isolate-and-sum over-prices a fully quantized 48-layer toy by "roughly 160 %"; sum of single-unit sensitivities / Shapley values = 5.87 (Qwen3-30B-A3B) and 3.50 (Qwen3-32B); sum-of-attributions error 25.0 % (Qwen3-30B-A3B) and 31.0 % (Qwen3-235B-A22B); and, crucially, **"Saturation is a property of activation quantization"; weight-only error is "close to additive"** (W4A16 median relative error of summed sensitivities 0.07-0.21, activation-only W16A4 0.35-2.83) ([arXiv html](https://arxiv.org/html/2607.12266), [abs](https://arxiv.org/abs/2607.12266); read v2 html, Table 4 partly garbled). Treat the first-pass numbers as unverified (possibly v1, possibly a different paper) until re-found.

The first pass's "Displacement Is Not Direction" figures were re-checked against the full html and hold (details below).

---

## 1. Does extra error cost less, the same, or more on an already-quantized model? (headroom/saturation vs cliff)

### Takeaway
Both effects are real and act on different axes. Across *more units / more error sources at small size*, damage is close to additive in KL (small independent errors add; for weight-only quant "close to additive"; saturation shows mainly for activation quant). Along *depth of degradation of one model*, sensitivity rises steeply at low bits: decision margins shrink multiplicatively (median surviving margin 0.86 at 4 bits, 0.33 at 3, 0.00 at 2) and every agentic study finds a cliff between ~3 and ~2 bits. So "an extra minor loss on top of a compressed pack only slightly changes the output" holds when the extra error is small *relative to the pack's own error* and uncorrelated with it, and the pack sits on the plateau (roughly >= 2.5-3 effective bpw for dense, lower for MoE experts); it does not hold near the cliff or for one-sided error.

### Cited Findings
**Component-by-component stacking (8-bit is near-free, 4-bit activations are not):**
- LLaMA-2-13B WikiText2 PPL, FP16 4.88: weights GPTQ INT8 4.89 / INT4 4.99; KV cache INT8 4.88 / INT4 5.27; temporary activations (per-token dynamic) INT8 4.92 / INT4 785.56 — [WKVQuant, arXiv 2402.12065 html](https://arxiv.org/html/2402.12065v2) (tables read). W4KV4 rows (W4 5.62 -> W4KV4 OmniQuant 6.09 on LLaMA-2-7B, FP16 5.47) exist, but the paper's PPL protocol does not exercise the KV cache ("past-only quantization"), so it is not a valid additivity test (noted in the same page).
- Activation quantization to 4 bits "destroys decision margins regardless of weight precision"; a block-diagonal Hadamard rotation moves the collapse about two bits lower; no repair beat spending one more bit — [Which Decisions Low-Bit Quantization Breaks, arXiv 2608.06564 html](https://arxiv.org/html/2608.06564v2) (main text read; appendix A.5-A.11 cut).
- KV on a q4_0-weight Qwen2.5-7B (reference = same q4_0 model with f16 KV, WikiText-2, ctx 512): K/V q8_0/q8_0 PPL 7.994 vs 7.961, mean KLD 0.00178, KLD99 0.0172, same-top 98.0 %; q8_0/q4_0 KLD 0.00477; f16/q4_0 0.00405; q4_0 K anything -> PPL ~1,560, KLD 5.49 (keys collapse on that model) — [llama.cpp discussion #23470](https://github.com/ggml-org/llama.cpp/discussions/23470). Qwen3.8-27B UD-Q6_K at ctx 65,536: KLD99 f16/f16 0.000037, bf16/bf16 0.0061, q8_0/q8_0 0.0064, q8_0/q4_0 0.0123, q4_0/q4_0 0.0221 (same thread). Another quoted Qwen3.6 run: mean KLD bf16 0.00038, q8_0 0.00233, q8_0-q4_0 0.00332, q4_0 0.00471. ARC-Challenge answer churn (500 q) for q8_0/q8_0 KV: 0, 4, 1 changed answers on Qwen2.5-7B, Mistral-7B, Qwen3.6-27B; q4_0/q4_0: 375, 34, 2, 3 (Qwen3.8-27B). Downstream long-doc QA (Q4_K_M weights): Muse Glimmer 30B f16 KV 81/96, q8_0 83/96; Gemma 4 26B-A4B f16 66, q8_0 63. The thread does **not** test whether KV error grows on lower-bit weights.
- Repo's own: 8-bit KV added nothing measurable on the 27B IQ4R pack (0.0044 KL vs BF16) — first-pass brief (repo docs).

**Bits sweep / where the plateau ends:**
- Quantization-induced degradation (QiD, loss_q - loss_16) fit on Pythia: ΔLoss = 0.017·D^0.525 / (N^0.226 · P^5.50) (D tokens, N params, P bits); bigger models and fewer training tokens tolerate low bits better; "If an LLM exhibits QiD after low-bit quantization, it suggests that the LLM is likely undertrained" — [Low-Bit Quantization Favors Undertrained LLMs, arXiv 2411.17691 html](https://arxiv.org/html/2411.17691v1) (fits from <= 300B-token Pythia; extrapolations flagged by the authors).
- Margin shrinkage: decision margin is multiplied by a factor that falls with bits (median 0.86 @4, 0.33 @3, 0.00 @2 bits); multiplicative form beats additive-noise models in all 332 damaged cells; a fit-free bound on independent error accumulation is violated in 107 of 183 bit steps; 64-token greedy check over 60 prompts: 9.3 % of positions diverge at 4 bits, 38.6 % at 3 bits; dense models only — [arXiv 2608.06564](https://arxiv.org/html/2608.06564v2).
- Expert layers vs dense FFN under the same weight bits (MoE MT model, BLEU change): 4 bits -0.22 vs -0.37; 3 bits -0.38 vs -4.34; 2 bits -3.14 vs -94.76 (Table 6); expert fc2 skewness -0.19 vs dense fc2 -10.7 (outliers inflate dense scales) — [MoQE, arXiv 2310.02410 html](https://arxiv.org/html/2310.02410v1).
- Agentic cliff on Qwen3.8-27B (hybrid DeltaNet + attention, MTP not quantized): DeepSWE score BF16 83.0 %, 3.0 bpw 84.9 %, 2.5 bpw 84.5 %, 2.0 bpw 75.7 % (-7.3, s.e. 3.3); Terminal Bench 2.1: 100 % / 102 % / 96 % / 84 % of BF16; model-written-token KL 0.0063 at 3.0 bpw and 0.0117 at 2.5 bpw (Unsloth UD-Q2_K_XL 2.85 bpw: 0.0275) — [NariQ, arXiv 2611.26157 html](https://arxiv.org/html/2611.26157v1). No KL for the 2.0 bpw file in what was read; no turn-by-turn analysis.
- Polish agentic tool use: cliff between 3 and 2 bits on three dense models (pass 0.716 -> 0.045) — first pass, [arXiv 2609.32042](https://arxiv.org/pdf/2609.32042).
- Llama 3 8B llama.cpp scoreboard (reference FP16 logits, WikiText): q8_0 KLD 0.00136 (PPL 6.2343 vs 6.2332), q6_K 0.00545, q5_K_M 0.0108, q4_K_M 0.0313, q3_K_M 0.102, q2_K 0.445 (PPL 9.75), iq1_S 2.29 (PPL 63.2); same-top q8_0 97.7 %, q4_K_M 91.9 %, q2_K 71.1 % — [llama.cpp perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md). Roughly 3x KLD per bit lost between 6 and 3 bits, then ~4x from 3 to 2 bits.
- Llama 4 Scout (MoE, 16 experts) sub-50 GB GGUFs vs BF16: IQ1_M KLD 0.691-0.933, same-top 62.7-68.6 %; IQ2_XXS 0.464-0.664; IQ2_S 0.361; UD-IQ1_M 0.376; Q2_K_L 0.217-0.332; UD-Q2_K_XL 0.185; IQ3_XXS 0.164-0.244 / 80-84 % — [bartowski blog](https://huggingface.co/blog/bartowski/llama4-scout-off). Recipe (which tensors stay high) moved KLD by 30-40 % at equal nominal type.
- Unsloth Flash-Next (base, not the pruned Coder): UD-IQ1_M KLD 0.315, top-1 79.7 %; UD-Q2_K_XL 0.225; UD-IQ3_XXS 0.165; Q8_0 0.0266 — first pass, [Unsloth page](https://unsloth.ai/docs/models/qwen3.8-flash-next).

**Additivity of separate error classes:**
- SaturQ v2: weight-only error "close to additive"; saturation "is a property of activation quantization" — [arXiv 2607.12266](https://arxiv.org/html/2607.12266) (see correction above).
- Price of Precision: per-unit KL summed over-estimates joint KL, but ranks configs well (Spearman 0.93-0.98) — first pass, arXiv 2610.15629 (full-PDF summary).
- Second-order Fisher KL predicts dense models well; on Qwen3-30B-A3B, KL scales as α^0.63 (not α^2) and routing flips as α^0.41 (6.6 % at α=1/4, 11.7 % at α=1) — first pass, arXiv 2611.12634 (html). So in MoE even tiny engine noise buys a step of routing flips, and KL is *larger* at small perturbation than the quadratic rule predicts.
- Routing flips from INT4 experts are 37.7-59 % of top-k selections at k >= 6 but mostly benign (median ΔNLL 0.0000); damage is a tail event — first pass, arXiv 2612.13752 (summary).

### Inferences
- **Quadratic-KL bookkeeping (derivation, valid for small logit perturbations δ):** KL ≈ ½ δᵀFδ, so KL(δ_w + δ_c) = KL_w + KL_c + δ_wᵀFδ_c. For an engine error δ_c uncorrelated with the pack's error δ_w the cross term averages to 0 and KLs add. The worst case (perfectly aligned) is (√KL_w + √KL_c)². Worked example with Flash-Next-like numbers: pack KL_w ≈ 0.30 (UD-IQ1_M class, base model), engine KL_c ≈ 0.011 (repo's KL vs llama.cpp): uncorrelated total ≈ 0.311 (+3.7 %); fully aligned (√0.30+√0.011)² ≈ 0.426 (+42 %, i.e. ~10x the engine's standalone KL). The real answer sits between and depends on whether engine error correlates with weight error — measurable (section 3). The MoE α^0.63 result says the small-δ expansion understates MoE KL, so treat these as orders of magnitude.
- **Budget relative to the pack (from the QiD law, an extrapolation):** if an extra error is converted to an equivalent loss of bits δP, relative extra loss ≈ γ·δP/P with γ ≈ 5.5. Writing added noise variance as a fraction r of the weight-error variance (δP ≈ r/ln 4), extra loss / pack loss ≈ 4·r/P: ≈ 2r at 2 bpw, ≈ 1.3r at 3, ≈ r at 4. So the same *relative* variance costs about twice as much (in relative loss) on a 2-bit pack as on a 4-bit one, while the same *absolute* noise costs less relative to the pack's (large) loss. Per unit of absolute added variance, the law's sensitivity is lowest near ~4.7 bpw and rises ~5-6x by 2 bpw. Dense Pythia fit; MoE experts sit lower on the curve (MoQE).
- **Rule (dense vs MoE):** MoE expert weights tolerate ~1 bit less than dense FFN for the same damage; the dense/shared/attention/output tensors of an MoE do not get that discount. Engine shortcuts that touch only expert matmuls are cheaper in KL than ones touching dense paths.
- **Rule (class ordering):** 8-bit weights, 8-bit KV and 8-bit per-token activations are each in the noise on dense 7-13B models; 4-bit activations are catastrophic without rotation; 4-bit keys are model-dependent and can collapse. The int8 KV and int8-activation shortcuts are low-risk classes; anything 4-bit on activations or keys needs its own KL gate.
- The framing is right for a pack on the plateau (Flash-Next Coder's engine KL 0.011 is ~4 % of a ~0.3 pack KL if uncorrelated), but the Coder pack (IQ1_M class, pruned) is the one most likely to be near the cliff, where margins are thinnest — so it is the pack where "small extra" is least safe in agentic use, even though its KL budget looks the largest.

### Gaps
- No study found that adds a fixed engine/KV/activation error to the *same* model at several weight bit widths (1-8 bpw) and measures the extra KL or task loss: the direct test of "tolerance by pack size". It would have to be run here (error injection at a fixed size on two or three packs of one model).
- No source measures the correlation between kernel/engine error and weight-quantization error.
- KV-quant-on-low-bit-weights: no controlled study; llama.cpp #23470 does not vary weight bits.
- NariQ KL at 2.0 bpw not found in the read portion.

---

## 2. Perplexity vs KL vs downstream/agentic quality; what deltas are called negligible

### Takeaway
KL and ln(PPL ratio) track each other across a quant ladder (r ≈ 0.99), but PPL alone can improve while the model moves away from the reference, and is blind to symmetric noise. Task scores correlate with KL across a whole ladder (ρ -0.72 to -0.86) but not among near-baseline quants: below a cohort-specific KL ("silent zone": 0.064 on a Qwen MoE, 0.027 on a dense 24B) no fidelity metric — mean, p99, top-1 — ranks task quality. Published "negligible" lines are scale-specific: Fireworks < 0.007 (8B dense vs BF16), smcleod 1e-3..5e-3 "very close / good 6-bit", 1e-2..5e-2 "4-bit territory", > 0.1 "obvious". None is defined relative to a low-bit pack's own error.

### Cited Findings
- ikawrakow (llama.cpp PR #5076, adding KLD): PPL and KL "basically the same thing"; ln(PPL_Q/PPL_fp16) vs KLD on Mistral-7B k-quants "pretty much the same", with some real differences; Bagel-34B Q4_K_S scored ~7 % *lower* PPL than fp16, so PPL / KLD / top-token on that data did not measure quant accuracy; KLD and ln(PPL ratio) have far smaller uncertainty than PPL itself; fp16 vs its own stored 16-bit logits: KLD ~4e-6 — [PR #5076](https://github.com/ggerganov/llama.cpp/pull/5076) (thread read via summary). Same PR: a Python script (all positions) gave 0.4387 vs llama.cpp's 0.3617 ± 0.0101 (positions from n_ctx/2 only) on one Q2_K_S — position masks change the number by ~20 %.
- ikawrakow on Scout: correlation 0.988 between mean KLD and ln(PPL), -0.978 for top-token probability; bartowski: "KLD is not everything, PPL is even less so, Top P is.. somewhat useful"; his Q2_K_L had the best PPL but diverged more than his IQ3_XXS — [bartowski blog](https://huggingface.co/blog/bartowski/llama4-scout-off).
- llama.cpp KLD mode also reports Δp percentiles: symmetric Δp percentiles indicate pure noise, a heavier negative tail indicates real degradation; RMS Δp is the noise s.d. if Gaussian. Noise floors: FP16 row KLD 0.00055 (16-bit logit storage); BF16 vs FP16 on CPU 0.0000252, RMS Δp 0.150 %, same-top 99.74 %; q8_0 0.00136 is well above that floor — [perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md).
- Gaussian noise kept PPL at 5.70 while KL rose 0.00 -> 5.67 and correct tokens fell 61 -> 21 %; flips correlate with KL (Spearman 0.981 on MMLU) — first pass, [Accuracy is Not All You Need, arXiv 2407.09141](https://arxiv.org/html/2407.09141).
- Silent zone (re-checked, full html): Qwen3.6-35B-A3B MoE, 28 GGUFs from 5 publishers, τ = 0.064 (17 silent / 11 lossy); Devstral-24B dense, 41 GGUFs, τ = 0.027 (16/25). ρ(KLD, composite) full cohort -0.72 / -0.86; silent zone +0.00 / -0.24 (p 0.36); lossy zone -0.80 / -0.94. Top-1 agreement: +0.70 / +0.86 full cohort, -0.04 / +0.25 in silent zone; KLD p99 in silent zone -0.11 / -0.21 — all 14 metric variants collapse in the silent zone. Exceptions: Qwen MMLU (-0.54*) and GSM8K-v thinking (-0.51*) stay significant in silent zone. Per-prompt routing to the lower-KLD quant right 42.3-49.4 % of the time (163-190 disagreement prompts; no significance test). Task-score noise (items, seeds) not reported; authors do not propose τ as a general rule — [arXiv 2606.19558 html](https://arxiv.org/html/2606.19558).
- Fireworks: divergence metrics rise monotonically with quantization level while MMLU does not (their level 2: 0.6766 > FP16 0.6763); "generally" KL < 0.007 gives high-quality deployments; Llama 3.1 8B levels: prefill KLD 0.0026-0.0122, generation KLD 0.0029-0.0080, token rejection (top-1 change) 1.7-2.9 %; FP16 vs itself in generation KLD 1.3e-6, rejection 0.00015; method: reference generates, quantized model is forced along it, top-16 logprobs renormalised; differences under ~1 % on benchmarks not to be read — [Fireworks research](https://fireworks.ai/research/llm-quantization-quality-kl-divergence.md).
- smcleod (Qwen-class instruct, 65,536 scored tokens "long mode"): bands < 1e-4 identical, 1e-3..5e-3 "very close; typical of well-made 6-bit", 1e-2..5e-2 "4-bit territory" (perceptibility "isn't well-established"), > 1e-1 "sampled outputs likely to differ obviously"; "ranking aids, not quality verdicts"; MoE 35B-A3B vs 8-bit reference: 6-bit RTN mean 0.0119 / median 0.0050, RTN-4bit 0.074 / 0.039; router left at 4 bits explains a ~34 % gap between two 4-bit recipes; dense and MoE rankings "don't generalise"; top-K=256 sparse KL reads ~4 % low (K=64: -6.6 %, K=1024: -2.3 %) — [smcleod.net](https://smcleod.net/2026/04/measuring-model-quantisation-quality-with-kl-divergence/).
- Neural Magic / Red Hat (Llama 3.1 8B/70B/405B): W8A8-FP "essentially lossless", W8A8-INT 1-3 % per task, W4A16 98.7-99.98 % recovery on Leaderboard V1; V2 >= 96 %; Arena-Hard all 95 % CIs overlap (e.g. 405B BF16 67.4, FP8 66.9, INT8 64.6, INT4 66.5); reasoning recovery > 99 % except small INT4 (R1-Distill-Qwen-1.5B W4A16 93.5 %); text similarity to BF16 output under greedy: 70B/405B ROUGE-L ≈ 0.56, BERTScore ≈ 0.93; 8B ROUGE-L ≈ 0.46 — i.e. "lossless" quants still rewrite about half of a long greedy answer; no PPL; recovery above 100 % appears often and small-benchmark variance is acknowledged — [arXiv 2411.02355 html](https://arxiv.org/html/2411.02355) (read to 100k of 102k chars).
- Reasoning: 3-bit AWQ on R1-Distill-Qwen-1.5B: MATH-500 85.6 -> 47.0 %, chain of thought 5.2K -> 23.4K tokens; accuracy loss vs CoT growth ρ -0.73 over 28 pairs; highest-KL tokens are hesitation markers ("Wait", "But"); token KL correlates with the BF16 model's next-token entropy (ρ 0.92); in up to 52 % of 3-bit failures the correct answer appeared mid-reasoning but was not committed — [arXiv 2606.00206](https://arxiv.org/pdf/2606.00206) (PDF summary).

### Inferences
- PPL is a weaker gate than KL for engine changes: an engine change that adds symmetric noise can leave PPL flat while KL and top-1 move. Use KL (and Δp percentile symmetry) for engine/kernel error; PPL only as a sanity number.
- Published thresholds are absolute and assume a near-lossless pack. For a pack whose own KL vs BF16 is ~0.2-0.3, a calculation budget should be set *relative* (e.g. engine KL <= a few % of pack KL and no top-1 regression beyond its noise), plus an absolute agentic gate, because the silent-zone result says KL differences inside the plateau do not predict tasks either way.
- Mask and position choice move KL by 3x (0.0224 model-written vs 0.0680 all positions on one Flash-Next pack, first pass) and by ~20 % (n_ctx/2 rule): compare only like with like.

### Gaps
- No study maps a KL *increment on a low-bit MoE pack* to a task-score increment.
- ExLlamaV3's doc gives PPL/HumanEval vs bpw only as images; no numbers or KL reading obtained ([exl3.md](https://raw.githubusercontent.com/turboderp-org/exllamav3/v1.4.4/doc/exl3.md)); note there: a repeatable HumanEval bump near 3 bpw, and output-layer quantisation "can make a huge difference ... especially for smaller models".
- ubergarm / ik_llama.cpp KLD tables were found (e.g. [Kimi-K2.6-GGUF](https://huggingface.co/ubergarm/Kimi-K2.6-GGUF), [ik_llama #477](https://github.com/ikawrakow/ik_llama.cpp/discussions/477)) but not read this pass.

---

## 3. Does a small one-sided (biased) error harm more than a larger random one?

### Takeaway
Yes, by construction and by evidence. Random, mean-zero, independent errors grow like √n through sums and their KL contributions add; a bias grows like n and adds coherently with any error in the same direction (in the quadratic picture up to 2√(KL_a·KL_b) extra). In networks, a mean shift alone can wreck a model that the same error variance would barely touch (MobileNetV2 INT8 0.12 % -> 52.0 % top-1 by bias correction alone).

### Cited Findings
- Biased quantization error shifts "the expected output of the original and quantized layer or network", "significantly harms model performance"; correction subtracts ΔW·E[x]; MobileNetV2 ImageNet INT8: 0.12 % plain, 52.02 % with bias correction only, 70.92 % with CLE + bias absorption, 71.19 % with all (FP32 71.72); round-to-nearest is not task-optimal: AdaRound all-layers 4-bit ResNet18 68.60 % vs nearest 23.99 % — [Nagel et al., White Paper, arXiv 2106.08295 html](https://arxiv.org/html/2106.08295v1).
- Probabilistic rounding analysis: independent mean-zero rounding errors give ~λ√n·u instead of n·u; fails with bias (stagnation in long sums) and dependence — first pass (Higham & Mary 2019). Bias term n|μ| grows linearly; small-into-large accumulation gives negative bias, worse in low precision — first pass, arXiv 2404.12556.
- Coherent error inside one tensor is the exception to negligible cross-tensor terms: last-layer down_proj ~32x block/diagonal ratio — first pass, arXiv 2611.12634.
- Margin shrinkage is multiplicative (systematic), not additive noise, and beats additive models in all 332 damaged cells; tool-call decisions collapse in one direction (≈96 % of should-call flip to not-call at 3 bits, ≈80 % of should-not-call survive) — [arXiv 2608.06564](https://arxiv.org/html/2608.06564v2). A one-sided effect on behaviour, even when the weight error itself is near symmetric.
- llama.cpp's Δp percentiles: symmetric = noise, heavier negative tail = degradation — [perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md).
- Dither (signal processing): adding random noise before quantization decorrelates the error from the signal, trading a larger error for no systematic distortion — [Wikipedia: Dither](https://en.wikipedia.org/wiki/Dither) (general background, not LLM-specific).

### Inferences
- Engine rule: a shortcut whose error has non-zero mean (e.g. truncation instead of rounding, a reduction that always drops small terms, bf16 accumulation of long sums, a scale that clips one way) should be charged by its *coherent* worst case, not its RMS. Test it by measuring the signed mean of the kernel's output error over many calls (shadow fp32/fp64), not only RMS.
- Cheap detector: in the per-token logit or log-prob differences (engine vs reference), check mean ≠ 0 and asymmetric Δp tails; and check correlation of engine error with weight error by running the engine change on the BF16/Q8 model and on the low-bit pack: if KL_add on the pack ≫ KL_add on Q8, the errors interact.
- Repo's int8 expert kernels (~0.4 % relative error per expert output): fine if mean-zero; check the signed mean.

### Gaps
- No LLM study found that injects matched-RMS biased vs unbiased noise into one layer and compares KL/task loss. This is a direct error-injection experiment worth running here.

---

## 4. Which score predicts long agentic work?

### Takeaway
Nothing offline predicts it reliably yet. The best evidence says: (a) mean KL / top-1 screen out damaged packs but do not rank near-baseline ones; (b) damage concentrates at thin-margin decisions (should-I-call-a-tool, hesitation tokens, stop/commit), so metrics restricted to those positions or to the reference model's high-entropy positions are better aimed than global means; (c) final task scores mask damage through error budgets (retries), so per-step failure rates and success-vs-budget curves are the sensitive readout.

### Cited Findings
- τ²-bench, Gemma-4 31B dense / 26B-A4B MoE and Qwen-3.6 27B dense / 35B-A3B MoE, INT4 AWQ weights (activations and KV 16-bit), 456 episodes per cell: no final-score change is significant; but Gemma-4 dense telecom tool-name hallucination 19.5 % -> 38.3 % of calls, budget exhaustions 5 -> 46 of 456, failed calls/episode 1.45 -> 3.64 while recovery after a failure stays 55 %; BF16-INT4 gap 1.3 points at error budget K=10, 7.5 at K=5, 16.7 at K=2; predictor is the full-precision model's own failure propensity (thin-margin mass), not KL/top-1; run-to-run noise ~1.5 points from vLLM batching non-determinism; trajectories lengthen (turns 16.4 -> 17.9, calls 7.3 -> 9.4); per-tool failure distribution preserved (r 0.97) — [Flat Score, Amplified Failures, arXiv 2607.27275 html](https://arxiv.org/html/2607.27275v1) (read to discussion; appendices not read).
- Free generation divergence: 9.3 % of positions diverge within 64 greedy tokens at 4 bits, 38.6 % at 3 bits; margin predicts divergence AUC 0.918 (4-bit), 0.816 (3-bit) — [arXiv 2608.06564](https://arxiv.org/html/2608.06564v2).
- NariQ: agent KL 0.0117 at 2.5 bpw with DeepSWE and Terminal Bench equal to BF16 within s.e.; 2.0 bpw -7.3 / -10.2 points; authors say PPL and short benchmarks "say little about agents" but give no correlation — [arXiv 2611.26157](https://arxiv.org/html/2611.26157v1).
- Reasoning failures concentrate on hesitation tokens; KL ~ reference entropy (ρ 0.92); quantization amplifies existing overthinking (BF16 overthinking errors 19 -> 139 at 3-bit AWQ) — [arXiv 2606.00206](https://arxiv.org/pdf/2606.00206).
- Silent zone: mean, p99 and top-1 all uninformative among near-baseline quants on tasks including BFCL v3 (tool calling) — [arXiv 2606.19558](https://arxiv.org/html/2606.19558).
- MT-Bench turn 2 degrades more than turn 1 — first pass, arXiv 2407.09141.
- Heavy tails: top 5 % of sequences carry up to 24 % of KL; tail index 1.7-2.4 — first pass, arXiv 2611.12634.

### Inferences
- A sensible agentic gate for an engine shortcut, in order: (1) mean KL increment small vs pack KL; (2) no shift in top-1 at *low-margin* positions (reference top-2 gap < some threshold) — compute "flip rate at thin margins"; (3) stop/EOS and tool-call-token probability unchanged in sign (one-sided drift there is the termination/act-or-not failure); (4) greedy divergence position distribution (tokens until first divergence) vs a harmless-change control; (5) a multi-turn agentic run reporting per-call failure and success vs error budget, with ≥ 2 repeats to measure run-to-run noise.
- Mean KL is the right *budget* currency (additive, low variance); tail and thin-margin flips are the right *veto*.

### Gaps
- No study found that correlates divergence@N or thin-margin flip rate with multi-turn agent success across many quants or engines.
- No agentic study on a hybrid linear-attention MoE at ~1.5-2 bpw (Flash-Next class).

---

## 5. Sample sizes, heavy tails, paired designs, trimmed means

### Takeaway
Per-token KL is extremely skewed (repo: mean 0.0110 vs median 0.0003), with tail index possibly below 2, so the plain standard error understates uncertainty and the mean is dominated by a few positions. Use paired designs on the same tokens, cluster (bootstrap) by prompt, and report a trimmed mean or median-of-means beside the mean. Absolute KL differences of ~0.001 need on the order of 10^5 tokens unpaired; paired differences need far fewer when the two arms' per-token KLs are correlated.

### Cited Findings
- llama.cpp's KLD uncertainty assumes per-token KL is Gaussian; same-top uncertainty uses the binomial normal approximation — [perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md).
- Tail index 1.7-2.4, top 5 % of sequences up to 24 % of KL; use trimmed means; reduction-order floor 0.17-0.22 nats per sequence; fp32 vs bf16 references disagree on 12 % of routing decisions — first pass, arXiv 2611.12634.
- Fireworks: KL "robust to prompt choice assuming sufficient token volume" (no count given) — [Fireworks](https://fireworks.ai/research/llm-quantization-quality-kl-divergence.md). smcleod uses 65,536 scored tokens (32 x 2,048, second half of each chunk scored); a 50-prompt short mode was "noisy, with swings on unlucky positions"; paired bootstrap planned, not done — [smcleod.net](https://smcleod.net/2026/04/measuring-model-quantisation-quality-with-kl-divergence/).
- Agentic noise: ~1.5 points run-to-run under greedy decoding in vLLM; 456 episodes per cell; TOST equivalence ±7.5 points — [arXiv 2607.27275](https://arxiv.org/html/2607.27275v1). Seeds at T=0.7 vary hugely (8, 49, 48 of 67) — first pass, arXiv 2609.32042. Benchmark differences < ~1 % not readable — [Fireworks](https://fireworks.ai/research/llm-quantization-quality-kl-divergence.md).
- Silent-zone study bootstrapped over models, not items; per-item noise not reported — [arXiv 2606.19558](https://arxiv.org/html/2606.19558).
- Repo: Coder 0.0110 ± 0.0019 over ~10-11K tokens (264 prompts); median 0.0003 — repo `docs/RESULTS.md` (local, read only).
- The GitHub tool "llm-quantization-quality-eval" (confidence intervals and a noise floor) was found but could not be read (fetch rate limit): [ErikWestring/llm-quantization-quality-eval](https://github.com/ErikWestring/llm-quantization-quality-eval).

### Inferences
- Back-of-envelope from the repo's figure, *assuming ± is one standard error over i.i.d. tokens*: per-token s.d. ≈ 0.0019·√10,500 ≈ 0.19 nats. To resolve an unpaired difference of 0.001 at ~2 s.e.: n per arm ≈ 2·(2·0.19/0.001)² ≈ 2.9·10^5 tokens; for 0.003: ~3.2·10^4. If ± is a 95 % interval, divide n by ~4. If the tail index is < 2 these are optimistic.
- Paired design: score both engine arms on identical tokens against the same reference; analyse the per-token difference d_t = KL_A,t - KL_B,t; its variance is var_A + var_B - 2cov, typically much smaller because hard positions are hard for both. Bootstrap by prompt (cluster), not by token, since tokens within a document are dependent.
- Report: mean ± clustered-bootstrap CI, 10 %-trimmed mean, median, p99, p99.9, top-1, and thin-margin flip rate; plus a harmless-change control (e.g. reduction-order change, or the repo's "movement vs a harmless change = 1.0" ledger) to calibrate what "no change" looks like on the same tokens. The repo's ledger approach (ratios to a harmless change) is the right normalisation for engine error.
- For bias detection, the *signed* mean of per-token Δlog p(correct) has much lower variance than KL and detects one-sided error with fewer tokens.

### Gaps
- No published power analysis for KL differences in LLM quantization was found.
- Whether per-token KL's tail index is < 2 on these packs is untested here; measurable from existing per-token reports (Hill plot of the top 1-5 %).

---

## 6. Newer 2026 work beyond the list

### Takeaway
2026 work converges on: fidelity metrics filter but don't rank (2606.19558), damage lives at thin margins and shows as one-sided behaviour shifts (2608.06564, 2607.27275), agentic cliffs near 2-2.5 bpw on dense/hybrid 27B models (2611.26157, 2609.32042), saturation mainly with activation quantization (2607.12266 v2), and cheap random-probe sensitivity estimates (2609.33923).

### Cited Findings
- Quantization Error Is Spectrally Flat (Kennedy & Kennedy, baa.ai): one Gaussian probe gives an unbiased estimate of ||ΔW||_F² for RTN error; effective dimensionality 0.93-0.96x of i.i.d. noise, unchanged 2-8 bits on the MoE; 4-bit isolated estimator relative MAE 6.2 % (Qwen3.5-35B-A3B) / 5.5 % (9B dense) with 1 probe, 1.4 % / 1.3 % with 20; **isolated vs propagated rankings on the MoE Spearman -0.01** (isolated error says nothing about end-to-end effect); propagated vs GPTQ objective 0.81-0.83; Qwen3.5-35B-A3B 33.6 GB build PPL 6.504 / MMLU 0.731 vs BF16 6.494 / 0.721; no KL reported; claim limited to RTN error of linear layers, not general Gaussian-noise-predicts-damage — [alphaXiv 2609.33923v2](https://alphaxiv.org/abs/2609.33923v2) (abstract + overview only).
- SaturQ (2607.12266 v2): KL to BF16 11-23 % lower than ModelOpt AutoQuantize at 4.2-6.0 effective bits on Qwen3-30B-A3B using 3 measured configs; prediction median error 6.9-11.4 % — [abs](https://arxiv.org/abs/2607.12266).
- Flat Score, Amplified Failures (2607.27275), NariQ (2611.26157), Which Decisions Low-Bit Quantization Breaks (2608.06564), Quantized reasoning models think longer (2606.00206): above.
- Also surfaced but not read: "How Fast Do Agents Rot?" long-horizon degradation ([arXiv 2609.01660](https://arxiv.org/pdf/2609.01660)), "Beyond the Leaderboard" tool-use synthesis ([arXiv 2607.05775](https://arxiv.org/pdf/2607.05775v1)), "ICE: Quantization by Error-Propagation Class in Sparse MoE" ([HF](https://huggingface.co/gbuzhf/ICE-quantization)).

### Inferences
- For error-injection validation of a theoretical error model: the spectrally-flat result supports using random probes to estimate a kernel's *local* error energy cheaply, but the MoE ρ ≈ -0.01 between isolated and propagated rankings warns that local error energy does not predict end-to-end KL in MoE; inject at the kernel and measure end-to-end KL, don't extrapolate from local RMS.

### Gaps
- 2609.33923 read via overview only; 2609.01660 and 2607.05775 not read.

---

## Summary rules for the skill (each with the traits it depends on)

1. **Currency:** budget calculation error in mean KL vs a fixed reference on fixed tokens (masked to model-written tokens), paired with the current build; veto on thin-margin flips, stop/tool-token drift and tail KL. Depends on: none (general); mask matters for chat/agent models.
2. **Size of budget:** set relative to the pack's own KL vs BF16 (e.g. engine increment a few % of it) *and* to a harmless-change control; never use absolute published lines (0.007, 0.01) for low-bit packs. Depends on: pack bit width (QiD law: relative sensitivity ~4r/P), MoE vs dense (experts ~1 bit more tolerant).
3. **Additivity:** small, independent, mean-zero errors from separate classes add in KL; check by measuring classes alone and together (repo ledger). Expect super-additivity from coherent/biased errors and from activation quantization; expect the quadratic rule to under-predict in MoE (α^0.63, routing flips). Depends on: MoE routing, bias of the error.
4. **Cliff:** below ~2.5-3 effective bpw (dense/hybrid 27B evidence) margins collapse and agentic scores drop; any extra error on a pack in or near that zone needs an agentic gate, not just KL. Depends on: bit width, model size, training tokens.
5. **Cheap classes:** int8 KV (per-token / per-head scaled), int8 per-token activations, 8-bit weights each sit near the noise floor on dense 7-30B; 4-bit keys and 4-bit activations are not cheap. Hybrid linear-attention KV/state formats untested in what was read. Depends on: attention type, outliers.
6. **Bias test:** measure the signed mean of each shortcut's error; charge biased errors at the coherent worst case.
7. **Statistics:** paired tokens, prompt-clustered bootstrap, trimmed mean + median + p99, ≥ ~10^5 tokens to see 0.001 differences unpaired; agentic runs need repeats to see a ~1.5-point noise floor.
