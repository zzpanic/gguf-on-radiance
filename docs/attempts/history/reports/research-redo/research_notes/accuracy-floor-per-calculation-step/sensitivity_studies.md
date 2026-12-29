# Per-layer and per-operation sensitivity of LLMs to numerical error

Scope: which calculation steps of a dense transformer, an MoE and a hybrid linear-attention model are most and least sensitive to rounding,
and how sensitivity is measured. Researched 26 December 2026. Not repeated here (already in `reports/MoE error budget and speed.md`): MoQE,
2612.13752 routing flips, 2611.12634 dose response, 2611.12127 bf16 recurrent state, 2606.19558, 2607.12266, KVQuant, KVTuner, QuaRot,
SpinQuant, SageAttention2 (2411.10958), 2611.38968 joint KV and state (noise vs real rounding), 2610.15139, DeepSeek-V3's MTP sections.

How each source was read:
- **full text (fetched)**: the paper's HTML or PDF was fetched in full and read through a summarising fetch tool. Long pages were cut at
  100,000 characters, so appendices may be missing. Tables were taken from that reading, not from the PDF itself.
- **page**: a blog post, forum post or GitHub page, read whole.
- **abstract**: the abstract or summary only.

Labels in the findings: [measured] is the source's own result, [authors' reading] is the source's interpretation, and the Inferences
sections hold my own reasoning.

---

## 1. Dense transformer steps: which are sensitive?

### Takeaway
A few places matter far more than the rest. The most sensitive are a handful of huge activations made by `down_proj` in the first few
layers, which act as attention sinks, together with the first and last blocks and the output layer (lm_head). Middle-layer MLPs and q/k
are the most forgiving. Among attention projections, v and o can matter more than q and k. Normalisation and softmax are well conditioned
in theory, except at the attention sink and near ties.

### Cited Findings
**Massive activations and super weights (the single most sensitive thing found)**
- [measured] Llama2-7B's largest hidden-state activation is 2,622 against a median of 0.2, about 10,000x. There are at most 4 such values
  among about 40,000 per hidden state. Mixtral-8x7B's top value is 7,100 against a median of 0.3. They appear at layer 2 (Llama2-7B) or
  layer 4 (13B), stay nearly constant through the middle layers and fade in the last few. They sit on the start token and the first "." or
  newline, in fixed dimensions (1415 and 2533 in Llama2-7B; 2070 in Mixtral and Mistral) — [Sun et al., Massive Activations, arXiv 2402.17762](https://arxiv.org/html/2402.17762v2) (full text, first 100k characters)
- [measured] Setting these few values to **zero** sends Llama2-7B's WikiText PPL from 5.47 to infinity, and 13B's from 4.88 to 5,729.
  Zero-shot accuracy falls from 68.95 % to 36.75 %. Setting them to their **mean** changes nothing (5.47 to 5.47; 68.94 %). Zeroing the
  same number of median activations has no effect — same source
- [authors' reading] They act as fixed bias terms. Attention concentrates on their tokens from layer 3 on, so the sink's value update is
  nearly the same for every token, an implicit bias in attention. In GPT-2, explicit learned attention biases removed them with no loss —
  same source
- [measured] Super weights are single weights in `mlp.down_proj` of an early layer: Llama-7B layer 2 [3968, 7003]; Llama-2-7B layer 1;
  Mistral-7B layer 1 [2070, 7310]; at most 3 per model in most models (Phi-3 has 6). Pruning the **one** super weight of Llama-7B takes
  Wiki-2 PPL from 5.67 to 1,211 and zero-shot accuracy from 70.11 % to 35.14 %. Pruning the next 7,000 largest weights instead only takes
  PPL to 6.08. Restoring the super activation alone recovers about 42 % of the loss — [Yu et al., The Super Weight, arXiv 2411.07191](https://arxiv.org/html/2411.07191) (full text)
- [measured] Without the super weight, stopword probabilities rise 2-5x ("," about 10x) and other tokens fall 2-3x. This is a one-sided
  error in the output distribution — same source
- [measured] For 4-bit RTN weights, keeping the super weight intact helps more as blocks get larger. Llama-7B at 64x64 blocks: 66.19 % to
  67.54 %; at 8x8 blocks: 69.59 % to 69.88 %. AWQ already scales Llama-7B's super weight by 12x, and SqueezeLLM's top 0.05 % FP16 outliers
  include it — same source
- [measured] The extreme outliers appear first in the `down_proj` input and output of early (and late) layers, then ride the residual
  stream as "stable outliers" through the middle layers. Emergence layers and channels: Llama2-7B layer 1 (channels 2533, 1415); Mistral-7B
  layer 1 (2070, 3398); Llama3-8B layer 1 (788, 1384, 4062) — [KVSink, arXiv 2508.04257](https://arxiv.org/html/2508.04257v1) (full text)
- [abstract] LLM.int8(): systematic outlier feature dimensions emerge; running only those dimensions in 16-bit and over 99.9 % of values
  in 8-bit gave no measured loss up to 175B — [Dettmers et al., arXiv 2208.07339](https://arxiv.org/abs/2208.07339) (abstract only; the
  well-known 6.7B emergence figure is not in the abstract and was not verified here)

**Which projections and which layers**
- [measured] A Kronecker-Fisher study of four small models (OPT-350M, Qwen2-0.5B, OLMo2-1B, Qwen2.5-7B) ranked the damage when one layer
  type at a time is quantized to 4 bits (PPL rise per parameter). The ranking is not stable across models: V was the worst in all but
  OLMo2-1B. OPT-350M: FC1 worst, O least (1.12), V 1.21. Qwen2-0.5B: V worst (11.71), gate least (3.94). OLMo2-1B: up worst (16.20), then
  down (14.02), V least (5.34). Qwen2.5-7B: gate worst by far (34.12), Q least (2.72). The first and last three blocks were excluded —
  [Scalable Kronecker-Fisher, arXiv 2609.02451](https://arxiv.org/pdf/2609.02451) (full text)
- [measured] Per-layer KL scans on Qwen3-0.6B (each layer quantized alone, KL of logits on WikiText-2): lm_head about 8x the median
  layer, last-block layers up to 6.8x, early layers with downstream amplification up to 10.4x, q/k projections 1.0x. Middle MLP layers
  were consistently robust. For the KV cache, layer 0 was about 56x more sensitive than the average layer, with the rest about equal.
  Uniform 4-bit KV took PPL from 21.2 to 507.5; keeping 7 of 28 layers at 8 bits fixed it — [mlx-optiq, Not All Layers Are Equal](https://mlx-optiq.com/blog/not-all-layers-are-equal) (page; a vendor blog, one small model)
- [measured] Gemma-3-1B under W8A8: outer layers (0-4, 21-25) had higher SQNR. Middle layers (10-15) had more gate_proj outliers, with
  activation SQNR down to 4-7 dB at layers 10-13. lm_head at W8A8 kept 98.9 % top-1 agreement at +0.85 % PPL — [arXiv 2608.28003](https://arxiv.org/html/2608.28003v1) (full text; one model, a 181-token test, and the paper's own sensitivity direction is inconsistent)
- [measured, MoE] In Mixtral and DeepSeek-MoE, giving more bits to the **first** 8 blocks beat giving them to the **last** 8: Mixtral
  58.16 % vs 47.36 %; DeepSeek 60.36 % vs 59.38 % — [QuantMoE-Bench, arXiv 2406.08155](https://arxiv.org/html/2406.08155v2) (full text)

**Activations vs weights: down_proj inputs are the hard activation**
- [measured] For RTN on Qwen1.5-MoE, uniform W4A4 gave PPL 36.4 and W5A5 gave 8.0 (baseline 6.79). On another model W4A4 gave PPL 68,079
  while W5A5 gave 41.4. [authors' reading] They blame massive outliers in the `down_proj` inputs — [MxMoE, arXiv 2505.05799](https://arxiv.org/html/2505.05799v1) (full text)
- [measured] On a hybrid 27B (Qwen3.8-27B; numbers in section 3), the inputs with the highest max/RMS ratio were MLP `down` (368) and the
  GDN `out_proj` (298), against 48-81 for the other inputs. With 16-element FP4 block scales, activation error was nonetheless 7.5-9.2 %
  for every role, and weight error (10.5-11.9 %) was larger than activation error everywhere — [arXiv 2609.04098](https://arxiv.org/html/2609.04098v1) (full text)

**Attention: softmax, QK^T and PV**
- [measured] Keys have channel outliers. Per-token INT8 quantization of Q and K gave a cosine similarity of only 62.2 % to the exact
  attention output; subtracting the mean key first (which leaves the softmax unchanged) raised it to 99.47 %, at under 0.2 % extra time.
  Moving P and V from FP8 E4M3 to INT8 raised relative L1 error from 0.035 to 0.104, while moving Q and K from INT8 to E4M3 raised it to
  0.061. So P·V is the matmul that needs the float format. An FP16 accumulator for P·V gave the same error as FP32 (cos 99.98 %, rel L1
  0.0156). End to end, Llama2 WikiText PPL went from 5.823 to 5.824 — [SageAttention, arXiv 2410.02367](https://arxiv.org/html/2410.02367v9) (full text)
- [measured] Excluding attention-sink tokens from KV quantization cut static per-token quantization error by up to 81 % for keys and 68 %
  for values (Llama2-7B). Keys were far more sensitive than values: static per-token 4-bit error 86.7 for keys against 9.75 for values.
  Keeping about 5 sink tokens' KV exact took 2-bit KVQuant on Llama2-13B from PPL 16.26 to 5.10 (FP16 4.57). Keeping the first N tokens
  instead misses sinks at other positions: Llama2-70B 4-bit static PFN PPL 59.5, while KVSink stayed within 2.5 PPL of FP16 — [KVSink, arXiv 2508.04257](https://arxiv.org/html/2508.04257v1) (full text)
- [analytical] Softmax is forward-stable. Subtracting the maximum at most quadruples its sensitivity, and only for flat distributions.
  RMSNorm's error depends only on its summation, about (7/2)u + (1/2)γ(d), while LayerNorm adds a term up to about (√d+1)/2 times that when
  a massive outlier sits on a small background. Summing many tiny exponentials can lose them ("absorption"), which matters at the
  attention sink — [Numerical stability analysis of LLMs, arXiv 2503.10251](https://arxiv.org/pdf/2503.10251) (full text, first 100k characters)
- [measured] GPT-2 XL in FP32 against an FP64 reference: rounding error grew slowly with depth, at a fitted rate of about 0.027 per
  layer (exponential). Unit roundoff is about 4e-3 for bf16 and 6e-8 for fp32 — same source
- [measured, with caveats] A layer-wise risk score, κ_softmax·(1+κ_score)·κ(V) scaled by machine epsilon, correlated positively with
  mismatch against FP32 in 18 of 18 GPT-2 runs, with a mean layer-ranking Spearman of only 0.362. The softmax Jacobian peaks near two-way
  ties — [arXiv 2510.21770, via its Pith page](https://pith.science/paper/2510.21770) (page; a machine-written review, which notes that the high headline correlation may come mostly from comparing bf16 runs with fp16 runs)

**What a model maker kept in high precision**
- [measured, training] DeepSeek-V3's FP8 training kept "the embedding module, the output head, MoE gating modules, normalization
  operators, and attention operators" in BF16 or FP32. Its relative loss error was under 0.25 % against BF16. Tensor-core FP8
  accumulation keeps only about 14 bits, which gave a maximum relative error of nearly 2 % at K = 4096. They fixed this by moving partial
  sums to FP32 every 128 elements. The MoE combine stayed in BF16, and the inputs to the linear layers after attention used a custom E5M6
  format — [DeepSeek-V3, arXiv 2412.19437](https://arxiv.org/pdf/2412.19437) (full text, first 100k characters; the report already cites this paper's MTP sections only)
- [measured, training] Nemotron-H's FP8 training kept the first 4 and last 4 layers (or GEMMs; the paper says both) in BF16. FP8 loss was
  within 0.1 % and downstream scores were equal or better. [authors' reading] Log-likelihood was not a reliable predictor of downstream
  scores — [Nemotron-H, arXiv 2504.03624](https://arxiv.org/html/2504.03624v4) (full text)

### Inferences
- The rule "the output layer forgives nothing" fits the data (lm_head about 8x the median layer). The first one or two layers' `down_proj`
  is a second candidate that the user's injection tests may not have separated out. One wrong digit there, in the super-weight or
  massive-activation path, is catastrophic. Mean-preserving errors there are harmless, though, which suggests that a **biased** error there
  is what costs (compare the one-sided stopword shift).
- "v and o more than q and k" holds only loosely. The rankings flip between models, so a per-model scan is needed rather than a rule.
- For the attention kernel, the evidence points to fp16 accumulation of P·V being free, Q·K being robust once keys are centred, and the
  sink token's KV being the place where KV rounding hurts most. That may explain part of why 8-bit KV cost more than its rounding size
  (see section 6).

### Gaps
- No published per-operation study measured rsqrt precision in RMSNorm, RoPE's sin/cos precision, or residual-add precision at inference
  in bf16 on a real LLM. Only analytical bounds (2503.10251) were found.
- LLM.int8() and SmoothQuant were not read in full here. Their standard numbers (outliers from 6.7B on, and SmoothQuant's migration
  strength) are not quoted for that reason.
- ShortGPT-type layer-redundancy studies were not fetched.

---

## 2. MoE-specific: routers, shared experts, gate/up vs down, frequency

### Takeaway
The router is the one step in an MoE where tiny rounding changes the *calculation path*. Rounding router logits or scores to bf16 alone
changes 0.6-4 % of token-layer expert picks, and 8-bit router weights change about 10 %. Shared experts and attention earn more bits than
routed experts. Down projections are more sensitive than gate and up. How often an expert is used does **not** predict how sensitive it is.

### Cited Findings
- [measured] RouterLab, a router numerics test kit, on real text. Rounding the router output to BF16 changed experts for 0.71 % of
  token-layer routings on OLMoE-1B-7B and 2.43 % on LFM2-8B-A1B. FP8 router weights changed 9.6 % and 11.0 %. Running the whole model in
  BF16 against FP32 changed up to 6.8 % and 27.8 % in the worst layer. Batch 4 against batch 1 changed 5.2 % and 15.6 %. In OLMoE layer 7,
  BF16 logits caused exact top-k ties for about 1.2 % of tokens, FP16 for about 0.1 %. The 1st-percentile margin between the k-th and
  (k+1)-th logit was 3.1e-4 and the median 0.028 — [RouterLab](https://github.com/upalchowdhury/routerlab) (page; a single author's GitHub project, measured on two models)
- [measured] On DeepSeek-V3's real checkpoint, casting the expert correction bias to BF16 merged 62 % of expert pairs to equal values,
  leaving a median of 3 distinct bias values per layer — same source
- [measured] vLLM, Bailing MoE (Ling-mini-2.0, 256 experts, top-8): the router GEMM ran in fp32, but its logits were cast to bf16 before
  the sigmoid, the bias and grouped top-k. That changed experts for 4.14 %, 2.04 % and 2.72 % of tokens in MoE layers 1-3 (maximum logit
  error 0.016-0.031). Most affected tokens had one of their 8 experts swapped. No accuracy or KL figure was given — [vLLM PR 63836](https://github.com/vllm-project/vllm/pull/63836) (page)
- [measured, synthetic] A BF16 sigmoid router turned 8 distinct logits into 8 scores of exactly 1.0, so tie-breaking picked the experts.
  The pick differed between CPU and CUDA. In a 3-layer test model, FP32 routing changed the expert set for 19 of 48 tokens, yet the loss
  moved only 4.8e-7 — [transformers issue 50599](https://github.com/huggingface/transformers/issues/50599) (page)
- [authors' reading] "Routing layers exhibit extreme sensitivity to quantization perturbations." [measured] Aligning the quantized
  router's logit distribution with the original's (KL restricted to the top-k experts was best) gained 0.9-1.3 points of average accuracy
  on OLMoE-7B W3A4, and more when the router itself was quantized harder (router W3A4 +1.30, W8A8 +0.90). There is no direct flip-rate
  measurement — [EAQuant, arXiv 2506.13329](https://arxiv.org/html/2506.13329v3) (full text)
- [measured] At equal average bits, giving attention 4 or 8 bits gained over 5 % in Mixtral and DeepSeek-MoE ("attention layers are more
  bit-efficient"). Giving shared experts more bits beat giving them to random routed experts (numbers only in a figure).
  Frequency-based picking beat random picking only slightly on DeepSeek-MoE (64.66 % vs 63.83 %), and less on Mixtral, whose routing is
  balanced. The best mix, on DeepSeek-MoE, was 65.35 % at 3.06 bits against 64.30 % for GPTQ 3-bit — [QuantMoE-Bench, arXiv 2406.08155](https://arxiv.org/html/2406.08155v2) (full text)
- [measured] Within one expert of DeepSeek-V2-Lite, down_proj needed more precision than gate_proj. In Qwen1.5-MoE layer 5 at W5A5, gate
  and up were almost all given 4-bit while down was given 8-bit in 35 of 61 experts. Allocating per linear block beat allocating per
  expert (DeepSeek-V2-Lite PPL 6.11 vs 6.32). Experts in one block differed in use by over 10x — [MxMoE, arXiv 2505.05799](https://arxiv.org/html/2505.05799v1) (full text)
- [measured] By a Hessian-trace measure (Hutchinson), expert sensitivity fell with depth, so the first layers got more bits. Activation
  frequency was "not a reliable indicator of expert importance in well-balanced models". Mixed 2/3/4-bit stayed near uniform 4-bit while
  10-27 % smaller (DeepSeek-VL2, MolmoE) — [MoPEQ, arXiv 2509.02512](https://arxiv.org/html/2509.02512v1) (full text)
- [measured] Qwen-3.6-35B-A3B (256 experts plus MTP head; ik_llama.cpp; KL against Q8_0 on 331K code tokens). Re-allocating expert bits by
  routing statistics never beat uniform. At about 4 bpw the uniform baseline had KL 0.01473 ± 0.00043 and the best candidate 0.01528. At
  about 2.7 bpw uniform had 0.0343 ± 0.0006 and every candidate 0.0381-0.0383, the same as **random** layer choices (0.0377-0.0378). The
  baseline KL distribution had median 0.0016, p95 0.119, maximum 26.4 and mean 0.034 (about 20x the median), so the mean is carried by
  the tail — [arXiv 2610.20826](https://arxiv.org/html/2610.20826v1) (full text)
- [abstract] QMoE compressed the 1.6T SwitchTransformer's experts to under 1 bit per parameter (0.8 bpp) with "minor" accuracy loss —
  [arXiv 2310.16795](https://arxiv.org/abs/2310.16795) (abstract only)

### Inferences
- For the user's model (top-10 of 256 plus a shared expert): routed experts are the most forgiving weights in the literature as well as
  in his own tests (QMoE, and the bits-to-attention results). The shared expert should be treated like a dense layer, not like a routed
  expert. Within experts, the down projection is the less forgiving of the three.
- The router's logit, sigmoid or softmax, bias add and top-k must be computed in fp32. bf16 at any point there flips 1-4 % of picks per
  layer by itself. Whether a flip hurts depends on the margin, and most flips swap the 10th and 11th expert, whose weights are small. That
  is consistent with the large flip rates and tiny loss changes reported above, but no source measured KL against flip rate directly.
- The 20x mean-to-median ratio of KL in 2610.20826 supports the user's "count texts, not steps" rule: a calculation shortcut that
  only touches the tail tokens will move the mean much more than the median.

### Gaps
- MoEQuant and MC-MoE were not read. No paper found gives expert-selection flip rate against KL or task loss on a top-10-of-256 model.
- No study found measured the precision of the routing **weights** (the normalised top-k probabilities used to blend expert outputs)
  apart from selection.

---

## 3. Hybrid linear attention and state-space models

### Takeaway
In Gated DeltaNet (GDN), the most directly relevant study (a Qwen3.8-27B hybrid with 48 GDN and 16 attention layers) found the plain
projections (`qkv`, `z`, `out_proj`) carry most of the error. The decay and write gates' *projections* are well protected by
softplus/exp/sigmoid. Error in the decay value α *after* the exponential, however, is the single most dangerous thing in the block:
0.1 % noise on α gave 22 % state error. The state's error reaches a plateau rather than growing. In Mamba, the SSM input x and output y,
the in_proj outliers and the out_proj input are the sensitive parts.

### Cited Findings
**Gated DeltaNet (Qwen3.8-27B, NVFP4 W4A4)**
- [measured] Setup: all 496 linear layers in W4A4. Embeddings, lm_head, the GDN conv1d, all norms, A_log and dt_bias stayed in BF16.
  Results: PPL@4K 6.95 to 7.67, PPL@32K 10.35 to 10.84, 5-task average 85.62 to 85.10 (−0.52). No task moved beyond its confidence
  interval, and RULER stayed at 100 at 32K and 64K. Community recipes that kept GDN in FP8 with the a/b gates in BF16 had lower PPL
  (7.16 and 7.35) but not better task scores — [Why Gated DeltaNet Survives 4-Bit Quantization, arXiv 2609.04098](https://arxiv.org/html/2609.04098v1) (full text)
- [measured] Each GDN projection quantized alone (median relative error of the block output y):
  - decay gate `a`: 2.1 %, from a GEMM error of 11.0 %
  - write gate `b`: 2.6 % (GEMM 8.5 %)
  - both gates: 3.6 %
  - `qkv`: 10.4 %
  - output gate `z`: 9.9 %
  - `out_proj`: 12.7 %
  - the whole block: 19.2 % (17.3 % in a second setup)
  State error: `qkv` 12.1 %, `a` 3.6 %, `b` 3.2 %, and 0 for `z` and `out_proj`, which act after the state — same source
- [measured] Synthetic noise on the gate *values*, from an FP32 lockstep run over 32K tokens:
  - 0.1 % noise on α: state error 2.3 % at step 256, 12.7 % at step 4,096, 19.7 % at step 32,768, plateau 22.2 %, maximum 40.9 %
  - 1 % noise on α: plateau 46 %, block output error 25.6 %
  - 1 % noise on β: state error only 0.39 %
  - a 1 % impulse at step 1,024 had decayed to 0.01 % by the end
  The full block's state error held flat at about 12.3-13 % from 256 to 32K tokens, so it does not accumulate. [authors' reading] The
  softplus and exp compress noise in the `a` projection before it reaches α, and the delta-rule overwrite erases state error key by key,
  faster than decay alone would. They warn that recurrent mixers whose decay is parameterised linearly may not share this protection —
  same source
- [measured] Mean α was 0.862 and mean β 0.447, with decay horizons of 1,895-61,659 tokens. Weight-rounding cost per token shrank with
  position (+0.081 nats in the first half, −0.053 at 30-32K), while FP8 KV cost grew with position (+0.008 to +0.019 nats in BF16) —
  same source
- [measured] Their FP32 kernel matched the reference to 7.7e-4 median relative output difference, and the served BF16 kernel to about
  3.8e-3 — same source
- [measured] Calibrating each module alone and then fusing GEMMs (qkv+z, b+a) left paired scales differing by 1.82x and 2.75x in all 48
  layers. The broken model scored AIME 80.8 against 86.7, yet its PPL@32K looked *better* than BF16 (6.86 against 10.35). Perplexity
  rewarded a bug — same source

**Mamba / Mamba2**
- [measured] Naive W8A8 collapses Mamba. Mamba-2.8B fell from 63.0 % to 45.9 % average accuracy and Wikitext2 PPL rose from 9.45 to 78.6.
  [authors' reading] The SSM input x is numerically small (mostly under 10) but the most sensitive tensor, because of the recurrence. The
  SSM output y has outliers of 100 or more. In transformers, quantizing the corresponding attention tensors costs little.
  [measured] Clipping x at a percentile and putting a Hadamard rotation on y restored 2.8B to 62.2 %. RMSNorm, residual adds and the scan
  output stayed in fp16 — [Quamba, arXiv 2410.13229](https://arxiv.org/html/2410.13229v2) (full text, first 100k characters)
- [measured] Quamba2 keeps x in 8 bits with 16 scales (sort and cluster), B and C in 8 bits with per-group scales, and a Hadamard
  rotation on the out_proj input (W4A8 fails without it). It caches the SSM state in 8 bits. Mamba2-8B average: W8A8 −0.9, W4A8 −1.4,
  W4A16 −0.6 points. MMLU lost far more: W4A8 47.0 to 41.2. 4-bit lm_head and embeddings cost about 0.2 points on LAMBADA —
  [Quamba2, arXiv 2503.22879](https://arxiv.org/html/2503.22879v4) (full text)
- [measured] Outlier channels: in_proj under 1 % of channels, in a consistent pattern; x_proj and out_proj under 1 % but irregular;
  dt_proj almost none. Zeroing them on Mamba-130m (52.64 % average): in_proj outliers only, 39.37 %; x_proj, 46.71 %; out_proj, 50.83 %;
  dt_proj, 51.91 %. Ā, Δ̄, B̄ and y were not quantized — [Mamba-PTQ, arXiv 2407.12397](https://ar5iv.labs.arxiv.org/html/2407.12397) (full text, first 100k characters)
- [measured] Outliers sit in the gate projection weights, the out_proj input activations and the parallel-scan output. Rotation that
  equalises channel variance kept W8A8 within 0.1-1.0 points on Mamba LLMs, against QuaRot's 1.7-3.2. W4A8 cost 3.7-9.0 points —
  [MambaQuant, arXiv 2501.13484](https://arxiv.org/html/2501.13484v3) (full text, first 100k characters)

### Inferences
- For the user's 36 GDN layers: the low-cost places are the `a` and `b` gate projections, which feed squashing functions. The costly
  place is any rounding *after* α = exp(g) is formed: α near 1 with decay horizons in the thousands means a relative error ε on α acts
  like an error of ε/(1−α) on the horizon. The chunked prefill's cumulative decay products and the bf16-stored inverse are therefore the
  steps to protect. This supports keeping gates and cumulative log-decay in fp32. The 0.1 % α-noise result (22 % state error) is a strong
  warning against bf16 α. bf16's unit roundoff is about 0.4 %, larger than that noise level, though the paper's noise was random per step
  while bf16 rounding of a slowly varying α is partly systematic.
- `z` and `out_proj` errors do not enter the state. They behave like dense-layer errors in a transformer and do not compound through time.
- The PPL-rewards-a-bug case argues for KL and task scores rather than PPL when judging a calculation shortcut on a hybrid.

### Gaps
- No study was found of the precision of the chunked (WY / UT-transform) solve in Gated DeltaNet prefill, of conv1d precision, or of
  L2-norm precision on q and k.
- No hybrid MoE (Jamba, Qwen3-Next) per-component sensitivity study was found. Nemotron-H gives only its FP8 *training* rule (first and
  last 4 layers in BF16).

---

## 4. Hyper-connections / multi-stream residuals

### Takeaway
No published measurement of hyper-connection numerical precision at inference was found. The only hard figures concern the
unconstrained mixing's gain. DeepSeek's mHC confines the mixing to doubly stochastic matrices, using 20 Sinkhorn iterations in DeepSeek-V4.

### Cited Findings
- [measured] Unconstrained hyper-connections in a 27B model: the composite mapping's gain (maximum absolute row or column sum) reached
  peaks of about 3,000, and training had a loss surge near step 12K. mHC projects the residual mixing onto doubly stochastic matrices
  (spectral norm ≤ 1) with Sinkhorn-Knopp, at n = 4 streams, for 6.7 % extra training time. It uses "mixed precision kernels" in TileLang,
  but the text read does not say which parts run in fp32 — [mHC, arXiv 2512.24880](https://arxiv.org/html/2512.24880v2) (full text
  fetched in two parts; the infrastructure section's precision details were not found in either)
- [measured] DeepSeek-V4: Sinkhorn t_max = 20, after an exponential for positivity. KV cache in FP8 except the RoPE dimensions in BF16.
  Routed experts in FP4 (QAT), and the lightning indexer's QK path in FP4. No accuracy effect of these choices is reported —
  [DeepSeek-V4, arXiv 2606.19348](https://arxiv.org/pdf/2606.19348) (full text, first 100k characters)

### Inferences
- With an unconstrained mixing gain of up to about 3,000, a relative error in the mixing coefficients is multiplied, not damped. For a
  doubly stochastic mixing (gain ≤ 1), bf16 coefficients should be safe in principle. Which form the user's model uses, and how far its
  20-iteration Sinkhorn result sits from doubly stochastic, decides this.
- The user's model keeps 4 streams, so the residual stream is four times wider. The massive activations of section 1 may sit in one
  stream, which makes the stream mixing a candidate for the same one-sided harm. This is untested.

### Gaps
- No source measured bf16 against fp32 for the stream mixing, or for the dynamic (input-dependent) coefficient computation, at inference.
  This is a real gap in the literature, and the user's own injection test would be new data.

---

## 5. MTP / draft heads

### Takeaway
With verification, draft-head precision cannot change greedy output. It affects only acceptance, and acceptance degrades slowly with
head weight bits (Q8 to Q2 cost about 6 points). The draft's own KV cache is more sensitive: q8 cut acceptance from 0.75 to 0.67.

### Cited Findings
- [measured] Gemma 4 12B with its MTP drafter, RTX 5060 8 GB: a Q8 to Q2 head dropped acceptance only from 55 % to 49 % (n_max = 2). A
  Q6_K head matched Q8's acceptance and was slightly faster (40.4 against 39.6 tok/s). [authors' reading] It is "verified-lossless by
  construction". No separate quality sweep across head types was made — [llama.cpp discussion 25357](https://github.com/ggml-org/llama.cpp/discussions/25357) (page; single user)
- [measured] Qwen3.6 27B with MTP (draft-n-max 3) at 256K context on one RTX 2080 Ti 22 GB:
  - f16 draft KV cache: 39.7 tok/s at acceptance 0.75
  - q8 draft cache: 36.5 tok/s at 0.67
  - q4 draft cache: 29.6 tok/s at 0.59
  The dequantisation scratch buffer also cost more VRAM than the storage saved. Repetitions were not recorded — [ai-muninn blog](https://ai-muninn.com/en/blog/mtp-quantized-draft-cache-backfires) (page)

### Inferences
- In greedy mode the draft head's precision is a speed matter only. Under sampled decoding with exact rejection sampling the output
  *distribution* is also preserved, so this holds there too, provided the verifier is exact. A bug in the acceptance rule is not covered.
  This fits the user's own lesson that the largest error found (9 %, in the drafter) cannot reach the text.
- The price of drafter error is acceptance. Each point of acceptance is worth more at greater draft depth.

### Gaps
- No paper measured acceptance against draft-head *calculation* precision (as distinct from its weights) for MTP heads.

---

## 6. Measurement methods, and activations vs weights vs KV

### Takeaway
Methods disagree, and only full-model KL, or task scores, on the target text can settle a ranking. Hessian and Fisher proxies only
partly predict which layers matter (R² 0.18-0.42 against the true Hessian on a toy model; a qualitative match on LLMs). Routing
statistics are no better than random. Output-SQNR proxies conflicted with quality in one study. PPL can even reward a bug. KV error grows
with position and costs more on an already-quantized model.

### Cited Findings
- [measured] A Kronecker-Fisher approximation explained 42.3 % (rank 16 with the exact diagonal) or 29.9 % (without the diagonal) of the
  true Hessian's variance on a toy model, and only 17.8 % or 3.2 % at rank 1. On LLMs, agreement with the measured per-layer PPL rise
  was only qualitative, with no correlation coefficient given — [arXiv 2609.02451](https://arxiv.org/pdf/2609.02451) (full text)
- [measured] Routing-statistics scores did no better than random layer choices (section 2) — [arXiv 2610.20826](https://arxiv.org/html/2610.20826v1)
- [measured] Per-layer KL of logits with one layer quantized at a time was used to set bits with a knapsack. On Qwen3-0.6B, mixed 4/8-bit
  gave PPL 17.4 and GSM8K 51 %, against 19.2 and 34 % for uniform 4-bit at 11 % more size. A layer's KV sensitivity changed with the
  weights' bit width (10 of 28 layers were re-assigned) — [mlx-optiq](https://mlx-optiq.com/blog/not-all-layers-are-equal) (page)
- [measured] A Fisher score of the form ½·E[(gᵀδw)²] was preferred over the XXᵀ (output-MSE) proxy because XXᵀ is biased toward deeper
  layers [authors' reading] — [SHMQ, EMNLP 2025 Industry](https://aclanthology.org/2025.emnlp-industry.175.pdf) (full text)
- [measured] A high-speed configuration at 9 dB activation SQNR was still rated "good", against a stated 40 dB threshold, so the output
  SQNR proxy did not match quality — [arXiv 2608.28003](https://arxiv.org/html/2608.28003v1) (full text)
- [measured] Perplexity was the only metric that ranked recipes. Task scores could not separate them, and a scale bug improved PPL@32K
  while cutting AIME by 6 points — [arXiv 2609.04098](https://arxiv.org/html/2609.04098v1)
- [measured] FP8 KV cost +0.13 PPL@32K on the BF16 model but +0.41 on the W4A4 model, about 3x. Static per-tensor KV scales recovered 83 %
  of the penalty (10.84 to 10.50) at no speed cost. KV cost per token grew with position, unlike weight cost — same source
- [measured] Weight error exceeded activation error in every role under block-scaled FP4 (10.5-11.9 % against 7.5-9.2 %) — same source
- [measured] Keys need far more care than values (section 1, KVSink) — [arXiv 2508.04257](https://arxiv.org/html/2508.04257v1)
- [measured] Expert-sensitivity rankings from Hessian traces differed from frequency rankings, and Hessian-based allocation beat
  frequency on 7 of 9 tasks for DeepSeek-VL2-Base — [MoPEQ, arXiv 2509.02512](https://arxiv.org/html/2509.02512v1)
- Noise against real rounding: already covered in the report ([arXiv 2611.38968](https://arxiv.org/pdf/2611.38968) found matched
  Gaussian noise near real rounding for KV, but far off for a recurrent state). New here: in GDN, 0.1 % random noise on α was much
  worse than the systematic error left by 4-bit quantization of the `a` projection (22 % against 3.6 % state error), because the
  nonlinearity shapes the real error — [arXiv 2609.04098](https://arxiv.org/html/2609.04098v1)

### Inferences
- The finding that 8-bit KV cost more than its rounding size predicted has a documented echo: FP8 KV cost about 3x more on an already
  quantized model than on BF16, and its cost grows with position. Static per-tensor scales recovered most of it. Rounding the KV of
  sink tokens is a second, independent candidate.
- An r = A·σ^β model with a fitted β is consistent with these sources. Where injected noise passes through a squashing nonlinearity
  (gates, router softmax), the effective σ at the output is much smaller than at the input. A model per place should therefore inject at
  the place's *output* (after the nonlinearity) only if real rounding happens there.
- For the user's budget: rank places by measured full-model KL with real rounding at that place, not by Fisher, Hessian, frequency or
  SQNR, and gate on task-level tests. All four proxies failed at least once above.

### Gaps
- No study compares the ability of KL, PPL, Fisher, Hessian trace and noise injection to predict end-task loss on one model at the
  calculation level (as opposed to weights).
- No published per-step study of an MoE plus GDN plus hyper-connection model as a whole was found.
