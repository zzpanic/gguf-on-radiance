# Per-tensor precision rules in quantization toolchains and recipe makers (read 26 December 2026)

Scope: the rules that the main toolchains and quant publishers write into code or recipes about which calculation steps must stay precise, as evidence of where the accuracy budget is tight. Nothing here repeats the existing report "MoE error budget and speed.md" (checked by grep: it cites Unsloth's Flash-Next KL ladder and bartowski's Llama 4 blog, but none of the ignore lists or promotion rules below). The Unsloth Flash-Next KL table is restated once below only because the toolchain section needs it next to the layer rules; the report already has its headline numbers.

Source marks: **[file]** = read the source file itself; **[page]** = read the web page (through a fetch tool, which sometimes summarises); **[summary]** = search snippet or tool summary only.

Version note: GitHub's API was not reachable from this session, so commit hashes could not be read. Every GitHub file was fetched from the `main`/`master` branch through raw.githubusercontent.com on 26 December 2026. Hugging Face could not be reached directly (blocked); HF pages were read through the fetch tool's stored copies (dates given per item).

---

## 1. llama.cpp `src/llama-quant.cpp` (mainline): what is never quantized, what is promoted, what needs an imatrix

### Takeaway
Mainline llama.cpp never quantizes the MoE router (`ffn_gate_inp`), norms, 1-D tensors or `ssm_conv1d`. In the 1-2-bit IQ file types it promotes the output layer to Q5_K, `attn_v` to Q4_K on any model with 4+ experts, and the first eighth of `ffn_down` tensors to Q2_K. Gated DeltaNet projections other than the conv get no special treatment, and neither do MTP heads, except on one architecture. The newer size-target mode (`--target-bpw`) encodes a priority list: dense `ffn_down` ×6, `output` ×3, tied embeddings ×2.5, `attn_v` ×1.25. Below 2.2 bpw it also caps expert `ffn_down_exps` so it can't get more bits than gate/up.

### Cited Findings
**Never quantized (function `tensor_allows_quantization`)** [file] — [llama-quant.cpp, master, 26 Dec 2026](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-quant.cpp)
- Anything with fewer than 2 dimensions: "quantize only 2D+ tensors (matrices, experts, conv kernels)". This covers `ssm_a`, `ssm_dt` (the bias), `ssm_d`, every bias and the 1-D hyper-connection `hc_*_base` / `hc_*_scale` tables. The code says so for one arch: "the 1D hc_*_base / hc_*_scale tensors are already excluded by the n_dims < 2 rule".
- Names containing `_norm.weight` ("do not quantize norm tensors"); `ssm_norm` and `attn_q_norm`/`attn_k_norm` fall under this rule.
- `ffn_gate_inp.weight`: "do not quantize expert gating tensors". This applies to all architectures. `ffn_gate_tid2eid.weight` (the DeepSeek-V4 token-to-expert table) is excluded too.
- `ssm_conv1d` and `shortconv.conv.weight`: "do not quantize Mamba/Kimi's small conv1d weights".
- `engram_gate.weight`: "Engram gate is an elementwise weight (ggml_mul), not a matmul operand". For `hy_v4_flash`, `engram_kv_b.weight` and `engram_hc_scale.weight` are excluded too ("these are ggml_add operands").
- `output.weight` is kept unquantized only when `--leave-output-tensor` is given (`params->quantize_output_tensor`).
- Per-architecture exclusions that matter for this model's parts:
  - Hyper-connection matrices `hc_` are excluded for `METIS16`, `GLM5_NEXT`, `XING4_0` ("do not quantize the MHC hyper-connection gate matrices") and `RAON1_MINI` ("mHC selectors and small RDA gate projections").
  - Gated-linear-attention gate projections stay unquantized on `GLM5_NEXT` and `RAON1_MINI`: `ssm_f_a`, `ssm_f_b`, `ssm_g_a`, `ssm_g_b`, `ssm_beta`, `ssm_rda`.
  - Sparse-attention indexers: Kimi-K3.1 excludes `indexer.attn_q_b`, `indexer.attn_k` and `indexer.proj`, because "the indexer picks the top-k cells, so keep its projections accurate". GLM5-next and MiniMax have similar rules. The ZAYA1 top-1 router `ffn_router_` stays F32.
- No rule names `qwen3next`, a Qwen3.8 or a Flash-Next architecture. For Qwen3-Next's Gated DeltaNet the tensors are `blk.%d.ssm_a`, `ssm_conv1d`, `ssm_dt`, `ssm_ba`/`ssm_alpha`/`ssm_beta`, `ssm_in`, `ssm_norm` and `ssm_out` ([llama-arch.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp) [file]). So only `ssm_conv1d`, the 1-D tensors and `ssm_norm` are protected. `ssm_ba`/`ssm_beta`/`ssm_alpha`, `ssm_in`/`attn_qkv` and `ssm_out` take the file's default type.

**Promotions in `llama_tensor_get_type_impl`, for the 1-3-bit file types** [file] — same file
- The `use_more_bits(i, n)` layer set: `i < n/8 || i >= 7*n/8 || (i - n/8) % 3 == 2`. That is the first and last eighth of the layers plus every third layer between. It is used only by Q3_K_M, Q4_K_M, Q5_K_M and IQ3_M, and in the IQ3_M expert-count case below.
- Output layer (and token embedding, when the two are tied): IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M and IQ3_XXS give Q5_K; other types give Q6_K. MXFP4_MOE, Falcon, and rows that aren't a multiple of the block give Q8_0.
- Untied `token_embd`: IQ1_S, IQ1_M, IQ2_XXS and IQ2_XS give Q2_K; IQ2_S, IQ2_M and IQ3_XXS give IQ3_S; TQ1_0, TQ2_0, Q2_0 and PTQ1_0 give Q4_K. The embedding gets fewer bits than the output layer: it is a lookup, not a matmul whose error reaches every logit [inference].
- **In the IQ1 and IQ2 file types:**
  - `attn_v`, fused `attn_qkv` and MLA `attn_kv_b` (the "attn_v-like" categories, commented "more sensitive to quantization") go to Q4_K when `n_gqa() >= 4 || n_expert >= 4`. Any MoE with 4+ experts gets Q4_K `attn_v` at IQ1_M.
  - `ffn_down` in the first eighth of `ffn_down` tensors, counted in order, goes to Q2_K (IQ3_S for IQ2_S/IQ2_M).
  - `attn_output` goes to IQ2_XXS at IQ1_S/IQ1_M, to IQ3_S at IQ2_S/IQ2_M, and to Q5_K for 8-expert models.
  - `attn_k` goes to Q4_K for 8-expert models.
- **IQ3_XXS:**
  - `attn_v` goes to Q4_K if `n_gqa() >= 4`.
  - `attn_output` goes to IQ3_S.
  - `attn_q`/`attn_k` go *down* to IQ2_S.
  - With no imatrix, `ffn_down` goes to Q4_K in the first eighth and Q3_K elsewhere.
- **IQ3_M:** `ffn_down` goes to Q4_K in the first eighth, or in `use_more_bits` layers when `n_expert == 8`.
- **Eight-expert special cases** (comments "for the 8-expert model, bumping this to Q8_0 trades just ~128MB" and "TODO: explore better strategies"): `attn_v` and `attn_k` go to Q8_0 at Q2_K and above. These fire only for `n_expert == 8`, not for 256.
- The 70B note: attn_v is "8x smaller compared to attn_q.weight. Hence, we can get a nice boost in quantization accuracy with nearly negligible increase in model size by quantizing this tensor with more bits".
- Q4_0/Q5_0 with an imatrix move the first-eighth `ffn_down` to Q4_1/Q5_1. The comment: "Safeguard against instability in the initial ffn_down layers".
- **MXFP4_MOE:** every `_exps.` tensor goes to MXFP4, every other tensor to Q8_0, the output layer to Q8_0.
- **Per-architecture floors:**
  - GLM5-next: `attn_q_a`, `attn_q_b` and the MTP projection **`nextn.eh_proj`** never go below Q8_0. This is the only MTP-specific rule in the file.
  - Raon1-mini: the MLA latents stay at source precision at Q6_K/Q8_0, because "quantizing them costs +5.8% mean KL in Q8_0 for 44 MB".
  - Raon1-mini, comment: "the dense attention projections and the shared expert carry most of the low-bit loss, attn_output and attn_gate most of all". At the 1-3-bit types, `attn_output`/`attn_gate` get a Q6_K floor (Q8_0 at Q4/Q5_K), and MLA projections and `_shexp` get a Q6_K floor.
  - Muse-Spark: `ffn_latent`/`attn_gate` are bumped to Q8_0 "since these tensors are not really big". A TODO says the same likely helps Nemotron 3 Super, afmoe, bailingmoe3, dots3note, hy-v4, kimi-k3 and laguna, "but it changes their files, so it wants a perplexity comparison per architecture first".
- **Shared experts (`_shexp`) get no generic promotion in mainline.** Only Raon1-mini has a floor. A `_shexp` tensor whose name contains `ffn_down` still counts toward the first-eighth `ffn_down` counter [inference from the substring categories].

**The size-target allocator (`target_bpw_type`, used with `--target-bpw`/`--target-size`)** [file] — same file
- Boost constants: `ffn_down_boost = 6.0f`, `output_boost = 3.0f`, `tied_embd_boost = 2.5f`, `attn_v_boost = 1.25f`, and `boost_taper = 2.2f` with the comment "boost starves other tensors below 2.2 bpw". Also `downward_threshold = 0.08`: "potential gains smaller than 8% are not trusted".
- The boost lowers the size penalty: "boosted tensors get a lower penalty" (`eff_mu = mu / tn.boost`). The 6× `ffn_down` boost matches `ffn_down.weight`, which is dense or plain FFN, not `ffn_down_exps` or `ffn_down_shexp` [inference from the substring]. Below 2.2 bpw the boost is replaced by an error multiplier, `1 + 2^(3 - bpw)` per candidate type.
- "Expert down-projection cap": below 2.2 bpw, `blk.N.ffn_down_exps` tensors whose chosen bpw is above the higher of the gate and up experts' mean are pinned back to at most that. At very low budgets the allocator refuses to spend more on expert `down` than on expert gate/up.
- Above 2.2 bpw there is a separate "Dense ffn_down cap" over `blk.N.ffn_down.weight` when 8 or more such tensors exist (logic not read in full).
- It warns: "remaining bpw is below the %.1f safety limit; model's quality may be severely compromised".
- Optional "degrade-one delta-KL" probes (`dkl_probes`) let a user feed a measured KL increase per tensor and probe type (default probe Q2_K). The allocator then scales that tensor's error model to it, and probed tensors get no boost.

**imatrix** [file] — same file, `tensor_requires_imatrix`
- IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M and IQ1_S always require an imatrix. Q2_K requires one only inside a Q2_K_S file ("as a general rule, the k-type quantizations don't require imatrix data"). `token_embd` and `output.weight` never require one.
- The imatrix changes promotions too: IQ3_XXS's `attn_v` is IQ3_S without an imatrix and IQ3_XXS with one, and `ffn_down` rules differ for IQ3_XXS and IQ4_NL/IQ4_XS.

### Inferences
- **Mapped onto Flash-Next with a stock IQ1_M/IQ2 file type** [inference]:
  - `attn_v` (12 full-attention layers) would go to Q4_K and `output` to Q5_K.
  - The first 1/8 of the `ffn_down*` tensors would go to Q2_K.
  - The router stays F32/BF16, and so do `ssm_conv1d`, `ssm_a`, `ssm_dt`, all norms and the 1-D `hc_` tables.
  - The 2-D `hc_` mixing matrices, `ssm_ba`/`ssm_beta`, `ssm_out` and `nextn.*` would be quantized at the base type unless the architecture gets its own rule. Several recent hybrid/mHC architectures did get one (Xing4.0, GLM5-next, Raon1-mini, Metis16).
- The rules point to the same places across architectures as tight steps: things that select (routers, indexers, top-k), small multiplicative gates (engram gate, `ssm_f`/`ssm_g`/`beta`), V/attention-output projections and the output layer. Where measured, the cost of loosening one is percent-level KL (Raon1-mini +5.8 % mean KL for 44 MB).
- The 1/8-of-layers rule is old Llama-era policy carried forward; the comments call several of these "TODO: explore better strategies".

### Gaps
- Commit hash and date of `llama-quant.cpp` not read (API blocked); only "master as fetched 26 Dec 2026".
- Not checked whether a Flash-Next GGUF arch exists in llama.cpp under another name. `grep -i qwen` in `llama-quant.cpp` found nothing.
- The bodies of the dense `ffn_down` cap and the degrade-one probe scoring were not read in full.

---

## 2. ik_llama.cpp built-in rules and ubergarm's custom recipes

### Takeaway
ik_llama.cpp keeps llama.cpp's router exclusion but lets it be overridden (`--ffn-gate-inp-type`). In its 1-bit types it promotes shared experts to IQ4_K, `attn_v` to IQ4_K, and `attn_q`/`attn_k` and layer 0's FFN on 8+ expert models. ubergarm's published recipes for a hybrid Gated-DeltaNet MoE put every attention, linear-attention and shared-expert tensor at q8_0 and spend the low bits only on routed experts.

### Cited Findings
- **ik_llama.cpp `src/llama-quantize.cpp`, main, 26 Dec 2026** [file] — [source](https://raw.githubusercontent.com/ikawrakow/ik_llama.cpp/main/src/llama-quantize.cpp)
  - Router: "do not quantize expert gating tensors". `ffn_gate_inp.weight` stays unquantized unless `params->ffn_gate_inp_type` is set to another type.
  - Excluded: `ssm_conv1d`, `shortconv.conv`, `ple_conv1d`, `ssm_x.weight`, `ssm_dt.weight`, norms and 1-D tensors.
  - mHC: `hc_attn_fn.weight` and `hc_ffn_fn.weight` are excluded for `XING4_0` and `SENSENOVA_LOOP`, with the comment "do not quantize the mHC projection weights", and all `hc_` for `NEMOCHONK`.
  - Raon-1 nano keeps `hc_*` and `ssm_f_a`/`ssm_f_b` "at source precision".
  - `ffn_effort_steer.weight` is forced to F32 ("added to the MoE output as-is").
  - Engram tables (`engram_k`, `engram_q`, `engram_embd`) and token embeddings may not be repacked.
- Same file, IQ1_S_R4/IQ1_M_R4 [file]:
  - `attn_v` goes to IQ4_K_R4 when `n_expert >= 4 || n_gqa >= 4`.
  - `attn_k` and `attn_q` go to Q4_K_R4 when `n_expert >= 8`.
  - `blk.0.ffn_down/gate/up` go to IQ3_K_R4 when `n_expert >= 8`.
  - **`_shexp.weight` goes to IQ4_K_R4.**
  - `ffn_down` in the first 1/8 goes to Q2_K_R4.
  - Fused `attn_qkv` goes to IQ2_K_R4.
  - `attn_output` goes to Q5_K_R4 if `n_expert >= 4`.
  - The non-R4 IQ1 path has the same structure (shexp promoted; attn_output Q5_K for `n_expert >= 4`). It uses the same `use_more_bits` function as mainline.
- Same file [file]: the imatrix lookup maps `ssm_beta_alpha.weight` to the `ssm_beta.weight` imatrix entry. A comment notes that the imatrix "does not contain data for the *.attn_k_b.weight and *.attn_v_b.weight" MLA split tensors.
- **ubergarm, Qwen3.5-397B-A17B GGUF (hybrid Gated Attention / Gated DeltaNet MoE, 60 layers)** [page, stored copy 11 Dec 2026] — [model card](https://huggingface.co/ubergarm/Qwen3.5-397B-A17B-GGUF)
  - In every recipe, `attn_gate`, `attn_qkv`, `attn_output`, `attn_q`, `attn_k`, `attn_v`, `ssm_alpha`, `ssm_beta` and `ssm_out` are q8_0 in all layers, and so are the shared experts (`ffn_down_shexp`, `ffn_gate/up_shexp`).
  - Routed experts by recipe:

    | Recipe | BPW | `ffn_down_exps` | `ffn_gate/up_exps` | `token_embd` | `output` |
    |---|---|---|---|---|---|
    | IQ4_KSS | 4.206 | iq4_ks | iq4_kss | iq6_k | iq6_k |
    | Q3_K | 3.90 | q4_K | q3_K | q4_K | q6_K |
    | IQ2_KL | 2.994 | iq3_ks | iq2_kl | iq4_k | iq6_k |
    | smol-IQ2_XS | 2.46 | iq2_xs | iq2_xs | q4_K | q6_K |
    | smol-IQ2_KS | 2.344 | iq2_ks | iq2_ks | iq4_k | iq6_k |
    | smol-IQ1_KT | 1.925 | iq1_kt | iq1_kt | iq4_k | iq6_k |

  - Perplexity on wiki.test.raw (580 chunks, n_ctx 512): BF16 3.4852, Q8_0 3.4862, IQ4_KSS 3.5102, Q3_K 3.5409, IQ2_KL 3.6536, smol-IQ2_XS 3.8717, smol-IQ2_KS 3.9153, smol-IQ1_KT 4.2523. These are ubergarm's own figures.
  - The non-"smol" recipes give `ffn_down_exps` one step more than gate/up. The "smol" ones give all three the same type.

### Inferences
- In this recipe family the accuracy budget is spent only on routed experts; everything that runs for every token (attention, Gated DeltaNet projections, shared experts) is held at 8 bits. That is about 0.3 % of the PPL change at Q8_0, against 22 % at 1.9 bpw.
- The ladder suggests what remains when experts alone go to 1.9 bpw: +22 % PPL over BF16 with everything else at q8_0.
- For Flash-Next this is a reference design: GDN `ssm_alpha`/`ssm_beta`/`ssm_out` and the shared expert at 8 bits, the output layer at 6 bits, and experts at 2 bits.

### Gaps
- The exact recipe text (regex lines) could not be quoted in full, because the fetch tool summarised it. ubergarm's DeepSeek and Kimi recipes were not read in this pass.
- ubergarm's perplexity is on wiki text at 512 context, not KL, and not code.

---

## 3. Unsloth Dynamic GGUFs (2.0, 3.0, 3.1)

### Takeaway
Unsloth publishes only a few per-layer rules; its current pages say the per-layer mix is "custom-tailored" per model. The one detailed public recipe (DeepSeek R1 1.58-bit, January 2025) kept everything that runs for every token at 4-6 bits, the router at 32 bits, and expert `down_proj` higher in early layers. Its stated reason: naive all-layer 1.58-bit gave endless loops. For Flash-Next, its stated rules are about the engram tables (4-bit minimum) and MTP choices.

### Cited Findings
- **DeepSeek R1 dynamic 1.58-bit** [page] — [Unsloth blog](https://unsloth.ai/blog/deepseekr1-dynamic)
  - "The first 3 dense layers use 0.5% of all weights. We'll leave these as 4 or 6bit."
  - "MoE layers use shared experts, using 1.5% of weights. We'll use 6bit."
  - "We can leave all MLA attention modules as 4 or 6bit, using <5% of weights."
  - Embedding 4-bit, lm_head 6-bit, the MoE router and all layer norms 32-bit. About 88 % of the weights (the routed experts) are at 1.58-bit.
  - The first 3-6 MoE layers' `down_proj` are kept higher. The reason given: up and gate "multiply to form larger numbers, and the down_proj has to scale them down", plus a citation of the Super Weights paper (most do-not-quantize weights sit in `down_proj`).
  - Down_proj in the bigger variants: 2.06-bit at IQ1_M; 2.5/2.06-bit at IQ2_XXS; 3.5/2.5-bit at Q2_K_XL.
  - Measured: naive 1.58-bit of all layers gave "endless loops & gibberish outputs" and scored 0 % on their Flappy Bird test. Naive 1.75-bit produced black screens (score 1.67) and naive 2.06-bit 61.7 %. Dynamic 1.58-bit scored 69.2 % and dynamic 2.22-bit 91.7 %. The 1.58-bit quant still produces about one wrong token per 8,000 (their min_p advice).
  - The page's own table and text conflict on whether the 212 GB Q2_K_XL used calibration.
- **Dynamic 2.0/3.0/3.1 page** [page, stored copy 26 Dec 2026] — [Unsloth docs](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs)
  - "we now dynamically adjust the quantization type of every possible layer, and the combinations will differ for each layer and model." "Each model now uses a custom-tailored quantization scheme."
  - v3.0 "improved layer selection".
  - v3.0 "removed the MTP module from smaller quants under `UD-Q2_K_XL`" (for Qwen3.8-27B: 8.37 GB and lower).
  - Calibration uses a new imatrix dataset; "we do NOT use QAT or QAD". KLD is used to evaluate, and the page does not say it drives layer choice.
- **Qwen3.8 Flash-Next** [page, stored copy 26 Dec 2026] — [Unsloth docs](https://unsloth.ai/docs/models/qwen3.8-flash-next)
  - The PLE/Ngram (engram) tables "are not quantized that heavily (4-bit minimum) since they have random access pattern" and "quantizing them heavily will damage the model". Users may pick BF16, Q8_0, Q5_1 or IQ4_NL engram parts. Relative RMSE against BF16: Q8_0 0.0053, Q5_1 0.0376, IQ4_NL 0.0757.
  - MTP is offered as "shared" (excluding `embed_tokens`, shared with the main model) or general, at BF16, Q8_0 or Q4_K_M.
  - No per-tensor types are published for attention, Gated DeltaNet, shared expert, router, output layer or `down_proj`.
  - The KL ladder (mean KLD and top-1): UD-IQ1_S 0.396 / 77.3 %, UD-IQ1_M 0.315 / 79.7 %, UD-Q2_K_XL 0.225 / 82.7 %, UD-IQ3_XXS 0.165 / 85.4 %, UD-Q4_K_XL 0.0469 / 92.3 %, Q8_0 0.0266 / 94.1 %. Q8_0's own KL is 0.0266, the floor of this measurement [their figures].

### Inferences
- The engram rule is a new kind of protection: by access pattern, not sensitivity. Random row reads make the table's bytes cheap to spend on bandwidth but expensive to save, so 4-bit is a floor set for quality, not size.
- Unsloth's Q8_0 floor of 0.027 KL on Flash-Next means differences below about 0.03 against their BF16 can't be resolved from their ladder [inference].

### Gaps
- No current Unsloth per-tensor table for Qwen3-Next, Qwen3.8 Flash-Next, gpt-oss or Kimi was found. Reading the GGUF headers would show the actual types, but HF wasn't reachable from this session.

---

## 4. bartowski and other GGUF publishers

### Takeaway
bartowski's "_L"/"_XL" variants are the standard mix with only `token_embd` and `output` raised to Q8_0. They are the publisher's evidence that those two tensors are cheap insurance, recommended at every size.

### Cited Findings
- Qwen3.5-122B-A10B GGUF: Q6_K_L, Q5_K_L, Q4_K_L, Q3_K_XL and Q2_K_L each "Uses Q8_0 for embed and output weights". Q2_K_L is "Very low quality but surprisingly usable". Made with llama.cpp b9222 and an imatrix dataset credited to kalomaze and Dampf. Nothing is said about attention, SSM or shared-expert tensors — [bartowski model card](https://huggingface.co/bartowski/Qwen_Qwen3.5-122B-A10B-GGUF) [page, stored copy 22 Dec 2026].
- ubergarm's Q3_K recipe calls itself "similar to AesSedai/ddh0's mixes" (attention and shared experts at the q8_0 default, experts q3/q4) — [ubergarm](https://huggingface.co/ubergarm/Qwen3.5-397B-A17B-GGUF) [page].

### Gaps
- No bartowski KL measurement of _L against plain variants was read this pass (the Llama 4 Scout blog is in the existing report).

---

## 5. NVIDIA TensorRT Model Optimizer (ModelOpt)

### Takeaway
ModelOpt's default exclusion list, imported by every FP8, NVFP4 and INT4-AWQ preset, keeps unquantized:
- the output head;
- every MoE router and the shared-expert gate;
- the MTP module;
- the Gated DeltaNet conv1d and its `in_proj_a`/`in_proj_b` (the decay and beta projections);
- the GDN state and `w` arithmetic (linear-attention emulation is opt-in).

Its Mamba-MoE presets also leave all attention projections unquantized.

### Cited Findings
- `modelopt_recipes/configs/ptq/units/default_disabled_quantizers.yaml` [file] — [source](https://raw.githubusercontent.com/NVIDIA/TensorRT-Model-Optimizer/main/modelopt_recipes/configs/ptq/units/default_disabled_quantizers.yaml). Disabled patterns, exactly:
  - `'*gdn_state_quantizer'` and `'*gdn_w_quantizer'`, with the comment "Linear-attention numerical emulation is opt-in, independently of projection quantization."
  - `'*block_sparse_moe.gate*'`, `'*linear_attn.conv1d*'` and `'*self_attention.conv1d*'` ("Megatron-Core names the GatedDeltaNet block ``self_attention``; HF calls it ``linear_attn``").
  - `'*linear_attn.in_proj_a*'`, `'*linear_attn.in_proj_b*'`, `'*lm_head*'`, `'*mixer.conv1d*'`, `'*mlp.gate.*'`, `'*mlp.shared_expert_gate.*'`, `'*output_layer*'`, `'*proj_out.*'`, `'*router*'`, **`'*mtp.*'`** and `'output.*'`.
  - Vision towers and projectors, because quantizing them "crashes export / produces garbage image embeddings".
  - BatchNorm.
- The FP8, NVFP4 and INT4-AWQ presets all import this unit after their enable rules (`ptq/presets/model/fp8.yaml`, `nvfp4.yaml`, `int4_awq.yaml`) [file]. In `config.py`, a custom INT4-AWQ example appends `{"quantizer_name": "*lm_head*", "enable": False}` [file] — [config.py](https://raw.githubusercontent.com/NVIDIA/TensorRT-Model-Optimizer/main/modelopt/torch/quantization/config.py).
- `mamba_moe_disabled_quantizers.yaml` [file] disables `*fc1_latent_proj*`, `*fc2_latent_proj*`, `*q_proj*`, `*k_proj*`, `*v_proj*`, `*o_proj*`, `*self_attention.linear_qkv*` and `*self_attention.linear_proj*`. The `mamba_moe_fp8_conservative` preset also disables `*mixer.in_proj*` and `*mixer.out_proj*`; the "aggressive" one leaves those two quantized. In the FP8 Mamba-MoE presets only the MoE/MLP (and in "aggressive" the Mamba in/out projections) are quantized [file].
- NVFP4 "experts only" and "MLP only" presets exist (`NVFP4_EXPERTS_ONLY_CFG`, `NVFP4_MLP_ONLY_CFG`, `NVFP4_OMLP_ONLY_CFG`): W4A4 on experts or MLP, with the default exclusions still applied [file].
- KV cache: `kv_fp8` enables `'*[kv]_bmm_quantizer'` at FP8 E4M3. There are presets `FP8_KV_CFG`, `FP8_AFFINE_KV_CFG`, `NVFP4_KV_CFG` and `NVFP4_AFFINE_KV_CFG` [file]. The KV quantizers cover only the attention K/V products; GDN state quantizers are off by default (above).
- MoE calibration options: `moe_calib_experts_ratio` ("% of experts to calibrate during forward pass") and `sync_expert_weight_amax` (one weight amax shared across local experts) [file].

### Inferences
- ModelOpt is the most explicit source for hybrid linear attention. It treats GDN's small per-head gate projections (`in_proj_a` decay, `in_proj_b` beta) and the conv as precision-critical even at FP8, while letting the large `in_proj_qkvz` and `out_proj` be quantized. That matches llama.cpp's GLM5-next and Raon1-mini choices (`ssm_beta`, `ssm_f_*`, `ssm_g_*` unquantized). For Flash-Next the tensors in question are `ssm_ba`/`ssm_alpha`/`ssm_beta`.
- Leaving `*mtp.*` unquantized by default points to the draft head being kept precise, so acceptance doesn't fall. The yaml gives no reason.

### Gaps
- Commit hash not read. No ModelOpt accuracy figure justifying each exclusion was found in the files.
- The bodies of `kv_nvfp4` and `base_disable_all` were not read.

---

## 6. Red Hat / Neural Magic llm-compressor and RedHatAI checkpoints

### Takeaway
llm-compressor itself defaults to ignoring nothing (`ignore` defaults to an empty list). Its MoE and hybrid examples and RedHatAI's published checkpoints always ignore:
- `lm_head`;
- the router `re:.*mlp.gate$`;
- `re:.*mlp.shared_expert_gate$`;
- for Qwen3-Next, the entire Gated DeltaNet block `re:.*linear_attn.*`, even at FP8.

### Cited Findings
- Default: `ignore: list[str] = Field(default_factory=list)`, documented as "Defaults to empty list" — [mixin.py](https://raw.githubusercontent.com/vllm-project/llm-compressor/main/src/llmcompressor/modifiers/quantization/quantization/mixin.py) [file].
- DeepSeek-R1 W4A16 GPTQ example: `ignore=["lm_head", "re:.*mlp.gate$"]`, with the comment "since the MoE gate layers are sensitive to quantization, we add them to the ignore list so they remain at full precision" — [example](https://raw.githubusercontent.com/vllm-project/llm-compressor/main/examples/quantizing_moe/deepseek_r1_example.py) [file].
- Qwen3-Next NVFP4 and FP8_DYNAMIC examples: `ignore=["lm_head", "re:.*mlp.gate$", "re:.*mlp.shared_expert_gate$", "re:.*linear_attn.*"]`. The NVFP4 one uses `moe_calibrate_all_experts=True` — [NVFP4](https://raw.githubusercontent.com/vllm-project/llm-compressor/main/examples/quantization_w4a4_fp4/qwen3_next_example.py), [FP8](https://raw.githubusercontent.com/vllm-project/llm-compressor/main/examples/quantization_w8a8_fp8/qwen3_next_example.py) [file].
- Llama 4 NVFP4 example: ignores `"re:.*lm_head"`, `"re:.*self_attn"`, `"re:.*router"`, the vision parts and `"Llama4TextAttention"`. All attention is kept at 16 bits — [example](https://raw.githubusercontent.com/vllm-project/llm-compressor/main/examples/quantization_w4a4_fp4/llama4_example.py) [file].
- MoE README (GLM-4.7 W4A16 AWQ): ignores `model.layers.0.*` to `model.layers.2.*` (the dense first layers) and `lm_head`. Its explanation: "Layers 0-2 are dense (non-MoE) layers that may be sensitive to aggressive quantization" and "The `lm_head` ... is typically kept at higher precision for better output quality" — [README](https://raw.githubusercontent.com/vllm-project/llm-compressor/main/examples/quantizing_moe/README.md) [file].
- RedHatAI/Qwen3-Next-80B-A3B-Instruct-NVFP4 uses the same four-entry ignore list. It was calibrated on only 20 ultrachat samples at 2048 tokens with all experts calibrated. The page has no accuracy table, and its text says "FP8" in one place, conflicting with the rest — [model card](https://huggingface.co/RedHatAI/Qwen3-Next-80B-A3B-Instruct-NVFP4) [page, stored copy 20 Nov 2026].
- NVFP4 MoE sweep on Qwen3-30B-A3B (48 layers): "all 48 `mlp.gate` routers and `lm_head` left unquantized" in all 20 variants. Mean recovery across six tasks ranged from 0.9885 (NVFP4-GPTQ-AWQ-ultrachat) to 0.9579 (NVFP4-SmoothQuant), with plain RTN NVFP4 at 0.9770 — [llm-compressor docs](https://docs.vllm.ai/projects/llm-compressor/en/latest/research/nvfp4-sweeps/nvfp4-moe-baseline-sweep-dsikka/) [page].

### Inferences
- At 4-bit weights and activations, with routers and the head protected, calibration choice moves recovery by 3 points (95.8 to 98.9 %). The algorithm matters about as much as the protected-layer list.
- Ignoring all of `linear_attn` at FP8 is more conservative than ModelOpt, which ignores only conv1d and `in_proj_a`/`in_proj_b`. Neither publishes the measurement behind its choice [inference: no figure found].

### Gaps
- RedHatAI recipe.yaml files and their accuracy-recovery tables for Qwen3-Next, Qwen3 MoE and DeepSeek could not be read (HF blocked; the model card read had no table).

---

## 7. Intel AutoRound (and OPEA mixed-bit checkpoints)

### Takeaway
AutoRound's published MoE checkpoints:
- keep `shared_expert_gate` at 16 bits (Qwen3-Coder-Next);
- quantize the routed gate to int4, which vLLM accepts only for this format;
- in a DeepSeek-R1 2-bit mix, put attention, the dense first layers and shared experts at 4 bits, and keep the **last layer's** expert `down_proj` at BF16.

### Cited Findings
- Intel/Qwen3-Coder-Next-int4-AutoRound `quantization_config.json`: 4-bit int, group 128, symmetric, AutoRound 0.10.0. `extra_config` sets `model.layers.{0..47}.mlp.shared_expert_gate` to 16-bit fp. Nothing else is listed (`linear_attn`, `lm_head` and MTP have no entry) — [config](https://huggingface.co/Intel/Qwen3-Coder-Next-int4-AutoRound/blob/main/quantization_config.json) [page].
- vLLM's Qwen3-Next code confirms the router choice: "INC/AutoRound decides per layer whether the routed gate is quantized (Intel/Qwen3-Coder-Next-int4-AutoRound stores it as int4); other formats keep the historical unquantized gate" — [qwen3_next.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/qwen3_next.py) [file].
- OPEA/DeepSeek-R1-int2-mixed-sym-inc: default 2-bit, group 64.
  - 4-bit (group 128): all attention (`q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`) in layers 0-60, dense MLP in layers 0-2, and shared experts in layers 3-60.
  - BF16: all 256 routed `down_proj` in layer 60 (the last layer), and layer 60's `shared_experts.down_proj`.

  The fetched copy was truncated and duplicated, so treatment of the gates and lm_head is unclear — [config](https://huggingface.co/OPEA/DeepSeek-R1-int2-mixed-sym-inc/blob/main/quantization_config.json) [page].
- AutoRound source has `ignore_layers` and `quant_lm_head=False` arguments (lm_head unquantized by default), and code that sets activation amax for "auxiliary layers in MOE modules (gate/router, shared_experts)" — [compressors/utils.py](https://raw.githubusercontent.com/intel/auto-round/main/auto_round/compressors/utils.py) [file, grep only].

### Inferences
- The two sources disagree on whether the router must stay 16-bit: AutoRound quantizes it at int4 on Qwen3-Coder-Next, while every other toolchain refuses to. Its int4 router is evidence that a calibrated (sign-optimised) router can survive 4 bits. RTN routers are not covered by that evidence.
- The OPEA mix protects the last layer's `down_proj`, which is the reverse of llama.cpp's "first eighth" `ffn_down` rule. The rules disagree on whether the first or last layers matter most.

### Gaps
- AutoRound's built-in default skip list (if any, beyond lm_head and shapes not divisible by the group) wasn't found in this pass. Its GGUF export rules and `--layer_config` MoE examples weren't read.
- GPTQModel, AutoAWQ (`modules_to_not_convert`), HQQ and bitsandbytes (`llm_int8_skip_modules`) defaults were not read: out of tool budget.

---

## 8. vLLM and SGLang: what serving engines refuse to quantize, and state/KV dtypes

### Takeaway
Both engines build the Qwen3-Next shared-expert gate with `quant_config=None`. vLLM keeps the routed gate unquantized except for AutoRound, and runs it through router GEMMs with FP32 output, often with FP32 weights. SGLang also builds the GDN conv1d unquantized. vLLM's KV cache can go to FP8/NVFP4, and some layers can be skipped. The GDN recurrent state follows the model dtype unless set; 8-bit SSM state is allowed only for Mamba2 layers.

### Cited Findings
- vLLM `qwen3_next.py` [file] — [source](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/qwen3_next.py)
  - `self.shared_expert_gate = ReplicatedLinear(..., 1, bias=False, quant_config=None)`.
  - `self.gate = GateLinear(..., quant_config=gate_quant_config)`, where `gate_quant_config` is non-None only for INC/AutoRound.
  - The weight mapper drops `"mtp."` from the main model (the MTP head loads separately).
- vLLM `GateLinear` [file] — [gate_linear.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/fused_moe/router/gate_linear.py)
  - Its dispatch tiers are bf16-in/fp32-out GEMMs, "fp32 specialized kernel", "ll_fp32w_gemm", "bf16x3", a "ROCm bf16x3 router GEMM (gfx950, bf16 in, fp32 weight, fp32 out)", and cuBLAS bf16×bf16→fp32.
  - "A `quant_config` that actually quantizes the gate disables every specialized tier".
  - FP32 kernels are compiled for (hidden, experts) pairs including (3072, 256).
- SGLang `qwen2_moe.py` builds `self.gate` and `self.shared_expert_gate` as `ReplicatedLinear(..., quant_config=None)`. `qwen3_next.py` builds the GDN `conv1d` with `quant_config=None` — [qwen2_moe.py](https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen2_moe.py), [qwen3_next.py](https://raw.githubusercontent.com/sgl-project/sglang/main/python/sglang/srt/models/qwen3_next.py) [file].
- vLLM `config/cache.py` [file] — [source](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/cache.py)
  - KV `cache_dtype` options include fp8 / fp8_e4m3 / fp8_e5m2, NVFP4 variants and recipes `"nvfp4_swa_fp8"`. Under that recipe the full-attention KV is NVFP4 and sliding-window KV is FP8 ("The full-attention dtype must be the more compressed one").
  - `kv_cache_dtype_skip_layers`: "Layer patterns to skip KV cache quantization", which "keep the model dtype regardless".
  - `mamba_cache_dtype` takes auto/float32/float16/bfloat16. `mamba_ssm_cache_dtype` adds int8/fp8, which "store one FP32 scale per state row" and work only on Mamba2 backends.
- vLLM `mamba_utils.py` [file] — [source](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/mamba/mamba_utils.py)
  - For Gated DeltaNet, `gated_delta_net_state_dtype` uses `_mamba_state_dtype`, which raises an error for int8/fp8 ("supported only for Mamba2 layers"). With "auto" the recurrent state takes the conv/model dtype.
  - With ReplaySSM the `g` ring is "float32".
  - For KDA (Kimi linear attention), "auto" means a **float32** recurrent state, and only float32 or bfloat16 are accepted.

### Inferences
- Serving engines agree with the quantizers: the routed gate and the sigmoid shared-expert gate stay at 16 bits, with fp32 accumulation and output. The rest of the model may be 4-bit or FP8.
- In vLLM, GDN state defaults to the model dtype (bf16), while KDA defaults to fp32. No engine read here allows a sub-16-bit GDN state.

### Gaps
- Not checked whether vLLM sets `mamba_ssm_cache_dtype` from the HF config (for example a `mamba_ssm_dtype: float32` field) for Qwen3-Next. That would change the "auto" default above.
- vLLM's per-method `get_quant_method` skips (for example GPTQ/AWQ skipping unsupported shapes) and SGLang's KV options were not read.

---

## Cross-tool summary: where the rules agree (evidence of a tight budget)

| Step | llama.cpp | ik_llama.cpp / ubergarm | Unsloth | ModelOpt | llm-compressor / RedHat | AutoRound | vLLM / SGLang |
|---|---|---|---|---|---|---|---|
| MoE router (`ffn_gate_inp` / `mlp.gate`) | never quantized | never (override flag) | 32-bit (R1) | disabled | ignored | **int4** (Qwen3-Coder-Next) | unquantized, fp32 out (except INC) |
| Shared-expert gate (sigmoid) | no named rule; `ffn_gate_inp_shexp` does not match the `ffn_gate_inp.weight` string, so it is protected only if stored 1-D (not checked) | — | — | disabled | ignored | 16-bit | `quant_config=None` |
| Shared expert | no generic rule; Raon1-mini Q6_K floor | IQ4_K at IQ1; q8_0 in recipes | 6-bit (R1) | quantized | quantized | 4-bit in a 2-bit mix | — |
| GDN conv1d | never | never | — | disabled | ignored (all `linear_attn`) | — | SGLang unquantized |
| GDN beta/decay projections (`ssm_ba`/`in_proj_a,b`) | default type (but `ssm_beta`, `ssm_f_*`, `ssm_g_*` kept on GLM5-next/Raon) | q8_0 in recipes | — | disabled | ignored | — | — |
| GDN in/out projections | default type | q8_0 in recipes | — | quantized (Mamba conservative: off) | ignored | int4 | — |
| GDN state | n/a | f32 per-step tensors | — | state/w emulation off | — | — | model dtype; no 8-bit for GDN |
| Attention V / output | `attn_v` Q4_K at IQ1-2 for ≥4 experts; `attn_output` raised | IQ4_K / Q5_K; q8_0 recipes | 4-6-bit (R1) | quantized (Mamba-MoE: off) | Llama 4: all attention ignored | 4-bit in a 2-bit mix | — |
| Output layer | Q5_K at IQ1-2, Q6_K otherwise; ×3 in allocator | iq6_k / q6_K | 6-bit (R1) | disabled | ignored | not quantized by default | — |
| Token embedding | Q2_K at IQ1-2 (untied) | iq4_k / q4_K | 4-bit (R1); engram ≥4-bit | — | — | — | — |
| Expert `down` | first 1/8 of `ffn_down` raised; capped ≤ gate/up below 2.2 bpw | one step above gate/up | raised in first 3-6 MoE layers | — | — | last layer BF16 (OPEA R1) | — |
| MTP / nextn head | only GLM5-next `nextn.eh_proj` ≥Q8_0 | — | BF16/Q8_0/Q4_K_M choice; dropped below Q2_K_XL (v3.0) | `*mtp.*` disabled | — | not listed | loaded separately |
| Hyper-connection matrices `hc_` | excluded on 4 archs; 1-D always | excluded on 3 archs | — | — | — | — | — |

The step most widely kept at 16 bits, across all seven sources, is the MoE router. Near-unanimous protection also goes to the output head and to the small GDN conv and gate/beta projections. Most raise attention V/output. Not one of the rules read gives a measured per-step error budget for them: the stated reasons are "sensitive", "small so cheap" or "selects top-k". The only measured figures found are:
- Raon1-mini MLA latents +5.8 % mean KL at Q8_0;
- Unsloth's naive-vs-dynamic DeepSeek R1 outcomes;
- ubergarm's experts-only PPL ladder;
- the llm-compressor NVFP4 recovery sweep.
