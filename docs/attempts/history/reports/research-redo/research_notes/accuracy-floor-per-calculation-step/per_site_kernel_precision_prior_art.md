# Prior art: choosing calculation precision per call site for fixed weights, and a fast and an exact form of one kernel chosen per site (read 26 December 2026)

Scope: who has set the precision of the engine's *calculation* (activations fed to a matmul, accumulator, intermediates, KV format) one call site at a time, for weights that stay as published, from a measured sensitivity; and who has kept an exact and a fast form of the same kernel and picked between them per site. Builds on `budget_allocation_methods.md` (HAWQ, ZeroQ, MPQCO, FIT, KVTuner, Precimonious/Daisy/FPTuner, Higham-Mary) and `toolchain_recipes.md` (llama.cpp quantize rules, ModelOpt disabled-quantizer lists, llm-compressor ignore lists, vLLM/SGLang router precision). Those are not repeated except where needed for the verdict.

Reading levels: **[source]** = code read directly; **[full]** = full text read through the fetch tool (which summarises); **[page]** = a docs or project page read; **[abstract]** = abstract or summary only.

Categories used below: (a) per-layer weight bits; (b) fixed lists by op type; (c) per-site activation / arithmetic / accumulation precision chosen from sensitivity, weights fixed; (d) per-site choice between an exact and an approximate form of one op.

---

## 1. Category (a), per-layer weight bit allocation: known, and not the question

### Takeaway
Choosing weight bits per layer from a sensitivity score under a size budget is well established (HAWQ, ZeroQ, MPQCO, FIT, MxMoE, already in `budget_allocation_methods.md`). The 2025-2026 tools add measured or modelled speed to the objective, but they still change the stored weights. That is exactly what this project's rules forbid.

### Cited Findings
- NVIDIA ModelOpt AutoQuantize picks a format per operator from NVFP4, FP8 and BF16. Coupled operators are grouped: "the Q, K, and V projections form one group, as do the gate and up projections", and "all sparse experts in an MoE layer" make one decision. The score is gradient-based ("the diagonal Fisher (squared gradients)"), with KL as an option: about 16 minutes by gradient against about 14 hours by KL. The budget is "the user-specified average effective-bits target (e.g. 4.8)". Latency is *not* an input; "hardware-measured costs" are listed as future work. The search minimises the summed scores as "a proxy for model accuracy loss", and MMLU is measured only afterwards. [page] — [ModelOpt AutoQuantize announcement](https://nvidia.github.io/Model-Optimizer/announcements/20260824-autoquantize.html)
- The same page says the output-side score "can evaluate joint weight-and-activation formats". It does not describe activation format as a separate search variable, and it says nothing about KV. [page] — [same](https://nvidia.github.io/Model-Optimizer/announcements/20260824-autoquantize.html)
- arXiv 2608.28003 frames the problem as "maximizing the number of tokens generated per second given a certain budget of quality drop". Speed is wall-clock tokens/s in TensorRT-LLM 1.2.1 on an RTX 5090 with Gemma-3-1B. The choice is per block group, W8A8 or FP16, with an SQNR-based sensitivity as the quality proxy. Results: 11.0 % less latency with FFN layers 0-4 and 21-25 plus lm_head at W8A8 (98.90 % top-1 agreement), and 19.1 % with all FFN layers, though Section 7 calls that output "degraded" (repetition). Quantising attention made the model *slower*. Kernel choice was "not a decision variable"; TRT-LLM's own policy (i8i8 vs i8f32) picked kernels. [full] — [arXiv 2608.28003](https://arxiv.org/pdf/2608.28003)
- MXSens gives MXINT mantissa widths of 4, 6 or 8 per *input column* within each linear layer, plus a per-layer scale. Columns are ranked by Hessian diagonal and layers by output L2 error with only that layer quantised. Weights and activations follow the same column allocation, and there is no fixed-weight ablation. There is no hardware measurement, only an estimate: "only 1% of all arithmetic operations require higher precision, resulting in an estimated 3% latency overhead". [full] — [MXSens, arXiv 2607.17733](https://arxiv.org/html/2607.17733v1)

### Inferences
- 2608.28003 has the right *objective* for this project: served tokens/s under a quality cap, with measured speed. That includes a negative result, a quantised step that made the model slower, which matches the repository's rule 5. It applies the objective to weight+activation formats, though, not to calculation alone. [inference]
- AutoQuantize's grouping (QKV together, gate+up together, all experts of a layer together) is the same unit this project calls a "call site" for a shared kernel launch. It is evidence that per-site decisions need to follow kernel fusion boundaries. [inference]

### Gaps
- AutoQuantize's source (whether `W4A16_NVFP4`, i.e. the same weights with 16-bit activations, can be a candidate beside `NVFP4` W4A4) was not read. If it can, AutoQuantize already does category (c) for NVFP4 weights; see section 4.

---

## 2. Category (b), fixed lists by op type, layer type or architecture

### Takeaway
Every mainstream framework and engine keeps calculation precision through fixed lists: by op type (softmax, norms, routers in fp32), by layer type (sliding-window KV in bf16), or by architecture (this model's router accumulates in fp32). The lists come from developers' experience or from a reference implementation, not from a per-model measurement. Users can override them per layer by hand.

### Cited Findings
- TensorRT 11: "Since 11.0, TensorRT supports only Strongly Typed networks". The model sets each tensor's type, and TensorRT "selects the computational precision for each layer based on tensor types". Matmul and convolution "accumulate in the input type or a wider type, at the whim of the optimizer". To force wider accumulation you cast up with `ICastLayer` around the op. Normalisation has a `compute_precision` attribute. The builder times each implementation and keeps those that "minimize the execution time of the engine", and "Only one tactic can be assigned to each layer" when tactics are pinned through the editable timing cache. [page] — [TensorRT Precision Control](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/precision-control.html)
- TensorRT's accuracy page: "By default, TensorRT chooses to run a layer in a precision that results in optimal performance", which "can result in poor accuracy". It also says "An experimental debug precision tool can help automatically find layers to run with high precision." [page] — [TensorRT Improving Model Accuracy](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/accuracy-builder.html)
- vLLM `--kv-cache-dtype-skip-layers` "leaves the specified layers at the model's native dtype". It takes layer indices or layer-type names such as `sliding_window`, chosen by the user. The docs say sliding-window layers "are more sensitive" but describe no measurement. Hybrid recipes such as `nvfp4_swa_fp8` assign the KV dtype by layer type. [page] — [vLLM quantized KV cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)
- llama.cpp (master, fetched 26 Dec 2026) sets precision through fixed rules in the graph builder. Flash attention gets `ggml_prec_set_acc(cur, GGML_PREC_F32)` for every model. The non-flash `kq` matmul gets `GGML_PREC_BF16` as its minimum accumulator. NVFP4-weight matmuls default to BF16 accumulation "after the NVFP4 default, so that the policy can request a higher precision". The router `ffn_gate_inp` is set to F32 accumulation for architectures with sqrt-softplus gating or `expert_router_f32`, citing the DeepSeek-V4-Flash reference code. Four named architectures (Mistral4, Mellum, Flint, Laguna) get BF16 activations into `ffn_down_exps`, or an amax rescale in place of that. [source] — [llama-graph.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-graph.cpp), [llama-model.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-model.cpp), [llama-arch.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp)
- DeepSeek-V3 FP8 training kept the embedding, output head, MoE gating, normalisation and attention operators at BF16/FP32. This is already in `numeric_floor.md` and `sensitivity_studies.md`. [full, earlier pass] — [arXiv 2412.19437](https://arxiv.org/abs/2412.19437)

### Inferences
- The project's belief ("the most sensitive site sets precision for all") is true of the *defaults* almost everywhere. The exceptions are hand-written per-architecture or per-layer-type rules. Nobody in this category measures where the rule should fall for the model in hand. [inference]
- TensorRT is the one engine where precision is a per-layer property *and* the builder times several implementations per layer. Since strongly typed networks arrived, though, the builder no longer trades accuracy for speed: the user fixes the types, and the builder only picks the fastest tactic within them. [inference from the two TensorRT pages]

### Gaps
- PyTorch autocast's op lists (which ops cast down, which go to fp32) could not be read: the docs pages fetched as redirect stubs and navigation only. The well-known fact that they are fixed op-type lists is not re-cited here. Apex AMP O1/O2 and TensorFlow mixed-precision policies were not read.
- Transformer Engine's `fp8_autocast` per-module exclusions and TensorRT-LLM's `use_fp8_context_fmha` were not read this pass.

---

## 3. Tools that *measure* which layers need high calculation precision

### Takeaway
Polygraphy's precision tool is the closest tool for fixed weights: it searches, by bisection, a linear walk or worst-first, for the layers that must run in fp32 so the engine's outputs pass a tolerance against reference ("golden") outputs. It is an accuracy-repair tool, though. It finds the smallest set to promote. It does not weigh speed per site, and it scores output closeness rather than a whole-model quality measure such as KL on text.

### Cited Findings
- `polygraphy precision`, marked experimental: "The tool works by iteratively marking a subset of the layers in the network in the specified higher precision" (default float32), "Then, it checks the accuracy against golden outputs." Its modes: bisect ("binary search by marking groups of adjacent layers"), linear ("marking layers one at a time") and worst-first ("find the layers that introduce the most error", which needs every layer marked as an output). It reports something like "the first N layers should run in a higher precision". [page, TensorRT 7.2 copy of the README] — [Polygraphy precision README](https://ccoderun.ca/programming/doxygen/tensorrt/md_TensorRT_tools_Polygraphy_polygraphy_tools_precision_README.html)
- Walking Noise injects Gaussian noise (additive, multiplicative or both) into the activations "exclusively at a single layer". It fits a logistic curve of accuracy against noise to get each layer's midpoint μ, where "a larger μ corresponds to more robustness". It doesn't assign precision. Its one allocation experiment repeats sensitive layers more often (repetitions ∝ 1/μ). It runs both with and without noise-aware retraining. [full] — [Walking Noise, arXiv 2212.10430](https://arxiv.org/pdf/2212.10430)
- KVTuner and the Qualcomm SQNR greedy walk (both in `budget_allocation_methods.md`) score per-layer candidates and then score the joint setting end to end. KVTuner does this for KV precision. — [budget_allocation_methods.md, section 1]

### Inferences
- Walking Noise is method-for-method this project's injection step: a known error at one place in the forward pass, a dose-response curve, a per-place tolerance. It measures robustness to *computation* noise (the analog-hardware motive), with the weights left alone in its inference-only runs. What it lacks is the second half: a speed per site and a choice among real kernel forms. [inference]
- Polygraphy proves that an engine vendor ships per-layer promotion found by search for fixed weights. Its objective is the reverse of this project's, though. It starts from everything fast and promotes until the output passes. This project starts from everything exact and demotes where the time is worth it and the text minds least. The two meet at the same frontier only if speed per layer is uniform. [inference]

### Gaps
- The current Polygraphy `debug precision` subcommand (TensorRT 10/11) was not read; only the 7.2-era README was. Whether it now accepts a custom accuracy script was not checked.

---

## 4. Category (c) and (d) in a shipping LLM engine: llama.cpp's per-tensor minimum-precision hints

### Takeaway
**The closest shipping prior art.** By December 2026, llama.cpp/ggml has a per-op, per-tensor "minimum precision" contract. One hint sets the smallest accumulator an implementation may use. A second sets the lowest format to which it may quantise the activations (src1): F32, BF16, F16, Q8 or Q4. Backends read these hints to pick between kernel forms of different exactness. For MXFP4 and NVFP4 weights, CUDA's MMQ has a Q4-activation kernel that uses native FP4 instructions, plus a Q8-activation kernel, and picks per call by the hint. A GGUF can carry a per-tensor list of which tensors may not take 4-bit activations. So "same weights, fast or more exact activation kernel, chosen per call site" exists and ships. **But** the per-site list is copied from the checkpoint maker's per-layer recipe (ModelOpt's `W4A16_NVFP4` vs W4A4 tags) or set by fixed architecture rules. llama.cpp itself measures no tolerance and weighs no speed.

### Cited Findings
- `ggml.h` [TAG_GGML_PREC]: `ggml_prec_set_acc` sets "the minimum required accumulator type for the implementation to use during the compute" (F32 requires F32; BF16 "can accumulate the results in BF16, F32"; F16 "can accumulate the results in F16, F32"). `ggml_prec_set_src` sets "the smallest rank that the implementation can use to internally convert the src[idx] data to". Its examples: "`ggml_prec_set_src(a, GGML_PREC_Q8, 1)`: allows the implementation to quantize F32, BF16, F16 data of src[1] down to GGML_TYPE_Q8_0 ... cannot quantize it down to GGML_TYPE_Q4_0 or GGML_TYPE_NVFP4". The enum, from most to least exact: F32, BF16, F16, Q8, Q4. [source] — [ggml.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/include/ggml.h)
- `llama_prec_policy` holds per-weight-tensor maps `prec_acc` and `prec_src1`, applied to every matmul and expert matmul (`build_lora_mm`, `set_prec_mm_id`). `llama_prec_policy::load` reads the GGUF keys `general.tensor_extra.name` and `general.tensor_extra.prec_a4` (a bool per tensor). Each tensor marked false gets `GGML_PREC_Q8` for its activations, with the comment "tensors that can not use 4-bit activations, keep src1 at higher precision". The code says: "per-tensor activation precision policy". [source] — [llama-model.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-model.cpp), [llama-graph.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-graph.cpp)
- The converter fills that list from the checkpoint's quantisation config. `_tag_prec_a4` walks up a tensor's module path to the nearest per-layer algorithm and, if it is `W4A16_NVFP4`, records `False`, with the comment "W4A16_NVFP4 should not use 4-bit activations". It falls back to the global algorithm. [source] — [conversion/base.py](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/conversion/base.py)
- CUDA MMQ dispatch: "src1 at Q4 uses the native FP4 instructions, which are Blackwell-only". For `GGML_TYPE_MXFP4` and `GGML_TYPE_NVFP4` it runs `mul_mat_q_case<..., GGML_PREC_Q4>` when the hint allows Q4, and the `GGML_PREC_Q8` form otherwise. Every other weight type has only the Q8-activation form. An environment variable `GGML_CUDA_MMQ_PREC` (q4, q8 or auto) "overrides the src1 precision requested by the graph" for every call at once. [source] — [mmq.cu](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cuda/mmq.cu)
- Vulkan reads the same hints. `ggml_vk_src1_prec_allows_q8` returns false for F32, BF16 and F16, which keeps the float-activation pipeline. `ggml_vk_prec_allows_f16acc` allows f16 accumulation unless F32 or BF16 is required, and the matmul pipeline map is chosen with `ggml_prec_get_acc(dst)`. The CPU backend has TODOs to use the hint for a faster F16 path. [source] — [ggml-vulkan.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp), [ggml-cpu.c](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cpu/ggml-cpu.c)
- A 2026 paper on a model that senses its own precision notes that llama.cpp casts activations according to each matrix's weight type, so the activation path is fixed by the file, not adapted. [full] — [arXiv 2611.38324](https://arxiv.org/pdf/2611.38324)

### Inferences
- This is the clearest evidence against "never been tried". An engine with millions of users carries, per weight tensor, a flag that picks a faster, lossier activation kernel or a more exact one for the *same stored weights*, plus a minimum-accumulator flag that backends honour by choosing among pipelines. The dispatch machinery for this project's plan exists, in a widely used engine, as of late 2026. [inference]
- What it lacks is the method this project is building. The flags come from a quantiser's per-layer label or a developer's per-architecture rule. Nothing measures per-site KL, nothing weighs speed, and Q4-vs-Q8 activations is the only real choice, and only for FP4 weights on Blackwell. For GGUF's K- and IQ-types there is a single (Q8-activation) kernel form, so the choice doesn't arise. [inference]
- Commit and PR history for TAG_GGML_PREC could not be read (GitHub API access refused in this session), so when it landed and what its PR discussion says about measured tolerance is unknown. [gap noted below]

### Gaps
- The PR(s) that added `ggml_prec_set_src`, `llama_prec_policy` and `prec_a4`, their dates, and any accuracy measurements in their discussion: not read (the GitHub API was not available here; only raw files on master).
- Whether ModelOpt's AutoQuantize can emit a mixed `NVFP4` / `W4A16_NVFP4` checkpoint, which would make the chain "sensitivity search → per-layer activation precision → llama.cpp per-site kernel choice" complete in practice: not checked.

---

## 5. Approximate computing: per-layer choice of approximate or exact arithmetic units (category d, outside LLMs)

### Takeaway
DNN-accelerator work has assigned an approximate (or exact) multiplier per layer by search over accuracy and power since at least 2019. This is category (d) in hardware: an exact and several approximate implementations of one operation, chosen per layer. It has been done on CNNs and vision transformers, mostly with weight remapping or retraining afterwards, and with simulated, not measured, energy. None of the work read targets LLMs.

### Cited Findings
- ALWANN (ICCAD 2019): each conv layer is mapped to one of a few tiles, and each tile gets one of "all 36 eight-bit multipliers" from EvoApproxLib, so "one approximate multiplier serves several layers". NSGA-II searches accuracy against energy. Energy is estimated as multiplications times average energy per multiplication. Accuracy comes from simulated inference of the whole network: 1,000 CIFAR-10 images during search, then the full validation set. It does not retrain, but it does remap weights per multiplier ("a simple weight updating scheme that compensates the inaccuracy"). ResNet-50: about 30 % multiplier energy saved for about 0.6 % accuracy lost. Whether an exact multiplier is in the library is not stated explicitly. [full] — [ALWANN, arXiv 1907.07229](https://ar5iv.labs.arxiv.org/html/1907.07229)
- TransAxx: four 8-bit multipliers are candidates "for each layer of every target model", with `mul8s_1KV6` "utilized as the accurate multiplier", so the exact unit is one of the options. A Monte Carlo tree search uses reward = accuracy − λ × power, a surrogate accuracy predictor and per-layer sensitivity in its rollout. Final points are re-scored on full ImageNet and then retrained for 5-15 epochs. Models: ViT-S, DeiT-S, Swin-S, GCViT-XXT. About 21 % less power at similar accuracy (within about 1 %) against uniform approximate baselines. [full; the fetch tool flagged Table IV as hard to parse] — [TransAxx, arXiv 2402.07545](https://ar5iv.labs.arxiv.org/html/2402.07545)
- TRAM (2026) trains a continuous multiplier structure per layer together with the weights; θ = 0 would be the exact multiplier. It covers CNNs and ViTs only, with "LLMs" as future work. DeiT-S keeps 76.78 % accuracy at 82.53 % multiplier power (8-bit exact: 79.34 %). [full] — [TRAM, arXiv 2605.08231](https://arxiv.org/html/2605.08231)

### Inferences
- In its *structure*, TransAxx is the closest match to "an exact and a fast form of one op, chosen per site by tolerance and gain": exact multiplier among the candidates, per layer, sensitivity-guided, reward = accuracy − λ × cost. It differs from this project in four ways. The weights are retrained afterwards, so they aren't fixed. The cost is synthesised power, not served time. It runs on ViTs at ImageNet accuracy, not an LLM at KL. And the "kernel" is a hardware multiplier, not a GPU code path. [inference]
- In this field the gain per site is known in advance (multiplier power × multiply count). On a GPU, a faster kernel's gain must be measured served, and it is often zero for memory-bound launches, a point the repository has already recorded. This is the main thing the hardware literature can't lend. [inference]

### Gaps
- AxDNN, LVRM, TFApprox/ApproxTrain and the 2023 approximate-computing survey (arXiv 2307.11128) were found but not read. They are likely more of the same per-layer approximate-unit assignment on CNNs.

---

## 6. HPC and program precision tuning: per-call exact fallback, per-variable precision from sensitivity

### Takeaway
HPC has both halves of the idea, in a different setting. Ozaki-scheme FP64 emulation (cuBLAS ADP) decides *per GEMM call* whether to run an emulated, faster low-precision form or the native exact FP64 kernel, from a cheap conservative bound on the inputs. Program tuners (ADAPT, Precimonious and others) pick precision per variable from a measured or AD-estimated error contribution. Neither works on a neural network's output distribution, and ADP's choice is accuracy-guaranteed, not tolerance-spent.

### Cited Findings
- cuBLAS-style automatic dynamic precision (ADP) for Ozaki-I emulated DGEMM: an Exponent Span Capacity estimate, from per-block max and min exponents, sets the needed slice count, with one bit of margin. "If the slice count remains within a performance-efficient range, the workflow dispatches the emulated GEMM kernel", and "Otherwise, native FP64 GEMM is launched instead". Inf or NaN also send it to native FP64, "guaranteeing correctness". Accuracy is graded offline with Demmel et al.'s BLAS tests (grade A with guardrails). The emulated result is not bit-identical to IEEE FP64 (signed zeros, Inf/NaN propagation, summation order). [full, first 100k of 120k characters] — [arXiv 2511.13778](https://arxiv.org/html/2511.13778v1)
- ADAPT (SC18): "uses algorithmic differentiation to accurately estimate the output error for mixed precision configuration", giving "floating-point precision sensitivity of programs" and "guarantees about the final output error". 1.2× speed-up on LULESH. [abstract] — [ADAPT, SC18](https://sc18.supercomputing.org/proceedings/tech_paper/tech_paper_pages/pap503.html); code at [llnl/adapt-fp](https://github.com/llnl/adapt-fp) (not read)
- CHEF-FP (2023) does floating-point error estimation through Clad's source-transformation AD. Found, not read. — [arXiv 2304.06441](https://arxiv.org/pdf/2304.06441)
- Precimonious, Daisy and FPTuner (delta debugging or optimisation over per-operation precision against an error budget) are summarised in `budget_allocation_methods.md` section 4.

### Inferences
- ADP is a genuine "fast form or exact form, chosen per call" dispatcher in a shipping library. Its signal is per call and data-dependent (exponent span), its goal is to stay exact, and it decides at run time. This project's plan is per site, decided once, and spends a quality budget. They share the dispatch pattern, not the objective. [inference]
- ADAPT/CHEF-FP are the formal analogue of the per-site injection: a first-order sensitivity of the output to each operation's rounding. For an LLM, AD through a 48-layer MoE to a KL would be costly but possible; the injection the project uses is the sampling equivalent. [inference]

### Gaps
- The Ozaki-II (moduli) ADP variant and EmuGEMM (arXiv 2606.25453) were not read.

---

## 7. Dynamic precision per step or token for LLMs, and "fast then verify"

### Takeaway
LLM work in 2024-2026 switches precision at run time, per decoding step or per layer per step, but mostly by switching *weight* precision (DP-LLM, AutoEMatic). The one clear case of same weights with two activation-precision kernels is QSpec: a W4A4 fast kernel drafts and a W4A16 more exact kernel verifies. It switches per draft/verify cycle for the whole model, not per call site.

### Cited Findings
- QSpec: "Only quantization schemes are switched, and no additional weights are incorporated". W4A4 drafts γ = 3 tokens and W4A16 verifies them in one pass. The W4A4 KV entries of accepted tokens are overwritten with "accurate A16 caches". Up to 1.64× and on average 1.38× over W4A16; 1.24× in vLLM at 93-95 % acceptance. There is no formal lossless guarantee: Atom MBPP 42.0 → 40.5, QuaRot HumanEval 45.7 → 47.6. [full] — [QSpec, arXiv 2410.11305](https://arxiv.org/html/2410.11305v3)
- DP-LLM (NeurIPS 2025) chooses each linear layer's *weight* precision per token, a higher or lower any-precision weight. The choice uses a relative-error proxy ‖ΔW x‖, estimated by regression on the input norm or a k = 64 random projection, against a per-layer threshold set from calibration quantiles. Overhead is 1.45 % (Llama-3-8B) and 0.81 % (Phi-3-Medium) on gpt-fast. [full] — [DP-LLM](https://proceedings.neurips.cc/paper_files/paper/2025/file/d56b84c063265da949fe0feb815dcce8-Paper-Conference.pdf)
- AutoEMatic (2026) adapts "the precision of weights, activations, and the KV cache at runtime". A policy "selects each layer's precision at every prefill and decode step" from next-token entropy and each layer's hidden-state update size, with 2-, 4- and 6-bit forms derived from one NVFP4 base. On GB300 it keeps about 90-98 % of NVFP4 decode throughput, with up to 21.7 % better accuracy than NVFP4. [abstract] — [arXiv 2611.10165](https://arxiv.org/abs/2611.10165)

### Inferences
- QSpec is the cleanest proof that a fast and a more exact matmul kernel over *identical weights* can coexist in one LLM engine and be switched at almost no cost. It also proves that the lossy one can carry most of the work if something downstream catches its mistakes. The repository's MTP drafter is the same structure, so a lossy kernel *only inside the draft head* is the same kind of approximation-then-verification. [inference]
- AutoEMatic includes activations and KV per layer per step, which is a dynamic version of category (c). But it changes the weights' effective precision too, and it needs a format family built for it. Only the abstract was read. [inference]

### Gaps
- The full AutoEMatic text was not read; whether weights stay fixed when only activation or KV precision drops is unknown.

---

## 8. Verdict: new, partly done, or done?

### Takeaway
**Partly done.** Each part exists somewhere:
- Per-site injection of computation noise to get tolerances (Walking Noise).
- A per-layer choice between exact and approximate arithmetic units, scored by accuracy against a cost (ALWANN, TransAxx).
- A search that finds which layers must run their calculation in fp32 for fixed weights (Polygraphy).
- A shipping LLM engine that carries per-tensor minimum-precision hints and picks a faster, lossier or a more exact kernel per call for the same weights (llama.cpp/ggml TAG_GGML_PREC, `prec_a4`).
- Per-call exact fallback in HPC (cuBLAS ADP).
- Objectives of served speed under a quality cap (arXiv 2608.28003).

What was **not found** is the combination this project is building. It would measure each call site's tolerance in whole-model KL for an LLM with fixed published weights, and weigh it against each site's *served* time saving. With that, it would decide, across every engine shortcut (activation format, accumulator, intermediates, KV), which sites get the fast form and which the exact one. The belief that "kernels are written once to be lossless and reused, so the most sensitive site sets precision for all" is true of most defaults. It is no longer true of llama.cpp's dispatch, which already lets the precision differ per site; it simply fills those per-site hints from recipes and rules, not measurements.

### Cited Findings
The three closest prior works:
1. **llama.cpp/ggml per-tensor precision policy** (`ggml_prec_set_src` / `ggml_prec_set_acc`, `llama_prec_policy`, GGUF `general.tensor_extra.prec_a4`; CUDA MMQ Q4- vs Q8-activation kernels for FP4 weights). Same weights, two kernel forms of different exactness, chosen per call site. Missing: a measured tolerance and a speed weighting; the flags come from the quantiser's per-layer algorithm or fixed architecture rules. [source] — [ggml.h](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/include/ggml.h), [llama-model.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-model.cpp), [mmq.cu](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cuda/mmq.cu), [conversion/base.py](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/conversion/base.py)
2. **TransAxx** (and ALWANN before it). An exact multiplier and approximate ones as per-layer candidates, sensitivity-guided search, reward = accuracy − λ × power. Missing: fixed weights (it retrains or remaps), LLMs, measured time, KL. [full] — [TransAxx](https://ar5iv.labs.arxiv.org/html/2402.07545), [ALWANN](https://ar5iv.labs.arxiv.org/html/1907.07229)
3. **Polygraphy precision** (with TensorRT's per-layer typed precision). It searches, for a fixed network, which layers' calculation must be promoted to fp32 to pass a tolerance against reference outputs. Missing: per-site speed, a whole-model quality measure, and the demote-where-it-pays direction. [page] — [Polygraphy README](https://ccoderun.ca/programming/doxygen/tensorrt/md_TensorRT_tools_Polygraphy_polygraphy_tools_precision_README.html)

Close runners-up: Walking Noise (the per-layer injection method, no allocation) — [arXiv 2212.10430](https://arxiv.org/pdf/2212.10430); QSpec (same weights, W4A4 vs W4A16 kernels, switched per step) — [arXiv 2410.11305](https://arxiv.org/html/2410.11305v3); arXiv 2608.28003 (served tokens/s under a quality cap, weights changed) — [arXiv 2608.28003](https://arxiv.org/pdf/2608.28003); cuBLAS ADP (per-call exact fallback) — [arXiv 2511.13778](https://arxiv.org/html/2511.13778v1).

### Inferences
- How to describe the work honestly: "the method is new for LLM inference on fixed weights; the mechanism isn't". Credit llama.cpp's precision hints for per-site kernel choice, the approximate-computing work (ALWANN, TransAxx) for per-layer exact-or-approximate selection, and Walking Noise and Polygraphy for per-layer error-injection and promotion searches. [inference]
- One practical lesson from the closest work: llama.cpp has a fast form only where the hardware makes one worth having (native FP4 activations on Blackwell). The repository's equivalent test is rule 13's "show first that it can save 0.3 ms served". Per-site choice matters only at sites where the fast form is measurably faster, and on a memory-bound GPU those are few. [inference]
- If the project wants interoperability, ggml's enum (F32, BF16, F16, Q8, Q4 for activations; F32, BF16, F16 for the accumulator) is a ready vocabulary for writing down a per-site plan. [inference]

### Gaps
- Not searched or not read this pass: Apex AMP, TensorFlow policies, Transformer Engine exclusions, TensorRT-LLM FP8 context FMHA, SGLang per-layer options, FlashAttention-3 FP8 per layer, AxDNN/LVRM/TFApprox, HiFPTuner, Ozaki-II ADP. Nothing in the snippets seen suggests any of them measures per-site tolerance for fixed weights, but that is not shown.
- The search could miss a 2026 workshop paper or engine PR doing exactly this. The strongest place to look next is llama.cpp's PR discussion of TAG_GGML_PREC and ModelOpt's AutoQuantize candidate list (whether W4A16 can be chosen per layer over W4A4 for the same NVFP4 weights).
