# What publishers keep in higher precision in their official low-precision releases

How these notes were made: every Hugging Face file below was opened with a web-fetch tool that passes the page through a small summarising model, so "read the file" means the file itself was the source, but the module names came back through that summariser. Names were checked a second time where a finding mattered most (Qwen3.8, Qwen3.5). Direct download of huggingface.co was blocked in this environment, and the gated Meta Llama 4 and Mistral Large 3 config files could not be opened at all. Dates are when the fetch tool stored its copy (Oct-Dec 2026).

A note that applies to every Hugging Face `fp8` and `compressed-tensors` entry below: these converters only replace linear (matrix) layers. Norm weights, `A_log`, `dt_bias`, `conv1d` (a convolution layer, not a linear one) and token embeddings are never converted whether listed or not. So when a list names them, it is belt and braces; the informative entries are the linear layers that a publisher chose to leave out (routers, small gate projections, attention, shared experts, output layer, MTP projections). This is my reading of how the converters work, not something the files state.

## Summary table across publishers

### Takeaway
Across eleven publishers the same steps are protected almost everywhere: the MoE router, all norms, the token embedding, the output layer, and, in hybrid models, the convolution and the small per-head gate projections of the linear-attention or Mamba layers, with the recurrent state in FP32. The newest releases protect more than the older ones: Qwen3.8 (including Qwen3.8-Flash-Next, the user's base model) keeps all attention, all linear-attention projections, shared experts and hyper-connection weights in BF16 and quantises only routed experts; NVIDIA, Moonshot and OpenAI do the same or close to it.

### Cited Findings

| Release | Low-precision part | Kept higher (exact names) | Precision kept | Source type |
|---|---|---|---|---|
| Qwen3-Next-80B-A3B-Instruct-FP8 | everything else, incl. routed experts, attention q/k/v/o, linear-attn `in_proj_qkvz`, `out_proj`, MTP experts and attention: FP8 E4M3, 128x128 blocks, dynamic activations | `lm_head`; per layer `input_layernorm`, `post_attention_layernorm`, `mlp.gate`, `mlp.shared_expert_gate`; linear-attn `A_log`, `conv1d`, `dt_bias`, `in_proj_ba`, `norm`; full-attn `q_norm`, `k_norm`; `mtp.fc`, `mtp.norm`, `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden`, `mtp.layers.0.mlp.gate`, `mtp.layers.0.mlp.shared_expert_gate`, MTP norms | BF16 (`torch_dtype` bfloat16) | read the file — [config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-FP8/raw/main/config.json) |
| Qwen3-235B-A22B-FP8 | all else, FP8 E4M3 128x128, dynamic | `lm_head`, `mlp.gate`, `input_layernorm`, `post_attention_layernorm` (layers 0-93) | BF16 | read the file — [config](https://huggingface.co/Qwen/Qwen3-235B-A22B-FP8/raw/main/config.json) |
| Qwen3-30B-A3B-GPTQ-Int4 | 4-bit, group 128, symmetric, `desc_act` false | no exclusion list in the config | not stated | read the file — [config](https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4/raw/main/config.json) |
| Qwen3-Coder-Next-FP8 (48 layers, 512 experts, top-10, attention every 4th layer) | all else FP8, 128x128, dynamic | `lm_head`, `model.embed_tokens`, `mlp.gate`, `mlp.shared_expert_gate`, `linear_attn.conv1d`, `linear_attn.in_proj_ba`; no `mtp.*` entries | BF16 | read the file — [config](https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8/raw/main/config.json) |
| Qwen3.5-397B-A17B-FP8 | all else FP8, incl. attention q/k/v/o, linear-attn `in_proj_qkv`, `in_proj_z`, `out_proj`, shared-expert projections | `lm_head`, `embed_tokens`, `mlp.gate`, `mlp.shared_expert_gate`, `linear_attn.conv1d`, `in_proj_a`, `in_proj_b`, `mtp.fc`, `mtp.layers.0.mlp.gate`, `mtp.layers.0.mlp.shared_expert_gate`; `mamba_ssm_dtype` "float32" | BF16; state FP32 | read the file — [config](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/raw/main/config.json) |
| Qwen3.6-35B-A3B-FP8 | as Qwen3.5 | as Qwen3-Next plus `embed_tokens`, `in_proj_a`, `in_proj_b`, and the whole vision encoder; `mamba_ssm_dtype` "float32" | BF16; state FP32 | read the file — [config](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/blob/main/config.json) |
| Qwen3.8-2.4T-A95B-FP8 (92 layers, 512 experts, top-10) | **routed experts only** (and MTP routed experts), FP8 128x128, dynamic | `lm_head`, `embed_tokens`; linear-attn `conv1d`, `in_proj_a`, `in_proj_b`, `in_proj_qkv`, `in_proj_z`, `out_proj`; full-attn `q_proj`, `k_proj`, `v_proj`, `o_proj`; `mlp.gate`; `mlp.shared_expert.gate_proj/up_proj/down_proj`; `mlp.shared_expert_gate`; MTP `fc`, attention, shared expert, router; `mamba_ssm_dtype` "float32" | BF16; state FP32 | read the file — [config](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8/raw/main/config.json) |
| **Qwen3.8-Flash-Next-FP8** (48 layers, 512 experts, top-10, `hc_count` 4, n-gram embedding) | routed experts; **plus the n-gram embedding table, named in `modules_to_convert`** | everything in the Qwen3.8 row, plus `self_attn.indexer.index_qk_proj`, `attn_hyper_connection.{block_inject_weight, input_mix_weight_down, input_mix_weight_up}`, `mlp_hyper_connection.{same three}`, `hyper_connection_mixer.input_mix_weight_down/up`, `ple.conv1d`, `ple.key_proj`, `ple.value_proj`, `mtp.fc_embedding`, `mtp.fc_hidden`, the MTP layer's hyper-connection weights, attention, indexer, shared expert and router; vision encoder | BF16; `mamba_ssm_dtype` "float32" | read the file, twice — [config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/raw/main/config.json) |
| DeepSeek-V3 / V3.1 | FP8 E4M3, 128x128 weight blocks, 1x128 activation tiles, dynamic; V3.1 adds `"scale_fmt": "ue8m0"` | embedding, output head, MoE gating, norms, attention operators (report); no exclusion list in the config | BF16 or FP32 | read the file — [V3.1 config](https://huggingface.co/deepseek-ai/DeepSeek-V3.1/raw/main/config.json); [V3 report](https://arxiv.org/pdf/2412.19437) (read the page) |
| DeepSeek-V4-Flash (`hc_mult` 4, 256 experts, top-6, 1 MTP layer) | routed experts FP4 (MXFP4, QAT); "most other parameters" FP8 128x128 with UE8M0 scales | per a third-party build script: router weight BF16, router bias FP32, compressor `wkv`/`wgate` BF16, indexer `weights_proj` BF16, embeddings and head BF16, norms BF16, `hc_*` FP32; shared experts and attention FP8 | BF16 / FP32 | read the file — [config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json); [card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) (read the page); per-tensor list summary only — [tiny-random mirror](https://huggingface.co/tiny-random/deepseek-v4-fp4-fp8) |
| Kimi-K2-Thinking | routed experts INT4, group 32, symmetric, weight-only (QAT) | `"lm_head"`, `"re:.*self_attn.*"`, `"re:.*shared_experts.*"`, `"re:.*mlp\\.(gate\|up\|gate_up\|down)_proj.*"` (the one dense first layer); `kv_cache_scheme` null | BF16 | read the file — [config](https://huggingface.co/moonshotai/Kimi-K2-Thinking/raw/main/config.json) |
| gpt-oss-120b | MoE experts MXFP4 (4.25 bits a weight) | `"model.layers.*.self_attn"`, `"model.layers.*.mlp.router"`, `"model.embed_tokens"`, `"lm_head"` | BF16 (card silent) | read the file — [config](https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json) |
| GLM-4.6-FP8 | FP8 weights per channel (static), activations per token (dynamic) | `model.embed_tokens`, `lm_head`, `model.norm`, all norms incl. `q_norm`/`k_norm`, q/k/v biases, `mlp.gate` and `mlp.gate.e_score_correction_bias`; MTP layer 92 `eh_proj`, `enorm`, `hnorm`, `shared_head.norm`, `embed_tokens` | BF16 | read the file — [config](https://huggingface.co/zai-org/GLM-4.6-FP8/raw/main/config.json) |
| MiniMax-M2 (all full attention, 3 MTP modules) | FP8 E4M3, 128x128, dynamic | `"gate"`, `"e_score_correction_bias"`, `"lm_head"` | BF16 | read the file — [config](https://huggingface.co/MiniMaxAI/MiniMax-M2/raw/main/config.json) |
| NVIDIA Nemotron-3-Nano-30B-A3B-FP8 (hybrid Mamba-2 + MoE + 6 attention layers) | FP8 weights, activations and KV cache | `lm_head`; attention `q/k/v/o_proj` in layers 5, 12, 19, 26, 33, 42; Mamba `in_proj`/`out_proj` in layers 4, 11, 18, 25, 32, 41 (the Mamba layer just before each attention layer); `conv1d` of every Mamba layer | BF16 | read the file — [hf_quant_config](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8/raw/main/hf_quant_config.json); reason from [report](https://arxiv.org/pdf/2512.20848) (read the page) |
| NVIDIA Nemotron 3 Ultra NVFP4 | routed experts NVFP4; shared experts and Mamba `in_proj`/`out_proj` FP8 per tensor | embeddings, output layer, MTP layers, attention linears, latent MoE, Mamba `conv1d` | BF16; KV FP8; Mamba state FP16 with stochastic rounding | read the page — [NVIDIA blog, 26 Jun 2026](https://developer.nvidia.com/blog/creating-the-nvidia-nemotron-3-ultra-nvfp4-checkpoint-with-nvidia-model-optimizer/) |
| IBM granite-4.0-h-small-FP8 (36 Mamba-2 + 4 attention layers, MoE) | FP8 weights per channel, activations per token dynamic, incl. Mamba projections, attention, experts | router `block_sparse_moe.router.layer` (all 40 layers), `lm_head` | BF16 | read the file — [config](https://huggingface.co/ibm-granite/granite-4.0-h-small-FP8/raw/main/config.json) |
| Mistral-Large-4-1T-A52B-NVFP4 | "NVFP4 MoE experts with FP8 linears" | not stated; FP8 MLA KV cache "needed for this checkpoint" | — | read the page — [card](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4) |
| Meta Llama-4-Maverick FP8 | "BF16 and FP8 quantized weights" | not stated on the card; config gated | — | read the page — [card](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8) |
| Google Gemma 3 / Gemma 4 QAT | Q4_0 | not stated | — | read the page — [Gemma 3 blog](https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/), [Gemma 4 blog](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/) |

### Inferences
- The router is the one step every publisher that names anything protects (Qwen all versions, gpt-oss, GLM, MiniMax, Granite, DeepSeek report, DeepSeek V4 per the third-party list). Where it isn't listed (Kimi, Nemotron), the router in those code bases is probably not a plain linear layer, so the converter wouldn't touch it anyway; that is unconfirmed.
- The output layer is kept in BF16 by every publisher that names it (Qwen, gpt-oss, Kimi, GLM, MiniMax, Granite, NVIDIA, DeepSeek). This is the strongest evidence that the output layer belongs at the strict end of the budget, which matches the repo's own lesson that "the output layer forgives nothing".
- Two directions over time: Qwen moved from protecting only tiny layers (Qwen3, Qwen3-Next, Qwen3.5, Qwen3.6) to quantising only routed experts (Qwen3.8). Kimi, gpt-oss, NVIDIA Ultra and DeepSeek V4 (FP4 only for routed experts) land in the same place. The publishers' implicit rule today is "routed experts take the low precision; everything read by every token stays higher".

### Gaps
- Llama 4 Maverick FP8 and Mistral Large 3 FP8 config files are gated and could not be read; their exclusion lists are unknown here.
- MiniMax-M1 (the hybrid lightning-attention model): no official FP8 release was found. M2 is full attention only.
- Qwen's AWQ/GPTQ releases show no exclusion list, so whether their router and output layer are 4-bit cannot be told from the config.

## Qwen family, including Qwen3.8-Flash-Next (hybrid Gated DeltaNet, MoE with shared expert, MTP)

### Takeaway
Every Qwen FP8 release keeps the router (`mlp.gate`), the shared-expert gate (`mlp.shared_expert_gate`), the norms, the linear-attention convolution and the small decay/beta projections (`in_proj_ba`, later split into `in_proj_a` and `in_proj_b`) in BF16, with the recurrent state in FP32. From Qwen3.8 on, including the official Qwen3.8-Flash-Next-FP8, they also keep every attention and linear-attention projection, the shared expert, the hyper-connection weights, the n-gram conv/key/value projections and the attention indexer in BF16, while the n-gram embedding table itself is explicitly converted to FP8.

### Cited Findings
- Qwen3-Next-80B-A3B-Instruct-FP8: `"activation_scheme": "dynamic"`, `"fmt": "e4m3"`, `"quant_method": "fp8"`, `"weight_block_size": [128, 128]`; about 400 exclusions; linear-attention exclusions are `linear_attn.A_log`, `linear_attn.conv1d`, `linear_attn.dt_bias`, `linear_attn.in_proj_ba`, `linear_attn.norm` on the 36 linear layers; full-attention layers keep only `q_norm` and `k_norm`. `linear_conv_kernel_dim` 4. Read the file — [config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-FP8/raw/main/config.json)
- Qwen3-Coder-Next-FP8: 48 layers, `num_experts` 512, `num_experts_per_tok` 10, `shared_expert_intermediate_size` 512, `full_attention_interval` 4; exclusions `lm_head`, `model.embed_tokens`, `mlp.gate`, `mlp.shared_expert_gate`, `linear_attn.conv1d`, `linear_attn.in_proj_ba`; no MTP entries and no `mamba_ssm_dtype`. Read the file — [config](https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8/raw/main/config.json)
- Qwen3.5-397B-A17B-FP8: layer 0 keeps only `linear_attn.conv1d`, `linear_attn.in_proj_a`, `linear_attn.in_proj_b`, `mlp.gate`, `mlp.shared_expert_gate`; layer 3 (full attention) only `mlp.gate`, `mlp.shared_expert_gate`; attention, `in_proj_qkv`, `in_proj_z`, `out_proj` and shared-expert projections are not excluded, so they are FP8. `"mamba_ssm_dtype": "float32"`. Read the file — [config](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/raw/main/config.json)
- Qwen3.5-35B-A3B-FP8 card: "fine-grained fp8 quantization with block size of 128", "its performance metrics are nearly identical to those of the original model"; MTP "trained with multi-steps", served with `qwen3_next_mtp` and 2 speculative tokens in vLLM. Read the page — [card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8)
- Qwen3.6-35B-A3B-FP8: adds `model.embed_tokens` and the whole vision encoder to the exclusions; `mtp_num_hidden_layers` 1; `"mamba_ssm_dtype": "float32"`. Read the file — [config](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/blob/main/config.json)
- Qwen3.8-2.4T-A95B-FP8, layer 0 (linear attention), verbatim: `linear_attn.conv1d`, `linear_attn.in_proj_a`, `linear_attn.in_proj_b`, `linear_attn.in_proj_qkv`, `linear_attn.in_proj_z`, `linear_attn.out_proj`, `mlp.gate`, `mlp.shared_expert.down_proj`, `mlp.shared_expert.gate_proj`, `mlp.shared_expert.up_proj`, `mlp.shared_expert_gate`. Layer 3 (full attention): `mlp.gate`, the three shared-expert projections, `mlp.shared_expert_gate`, `self_attn.k_proj`, `o_proj`, `q_proj`, `v_proj`. No `mlp.experts` entry anywhere. Read the file — [config](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8/raw/main/config.json)
- **Qwen3.8-Flash-Next-FP8** (`hc_count` 4, `hc_lowrank` 320, `ngram_size` 3, `ngram_vocab_size_base` 20000000, `heads_per_ngram` 8, `ple_layer_ids` [2], `ple_embed_dim` 2560, 48 layers, 512 experts, top-10, `mamba_ssm_dtype` "float32"): `"modules_to_convert": ["ple.ple_embedding.ngram_embedding"]`; per layer it keeps in BF16 `attn_hyper_connection.block_inject_weight`, `attn_hyper_connection.input_mix_weight_down`, `attn_hyper_connection.input_mix_weight_up`, the same three for `mlp_hyper_connection`, the six linear-attention projections and `conv1d`, `self_attn.indexer.index_qk_proj` and `q/k/v/o_proj`, `mlp.gate`, the shared expert and its gate; also `hyper_connection_mixer.input_mix_weight_down/up`, `ple.conv1d`, `ple.key_proj`, `ple.value_proj`, `model.language_model.embed_tokens`, `lm_head`. No routed-expert entry. Read the file — [config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/raw/main/config.json)
- Qwen3.8-Flash-Next blog (27 Aug 2026): three of four layers Gated DeltaNet, the rest global attention with Qwen Sparse Attention (QSA), MTP also uses QSA; "Gated Residual" widens the residual to four branches; n-gram embedding adds 51B lookup parameters that "can be held in host memory and prefetched asynchronously"; "the Residual State supports FP8 storage, further reducing memory-access overhead"; AdamW (not Muon) for embeddings, the MoE router and the low-rank Gated Residual parameters. Read the page — [Alibaba Cloud blog](https://www.alibabacloud.com/blog/603501)

### Inferences
- For the user's model the publisher's own FP8 release is the closest evidence available: Qwen treats the routed experts as the only calculation that may run at 8 bits. The hyper-connection mixing weights, every attention and DeltaNet projection, the shared expert, the router and the indexer projection are treated as needing BF16. The n-gram table, which is a lookup, not a calculation, is the one other thing they let go to FP8.
- The residual state (the four streams) "supports FP8 storage" per the blog, while the weights that mix those streams stay BF16. These are two different things: storing the stream in FP8 between layers is allowed by the publisher; computing the mix in low precision is not shown to be.
- The step from Qwen3.5/3.6 (attention and DeltaNet projections in FP8) to Qwen3.8 (all in BF16) may reflect the larger hyper-connected model being more sensitive, or a change of policy; no Qwen text gives the reason.
- `in_proj_a`/`in_proj_b` (the per-head decay and write-strength gates of Gated DeltaNet) are kept in BF16 in every Qwen hybrid release, while `in_proj_qkv` was FP8 until 3.8. That suggests the decay and beta gates are the most sensitive part of a DeltaNet layer: they set how fast the state forgets, and an error there compounds over the whole sequence. This is inference.

### Gaps
- No official FP8 config could be opened for a Qwen3.8-Flash-Next Coder variant (the fetch failed); the base Flash-Next FP8 is used as the nearest.
- Qwen gives no stated reason for any exclusion, and no KV-cache dtype for any of these releases.
- Whether the Qwen3.8 FP8 release stores the residual state in FP8 in practice (the config has no such field) is not stated.

## DeepSeek V3 / V3.1 / V4 (MoE, MTP, and in V4 four-stream hyper-connections)

### Takeaway
DeepSeek's V3 report is the clearest written rule: the embedding, output head, MoE gating, norms and attention operators keep BF16 or FP32, and matrix products accumulate in FP32 every 128 elements. V4 puts routed experts in MXFP4 by quantisation-aware training and nearly everything else in block FP8, and its KV cache stores the rotary dimensions in BF16 and the rest in FP8.

### Cited Findings
- V3 report: it will "maintain the original precision (e.g., BF16 or FP32)" for the embedding module, output head, MoE gating modules, normalisation operators and attention operators; master weights, weight gradients and optimizer states in higher precision (AdamW moments BF16, master weights and gradients FP32). Read the page — [arXiv 2412.19437](https://arxiv.org/pdf/2412.19437)
- V3 scaling: activations on a "1x128 tile basis (i.e., per token per 128 channels)", weights on a "128x128 block basis"; E4M3 on all tensors; scales computed online from the max absolute value of each tile or block; scales are an integral power of 2 for some activations; a custom E5M6 format for the inputs of the linear layers after attention; MoE dispatch in FP8, MoE combine in BF16. Read the page — [arXiv 2412.19437](https://arxiv.org/pdf/2412.19437)
- V3 accumulation: limited tensor-core accumulation "results in a maximum relative error of nearly 2%" for random matrices at K = 4096; partial sums are promoted to FP32 registers on CUDA cores every N_C = 128 elements. FP8 training loss stayed within 0.25 % relative of BF16. Read the page — [arXiv 2412.19437](https://arxiv.org/pdf/2412.19437)
- V3 report says nothing about the MTP module's precision; the MTP module shares the embedding and output head with the main model. Read the page — [arXiv 2412.19437](https://arxiv.org/pdf/2412.19437)
- V3.1 config: `"quant_method": "fp8"`, `"fmt": "e4m3"`, `"weight_block_size": [128, 128]`, `"activation_scheme": "dynamic"`, `"scale_fmt": "ue8m0"`; no exclusion list (DeepSeek's own loader decides); `num_nextn_predict_layers` 1, 256 routed experts, top-8, sigmoid scoring with `noaux_tc`. Read the file — [config](https://huggingface.co/deepseek-ai/DeepSeek-V3.1/raw/main/config.json)
- V4-Flash config: same FP8 block settings with `"scale_fmt": "ue8m0"` plus `"expert_dtype": "fp4"`; `"hc_mult": 4`, `"hc_sinkhorn_iters": 20`; 256 experts, top-6, 1 shared expert, `num_nextn_predict_layers` 1; indexer `index_topk` 512. Read the file — [config](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json)
- V4 card: "MoE expert parameters use FP4 precision; most other parameters use FP8." Tensor types present: BF16, I64, F32, F8_E4M3, I8. Read the page — [card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
- V4 report: FP4 QAT "for MoE expert weights and the indexer QK path"; format MXFP4 in 1x32 sub-blocks inside 128x128 FP8 blocks; "our FP4-to-FP8 dequantization is lossless" because E4M3 has two more exponent bits than E2M1, provided the ratio of largest to smallest sub-block scale stays under a threshold; indexer scores quantised "from FP32 to BF16" with 99.7 % recall of the chosen KV entries. Read the page — [V4 report](https://huggingface.co/papers/2606.19348.md)
- Per-tensor list for V4 (from the build script of a randomly initialised copy, not from DeepSeek): routed experts FP4; shared experts FP8; attention projections FP8; attention compressor `wkv`/`wgate` BF16, `ape` F32; indexer `wq_b` FP8, `weights_proj` BF16; router weight BF16, bias F32; embeddings and head BF16; MTP `e_proj`/`h_proj` FP8; norms BF16; `hc_*` F32. Summary only — [tiny-random/deepseek-v4-fp4-fp8](https://huggingface.co/tiny-random/deepseek-v4-fp4-fp8)

### Inferences
- DeepSeek V4 is the only other publisher with four-stream hyper-connections; per the third-party list, its hyper-connection parameters are FP32, stricter even than Qwen3.8's BF16. If true, both publishers treat the stream mixing as a step to keep precise.
- DeepSeek's 2 % error figure at K = 4096 is the publisher's own measure of what low-precision accumulation costs; it is the reason to keep FP32 sums in any of our kernels whose inner length is in the thousands.

### Gaps
- DeepSeek's own inference code for V4 was not read, so the per-tensor V4 list rests on a third party.
- No DeepSeek text states the router or MTP precision for V4 directly.

## Moonshot Kimi K2-Thinking INT4

### Takeaway
Only the routed experts are INT4; attention, the shared expert, the dense first layer and the output layer stay BF16, and the KV cache is not quantised.

### Cited Findings
- Config: weights `"num_bits": 4`, `"group_size": 32`, `"strategy": "group"`, `"symmetric": true`, `"type": "int"`, activations none; ignore `"lm_head"`, `"re:.*self_attn.*"`, `"re:.*shared_experts.*"`, `"re:.*mlp\\.(gate|up|gate_up|down)_proj.*"`; `"kv_cache_scheme": null`; `first_k_dense_replace` 1, `num_nextn_predict_layers` 0. Read the file — [config](https://huggingface.co/moonshotai/Kimi-K2-Thinking/raw/main/config.json)
- Card: QAT in post-training applying "INT4 weight-only quantization to the MoE components"; "All benchmark results are reported under INT4 precision"; roughly 2x faster generation. Read the page — [card](https://huggingface.co/moonshotai/Kimi-K2-Thinking)

### Inferences
- The last regex matches the dense layer-0 MLP but not `mlp.experts.N.gate_proj`, so routed experts alone are 4-bit. The shared expert being kept in BF16 is a deliberate choice: it is read by every token, like attention.
- K2-Thinking ships no MTP layer, so it says nothing about draft heads.

### Gaps
- Moonshot gives no reason for the exclusions.

## OpenAI gpt-oss MXFP4

### Takeaway
MXFP4 is used for the MoE expert weights only; attention, the router, the embedding and the output layer are listed as not converted.

### Cited Findings
- Config: `"modules_to_not_convert": ["model.layers.*.self_attn", "model.layers.*.mlp.router", "model.embed_tokens", "lm_head"]`, `"quant_method": "mxfp4"`; 128 experts, 4 a token; layers alternate sliding window (128) and full attention. Read the file — [config](https://huggingface.co/openai/gpt-oss-120b/raw/main/config.json)
- Model card: "We post-trained the models with quantization of the MoE weights to MXFP4 format", "quantized to 4.25 bits per parameter", "The MoE weights are responsible for 90+% of the total parameter count". Read the page — [arXiv 2508.10925](https://arxiv.org/pdf/2508.10925)

### Inferences
- 4.25 bits is 4-bit values plus one 8-bit shared scale per 32 values, which is the MXFP4 layout (E8M0 scale). This is the standard format definition, not stated in the card.

### Gaps
- The card does not say whether the training was quantisation-aware, nor the attention-sink precision.

## Zhipu GLM-4.6 and MiniMax-M2 FP8

### Takeaway
Both keep only the router (and its bias), norms, embeddings and output layer in BF16; GLM also keeps the MTP layer's combining projection `eh_proj` and its norms in BF16 while quantising the MTP layer's attention and experts.

### Cited Findings
- GLM-4.6-FP8: compressed-tensors, weights 8-bit `"strategy": "channel"`, `"dynamic": false`; activations 8-bit `"strategy": "token"`, `"dynamic": true`; ignore `model.embed_tokens`, `lm_head`, `model.norm`, all layernorms, `q_norm`/`k_norm`, q/k/v biases, `mlp.gate`, `mlp.gate.e_score_correction_bias`, and for the MTP layer 92 `eh_proj`, `enorm`, `hnorm`, `shared_head.norm`, `embed_tokens`; `num_nextn_predict_layers` 1, `first_k_dense_replace` 3. Read the file — [config](https://huggingface.co/zai-org/GLM-4.6-FP8/raw/main/config.json)
- MiniMax-M2: `"fmt": "float8_e4m3fn"`, dynamic, 128x128 blocks; `modules_to_not_convert` `"gate"`, `"e_score_correction_bias"`, `"lm_head"`; `"use_mtp": true`, `"num_mtp_modules": 3`; every layer full attention. Read the file — [config](https://huggingface.co/MiniMaxAI/MiniMax-M2/raw/main/config.json)

### Inferences
- The router's correction bias is listed separately by both, which suggests it is stored as a separate parameter that a careless converter could touch; both publishers make sure it isn't.

### Gaps
- No official FP8 of the hybrid MiniMax-M1 (lightning attention) was found.

## Hybrid Mamba models: NVIDIA Nemotron 3 and IBM Granite 4

### Takeaway
NVIDIA's own sensitivity analysis kept the attention layers, the Mamba layer feeding each attention layer, and every Mamba convolution in BF16, and in Nemotron 3 Ultra also the MTP layers, embeddings, output layer and latent-MoE projections; the Mamba state is kept at FP16 with stochastic rounding there. IBM's Granite FP8 quantises nearly everything, keeping only router and output layer.

### Cited Findings
- Nemotron 3 Nano FP8 report: "self-attention layers (6 out of 52 layers for Nemotron 3 Nano) are the most sensitive components"; "the Mamba layers that feed into the self-attention layers were found to be sensitive"; "Conv1D within all the Mamba layers are kept in BF16"; "The model weights, activations, and KV cache are quantized to FP8"; "approximately 99% median accuracy recovery". Read the page — [arXiv 2512.20848](https://arxiv.org/pdf/2512.20848)
- Nemotron 3 Nano FP8 file: `"quant_algo": "FP8"`, `"kv_cache_quant_algo": "FP8"`; excludes `lm_head`, `mixer.in_proj`/`mixer.out_proj` in layers 4, 11, 18, 25, 32, 41, `mixer.q_proj/k_proj/v_proj/o_proj` in layers 5, 12, 19, 26, 33, 42, `mixer.conv1d` in all Mamba layers. Read the file — [hf_quant_config](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8/raw/main/hf_quant_config.json)
- Nemotron 3 Ultra NVFP4 (26 Jun 2026): BF16 for embeddings, output layer, MTP layers, attention linears, latent MoE and Mamba `conv1d`; NVFP4 for routed experts; FP8 per-tensor for shared experts and Mamba mixer linears; KV cache FP8 (baseline BF16); Mamba SSM cache FP16 with stochastic rounding (baseline FP32); NVFP4 is E2M1 in 16-wide blocks with E4M3 block scales and an FP32 tensor scale; "four-over-six" per-block choice for routed experts; per-layer formats searched under a bit budget, 5.03 effective bits chosen; 98.5 % median recovery against BF16. Read the page — [NVIDIA blog](https://developer.nvidia.com/blog/creating-the-nvidia-nemotron-3-ultra-nvfp4-checkpoint-with-nvidia-model-optimizer/)
- Granite-4.0-H-small-FP8: weights 8-bit per channel static, activations 8-bit per token dynamic, targets `Linear` and `GraniteMoeHybridParallelExpertsLinear`; ignore only `block_sparse_moe.router.layer` (40 layers) and `lm_head`; no state dtype field. Read the file — [config](https://huggingface.co/ibm-granite/granite-4.0-h-small-FP8/raw/main/config.json)
- NVIDIA's DeepSeek-V4-Flash-NVFP4: "Only the weights and activations of the linear operators within transformer blocks in MoE are quantized"; GPQA Diamond 0.894 to 0.891, AA-LCR 0.658 to 0.655. Read the page — [card](https://huggingface.co/nvidia/DeepSeek-V4-Flash-NVFP4)

### Inferences
- NVIDIA's finding that the layer just before each attention layer is sensitive is a placement rule, not a type rule: error that enters the input of a full-attention layer is read by every later position. For the user's model (attention every fourth layer) the same would point at the DeltaNet layers 2, 6, 10, … as the ones to treat most carefully. This is inference from a different architecture.
- Granite and NVIDIA disagree on how much a hybrid model can take at FP8 (Granite: all Mamba and attention projections FP8). Granite publishes no accuracy comparison in the config, so the two can't be weighed here.

### Gaps
- The Nemotron 3 Nano Mamba state precision is not stated; router precision is not stated for Nemotron.

## Gemma QAT, Llama 4 and Mistral

### Takeaway
None of these publishers says per tensor what stays higher; only formats and headline quality are given.

### Cited Findings
- Gemma 3 QAT: about 5,000 QAT steps with the unquantised checkpoint's probabilities as targets; "We reduce the perplexity drop by 54% (using llama.cpp perplexity evaluation) when quantizing down to Q4_0". Read the page — [Google blog](https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/)
- Gemma 4 QAT (5 Jun 2026): QAT applied to Q4_0 for all models; a new format for the E2B/E4B mobile models; the post says compression "focused" on "the model's vocabulary list and its short-term memory" (embeddings and KV cache) and describes a "targeted 2-bit quantization" with core reasoning layers kept "at higher precision", without bit widths per part. Read the page — [Google blog](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/)
- Llama 4: Maverick "is released as both BF16 and FP8 quantized weights"; Scout "can fit within a single H100 GPU with on-the-fly int4 quantization"; "all reported evaluations and testing were conducted on bf16 models". Read the page — [card](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8)
- Mistral Large 4: "NVFP4 MoE experts with FP8 linears"; "FP8 KV cache for the MLA layers, needed for this checkpoint"; "NvFP4 checkpoint matches FP8 behaviour". Read the page — [card](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4)

### Inferences
- Mistral follows the same split as NVIDIA and DeepSeek V4: 4-bit for routed experts, 8-bit for the rest.

### Gaps
- The Gemma 4 wording on "2-bit" is ambiguous from the post alone; the model files were not read.
- Llama 4 and Mistral Large 3 config files were gated and not read.

## KV cache and recurrent state

### Takeaway
Publishers who ship a quantised KV cache use FP8 (NVIDIA, Mistral, DeepSeek V4 for non-rotary dimensions); Qwen and Moonshot state none. Every Qwen hybrid release keeps the DeltaNet state in FP32; NVIDIA lets the Mamba state go to FP16 only with stochastic rounding.

### Cited Findings
- Qwen3.5-397B, Qwen3.6-35B, Qwen3.8-2.4T and Qwen3.8-Flash-Next FP8 all carry `"mamba_ssm_dtype": "float32"`. Read the files — [3.5](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/raw/main/config.json), [3.6](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/blob/main/config.json), [3.8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8/raw/main/config.json), [Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/raw/main/config.json)
- Qwen3-Next and Qwen3-Coder-Next FP8 configs have no state-dtype field. Read the files — [Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-FP8/raw/main/config.json), [Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8/raw/main/config.json)
- DeepSeek V4: "BF16 precision is used for the rotary positional embedding (RoPE) dimensions", "FP8 precision is applied to the remaining dimensions", nearly halving the KV cache against BF16. Read the page — [V4 report](https://huggingface.co/papers/2606.19348.md)
- Nemotron 3 Nano FP8 ships `"kv_cache_quant_algo": "FP8"`; Nemotron 3 Ultra uses FP8 KV and FP16 Mamba state with stochastic rounding. Read the file/page — [hf_quant_config](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8/raw/main/hf_quant_config.json), [blog](https://developer.nvidia.com/blog/creating-the-nvidia-nemotron-3-ultra-nvfp4-checkpoint-with-nvidia-model-optimizer/)
- Kimi-K2-Thinking: `"kv_cache_scheme": null`. Read the file — [config](https://huggingface.co/moonshotai/Kimi-K2-Thinking/raw/main/config.json)
- Mistral Large 4 NVFP4 needs FP8 MLA KV. Read the page — [card](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4)

### Inferences
- The FP32 state in every Qwen DeltaNet release is the publisher's statement that the recurrent state is not a place to save precision, even in an FP8 release.
- DeepSeek keeping the rotary dimensions in BF16 is a specific rule worth carrying over: position information is the part of a key that low precision damages first.

### Gaps
- No Qwen release states a KV-cache dtype.

## Scaling and accumulation details stated by publishers

### Takeaway
Block FP8 with 128x128 weight blocks and dynamic per-token, per-128-channel activation scales is the common form (Qwen, DeepSeek, MiniMax); DeepSeek and its descendants use power-of-two (UE8M0) scales; 4-bit formats use 32-value (MXFP4, Kimi INT4) or 16-value (NVFP4) groups.

### Cited Findings
- Qwen, MiniMax, DeepSeek: 128x128 weight blocks, dynamic activations; Qwen3.8 adds `"weight_per_tensor": false`, `"act_per_tensor": false`. Read the files — [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B-FP8/raw/main/config.json), [MiniMax-M2](https://huggingface.co/MiniMaxAI/MiniMax-M2/raw/main/config.json), [DeepSeek-V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1/raw/main/config.json)
- DeepSeek V3.1/V4: `"scale_fmt": "ue8m0"`. Read the files — [V3.1](https://huggingface.co/deepseek-ai/DeepSeek-V3.1/raw/main/config.json), [V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/raw/main/config.json)
- GLM and Granite: per-channel static weight scales, per-token dynamic activation scales. Read the files — [GLM-4.6-FP8](https://huggingface.co/zai-org/GLM-4.6-FP8/raw/main/config.json), [Granite](https://huggingface.co/ibm-granite/granite-4.0-h-small-FP8/raw/main/config.json)
- DeepSeek V3: FP32 promotion every 128 elements; near 2 % maximum relative error without it at K = 4096. Read the page — [arXiv 2412.19437](https://arxiv.org/pdf/2412.19437)
- DeepSeek V4: cross-rank gradient sums done "in FP32" "to avoid accumulation errors introduced by low-precision adders". Read the page — [V4 report](https://huggingface.co/papers/2606.19348.md)

### Inferences
- No publisher accumulates in less than FP32 in what it describes; FP32 sums are the floor every one of them assumes.

### Gaps
- Qwen states no accumulation precision.

## MTP / draft heads

### Takeaway
Publishers disagree: Qwen3-Next and Qwen3.5 quantise the MTP layer's experts and attention to FP8 but keep its combining projection (`mtp.fc`) and norms BF16; Qwen3.8 keeps everything in the MTP layer BF16 except its routed experts; NVIDIA keeps whole MTP layers BF16; GLM keeps only `eh_proj` and norms BF16.

### Cited Findings
- Qwen3-Next FP8: MTP exclusions only `mtp.fc`, norms, `mtp.layers.0.mlp.gate`, `mtp.layers.0.mlp.shared_expert_gate`, q/k norms. Read the file — [config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-FP8/raw/main/config.json)
- Qwen3.5-397B FP8: `mtp.fc`, `mtp.layers.0.mlp.gate`, `mtp.layers.0.mlp.shared_expert_gate` only. Read the file — [config](https://huggingface.co/Qwen/Qwen3.5-397B-A17B-FP8/raw/main/config.json)
- Qwen3.8-Flash-Next FP8: `mtp.fc_embedding`, `mtp.fc_hidden`, the MTP hyper-connection mixer and per-layer hyper-connection weights, `mtp.layers.0.self_attn.{q,k,v,o}_proj` and `indexer.index_qk_proj`, the MTP shared expert, router and shared-expert gate. Read the file — [config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/raw/main/config.json)
- Nemotron 3 Ultra NVFP4: MTP layers BF16. Read the page — [blog](https://developer.nvidia.com/blog/creating-the-nvidia-nemotron-3-ultra-nvfp4-checkpoint-with-nvidia-model-optimizer/)
- GLM-4.6 FP8: MTP `eh_proj`, `enorm`, `hnorm`, `shared_head.norm`, `embed_tokens` BF16; rest of the MTP layer FP8. Read the file — [config](https://huggingface.co/zai-org/GLM-4.6-FP8/raw/main/config.json)
- DeepSeek V4: MTP `e_proj`/`h_proj` FP8 per a third-party script. Summary only — [tiny-random mirror](https://huggingface.co/tiny-random/deepseek-v4-fp4-fp8)
- MiniMax-M2: three MTP modules, none excluded by name. Read the file — [config](https://huggingface.co/MiniMaxAI/MiniMax-M2/raw/main/config.json)

### Inferences
- The draft head can only change speed (acceptance), not the verified text, which may be why publishers are less consistent here. The one part nearly all of them keep precise is the projection that joins the embedding and the hidden state (`mtp.fc`, `fc_embedding`/`fc_hidden`, `eh_proj`), DeepSeek V4 excepted.

### Gaps
- No publisher reports draft acceptance with and without its quantisation.
