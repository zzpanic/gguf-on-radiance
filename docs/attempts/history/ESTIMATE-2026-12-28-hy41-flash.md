# Hy4.1-flash IQ2_XXS (ISTA-DASLab GSQ-RCO) on one R9700: an estimate

28 December 2026. Worked out on paper: no download, no card run, no build. Hugging Face could not be reached from the shell (the proxy
refused it), so the model card, file list and allocation file were read through a fetch tool's summaries of stored copies from 27 December.
Every figure from those pages is the publisher's. The sums are in [estimate_hy41_iq2_xxs.py](estimate_hy41_iq2_xxs.py)
(`python3 -I docs/attempts/history/estimate_hy41_iq2_xxs.py`). Repository facts are from commit `a0e428d`.

## The short answer

- **About 45 tok/s for one request without drafting (31-55), about 55 with a shallow draft (33-78).** That is 40-50 % of the Coder's 118.4.
- **It doesn't fit on the card.** 43.7 GB of weights against 32 GiB: about 15 GiB of experts would sit in system RAM and be copied over
  PCIe 3.0 when needed, as with Flash-Next IQ3_XXS and IQ3_S. The 127 GB Engram table stays on the drive.
- **What dominates is the part read every step, not the experts:** about 6 GB of attention and other always-used weights a token, half
  as much again as the Coder's whole step (4.1 GB). Several of those tensors are BF16 as published. Expert copies come second, about 3-8 ms a step.
- **Radiance has the architecture, but not for GGUF.** Stock 2.13.0 serves Hy4-Flash (Engram, the four-stream residual, MLA attention,
  DFly2 drafting) from its own packs. Hy4.1 keeps the same backbone; only the drafter changed (DFly2.1). Serving ISTA's GGUF needs a GGUF
  plugin like `qwen4exp_gguf`, a new `q1_0` expert kernel, and a `q8_0` dense path.
- **ISTA's scores for this build are close to the original's** on three reasoning and coding tests (below). No KL, and no agent-task scores yet.
  Two public BF16 recordings exist to score it against (section 8).

## 1. What ISTA published

Repository [ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF), latest commit `c7fc5b4f7cb8`
("Rename the K-quants to Q2_K_XL and Q3_K_S"). Base: Tencent's [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash), weights released
24 December 2026. Licence: Tencent Hy License 1.0 (Apache 2.0 with extra terms for very large services).

| File | bpw | Size | On the card (`-ngl 99`, ISTA's figure) |
|---|---|---|---|
| IQ2_XXS | 2.25 | 44.41 GB | 43.66 GB |
| IQ2_S | 2.75 | 54.10 GB | 53.36 GB |
| Q2_K_XL | 3.00 | 58.93 GB | 58.19 GB |
| Q3_K_S | 3.50 | 68.67 GB | 67.92 GB |
| Engram table, BF16, shared by all builds | | 126.72 GB | none: memory-mapped from the drive |
| DFly2.1 draft, BF16 or Q8_0 | | 1.71 or 0.91 GB | |
| Vision projector, BF16 or Q8_0 | | 1.04 or 0.78 GB | |

IQ2_XXS is the smallest build. Same method as the Flash-Next files we serve (GSQ for each tensor, RCO for the mix of types); no experts were
pruned. The token embedding (0.74 GB) is BF16 in every build.

**IQ2_XXS's types** (the allocation file, 1,380 tensors, measured 2.2503 bpw):

| Part | Types |
|---|---|
| Routed experts, gate and up (41 layers) | **q1_0 10**, iq2_xxs 16, iq2_xs 10, iq2_s 4, iq3_xxs 1 |
| Routed experts, down | **q1_0 7**, iq2_xxs 16, iq2_xs 9, iq2_s 8, iq3_xxs 1 |
| Attention gate and output (84) | iq4_xs 59, q4_K 25 |
| Attention `q_b` (42), shared experts (123) | q8_0 |
| Attention `q_a`, `kv_a`, `k_b`, `v_b`; latent in and out of the experts; the dense FFN of layer 0 | bf16 |
| Output layer | iq3_s |
| Embedding, Engram table | bf16 |

The first layers lean on `q1_0` (1.125 bpw): gate and up in layers 1-4, 6, 11, 13 and 14 are `q1_0`, and so are their downs in most of them.

## 2. The model's shape

From Tencent's model card and a comparison of the two configs (same `text_config` as Hy4-Flash; only the drafter differs):
42 layers (1 dense, 41 MoE), hidden size 3,072. Experts: 512 a layer, **16 active** plus one shared, each working in a 1,536-wide latent
(1,536 x 1,536 matrices). Attention: MLA, 12 sparse layers (up to 2,048 chosen tokens) and 30 sliding-window layers (512 tokens). Engram
lookups at layers 1, 11, 21 and 31. Four residual streams. 1M context.

**Check of the shapes:** with these sizes the sum gives 155.0 billion weights (ISTA: 155.2) and 43.2 GB (ISTA: about 42.9 without the
embedding), so the byte counts below should be within a few per cent. The shared expert's width isn't published; 1,536 is assumed.

**Read every decode step** (one token row):

| Part | GB |
|---|---|
| Routed experts, 16 x 41 | 1.16 |
| Attention gate and output (iq4_xs, q4_K) | 1.96 |
| Attention `q_a`, `kv_a`, `k_b`, `v_b` (bf16) | 1.47 |
| Latent in and out of the experts (bf16) | 0.77 |
| Attention `q_b` (q8_0) | 0.64 |
| Shared expert (q8_0) | 0.62 |
| Dense FFN, layer 0 (bf16) | 0.25 |
| Output layer (iq3_s), Engram projections | 0.24 |
| **Total** | **7.1** |

The Coder reads 5.1 GB at one row, of which 1.0 GB experts. Hy4.1's experts read little; its trunk reads a lot.

## 3. Fit

| On the card | GiB |
|---|---|
| Everything but the routed experts | 5.5 |
| DFly2.1 draft (q8_0) | 0.8 |
| KV cache for one 256K request (int8, about 8.4 KB a token, sparse layers only) | 2.0 |
| Workspace and buffers (assumed; Flash-Next leaves about 10 GiB beside its dense weights) | 3-5 |
| **Room for experts** | **about 19.6 of 34.7** |

So about 56 % of the expert bytes stay on the card and **about 15 GiB go to the host pool**, between Flash-Next IQ3_XXS (about 46 % on the
card) and IQ3_S (38 %). The embedding can sit in host memory too. The test host's 39 GiB of RAM holds the pool, but leaves little page cache
for the Engram table, so most Engram lookups would be reads from the drive. Disk: 171 GB for the GGUF and the Engram table, more if a pack copies the table.

## 4. Kernels

| Type | Where | Our kernel today |
|---|---|---|
| iq2_s, iq3_xxs experts | 30 tensors | int8 kernels, tuned on the Coder |
| iq2_xxs, iq2_xs experts | 77 tensors | int8 kernels, **right but never tuned** (64 % of memory speed on the bench, `G4R_I8_BITS` written) |
| **q1_0 experts** | 27 tensors | **none.** A new block type (128 signs and an f16 scale), close to our `q2_0` kernel; all five places in LESSONS.md |
| iq4_xs, q4_K dense | attention gate and output | pair forms (`IQ4DOT`, `FACT`); `GV_I8` for q4_K |
| **q8_0 dense** | `q_b`, shared experts, 1.26 GB a step | **none in our plugin**; check whether stock's GGUF path has one |
| bf16 dense | 2.5 GB a step | stock's |
| iq3_s output layer | 1 | pair form (`DOTX`) |

Every expert matrix here is 1,536 x 1,536, a shape our kernels have never run (Flash-Next's are 2,560 x 640 and 640 x 2,560), so each
needs its own timing (rule 7).

## 5. Decode speed

The same sum reproduces Flash-Next IQ3_S (23.7 ms a step against 24.2 from its published speed) and IQ3_XXS (18.3 against 18.7):

- time on the card: bytes over 639 GB/s, times 1.6 (the Coder's measured step over its floor; range 1.4-1.9);
- copies: expert reads missed times 0.17 ms each over PCIe 3.0 (11.9 GB/s; mean expert 1.77 MB). Flash-Next IQ3_S, with 38 % of its expert
  bytes on the card, hits 94.75 % (another project's measurement). With 56 % here, 97 % is taken as central, 93-98 % as the range;
  Hy4's routing may be spread more evenly than Flash-Next's, which would be worse;
- the Engram wait: Flash-Next's n-gram wait is 0.6-2.3 ms a step with 16 rows a token from a 26.8 GiB table. Hy4.1 reads 64 rows a token
  from a 127 GB table, the first at layer 1, so 0.5-3.5 ms.

| | On the card, ms | Copies, ms | Engram, ms | Step, ms | Tokens a step | tok/s |
|---|---|---|---|---|---|---|
| No drafting, central | 17.8 | 3.3 | 1.2 | 22.3 | 1.0 | **45** |
| No drafting, range | 15.6-21.2 | 2.2-7.8 | 0.5-3.0 | 18.3-31.9 | 1.0 | 31-55 |
| Shallow draft (2 rows), central | 22.1 | 5.7 | 1.5 | 29.3 | 1.65 | **56** |
| Shallow draft, range | 19.4-26.3 | 3.8-13.2 | 0.6-3.5 | 23.7-43.0 | 1.4-1.85 | 33-78 |

Drafting is the least certain part. DFly2.1 isn't in Radiance's DFly2 code yet, and ISTA measured only 23-28 % of drafted tokens accepted
and 1.10-1.19 times the speed (four prompts, one H200, llama.cpp). Deep drafts would hurt here: an 8-token check reads several times more
distinct experts, and the misses grow with them. Two other people's figures, not comparable: Strata's Q4_K_M on a 16 GiB NVIDIA card
with experts in RAM, 36.8 tok/s on prose and 47.6 on code with its drafter (aiwiki's summary of the GGUF card).

**Where the time goes, central case without drafting:** the always-read trunk about 15 ms (two thirds), the experts on the card about
3 ms, copies 3.3 ms, Engram 1.2 ms. Kernel tuning can only trim the first two; the trunk's BF16 tensors are 2.5 GB of it, and serving them
in another format would need the maintainer's entry in `rewrites.toml` (lossy, with its own KL).

**Prompts** will be slow for the same reason as IQ3_S (798 tok/s at 32K): a prompt chunk touches nearly every expert, so the 15 GiB in RAM
cross the link once a chunk, about 1.4 s. A rough guess is 1,000-1,500 tok/s at 32K; not worked out.

## 6. What it would take

1. A GGUF plugin for the `hyv4flash` architecture that maps ISTA's tensor names to stock's, and opens the Engram table from its own GGUF.
2. A `q1_0` kernel (decode and prompt), and a `q8_0` dense path if stock has none for GGUF blocks.
3. The DFly2.1 drafter, or serving with DFly2's code if it loads (not checked).
4. A llama.cpp build with Hy4.1 support and `--ple` for the reference checks (ISTA names the DFly pull request, ggml-org/llama.cpp#35929).
5. Then pass 0: kernels against llama.cpp, KL against the original, and a served speed.

## 7. ISTA's accuracy figures (theirs)

Reasoning effort high, temperature 0.9, top-p 1.0; run in vLLM on the dequantized weights, not in a GGUF engine. AIME25 averages 16 runs,
GPQA-Diamond and LiveCodeBench v6 three each.

| Build | AIME25 | GPQA-D | LCB v6 |
|---|---|---|---|
| Original, BF16 | 99.58 | 92.76 | 83.05 |
| IQ2_XXS | 99.58 | 90.74 | 84.76 |
| IQ2_S | 99.17 | 93.43 | 83.43 |

Run-to-run spread, theirs: 0.3-1.1 points on GPQA-D and 0.6-3.1 on LCB v6, so IQ2_XXS's 2-point GPQA drop is the only gap above noise.
Terminal-Bench and DeepSWE are "to be added". On ISTA's NemoChonk files those agent tasks were where the IQ2 builds lost 4.5-13 points
while the same three tests held, and Unsloth could not reproduce ISTA's figures on DeepSeek-V4.1-Flash (27 December's NemoChonk comparison).
No KL is published.

## 8. A BF16 reference to score against

Looked for on 28 December (Hugging Face pages through stored copies of 22-28 December; nothing downloaded). Two public recordings of the
original Hy4.1-flash exist, both in llama.cpp's `--kl-divergence-base` format (every token's log-probability, 2 bytes each):

| Who | File | Size | Text | Context | Positions scored |
|---|---|---|---|---|---|
| [ilmmatias](https://huggingface.co/ilmmatias/Hy4.1-Flash-ZNQ-GGUF) | `Hy4.1-Flash-BF16.kld`, with its text `eval-500K-hy41.txt` (2.09 MB) | 65.5 GB | their own mix, 265 chunks in the Hy4.1 chat template | 2,048 | about 271,000 |
| [jabbatheduck/basalt-kld](https://huggingface.co/datasets/jabbatheduck/basalt-kld) (recorded by "giveen") | `hy41flash-bf16-base.kld` | 5.74 GiB | WikiText-2, 100 chunks | 512 | about 25,600 |

ilmmatias recorded with BF16 weights and the BF16 Engram table, f16 KV, `-c 2048`, in their own llama.cpp fork (commit not given). Their
KL ladder against it starts high: their 7-bit tier scores 0.151 (top-1 93.0 %), their 2-bit tier 0.367. Serveurperso's Q8_0 scores 0.190
against a BF16 run whose logits aren't published. So expect even good quants of this model to read well above Flash-Next's 0.01-0.02;
part of ilmmatias's floor may be their quantised Engram shard, which ISTA's build doesn't use. Not explained.

Not usable: [Grawnch's logits](https://huggingface.co/Grawnch/Hy4-Flash-BF16-Reference-Logits) (10.65 GB, safetensors) are of Hy4-Flash, the
earlier weights. Nothing from ISTA, Tencent, Unsloth or bartowski was found.

**With our tools:** `tools/kld_import.py` reads only jyohukuchan's raw f32 layout. A reader for llama.cpp's `.kld` (its tokens, then each
scored position as a scale, a minimum and 16-bit values) is a small addition; it would keep the top 512 a position, about 1.1 GB for
ilmmatias's file, and score only the second half of each chunk, as llama.cpp does. There is no mask, so the score covers the template's
tokens as well as the text. It can only be used once Hy4.1 runs in Radiance. Sooner: llama.cpp itself (a build with Hy4.1 and `q1_0`) could
score ISTA's IQ2_XXS against either file on the PC, experts partly in system RAM and the Engram table from the drive. That is a KL for the
file, not for our kernels.

**Recording one ourselves** would need the BF16 model: 312 GB plus the 127 GB Engram table, far beyond one card and 39 GiB of RAM. On
rented GPUs that is about four 141 GB cards. Not needed while the two above exist.

**Flash-Next Coder:** already covered. [jyohukuchan's BF16 logits](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits)
of the unpruned Flash-Next are public and we scored the Coder against them on 24 December ([KL.md](../../KL.md#getting-the-reference)).

## Not checked

The GGUF header itself (shapes, the shared expert's width), the Engram file's layout, whether stock Radiance reads `q1_0` or `q8_0` GGUF
blocks, whether its DFly2 code loads DFly2.1, Hy4's real routing skew and hit rate on one card, and the workspace stock's Hy4 path needs.
