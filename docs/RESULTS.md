# Results

One row per pack, every row measured the same way, so a new model or quant is one more row. A dash is not measured yet.

Measured on:

- One R9700 (32 GB) in a QEMU guest with a 256 MiB BAR, 40 GB of RAM (39 GiB visible), Linux, rootless
  podman, the ROCm kernel driver on the host.
- Speeds: Radiance 2.12.0, `docker.io/stilldeadcode/radiance:2.12.0`, commit `45bdf76`, with every pack on an SSD.
- KL of the StillDeadcode and 27B rows: Radiance 2.10.1.

<!-- table: tools/results.py -->
| model | quant | cards | VRAM for all weights, GiB | KL against BF16: mean | p99 | same top token | KL against llama.cpp, same GGUF: mean | same top token | decode, tok/s | concurrency 1, total tok/s | concurrency 2, total tok/s | prefill at 32K, tok/s | KV tokens | system RAM for 2 x 256K, GiB | speed measured at commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next (StillDeadcode) | iqr-v4 | 2 | 62.0 | 0.0224 | 0.29 | 94.93 % | - | - | - | - | - | - | - | - | - |
| Qwen3.8-Flash-Next (StillDeadcode) | fp8-iq4r-moe | 2 | 62.3 | 0.0250 | 0.34 | 94.54 % | - | - | - | - | - | - | - | - | - |
| Qwen3.8-Flash-Next | GSQ-RCO IQ3_S | 1 | 50.7 | - | - | - | 0.0128 | 97.37 % | 76.6 | 52.8 | 60.8 | 798 | 262,208 (i8) | 46 (48 GB machine) | [`f92870f`](https://github.com/zzpanic/gguf-on-radiance/commit/f92870f608) |
| Qwen3.8-Flash-Next | GSQ-RCO IQ3_XXS | 1 | 43.5 | - | - | - | 0.0107 | 97.36 % | 98.9 | 72.5 | 89.0 | 1,129 | 262,208 (i8) | 39 (40 GB machine) | [`f92870f`](https://github.com/zzpanic/gguf-on-radiance/commit/f92870f608) |
| Qwen3.8-Flash-Next | GSQ-RCO IQ2_XS | 1 | 36.2 | - | - | - | 0.0109 | 97.42 % | 127.3 | 102.6 | 139.6 | 2,068 | 262,208 (i8) | 32 (40 GB machine) | [`f92870f`](https://github.com/zzpanic/gguf-on-radiance/commit/f92870f608) |
| Qwen3.8-Flash-Next | GSQ-RCO Q2_0 | 1 | 34.8 | - | - | - | 0.0066 | 98.06 % | 120.0 | 102.0 | 145.4 | 2,293 | 262,208 (i8) | 31 (32 GB machine) | [`f92870f`](https://github.com/zzpanic/gguf-on-radiance/commit/f92870f608) |
| Qwen3.8-Flash-Next Coder | GSQ-RCO IQ1_M | 1 | 27.2 | - | - | - | 0.0110 | 96.75 % | 139.4 | 134.1 | 186.6 | 3,322 | 262,216 (i8) | 22 (24 GB machine) | [`86c5250`](https://github.com/zzpanic/gguf-on-radiance/commit/86c5250a11) |
| Qwen3.8-27B (StillDeadcode) | iq2r-l-v4 | 1 | 8.4 | 0.0349 | 0.39 | 93.53 % | - | - | - | - | - | - | - | - | - |
| Qwen3.8-27B (Unsloth) | UD-Q2_K_XL (llama.cpp) | 1 | 8.5 | 0.0598 | 0.63 | 90.93 % | - | - | - | - | - | - | - | - | - |
| Qwen3.8-27B (ByteShape) | IQ3_XS 3.01 bpw (llama.cpp) | 1 | 8.8 | 0.0842 | 0.91 | 89.63 % | - | - | - | - | - | - | - | - | - |
| Qwen3.8-27B | GSQ-RCO IQ3_XXS (llama.cpp) | 1 | 9.0 | 0.0629 | 0.67 | 90.86 % | - | - | - | - | - | - | - | - | - |
| Qwen3.8-27B (Unsloth) | UD-IQ3_XXS (llama.cpp) | 1 | 9.5 | 0.0489 | 0.49 | 91.73 % | - | - | - | - | - | - | - | - | - |
| Qwen3.8-27B (StillDeadcode) | iq3r-s-v4 | 1 | 9.6 | 0.0216 | 0.23 | 94.92 % | - | - | - | - | - | - | - | - | - |
| Qwen3.8-27B (StillDeadcode) | iq4r-v4 | 1 | 13.5 | 0.0046 | 0.04 | 97.82 % | - | - | - | - | - | - | - | - | - |
<!-- end -->

- **VRAM for all weights**: the bytes of the weights the GPU computes with, the size to compare KL by. Not in it: what the engine
  keeps out of VRAM (the token embedding and the vision tower in system RAM, the n-gram table on disk) and the draft head. For
  the 27B it is what the engine loaded. Flash-Next's experts don't all fit on one card: the rest of these bytes sit in system RAM.
- **KL against BF16**: what the quant lost: how far the pack's next-token predictions are from the bf16 model's, in nats; lower is better. ISTA-DASLab's five
  builds have none here, as the public recording of the BF16 Flash-Next is another engine's on another text: [scored separately](#accuracy-against-the-full-model). It is the mean over
  the text the model wrote itself, with Radiance's own tool (`kld-ref`) on StillDeadcode's reference recording, the one
  behind the figures on the Radiance packs' cards. KV cache bf16, no drafts. p99 is the worst 1 % of positions; same top token is how
  often the most likely token is the same. The tool reads documents as prompts, so the int8 expert decode kernels are not in
  it; `tests/kld.py` measures those. [KL.md](KL.md) says how to do it yourself. Each model has
  its own reference, so compare KL only between quants of one model. Flash-Next Coder is scored against the unpruned model, so its pruning counts.
- **KL against llama.cpp, same GGUF**: how faithfully we run the file, not what the quant lost ([below](#accuracy-what-the-server-writes-against-llamacpp)). The
  two KLs don't compare.
- The **Qwen3.8-27B** rows are KL only, on the public set of StillDeadcode's
  [challenge](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge): 1,167,650 positions. Its card gives
  iq4r-v4 0.0044 on the private set, so the two sets agree to about 5 %.
- **Speed**: [BetterBench](../benchmark/README.md), 20 passes a category, on one R9700, with two requests of 128K tokens
  each configured and MTP depth 1. Decode is the weighted single-stream figure: how fast one answer is written.
  **Concurrency 1 and 2** are the aggregate of its concurrency test: all tokens written over all the time taken, waits for the first token included. Compare
  those two with each other, not with decode: the prompts differ too. A quick pass runs first and is thrown away, so most n-gram rows
  are in RAM. **New text is slower:** in a kernel trace of the Coder, waiting for rows from the SSD took 1.7 ms more a step the first time a
  reply was written than when it was repeated, and 2.5 more with two requests. From a hard disk it is far slower still.
- **Raw runs** of all five: [benchmark/](../benchmark/README.md#the-runs).
- **Commit**: the code and settings the speed was measured with. Check it out, run `tools/build.sh`, then `tools/measure.sh` to repeat it.
- **KV tokens**: what the KV pool holds in the speed run, and its format.
- **System RAM**: worked out, not measured: the least a machine needs for two requests of 256K each with an `i8` KV cache, 20 GDN
  snapshots a request, a 1 GiB prefix cache and 6 GiB for the rest of the system, and the next usual size up. It comes
  from the sizes in the GGUF and Radiance's startup figures (`system_ram` in `tools/results.py`).

## Add a row

```
MODEL=PACK.rad tools/measure.sh NAME speed
MODEL=PACK.rad tools/measure.sh NAME kl REFDIR
tools/results.py sizes PACK FIRST-SHARD.gguf       # for the system RAM column
```

`NAME` is a `tools/serve_default.sh` name. The figures go to `benchmark/results/PACK.json`, where `model`, `quant`, `cards` and
`order` are filled in by hand, and `tools/results.py table` redraws the table.

## Accuracy: what the server writes, against llama.cpp

Our server's own text, scored by llama.cpp b12738 (Vulkan) on the same GGUF: 264 prompts, about 10,000 to 11,000 tokens a model
([KL.md](KL.md#what-the-score-leaves-out)). 0 would be identical. It shows how closely we match llama.cpp, **not** what the quant lost, so it doesn't compare with
the KL against BF16 above.

| model | as shipped: KL mean | median | same top token | with the plain kernels: KL mean |
|---|---|---|---|---|
| Flash-Next Coder IQ1_M | 0.0110 +- 0.0019 | 0.0003 | 96.75 % | 0.0114 +- 0.0020 |
| Flash-Next Q2_0 | 0.0066 +- 0.0013 | 0.0002 | 98.06 % | 0.0065 +- 0.0011 |
| Flash-Next IQ2_XS | 0.0109 +- 0.0025 | 0.0002 | 97.42 % | 0.0106 +- 0.0022 |
| Flash-Next IQ3_XXS | 0.0107 +- 0.0018 | 0.0002 | 97.36 % | 0.0112 +- 0.0019 |
| Flash-Next IQ3_S | 0.0128 +- 0.0024 | 0.0002 | 97.37 % | 0.0124 +- 0.0023 |

The faster kernels cost nothing measurable: shipped and plain differ by less than the error on every model. Our KV cache is `i8` and
llama.cpp's f16; how much of the figure that explains isn't measured.

## Accuracy against the full model

Distance from the full BF16 Flash-Next over 29,043 written steps of code, prose and WikiText-2, each forced, scored on 27 and 28 December 2026 with these plugins on Radiance 2.13.0 and with llama.cpp b12738 (Vulkan) on the same GGUF. The reference is
[jyohukuchan's recording](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits), made with exllamav3. KV `i8` here, f16 in llama.cpp; no drafts. Lower is better.

| | Coder IQ1_M: KL | same first choice | IQ3_S: KL | same first choice |
|---|---|---|---|---|
| llama.cpp, same GGUF | 0.533 | 72.85 % | 0.141 | 88.53 % |
| these plugins, exact kernels | 0.534 | 72.87 % | 0.144 | 88.39 % |
| exact kernels, some sums in another order | 0.538 | 72.68 % | 0.141 | 88.23 % |
| these plugins, v0.1.5's kernels | 0.535 | 72.69 % | 0.148 | 88.25 % |
| **these plugins, v0.1.6 as shipped** | **0.536** | 72.70 % | **0.136** | 88.82 % |

- **What the file loses is far more than what any engine or kernel adds.** The Coder is scored against the model it was pruned from, so its pruning counts.
- The third row changes nothing that matters, and moves the figure by 0.004 and 0.002. Differences of that size say nothing. IQ3_S as shipped came out nearer the original than its exact kernels; that is this text, not better quality.
- **The smaller packs,** exact kernels and as shipped: IQ3_XXS 0.202 and 0.212, IQ2_XS 0.300 and 0.300, Q2_0 0.339 and 0.335. A harmless change moved these by 0.001 to 0.005.

## Flash-Next Coder in detail

The v0.1.5 [run](../benchmark/runs/2026-12-23-v0.1.5-coder/summary.md): `reasoning-effort: low`, temperature 0.7.

| | |
|---|---|
| decode, one request, weighted | 118.4 tok/s |
| first token, median | 115 ms |
| gap between updates, worst 1 % | 26.1 ms |
| prompts of 2K / 8K / 16K / 32K / 64K | 3,277 / 3,285 / 3,280 / 3,262 / 3,270 tok/s |

| requests at once | tok/s in total | tok/s each, median | first token, median |
|---|---|---|---|
| 1 | 114.0 | 121.7 | 115 ms |
| 2 | 156.2 | 83.7 | 137 ms |

97 of the 160 decode runs hit the token limit, many still thinking, so the decode figure mostly measures thinking. BetterBench's prompts come
out shorter than their names: 1.6K, 6.0K, 11.8K, 23.6K and 47.2K tokens.

**What the text does to speed.** Code 122.2 tok/s, file edits 124.9, JSON 122.6, reasoning 114.6, prose 105.1. The more drafts are accepted, the
faster.

**What context does to speed.** A step takes 15.6 ms at 1K tokens (121 tok/s), 17.4 at 32K (109) and 18.4 at 128K (104), because the growing KV cache
pushes experts out to system RAM. These are from our own greedy test, one request
([record](attempts/2026-12-22-radiance-2.12.md#the-v015-defaults-together-the-four-winners-with-g4r_heat_decode2-22-dec)).

## Flash-Next, the unpruned model

It has 512 experts a layer where the Coder keeps 256, and is otherwise the same model. More of it sits in system RAM, so the bigger builds are slower.
[BetterBench](../benchmark/README.md#the-runs), v0.1.5:

| build | decode | 1 request, total | 2 requests, total | prompts of 2K / 8K / 16K / 32K / 64K, tok/s |
|---|---|---|---|---|
| Q2_0 | 120.0 | 102.0 | 145.4 | 1,568 / 2,052 / 2,300 / 2,293 / 2,347 |
| IQ2_XS | 127.3 | 102.6 | 139.6 | 1,429 / 1,886 / 1,962 / 2,068 / 2,211 |
| IQ3_XXS | 98.9 | 72.5 | 89.0 | 816 / 1,086 / 1,097 / 1,129 / 1,236 |
| IQ3_S | 76.6 | 52.8 | 60.8 | 631 / 807 / 794 / 798 / 839 |

## A nearly full context

The shipped config of each, asked for three codes hidden in a prompt of 217,005 tokens. All five found all three:

| Coder | Q2_0 | IQ2_XS | IQ3_XXS | IQ3_S |
|---|---|---|---|---|
| 131 s | 160 s | 173 s | 251 s | 330 s |

The time is for reading the prompt and answering, nothing cached before.
