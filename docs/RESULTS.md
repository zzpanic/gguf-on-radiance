# Results

One row per pack, every row measured the same way, so a new model or quant is one more row. A dash: not measured that way. ISTA-DASLab's packs have no **KL against BF16** in the table because it needs a recording
of the full model made with the same tool on the same text, and none is public. What was measured on other recordings: the Coder 0.536, IQ3_S 0.136 ([below](#accuracy-against-the-full-model)) and
Hy4.1-flash IQ2_XXS 0.85 ([record](attempts/2026-12-28-hy41-flash.md)). The Coder and IQ3_S share a recording, so those two compare; Hy4.1-flash's is another, and none compares with the table's. The other builds haven't been scored against a full model.

Measured on:

- One R9700 (32 GB) in a QEMU guest with resizable BAR on, 40 GB of RAM (39 GiB visible), Linux, rootless
  podman, the ROCm kernel driver on the host.
- Speeds: Flash-Next with v0.1.6 on Radiance 2.13.0, 28 December 2026; Hy4.1-flash with v0.1.7 on 2.14.0, 29 December. Every pack on an SSD. Flash-Next hasn't been timed on 2.14.0.
- KL of the StillDeadcode and 27B rows: Radiance 2.10.1.

<!-- table: tools/results.py -->
| model | quant | cards | VRAM for all weights, GiB | KL against BF16: mean | p99 | same top token | KL against llama.cpp, same GGUF: mean | same top token | decode, tok/s | concurrency 1, total tok/s | concurrency 2, total tok/s | prefill at 32K, tok/s | KV tokens | system RAM for 2 x 256K, GiB | speed measured at commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next (StillDeadcode) | iqr-v4 | 2 | 62.0 | 0.0224 | 0.29 | 94.93 % | - | - | - | - | - | - | - | - | - |
| Qwen3.8-Flash-Next (StillDeadcode) | fp8-iq4r-moe | 2 | 62.3 | 0.0250 | 0.34 | 94.54 % | - | - | - | - | - | - | - | - | - |
| Hy4.1-flash | GSQ-RCO IQ2_XXS | 1 | 41.4 | - | - | - | 0.0138 | 97.19 % | 56.9 | 43.8 | 54.0 | 1,108 | 262,208 (i8) | 30 (32 GB machine) | [`f1c9151`](https://github.com/zzpanic/gguf-on-radiance/commit/f1c9151dec) |
| Qwen3.8-Flash-Next | GSQ-RCO IQ3_S | 1 | 50.7 | - | - | - | 0.0128 | 97.37 % | 88.0 | 57.2 | 66.4 | 1,181 | 262,208 (i8) | 46 (48 GB machine) | [`82cd504`](https://github.com/zzpanic/gguf-on-radiance/commit/82cd5046a1) |
| Qwen3.8-Flash-Next | GSQ-RCO IQ3_XXS | 1 | 43.5 | - | - | - | 0.0107 | 97.36 % | 116.4 | 81.5 | 100.4 | 1,947 | 262,208 (i8) | 39 (40 GB machine) | [`82cd504`](https://github.com/zzpanic/gguf-on-radiance/commit/82cd5046a1) |
| Qwen3.8-Flash-Next | GSQ-RCO IQ2_XS | 1 | 36.2 | - | - | - | 0.0109 | 97.42 % | 145.8 | 117.0 | 166.7 | 3,002 | 262,208 (i8) | 32 (40 GB machine) | [`82cd504`](https://github.com/zzpanic/gguf-on-radiance/commit/82cd5046a1) |
| Qwen3.8-Flash-Next | GSQ-RCO Q2_0 | 1 | 34.8 | - | - | - | 0.0066 | 98.06 % | 140.8 | 117.0 | 175.5 | 2,487 | 262,208 (i8) | 31 (32 GB machine) | [`82cd504`](https://github.com/zzpanic/gguf-on-radiance/commit/82cd5046a1) |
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
- **KL against BF16**: what the quant lost: how far the pack's next-token predictions are from the bf16 model's, in nats; lower is better. ISTA-DASLab's
  builds have none here (top of the page). It is the mean over
  the text the model wrote itself, with Radiance's own tool (`kld-ref`) on StillDeadcode's reference recording, the one
  behind the figures on the Radiance packs' cards. KV cache bf16, no drafts. p99 is the worst 1 % of positions; same top token is how
  often the most likely token is the same. The tool reads documents as prompts, so the int8 expert decode kernels are not in
  it; `tests/kld.py` measures those. [KL.md](KL.md) says how to do it yourself. Each model has
  its own reference, so compare KL only between quants of one model. Flash-Next Coder is scored against the unpruned model, so its pruning counts.
- **KL against llama.cpp, same GGUF**: how faithfully we run the file, not what the quant lost, measured with v0.1.5 ([below](#accuracy-what-the-server-writes-against-llamacpp)). The
  two KLs don't compare.
- The **Qwen3.8-27B** rows are KL only, on the public set of StillDeadcode's
  [challenge](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge): 1,167,650 positions. Its card gives
  iq4r-v4 0.0044 on the private set, so the two sets agree to about 5 %.
- **Speed**: [BetterBench](../benchmark/README.md), 20 passes a category, on one R9700, with two requests of 128K tokens
  each configured, Flash-Next with one draft a step and Hy4.1-flash with two. Flash-Next at reasoning effort `low`; Hy4.1-flash at `high`, as its template has no `low`. Decode is the weighted single-stream figure: how fast one answer is written.
  **Concurrency 1 and 2** are the aggregate of its concurrency test: all tokens written over all the time taken, waits for the first token included. Compare
  those two with each other, not with decode: the prompts differ too. A quick pass runs first and is thrown away, so most n-gram rows
  are in RAM. **New text is slower:** in a kernel trace of the Coder, waiting for rows from the SSD took 1.7 ms more a step the first time a
  reply was written than when it was repeated, and 2.5 more with two requests. From a hard disk it is far slower still.
- **Raw runs** of every model: [benchmark/](../benchmark/README.md#the-runs).
- **Commit**: the code and settings the speed was measured with. Check it out, run `tools/build.sh`, then `tools/measure.sh` to repeat it.
- **KV tokens**: what the KV pool holds in the speed run, and its format.
- **System RAM**: worked out, not measured: the least a machine needs for two requests of 256K each with an `i8` KV cache, 20 GDN
  snapshots a request, a 1 GiB prefix cache and 6 GiB for the rest of the system, and the next usual size up. It comes
  from the sizes in the GGUF and Radiance's startup figures (`system_ram` in `tools/results.py`; for Hy4.1-flash, `tools/hy41_quants.py`, with the draft model).

## Add a row

```
MODEL=PACK.rad tools/measure.sh NAME speed
MODEL=PACK.rad tools/measure.sh NAME kl REFDIR
tools/results.py sizes PACK FIRST-SHARD.gguf       # for the system RAM column
```

`NAME` is a `tools/serve_default.sh` name. The figures go to `benchmark/results/PACK.json`, where `model`, `quant`, `cards` and
`order` are filled in by hand, and `tools/results.py table` redraws the table.

## Accuracy: what the server writes, against llama.cpp

**Flash-Next.** 
Our server's own text, scored by llama.cpp b12738 (Vulkan) on the same GGUF: 264 prompts, about 10,000 to 11,000 tokens a model
([KL.md](KL.md#what-the-score-leaves-out)). 0 would be identical. It shows how closely we match llama.cpp, **not** what the quant lost, so it doesn't compare with
the KL against BF16 above. **These are v0.1.5's figures,** of 23 December; they weren't repeated for v0.1.6. The GGUFs of Q2_0, IQ2_XS and IQ3_XXS are no longer on the test machine; those of the Coder and IQ3_S are. What v0.1.6's
faster path adds is scored against the exact kernels and the full model instead ([next section](#accuracy-against-the-full-model)).

| model | v0.1.5 as shipped: KL mean | median | same top token | with the plain kernels: KL mean |
|---|---|---|---|---|
| Flash-Next Coder IQ1_M | 0.0110 +- 0.0019 | 0.0003 | 96.75 % | 0.0114 +- 0.0020 |
| Flash-Next Q2_0 | 0.0066 +- 0.0013 | 0.0002 | 98.06 % | 0.0065 +- 0.0011 |
| Flash-Next IQ2_XS | 0.0109 +- 0.0025 | 0.0002 | 97.42 % | 0.0106 +- 0.0022 |
| Flash-Next IQ3_XXS | 0.0107 +- 0.0018 | 0.0002 | 97.36 % | 0.0112 +- 0.0019 |
| Flash-Next IQ3_S | 0.0128 +- 0.0024 | 0.0002 | 97.37 % | 0.0124 +- 0.0023 |

The faster kernels cost nothing measurable: shipped and plain differ by less than the error on every model. Our KV cache is `i8` and
llama.cpp's f16; how much of the figure that explains isn't measured.

**Hy4.1-flash IQ2_XXS,** v0.1.7 on Radiance 2.14.0, against llama.cpp b13562 (Vulkan, f16 KV) on the same GGUF and lookup table, as shipped but undrafted:

| text | steps | as shipped: KL mean | median | same top token | with the exact kernels and `bf16` KV: KL mean |
|---|---|---|---|---|---|
| 66 chat questions in the model's own template | 4,157 | 0.0025 +- 0.0004 | 0.0001 | 97.79 % | 0.0023 +- 0.0003 |
| 132 plain texts (HumanEval, WikiText-2), the table's figure | 8,173 | 0.0138 +- 0.0045 | 0.0002 | 97.19 % | 0.0125 +- 0.0043 |

On plain text 1 % of the steps hold about half of the KL, and llama.cpp does the same against itself: 0.022 on 40 of these texts, a reply read in one batch or a token at a time
([record](attempts/2026-12-28-hy41-flash.md#accuracy-against-llamacpp)). **What the 2-bit weights lost** was scored with llama.cpp alone, against a recording of the full model: KL 0.85 on plain text, the same likeliest word 71.9 % of the time.
Not measured on chat.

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
- **The faster path alone, on long agent sessions** (prompt and reply, against the exact kernels, beyond what a harmless change gives): Coder 0.010, IQ3_S 0.010, IQ3_XXS 0.007, IQ2_XS 0.010, Q2_0 0.016, each within about 0.008
  ([record](attempts/2026-12-28-prompts-and-copies.md)).

## Flash-Next Coder in detail

The v0.1.6 [run](../benchmark/runs/2026-12-28-v0.1.6-coder/summary.md) beside v0.1.5's of [the same afternoon](../benchmark/runs/2026-12-28-v0.1.5-coder/summary.md): `reasoning-effort: low`, temperature 0.7.

| | v0.1.6 | v0.1.5 |
|---|---|---|
| decode, one request, weighted | **139.4 tok/s** | 124.4 tok/s |
| two requests, in total | **186.6 tok/s** | 163.2 tok/s |
| prompts of 2K / 8K / 16K / 32K / 64K, tok/s | 3,316 / 3,331 / 3,343 / 3,322 / 3,350 | 3,376 / 3,378 / 3,376 / 3,349 / 3,349 |

v0.1.5 was published at 118.4 and 156.2 on 23 December, before resizable BAR was turned on in this machine: compare versions within one day.

| v0.1.6, requests at once | tok/s in total | tok/s each, median | first token, median |
|---|---|---|---|
| 1 | 134.1 | 145.7 | 109 ms |
| 2 | 186.6 | 99.8 | 128 ms |

The gap between updates is 22.4 ms at its worst 1 %. 111 of the 160 decode runs hit the token limit, many still thinking, so the decode figure mostly measures thinking. BetterBench's prompts come
out shorter than their names: 1.5K, 6.0K, 11.8K, 23.6K and 47.1K tokens.

**What the text does to speed.** Code 144.8 tok/s, file edits 147.9, JSON 146.1, reasoning 132.8, prose 123.0. The more drafts are accepted, the
faster.

**What context does to speed.** With v0.1.5 a step takes 15.6 ms at 1K tokens (121 tok/s), 17.4 at 32K (109) and 18.4 at 128K (104), because the growing KV cache
pushes experts out to system RAM. These are from our own greedy test, one request
([record](attempts/2026-12-22-radiance-2.12.md#the-v015-defaults-together-the-four-winners-with-g4r_heat_decode2-22-dec)).

## Flash-Next, the unpruned model

It has 512 experts a layer where the Coder keeps 256, and is otherwise the same model. More of it sits in system RAM, so the bigger builds are slower.
[BetterBench](../benchmark/README.md#the-runs), v0.1.6, with v0.1.5's published figures below them. Those are from before resizable BAR was turned on; v0.1.5 itself scored 5 % more on the Coder afterwards, so part of the gain below is probably the machine's:

| build | decode | 1 request, total | 2 requests, total | prompts of 2K / 8K / 16K / 32K / 64K, tok/s |
|---|---|---|---|---|
| **v0.1.6** Q2_0 | **140.8** | 117.0 | 175.5 | 1,643 / 2,220 / 2,441 / 2,487 / 2,313 |
| IQ2_XS | **145.8** | 117.0 | 166.7 | 1,409 / 2,167 / 2,768 / 3,002 / 2,929 |
| IQ3_XXS | **116.4** | 81.5 | 100.4 | 783 / 1,493 / 1,993 / 1,947 / 1,919 |
| IQ3_S | **88.0** | 57.2 | 66.4 | 615 / 1,142 / 1,193 / 1,181 / 1,181 |
| **v0.1.5** Q2_0 | 120.0 | 102.0 | 145.4 | 1,568 / 2,052 / 2,300 / 2,293 / 2,347 |
| IQ2_XS | 127.3 | 102.6 | 139.6 | 1,429 / 1,886 / 1,962 / 2,068 / 2,211 |
| IQ3_XXS | 98.9 | 72.5 | 89.0 | 816 / 1,086 / 1,097 / 1,129 / 1,236 |
| IQ3_S | 76.6 | 52.8 | 60.8 | 631 / 807 / 794 / 798 / 839 |

## Hy4.1-flash

IQ2_XXS, [BetterBench](../benchmark/README.md#the-runs), v0.1.7:

| build | decode | 1 request, total | 2 requests, total | prompts of 2K / 8K / 16K / 32K / 64K, tok/s |
|---|---|---|---|---|
| IQ2_XXS | 56.9 | 43.8 | 54.0 | 746 / 934 / 1,088 / 1,108 / 1,229 |

A third of its experts sit in system RAM, and each token looks up rows in a 118 GiB table on the drive. A step that checks two drafts takes 30.9 ms against 20.5 for one token
([record](attempts/2026-12-28-hy41-flash.md#a-drafted-step-and-what-each-step-can-stand)).

## A nearly full context

Flash-Next's shipped configs, asked for three codes hidden in a prompt of 217,005 tokens. All five found all three (not run on Hy4.1-flash):

| | Coder | Q2_0 | IQ2_XS | IQ3_XXS | IQ3_S |
|---|---|---|---|---|---|
| v0.1.6 | 130 s | 162 s | 131 s | 163 s | 246 s |
| v0.1.5 | 131 s | 160 s | 173 s | 251 s | 330 s |

The time is for reading the prompt and answering, nothing cached before.
