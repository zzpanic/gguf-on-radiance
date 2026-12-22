# Results

One row per pack, every row measured the same way, so a new model or quant is one more row. A dash is not measured yet.

Measured on:

- One R9700 (32 GB) in a QEMU guest with a 256 MiB BAR, 40 GB of RAM (39 GiB visible), Linux, rootless
  podman, the ROCm kernel driver on the host.
- Radiance 2.10.1, `docker.io/stilldeadcode/radiance:2.10.1`, commit `fb0b4a3c`.

<!-- table: tools/results.py -->
| model | quant | cards | VRAM for all weights, GiB | KL mean | KL p99 | top-1 | decode, tok/s | concurrency 1, total tok/s | concurrency 2, total tok/s | prefill at 32K, tok/s | KV tokens | system RAM for 2 x 256K, GiB | speed measured at commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next (StillDeadcode) | iqr-v4 | 2 | 62.0 | 0.0224 | 0.29 | 94.93 % | - | - | - | - | - | - | - |
| Qwen3.8-Flash-Next (StillDeadcode) | fp8-iq4r-moe | 2 | 62.3 | 0.0250 | 0.34 | 94.54 % | - | - | - | - | - | - | - |
| Qwen3.8-Flash-Next | GSQ-RCO IQ3_S | 1 | 50.7 | - | - | - | - | - | - | - | - | 46 (48 GB machine) | - |
| Qwen3.8-Flash-Next | GSQ-RCO IQ3_XXS | 1 | 43.5 | - | - | - | - | - | - | - | - | 39 (40 GB machine) | - |
| Qwen3.8-Flash-Next | GSQ-RCO IQ2_XS | 1 | 36.2 | - | - | - | - | - | - | - | - | 32 (32 GB machine) | - |
| Qwen3.8-Flash-Next | GSQ-RCO Q2_0 | 1 | 34.8 | - | - | - | - | - | - | - | - | 30 (32 GB machine) | - |
| Qwen3.8-Flash-Next Coder | GSQ-RCO IQ1_M | 1 | 27.2 | - | - | - | 96.0 | 93.3 | 127.1 | 3,124 | 524,288 (i8) | 22 (24 GB machine) | [`fd5831c`](https://github.com/zzpanic/gguf-on-radiance/commit/fd5831cdf7) |
| Qwen3.8-27B (StillDeadcode) | iq2r-l-v4 | 1 | 8.4 | 0.0349 | 0.39 | 93.53 % | - | - | - | - | - | - | - |
| Qwen3.8-27B (Unsloth) | UD-Q2_K_XL (llama.cpp) | 1 | 8.5 | 0.0598 | 0.63 | 90.93 % | - | - | - | - | - | - | - |
| Qwen3.8-27B (ByteShape) | IQ3_XS 3.01 bpw (llama.cpp) | 1 | 8.8 | 0.0842 | 0.91 | 89.63 % | - | - | - | - | - | - | - |
| Qwen3.8-27B | GSQ-RCO IQ3_XXS (llama.cpp) | 1 | 9.0 | 0.0629 | 0.67 | 90.86 % | - | - | - | - | - | - | - |
| Qwen3.8-27B (Unsloth) | UD-IQ3_XXS (llama.cpp) | 1 | 9.5 | 0.0489 | 0.49 | 91.73 % | - | - | - | - | - | - | - |
| Qwen3.8-27B (StillDeadcode) | iq3r-s-v4 | 1 | 9.6 | 0.0216 | 0.23 | 94.92 % | - | - | - | - | - | - | - |
| Qwen3.8-27B (StillDeadcode) | iq4r-v4 | 1 | 13.5 | 0.0046 | 0.04 | 97.82 % | - | - | - | - | - | - | - |
<!-- end -->

- **VRAM for all weights**: the bytes of the weights the GPU computes with, the size to compare KL by. Not in it: what the engine
  keeps out of VRAM (the token embedding and the vision tower in system RAM, the n-gram table on disk) and the draft head. For
  the 27B it is what the engine loaded. Flash-Next's experts don't all fit on one card: the rest of these bytes sit in system RAM.
- **KL**: how far the pack's next-token predictions are from the bf16 model's, in nats; lower is better. It is the mean over
  the text the model wrote itself, with Radiance's own tool (`kld-ref`) on StillDeadcode's reference recording, the one
  behind the figures on the Radiance packs' cards. KV cache bf16, no drafts. p99 is the worst 1 % of positions; top-1 is how
  often the most likely token is the same. The tool reads documents as prompts, so the int8 expert decode kernels are not in
  it; `tests/kld.py` measures those. [KL.md](KL.md) says how to do it yourself. Each model has
  its own reference, so compare KL only between quants of one model. Flash-Next Coder is scored against the unpruned model, so its pruning counts.
- The **Qwen3.8-27B** rows are KL only, on the public set of StillDeadcode's
  [challenge](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge): 1,167,650 positions. Its card gives
  iq4r-v4 0.0044 on the private set, so the two sets agree to about 5 %.
- **Speed**: [BetterBench](../benchmark/README.md), 20 passes a category, on one R9700, with two requests of 128K tokens
  each configured and MTP depth 1. Decode is the weighted single-stream figure: how fast one answer is written.
  **Concurrency 1 and 2** are the aggregate of its concurrency test: all tokens written over all the time taken, waits for the first token included. Compare
  those two with each other, not with decode: the prompts differ too. The n-gram rows its prompts read are already
  in RAM, as they come from a fast SSD; a pack on a hard disk is far slower on new text.
- The **Flash-Next Coder** speeds are the release run's ([raw run](../benchmark/runs/2026-12-18-v0.1.1/summary.md)): two requests of 256K each, so
  its KV pool is twice the size.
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

## Flash-Next Coder in detail

v0.1.4's default config on one R9700, Radiance 2.10.1. The [raw run](../benchmark/runs/2026-12-18-v0.1.1/summary.md) is v0.1.1's, which has the
same kernels; BetterBench, `reasoning-effort: low`, temperature 0.7.

| | |
|---|---|
| decode, one request, weighted | 96.0 tok/s |
| first token, median | 124 ms |
| gap between updates, worst 1 % | 30.1 ms |
| prompts of 2K / 8K / 16K / 32K / 64K | 2,675 / 2,969 / 3,003 / 3,124 / 3,215 tok/s |

| requests at once | tok/s in total | tok/s each, median | first token, median |
|---|---|---|---|
| 1 | 93.3 | 99.9 | 123 ms |
| 2 | 127.1 | 67.7 | 143 ms |

97 of the 160 decode runs hit the token limit, many still thinking, so the decode figure mostly measures thinking. BetterBench's prompts come
out shorter than their names: 1.6K, 6.0K, 11.8K, 23.6K and 47.1K tokens.

**What the text does to speed.** Greedy, one request: code 98.6 tok/s, prose 94.8, tool calls 101.7, SQL 94.0. The more drafts are accepted, the
faster.

**What context does to speed.** A step takes 18.8 ms at 1K tokens, 22.2 at 32K, 25.5 at 128K and 29.6 at 246K, because the growing KV cache
pushes experts out to system RAM ([record](attempts/2026-12-19-levers.md#why-decode-slows-with-context)).

## Flash-Next, the unpruned model

It has 512 experts a layer where the Coder keeps 256, and is otherwise the same model. BetterBench hasn't been run on it yet. One run each
with the shipped config on Radiance 2.10.1:

| build | prompt of about 258,000 tokens, read at | decode after it | decode, short prompts sent before |
|---|---|---|---|
| Q2_0 | 1,790 tok/s | 8.3 tok/s | 90-109 tok/s |
| IQ2_XS | 1,594 tok/s | 12.1 tok/s | 75-104 tok/s |
| IQ3_XXS | 1,085 tok/s | 12.0 tok/s | 60-98 tok/s |
| IQ3_S | 830 tok/s | - | 77-89 tok/s |

**These ran from hard disks,** which decide the long-prompt figures: new text then decodes at 2-8 tok/s, waiting for the n-gram table. Every
build found the codes hidden in its long prompt. Not checked: speed from an SSD, quality, and two requests at full context.
