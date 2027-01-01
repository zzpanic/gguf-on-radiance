# Results

How fast each model runs on one R9700, what memory it takes, and how accurate it is. The detail is elsewhere: [raw runs](../benchmark/README.md#the-runs), [how KL is scored](KL.md), [what was tried](attempts/README.md).

## Speed

Tokens a second, measured with [BetterBench](https://github.com/GGZ14/BetterBench); higher is better. Two requests of 128K are set up, unless a row says otherwise, and a draft model is on.

<!-- speed: tools/results.py table -->
| model | GGUF quant | decode, weighted | 1 request, total | 2 requests, total | prompts of 2K / 8K / 16K / 32K / 64K | measured at |
|---|---|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | **154.3** | 146.9 | 173.6 | 3,219 / 3,091 / 3,141 / 3,185 / 3,209 | [`bb304f8`](https://github.com/zzpanic/gguf-on-radiance/commit/bb304f8d5f) |
| Flash-Next | Q2_0 | **171.4** | 144.7 | 178.7 | 2,304 / 2,692 / 2,754 / 2,693 / 2,545 | [`bb304f8`](https://github.com/zzpanic/gguf-on-radiance/commit/bb304f8d5f) |
| Flash-Next | IQ2_XS | **169.1** | 135.6 | 154.0 | 1,751 / 2,448 / 3,068 / 3,115 / 3,051 | [`bb304f8`](https://github.com/zzpanic/gguf-on-radiance/commit/bb304f8d5f) |
| Flash-Next | IQ3_XXS | **128.0** | 85.4 | 99.9 | 788 / 1,429 / 1,960 / 2,037 / 2,049 | [`bb304f8`](https://github.com/zzpanic/gguf-on-radiance/commit/bb304f8d5f) |
| Flash-Next | IQ3_S | **95.2** | 59.5 | 62.2 | 610 / 1,058 / 1,143 / 1,136 / 1,126 | [`bb304f8`](https://github.com/zzpanic/gguf-on-radiance/commit/bb304f8d5f) |
| Hy4.1-flash | IQ2_XXS | **56.9** | 43.8 | 54.0 | 746 / 934 / 1,088 / 1,108 / 1,229 | [`f1c9151`](https://github.com/zzpanic/gguf-on-radiance/commit/f1c9151dec) |
| Hy4.1-flash | Q2_K_XL (2 x 56K) | **33.1** | 25.3 | 27.8 | 272 / 390 / 412 / 429 / 446 | [`8eaced7`](https://github.com/zzpanic/gguf-on-radiance/commit/8eaced7d79) |
<!-- end speed -->

- **Decode** is the combined figure BetterBench works out itself, for one request at a time: how fast a reply is written once it starts, on each kind of text, weighted code 30 %, reasoning 20 %, prose 15 %, JSON 15 %, file edits 10 %, summaries 10 %. It is not a plain average, and chat and maths are measured but not in it.
- **Total** counts everything, waits for the first word included, over a whole test; compare the two totals with each other, not with the first column.
- **The bigger the build, the more of its experts sit in system RAM,** and copying them to the card costs time. Flash-Next has twice the Coder's experts; Hy4.1-flash keeps a third of its own in RAM (IQ2_XXS) or over half (Q2_K_XL), and reads a 118 GiB table from the drive as it writes.
- **Apart from the card, the test machine is ordinary and old:** a 4-core Intel Core i5-7600, DDR4-2400 memory and PCIe 3.0 x16. Builds that don't fit on the card copy experts over that link at every step, so a machine with faster memory and PCIe 4.0 or 5.0 should do better on them. Not tried; the Coder, which mostly fits, has less to gain.
- **When:** Flash-Next on 1 January 2027, v0.1.10's plugins on Radiance 2.14.0 with two drafts a step. Against the 28 December runs (v0.1.6, Radiance 2.13.0, one draft) it writes 8 to 22 % faster with one request; two requests together range from 8 % slower (IQ2_XS) to 2 % faster (Q2_0). Three things changed between them, the settings, Radiance and the card's voltage (-50 mV then, 0 now), so this is no measure of any one ([both runs](../benchmark/README.md#the-runs)). Hy4.1-flash with v0.1.7 on 2.14.0, 29 December; Q2_K_XL with corrected memory settings, its kernels the same.
- **Most of this is thinking speed.** Many replies reached the length limit still thinking: 97 of 160 on the Coder, 155 on Hy4.1-flash. Flash-Next ran at reasoning effort `low`, Hy4.1-flash at `high`, as its template has no `low`.

### What changes the speed

- **The kind of text:** on the Coder, file edits 175.9 tok/s, JSON 168.4, code 164.2, reasoning 137.9, prose 120.5. The more drafts are accepted, the faster.
- **A second request:** the Coder writes 165.5 tok/s alone and 95.8 each for two, and the first word comes after 111 and 138 ms.
- **A long context:** on the Coder with v0.1.5, 121 tok/s at 1K tokens, 109 at 32K and 104 at 128K, as the growing cache pushes experts into system RAM ([record](attempts/2026-12-22-radiance-2.12.md#the-v015-defaults-together-the-four-winners-with-g4r_heat_decode2-22-dec)).
- **Text the machine hasn't seen:** slower, because rows of the n-gram or lookup table come from the SSD: 1.7 ms more a step on the Coder, 2.5 with two requests. From a hard disk it is far slower still.
- **Drafts on Hy4.1-flash:** a step that checks two takes 30.9 ms against 20.5 for a plain one ([record](attempts/2026-12-28-hy41-flash.md#a-drafted-step-and-what-each-step-can-stand)).

### A nearly full context

Seconds to read a very long prompt, nothing cached, and give back the three codes hidden in it. Every model found all three.

| | prompt, tokens | v0.1.6 or later | v0.1.5 |
|---|---|---|---|
| Flash-Next Coder IQ1_M | 217,005 | 130 | 131 |
| Flash-Next Q2_0 | 217,005 | 162 | 160 |
| Flash-Next IQ2_XS | 217,005 | 131 | 173 |
| Flash-Next IQ3_XXS | 217,005 | 163 | 251 |
| Flash-Next IQ3_S | 217,005 | 246 | 330 |
| Hy4.1-flash IQ2_XXS | 122,559 | 118 (v0.1.7) | - |

### Against the version before

| tok/s | decode, weighted: v0.1.6 | v0.1.5 | 2 requests, total: v0.1.6 | v0.1.5 | prompt of 32K: v0.1.6 | v0.1.5 |
|---|---|---|---|---|---|---|
| Flash-Next Coder IQ1_M | **139.4** | 124.4 | 186.6 | 163.2 | 3,322 | 3,349 |
| Flash-Next Q2_0 | **140.8** | 120.0 | 175.5 | 145.4 | 2,487 | 2,293 |
| Flash-Next IQ2_XS | **145.8** | 127.3 | 166.7 | 139.6 | 3,002 | 2,068 |
| Flash-Next IQ3_XXS | **116.4** | 98.9 | 100.4 | 89.0 | 1,947 | 1,129 |
| Flash-Next IQ3_S | **88.0** | 76.6 | 66.4 | 60.8 | 1,181 | 798 |

Both of the Coder's figures are from the same afternoon. The other four v0.1.5 figures are from before resizable BAR was turned on, which gave the Coder about 5 %, so part of their gain is the machine's.

## Memory

<!-- memory: tools/results.py table -->
| model | GGUF quant | weights the card works with, GiB | system RAM for 2 x 256K, GiB | cache in the speed run, tokens |
|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | 27.2 | 22 (24 GB machine) | 262,216 (`i8`) |
| Flash-Next | Q2_0 | 34.8 | 31 (32 GB machine) | 262,176 (`i8`) |
| Flash-Next | IQ2_XS | 36.2 | 32 (40 GB machine) | 262,176 (`i8`) |
| Flash-Next | IQ3_XXS | 43.5 | 39 (40 GB machine) | 262,176 (`i8`) |
| Flash-Next | IQ3_S | 50.7 | 46 (48 GB machine) | 262,176 (`i8`) |
| Hy4.1-flash | IQ2_XXS | 41.4 | 30 (32 GB machine) | 262,208 (`i8`) |
| Hy4.1-flash | Q2_K_XL (2 x 56K) | 54.9 | 43 (48 GB machine) | 89,508 (`i8`) |
<!-- end memory -->

- **Weights the card works with** are the bytes it computes with, wherever they sit: what doesn't fit in its 32 GB waits in system RAM. The image tower, the embedding, the n-gram table and the draft head aren't in it.
- **System RAM** is worked out, not measured: two requests of 256K, an `i8` cache, 1 GiB for finished conversations and 6 GiB for the rest of the system. [SERVE.md](SERVE.md#how-much-system-ram) has other setups, and Hy4.1-flash's other builds.

## Accuracy

Two separate questions. KL says how far one model's word choices are from another's: 0 is identical, lower is better.

### Do we run the file correctly?

Our server's own text, scored again by llama.cpp on the same GGUF. This is the measure of our work.

| model | text | KL, mean | median | same top word | the same with our plain, slower kernels |
|---|---|---|---|---|---|
| Flash-Next Coder IQ1_M | 264 prompts | 0.0110 +- 0.0019 | 0.0003 | 96.75 % | 0.0114 +- 0.0020 |
| Flash-Next Q2_0 | 264 prompts | 0.0066 +- 0.0013 | 0.0002 | 98.06 % | 0.0065 +- 0.0011 |
| Flash-Next IQ2_XS | 264 prompts | 0.0109 +- 0.0025 | 0.0002 | 97.42 % | 0.0106 +- 0.0022 |
| Flash-Next IQ3_XXS | 264 prompts | 0.0107 +- 0.0018 | 0.0002 | 97.36 % | 0.0112 +- 0.0019 |
| Flash-Next IQ3_S | 264 prompts | 0.0128 +- 0.0024 | 0.0002 | 97.37 % | 0.0124 +- 0.0023 |
| Hy4.1-flash IQ2_XXS | 66 chat questions | 0.0025 +- 0.0004 | 0.0001 | 97.79 % | 0.0023 +- 0.0003 |
| Hy4.1-flash IQ2_XXS | 132 plain texts | 0.0138 +- 0.0045 | 0.0002 | 97.19 % | 0.0125 +- 0.0043 |

- **The faster kernels cost nothing this test can see:** the two KL columns differ by less than their error on every row.
- **Flash-Next's rows are v0.1.5's,** of 23 December, against llama.cpp b12738. v0.1.6's faster path is scored in the next section instead. Hy4.1-flash's are v0.1.7's, against b13562, without drafts.
- **Hy4.1-flash on plain text:** 1 % of the steps hold about half of the KL, and llama.cpp differs from itself by 0.022 there when it reads a reply in one batch or a token at a time ([record](attempts/2026-12-28-hy41-flash.md#accuracy-against-llamacpp)).
- Our cache is `i8` and llama.cpp's f16; how much of the figure that explains isn't measured.

### What did the small file lose?

The distance from the original full-size model. This is the price of the publisher's quant, not of our kernels.

| model | KL: llama.cpp | our exact kernels | as shipped, v0.1.6 | same top word, as shipped |
|---|---|---|---|---|
| Flash-Next Coder IQ1_M | 0.533 | 0.534 | **0.536** | 72.70 % |
| Flash-Next Q2_0 | - | 0.339 | **0.335** | - |
| Flash-Next IQ2_XS | - | 0.300 | **0.300** | - |
| Flash-Next IQ3_XXS | - | 0.202 | **0.212** | - |
| Flash-Next IQ3_S | 0.141 | 0.144 | **0.136** | 88.82 % |
| Hy4.1-flash IQ2_XXS | 0.852 | - | - | 71.9 % (llama.cpp) |

- **The file loses far more than any engine or kernel adds.**
- **Compare the Flash-Next rows with each other only.** They are scored on [one public recording](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits) of the full model, 29,043 steps of code, prose and WikiText-2; Hy4.1-flash's is another, on plain text. The Coder is held
  against the model it was pruned from, so its missing experts count.
- **Differences of about 0.005 say nothing:** adding the same numbers in another order moved these figures by 0.001 to 0.005. IQ3_S as shipped isn't better than its exact kernels.
- **What v0.1.6's faster path adds by itself,** on long agent sessions against the exact kernels: Coder 0.010, IQ3_S 0.010, IQ3_XXS 0.007, IQ2_XS 0.010, Q2_0 0.016, each within about 0.008 ([record](attempts/2026-12-28-prompts-and-copies.md)).

## Other publishers' quants

For comparison: accuracy only, scored with Radiance's own tool against StillDeadcode's recordings. That is a third kind of recording, so these don't compare with the tables above, only between quants of one model.

<!-- others: tools/results.py table -->
| model | quant | cards | weights, GiB | KL from the full model | worst 1 % | same top word |
|---|---|---|---|---|---|---|
| Flash-Next (StillDeadcode) | iqr-v4 | 2 | 62.0 | 0.0224 | 0.29 | 94.93 % |
| Flash-Next (StillDeadcode) | fp8-iq4r-moe | 2 | 62.3 | 0.0250 | 0.34 | 94.54 % |
| Qwen3.8-27B (StillDeadcode) | iq2r-l-v4 | 1 | 8.4 | 0.0349 | 0.39 | 93.53 % |
| Qwen3.8-27B (Unsloth) | UD-Q2_K_XL (llama.cpp) | 1 | 8.5 | 0.0598 | 0.63 | 90.93 % |
| Qwen3.8-27B (ByteShape) | IQ3_XS 3.01 bpw (llama.cpp) | 1 | 8.8 | 0.0842 | 0.91 | 89.63 % |
| Qwen3.8-27B | GSQ-RCO IQ3_XXS (llama.cpp) | 1 | 9.0 | 0.0629 | 0.67 | 90.86 % |
| Qwen3.8-27B (Unsloth) | UD-IQ3_XXS (llama.cpp) | 1 | 9.5 | 0.0489 | 0.49 | 91.73 % |
| Qwen3.8-27B (StillDeadcode) | iq3r-s-v4 | 1 | 9.6 | 0.0216 | 0.23 | 94.92 % |
| Qwen3.8-27B (StillDeadcode) | iq4r-v4 | 1 | 13.5 | 0.0046 | 0.04 | 97.82 % |
<!-- end others -->

- **Flash-Next** rows need two cards. **Qwen3.8-27B** rows are on the public set of StillDeadcode's [challenge](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge), 1,167,650 steps; its card gives iq4r-v4 0.0044 on the private set, so the two agree to about 5 %.
- Scored on Radiance 2.10.1 with a `bf16` cache and no drafts, over the text the model wrote itself. The rows marked llama.cpp ran there.

## How it was measured

- **Machine:** one R9700 (32 GB) in PCIe 3.0 x16 with resizable BAR on; Intel Core i5-7600 (4 cores, 2017); 64 GB of DDR4-2400, 40 of it for the virtual machine everything runs in; Linux, rootless podman, every pack on an SSD.
- **Speed:** BetterBench, 20 passes for each kind of text ([how it is run, and every raw run](../benchmark/README.md)), after a quick pass that is thrown away, so most table rows are already in RAM. Its prompts come out shorter than their names: about 1.5K, 6K, 12K, 23.5K and 47K tokens. Every model drafts two tokens a step, with copied drafts beside them on the Coder.
- **To repeat a speed:** check out the commit in its row, run `tools/build.sh`, then `tools/measure.sh`. Compare versions within one day: a changed firmware setting once moved a figure by 5 %.

To add a row:

```
MODEL=PACK.rad tools/measure.sh NAME speed
MODEL=PACK.rad tools/measure.sh NAME kl REFDIR
tools/results.py sizes PACK FIRST-SHARD.gguf       # for the system RAM column
```

`NAME` is a `tools/serve_default.sh` name. The figures go to `benchmark/results/PACK.json`, where `model`, `quant`, `cards` and `order` are filled in by hand, and `tools/results.py table` redraws the marked tables.
The accuracy tables of our own packs are typed.
