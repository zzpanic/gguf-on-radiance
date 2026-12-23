# References

What others have published on the questions we work on, and what it means here. Assume an idea has been had before: look here, then search, then add what turned up,
with the ideas that turned out not to be new. Code repositories are in `mined.toml` (`python3 tools/mined.py`), copied code in
[THIRD_PARTY.md](../third_party/THIRD_PARTY.md).

**Read** says how far a claim can be trusted: *paper* = its main sections were read; *search* = only a search summary, so read it before relying on a figure.
**Use**: *used* = it changed something here; *lead* = worth trying; *background* = explains what we see.

## How much accuracy a faster calculation may cost

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| [Displacement Is Not Direction](https://arxiv.org/abs/2606.19558), arXiv 2606.19558 | In 28 quants of a 35B expert model, benchmark scores had no relation to KL below 0.064 | No fixed KL limit; a small KL proves neither harm nor safety | used: [KL.md](KL.md#how-much-may-a-faster-kernel-cost) | paper, 24 Dec |
| [The Price of Precision](https://arxiv.org/abs/2610.15629), arXiv 2610.15629 | Prices time and KL for each weight group on AMD cards and picks the best mix. Separate KLs rank well and overstate the sum | The nearest thing to this experiment. It covers weights and the KV cache; we do the arithmetic inside kernels | used: one at a time, then all together | paper, 24 Dec |
| [AutoQuantize](https://nvidia.github.io/Model-Optimizer/announcements/autoquantize.html), NVIDIA | One layer at a time scored by KL or gradient, then the best mix within a budget. 8-bit is a good middle step | The same method, for how weights are stored | background | search, 24 Dec |
| [Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141), arXiv 2407.09141 | A benchmark score can stay level while many single answers change | Count changed answers, not only the score | lead | search, 24 Dec |
| [Fireworks on KL](https://fireworks.ai/research/llm-quantization-quality-kl-divergence.md) | Rule of thumb: below about 0.007 is high quality | One vendor's figure; not a limit | background | search, 24 Dec |
| fitq (`mined.toml`) | Publishes KL beside a BF16 noise floor, 0.006-0.023 on models with hyper-connections | The noise floor isn't our idea, and theirs isn't zero either | used | repository, 21 Dec |

## Why a harmless change alters the text

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| [Numerical Sources of Nondeterminism](https://arxiv.org/abs/2506.09501), arXiv 2506.09501 | The order of sums at 16-bit precision alone moved a small model's scores by up to 9 % | Our noise floor (KL 0.003) has the same cause; compare task scores over several runs | background | search, 24 Dec |
| [Beyond Routing Flips](https://arxiv.org/abs/2612.02954), arXiv 2612.02954 | Where two experts are nearly tied, a rounding difference swaps them and the output jumps | May be why size of error hardly matters here. Untested on our model | lead: count swapped experts | search, 24 Dec |
| [HDA-MoE](https://arxiv.org/abs/2609.08682), arXiv 2609.08682 | Swapping a low-ranked expert changes little, the first one more | Would explain why most steps don't move | background | search, 24 Dec |

## The KV cache

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| [KVarN](https://arxiv.org/abs/2606.03458), arXiv 2606.03458 | Cache errors build up over layers and over the length of a reply; tests must let later tokens be computed from the rounded cache | The build-up question. Our depth test works that way | used: the depth test is read against it | search, 24 Dec |
| [KVTuner](https://arxiv.org/abs/2502.04420), arXiv 2502.04420 | Layers differ in how much they mind, the same ones for any text; keys matter more than values; 8-bit is close to lossless | If `i8` costs too much at depth: keep only the sensitive layers, or the keys, finer | lead | search, 24 Dec |
| [SQuat](https://arxiv.org/abs/2503.24358), arXiv 2503.24358 | Errors in early tokens grow while decoding | As KVarN | background | search, 24 Dec |
| [MixKVQ](https://arxiv.org/abs/2512.19206), arXiv 2512.19206 | A few outlier channels in the keys cause much of the error | Check our keys for outliers before choosing a finer format | lead | search, 24 Dec |
| [AnTKV](https://arxiv.org/abs/2506.19505), arXiv 2506.19505 | A few tokens are far more sensitive than the rest | Keep those finer | background | search, 24 Dec |
| [NVFP4 KV cache](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/), NVIDIA | A 4-bit cache cost under 1 % on their tests, up to 64K | Their models, their figures. Our 4-bit cache moves the text about three times the noise | background | search, 24 Dec |

## Arithmetic tricks in kernels

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| Quake III's fast inverse square root | Reading a number's bits as another type gives nearly the answer; one correction finishes it | The maintainer's starting point: use how numbers are stored, know the accuracy needed | used | well known |
| llama.cpp's x86 kernels (`mul_sum_i8_pairs`) | Signs are moved onto the other operand by one byte instruction | `G4R_I8_BITS` is the same family: the card has no such instruction, so a subtraction and a byte permute do it. The idea isn't new; the gfx1201 form wasn't in the sources searched | background | search, 24 Dec |
| [Kernels and codebooks for Arm CPUs](https://arxiv.org/abs/2501.00032), arXiv 2501.00032 | `iq4_nl` decoded by the CPU's table instruction, weights repacked for it | Our `iq4_nl` does the same with byte permutes. Repacking is open to us only as a layout change | lead: compare layouts | search, 24 Dec |
| [Pretraining with NVFP4](https://arxiv.org/abs/2509.25149), arXiv 2509.25149 | Rounding to nearest for weights and activations; about 15 % of the network, mostly its end, kept finer | Supports looking for errors that lean one way, and at the last layers first | background | search, 24 Dec |

## Power and heat

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| [The Illusion of Power Capping in LLM Decode](https://arxiv.org/abs/2605.11999), arXiv 2605.11999 | Writing a reply is held back by memory and stays under the power limit, so a lower clock costs almost nothing there | Would mean less arithmetic buys no clock while decoding, unless the card is at its limit: ours has to be measured | lead: power during decode | search, 24 Dec |
| [Energy-Performance Tradeoffs](https://arxiv.org/abs/2501.08219), arXiv 2501.08219 | Decode hardly minds the clock | As above; on prompts our card does sit at its limit | background | search, 24 Dec |
