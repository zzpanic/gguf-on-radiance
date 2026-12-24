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
| [Don't Skip the Baseline](https://arxiv.org/abs/2610.28369), arXiv 2610.28369 | Four dynamic expert-skipping methods (NAEE, DiEP, MoDES, Ada-K) against simply lowering top-k for every token, on Qwen3-30B-A3B, Gemma4-26B-A4B and Qwen3-VL-30B-A3B: none beat the static cut consistently at the same measured expert count | Test `G4R_TOPK` first, and hold any threshold or learned form against it | used: [SHORTCUTS.md](SHORTCUTS.md) | paper by a summary of its text, 24 Dec |
| [Mixture of Cache-Conditional Experts](https://arxiv.org/abs/2412.00099), arXiv 2412.00099 | Cache-Prior: the experts already in memory get a bonus of λ times the router scores' running range before the top k are taken; the router's own weights are kept. Misses fell by about half on four models (Qwen1.5-MoE 35 to 16 %) for 0.1-3 % more WikiText perplexity and under 0.1 point on MMLU and GSM8K; over 2x on phones | The strongest lead for IQ3_S, whose extra time is experts copied from RAM. Needs the residency map in the router; `tools/route_study.py` simulates it from a logged run | lead | paper by a summary of its text, 24 Dec |
| [ReaLM](https://arxiv.org/abs/2503.24053), arXiv 2503.24053 | Adds errors to one part of a model at a time: parts differ widely in what they stand | The same idea as `G4R_NOISE`: turn one kernel's error up until the model notices | used | search, 24 Dec |
| [Unsloth's Flash-Next guide](https://unsloth.ai/docs/models/qwen3.8-next) | KL of their packs against BF16: `Q8_0` 0.027 and 94.1 % same top token, `UD-IQ3_XXS` 0.165, `UD-Q2_K_XL` 0.225 | Even 8 bits moves this model that much. Text and method aren't stated, so not comparable with ours | background | paper, 24 Dec |
| [BF16 logits of Flash-Next](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits) | The original's answers at 32,359 positions, with token ids, checksums and method; its own noise floor is 0.015 | Scores our packs against the original with `tools/kld_import.py`. After the split by kernel | lead | paper, 24 Dec |

## Building the error budget

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| [radiance-gguf-pack](https://github.com/ErikBAndersen/radiance-gguf-pack), ErikBAndersen | Serves a GGUF's blocks as stored and as close to llama.cpp "as two correct implementations get": KL about 0.0003, the same tokens fed to both. The pack's own loss against BF16 stands apart, 0.0116 (Mistral-7B; both without experts) | **Where the accuracy question started** (the maintainer): how little error can a kernel add? We ask the next one, how much it may. The two projects began separately: ours was first committed on 11 December, theirs on the 17th from earlier work of its own; we read it from the 22nd. Their two columns are our two accounts, calculation and data | used | README at `ef9237c`, 24 Dec |
| [Guide to the expression of uncertainty in measurement](https://www.bipm.org/documents/20126/2071204/JCGM_100_2008_E.pdf) (GUM, JCGM 100:2008), and [NIST's handbook](https://itl.nist.gov/div898/handbook/mpc/section5/mpc56.htm) | List every source with its size, its sensitivity (how far the result moves for each unit of it) and how many observations stand behind it; add independent ones as the root of the sum of squares, correlated ones directly | The frame for our accuracy budget, from the maintainer's physics training. We lack sensitivities (`G4R_NOISE` measures them) and observations (one harmless change is one) | used: skill `accuracy-budget` follows clause 8; 5.1.4 is our known-error test | paper: clause 8 and parts of 5, 24 Dec |
| [Morris method](https://en.wikipedia.org/wiki/Morris_method) | Change one input at a time from several starting points: the mean effect ranks the inputs, its spread shows which ones act together | If the kernel groups turn out to depend on each other | lead | article, 24 Dec |
| [JCGM 101:2008](https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf), the GUM's supplement on Monte Carlo | Propagate every input's whole range by drawing them together, not only by sensitivities, and check the result against the simpler model | `tools/inject/budget.py sensitivity`: inputs one at a time, then all drawn together; a verdict counts as settled when nine draws in ten agree ([INJECTION.md](INJECTION.md#settling-the-answer-sensitivity-checks)) | used | search (research notes), 24 Dec |
| Error through an expert model's layers, arXiv 2611.12634 | On Qwen3-30B-A3B, KL grows as the error to the power 0.63, not 2; the share of changed expert choices as 0.41 | Why a place before a choice gets its own beta in the error model, and may come out near 1 | lead | search (research notes), 24 Dec |
| [Saturation Makes Quantization Error Additive](https://huggingface.co/papers/2607.12266.md), arXiv 2607.12266 | Measured each part alone and added: the sum overstated the whole by 71-376 % on large errors | Expect sets of large errors to add to less than their parts; stage 3's large set tests it | lead | search (research notes), 24 Dec |
| [LAMP](https://arxiv.org/abs/2601.21623), arXiv 2601.21623 | An error matters only where the next operation magnifies it. Finds those few results and recomputes them more exactly: with 16-bit (bf16) sums, redoing 8.3 % gave the error of a format with 3 more bits. GPT-2, attention's products, simulated, no speeds | Precision chosen inside a calculation has been done. For us: compute cheaply, redo only the doubtful ones. First place to look is the expert choice, where the 10th and 11th nearly tie | lead | paper, 24 Dec |
| [Accumulation guided by error analysis](https://arxiv.org/abs/2503.15568), El Arar and others, arXiv 2503.15568 | The theory behind it: give each result precision in proportion to how much its error is magnified, found from a cheap first pass | As above | background | abstract, 24 Dec |
| [Rounding errors of neural networks](https://tmary.perso.lip6.fr/doc/BEA_NN.pdf), Beuzeville and others | Errors that average zero grow with the root of the number of steps, not the number | Why leaning errors matter more than large ones | background | search, 24 Dec |
| Sources of error in numerical analysis, [Heath's slides](https://classpages.cselabs.umn.edu/Fall-2021/csci5304/HeathSlides/chap01.pdf), [Bindel's notes](https://www.cs.cornell.edu/~bindel/nmds/bg_error.html) | Keep the errors of the model, the data, the method and the rounding apart; no use making one far smaller than the rest | Data error and computational error are the two accounts, and the textbook form of our four layers ([KL.md](KL.md#the-layers-of-loss)) | used | search, 24 Dec |
| [Synthesizing Efficient Low-Precision Kernels](https://people.mpi-sws.org/~eva/papers/atva2019.pdf), Izycheva, Darulova, Seidl | A given error budget is shared out over the operations of a kernel by calculation, then the cheapest forms are picked; 2.23 times fewer cycles | The nearest thing to spending an error budget inside a kernel. Small scalar kernels, proven worst cases | lead: their way of sharing out | search, 24 Dec |
| [Fixed Point Quantization of Deep Convolutional Networks](https://arxiv.org/abs/1511.06393), arXiv 1511.06393 | Calculates each layer's noise from the bit widths and picks the widths from that. The calculated figures miss the measured ones but follow the same trend | Calculate first, measure to check: calculation ranks, it doesn't replace the test | lead | search, 24 Dec |
| [Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/abs/2611.38968), arXiv 2611.38968 | An error bound for models that mix attention and linear attention: it doubles for each bit removed, and is loose in practice | Same kind of model as Flash-Next | lead: read before calculating the KV layer | search, 24 Dec |
| [INT v.s. FP](https://arxiv.org/abs/2510.25602), arXiv 2510.25602 | Theorem 1 gives the error of int8 with one scale a block from one property of the numbers, largest over typical size (the crest factor). In blocks of 32 of a Llama model's activations: median 2.48, worst 4.26 | By that formula 0.55 % for us at their median, 0.94 % at their worst. Our own crest factors still to be measured | used: to calculate int8 dense rows | paper: section 4 and table 2, 24 Dec |
| [HAWQ-V3](https://arxiv.org/abs/2011.10680), arXiv 2011.10680 | Measures each layer's time at each precision on the device, estimates its harm, and solves for the best mix within a limit. Image models: 1.45 times the speed of 8 bits with 4 bits throughout, 1.23 with a mix. Takes the layers' errors as independent | The closest published method for choosing. Good for candidates; ours aren't independent, so the mix is tested whole | background | search, 24 Dec |
| [Memory-Bound but Not Bandwidth-Limited](https://huggingface.co/papers/2605.30571), arXiv 2605.30571 | Writing a reply with 7-8B models: a small L4 reaches about 81 % of its memory speed, an H100 about 27 % | A faster card is harder to fill. Our step is at about 63 % (9.7 of 15.5 ms). No figures found for this card's generation or for expert models | background | search, 24 Dec |

## Why a harmless change alters the text

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| [Numerical Sources of Nondeterminism](https://arxiv.org/abs/2506.09501), arXiv 2506.09501 | The order of sums at 16-bit precision alone moved a small model's scores by up to 9 % | Our noise floor (KL 0.003) has the same cause; compare task scores over several runs | background | search, 24 Dec |
| [Beyond Routing Flips](https://arxiv.org/abs/2612.02954), arXiv 2612.02954 | Where two experts are nearly tied, a rounding difference swaps them and the output jumps | May be why size of error hardly matters here. Untested on our model | lead: count swapped experts | search, 24 Dec |
| [How Far Does Second-Order Linear Response Predict Quantization Mismatch?](https://arxiv.org/abs/2611.12634), arXiv 2611.12634 | On a 30B expert model with 8-bit weights, KL grows only as error^0.63, because choices of experts flip: 6.6 % at a quarter of the error, 11.7 % at all of it. Full precision and bf16 already differ in 12 % of the choices. The usual squared rule fails there, worst for small errors; they call that run inconclusive as a test | The likely cause of what we see: a floor any change reaches, parts that don't add, then a steady climb. The squared rule can't calculate our small errors | used; lead: count our flips | paper: the expert-model part, 24 Dec |
| StillDeadcode's IQR-V4 model cards (Qwen3.8-27B; Qwen4-35B-A3B), on Hugging Face | KL against BF16 on 1.05M and 5.50M positions. The dense 27B falls steadily to 0.0005 at 8 bits. The 35B with experts levels off: 0.0180 at `iq5r-s`, 0.0139 at `iq6r`, 0.0122 at 8 bits. No noise floor stated | An expert model may have a floor near 0.012 there that more bits don't remove; flips of experts would explain it (our reading). KL figures of dense and expert models don't compare | background; lead | model cards, 24 Dec |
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
| [The Illusion of Power Capping in LLM Decode](https://arxiv.org/abs/2605.11999), arXiv 2605.11999 | Writing a reply is held back by memory and stays under the power limit, so a lower clock costs almost nothing there | Would mean less arithmetic buys no clock while decoding, unless the card is at its limit. Ours is: 291-298 W of 300 while decoding | background | search, 24 Dec |
| [Energy-Performance Tradeoffs](https://arxiv.org/abs/2501.08219), arXiv 2501.08219 | Decode hardly minds the clock | Not tested here | background | search, 24 Dec |

## Classic techniques and where they show up here

Older computer science with the same shape as our problems. "Not tried" = nothing in `attempts/` under those words on 24 December; the ideas are guesses until worked out.

| Technique | What it does | Here | State | Read |
|---|---|---|---|---|
| Quake: a true division only every 16 pixels, estimates between ([on it](https://archive.gamedev.net/archive/reference/articles/article331.html)) | Spends accuracy only where the eye would notice | The noise-floor rule: exact steps where the answer needs them, cheap ones elsewhere | used | search, 24 Dec |
| Quake: that slow division runs while the pixels are drawn (same source) | Hides a long wait behind other work | Weights loaded while the kernel before still runs: chained launches, `G4R_I8_LEAN` | used | search, 24 Dec |
| Quake: which walls can be seen from each room, worked out beforehand | Never fetches what can't be needed | Which experts stay on the card, and expert prefetch. Asking which experts follow which: not tried | lead | well known |
| Bit tricks on several small values in one register (Hacker's Delight, "SWAR") | One instruction does the work of four | `G4R_I8_BITS` | used | well known |
| Tables of partial sums ("method of four Russians"); for low-bit models [T-MAC](https://arxiv.org/abs/2407.00088), arXiv 2407.00088, up to 4x on CPUs | Works out each possible small sum once, then looks it up | The iq grids repeat over thousands of rows, but every value has its own sign, which multiplies the table by 128; and here a table read costs more than a four-way dot. `q2_0` has no signs, and is already near its limit | not tried, poor odds | search, 24 Dec |
| Dither (audio, images) | A little noise so rounding errors don't lean one way | For attention's three cut-offs, if their lean of about -0.04 % turns out to matter. They are Radiance's | lead | well known |
| Compensated summation (Kahan) | Carries the rounding error along, so a long sum stays exact | Sums are f32 already; only where a bf16 value is added to again and again, as between layers | not tried | well known |
| Branch prediction | Guess ahead, check, throw away wrong guesses | Draft tokens. A processor also tracks how sure it is, as an adaptive draft depth would | used; depth is next | well known |
| Bounds that rule out most of a search | Skips work that can't win | The output-layer screen ([OPTIMISING.md](OPTIMISING.md), rule 9) | on file | our records |
| Amdahl's law | A part's speed-up counts only by its share of the total | `iq2_xs` is 21 % faster and the Coder has none; `iq2_s` is 9 % faster and it has 20 layers | used | well known |
