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
| [Beyond the Gate (CASE)](https://arxiv.org/abs/2612.18209), arXiv 2612.18209 | Skips routed experts by contribution, the gate's weight times the size of the expert's output, not by the weight alone | The rank to use if experts are ever dropped on IQ3_S; a fixed lower top-k stays the baseline to beat | lead | through Maya's code (`c5cbaff2`), 27 Dec; paper not read |
| [CAPE-MoE](https://arxiv.org/abs/2612.24005), arXiv 2612.24005 | A prompt chunk's tokens all choose from one smaller pool of experts | Fewer experts copied for a prompt on IQ3_S; lossy, and prompts there aren't the target now | background | through Maya's settings page, 27 Dec; paper not read |
| [Mixture of Cache-Conditional Experts](https://arxiv.org/abs/2412.00099), arXiv 2412.00099 | Cache-Prior: the experts already in memory get a bonus of λ times the router scores' running range before the top k are taken; the router's own weights are kept. Misses fell by about half on four models (Qwen1.5-MoE 35 to 16 %) for 0.1-3 % more WikiText perplexity and under 0.1 point on MMLU and GSM8K; over 2x on phones | The strongest lead for IQ3_S, whose extra time is experts copied from RAM. Needs the residency map in the router; `tools/route_study.py` simulates it from a logged run | lead | paper by a summary of its text, 24 Dec |
| [ReaLM](https://arxiv.org/abs/2503.24053), arXiv 2503.24053 | Adds errors to one part of a model at a time: parts differ widely in what they stand | The same idea as `G4R_NOISE`: turn one kernel's error up until the model notices | used | search, 24 Dec |
| [Unsloth's Flash-Next guide](https://unsloth.ai/docs/models/qwen3.8-next) | KL of their packs against BF16: `Q8_0` 0.027 and 94.1 % same top token, `UD-IQ3_XXS` 0.165, `UD-Q2_K_XL` 0.225 | Even 8 bits moves this model that much. Text and method aren't stated, so not comparable with ours | background | paper, 24 Dec |
| [BF16 logits of Flash-Next](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits) | The original's answers at 32,359 positions, with token ids, checksums and method; its own noise floor is 0.015 | Scores our packs against the original with `tools/kld_import.py`. After the split by kernel | lead | paper, 24 Dec |

## Building the error budget

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| [radiance-gguf-pack](https://github.com/ErikBAndersen/radiance-gguf-pack), ErikBAndersen | Serves a GGUF's blocks as stored and as close to llama.cpp "as two correct implementations get": KL about 0.0003, the same tokens fed to both. The pack's own loss against BF16 stands apart, 0.0116 (Mistral-7B; both without experts) | **Where the accuracy question started** (the maintainer): how little error can a kernel add? We ask the next one, how much it may. The two projects began separately: ours was first committed on 11 December, theirs on the 17th from earlier work of its own; we read it from the 22nd. Their two columns are our two accounts, calculation and data | used | README at `ef9237c`, 24 Dec |
| [Guide to the expression of uncertainty in measurement](https://www.bipm.org/documents/20126/2071204/JCGM_100_2008_E.pdf) (GUM, JCGM 100:2008), and [NIST's handbook](https://itl.nist.gov/div898/handbook/mpc/section5/mpc56.htm) | List every source with its size, its sensitivity (how far the result moves for each unit of it) and how many observations stand behind it; add independent ones as the root of the sum of squares, correlated ones directly | The frame for our accuracy budget, from the maintainer's physics training. We lack sensitivities (`G4R_NOISE` measures them) and observations (one harmless change is one) | used: skill `accuracy-budget` follows clause 8; 5.1.4 is our known-error test | paper: clause 8 and parts of 5, 24 Dec |
| [Tolerance stack-ups](https://faculty.washington.edu/fscholz/DATAFILES498B2008/TOLSTACK.pdf) (Scholz), and [JCGM 106:2012](https://www.oiml.org/en/files/pdf_g/g001-106-e12.pdf) on conformity | A limit on the whole is shared out over the parts, added as worst case or as squares; a part passes only with the measurement's own uncertainty counted | The maintainer's rule that every kernel gets a tolerance and is inspected in a bench ([KL.md](KL.md#each-places-tolerance)) | used: the frame | search, 27 Dec |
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
| llama.cpp's CPU kernels for the I and K quants (`ggml_vec_dot_iq2_s_q8_K` and its kin) | A block's small scales are whole numbers: they multiply the integer sums, and the one real scale is applied once a block of 256 | `G4R_WM_FOLD` is the same algebra moved one step earlier, into the weight, so that a matrix instruction can do the summing. Exact there because (2n + 1) g fits f16's 11 bits. No GPU kernel doing it turned up | used | well known; two searches, 27 Dec |
| Linnea; TENSAT | Programs that rewrite a matrix expression into equal ones and pick by cost. Linnea: 4 % more arithmetic ran 27 % faster | They work on whole matrices, not on packed weights in a kernel. The list of rewrites in `try-kernel-form` is the by-hand version; count, then time | background | search, 27 Dec |
| AlphaEvolve, OpenEvolve | A model writes variants, a test times them, the best breed | What `tests/quick.sh` and the bench do by hand. OpenEvolve's own kernel example ended 3.2 % slower than the original | background | search, 27 Dec |
| Strassen and its kin | 7 multiplications for 8, for sums of blocks prepared first | 1.1-1.2 times on large plain matrices on a V100. It adds weight blocks together, which packed weights can't do without unpacking | background | search, 27 Dec |
| Quake III's fast inverse square root | Reading a number's bits as another type gives nearly the answer; one correction finishes it | The maintainer's starting point: use how numbers are stored, know the accuracy needed | used | well known |
| llama.cpp's x86 kernels (`mul_sum_i8_pairs`) | Signs are moved onto the other operand by one byte instruction | `G4R_I8_BITS` is the same family: the card has no such instruction, so a subtraction and a byte permute do it. The idea isn't new; the gfx1201 form wasn't in the sources searched | background | search, 24 Dec |
| [Kernels and codebooks for Arm CPUs](https://arxiv.org/abs/2501.00032), arXiv 2501.00032 | `iq4_nl` decoded by the CPU's table instruction, weights repacked for it | Our `iq4_nl` does the same with byte permutes. Repacking is open to us only as a layout change | lead: compare layouts | search, 24 Dec |
| Ogita, Rump and Oishi, *Accurate sum and dot product*, SIAM J. Sci. Comput. 26 (2005) | Dot2: each product split exactly by an FMA, the running sum kept exact by TwoSum, the lost parts summed alongside; as accurate as twice the precision | `G4R_CR`'s sum ([EXACT.md](EXACT.md)), with a bound carried so that each output can be rounded once, correctly | used | from memory, 25 Dec; the bound is derived in `g4r_cr.h` and checked against an exact sum |
| Boldo and Melquiond, *Emulation of FMA and correctly rounded sums: proved algorithms using rounding to odd*, IEEE Trans. Computers 57 (2008) | A sum rounded to odd in a format two or more bits wider, then rounded to nearest, gives the correctly rounded result | `G4R_CR`'s second pass: double precision rounded to odd, then to bf16 or f32 | used | from memory, 25 Dec |
| [Pretraining with NVFP4](https://arxiv.org/abs/2509.25149), arXiv 2509.25149 | Rounding to nearest for weights and activations; about 15 % of the network, mostly its end, kept finer | Supports looking for errors that lean one way, and at the last layers first | background | search, 24 Dec |

## Drafting on expert models, and lossless weight forms

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| [HybridSpec](https://arxiv.org/abs/2611.04055), arXiv 2611.04055 | On delta-net and expert hybrids (Qwen3.5/3.6-35B-A3B, A100) verification cost rises 71 % from 4 to 16 rows. Length chosen from a measured cost curve (1.19x), a draft token cut at the first router by the new experts it brings (1.06x), one commit kernel for the delta-net state; lossless | The same kind of model. The router cut is new to us ([reference mining](attempts/2026-12-28-reference-mining.md)); the state commit is stock Radiance already | lead | summary of its text, 28 Dec |
| [Routing the Speculation](https://arxiv.org/abs/2612.32635), arXiv 2612.32635 | A verify step's cost follows the count of distinct experts it activates, not its tokens: fit R² 0.78 to 0.92 on Qwen3-30B-A3B | A draft cost table here needs an expert term | lead | summary of its text, 28 Dec |
| [LuckySpec](https://arxiv.org/abs/2612.19204), arXiv 2612.19204 | In a verify window each token keeps its core experts and reuses ones already fetched; +19-20 % on a 512-expert model, 86 % fewer PCIe misses with a small expert cache | Lossy; the lead for IQ3_S's expert copies | lead | abstract, 28 Dec |
| [TreeWY](https://arxiv.org/abs/2608.20961), arXiv 2608.20961 | Delta-net verification without a state per draft row (one triangular solve, the accepted state rebuilt on commit); not bit-identical; trees correct but no throughput win | Radiance keeps update factors and replays the accepted prefix, the same saving | background | summary of its text, 28 Dec |
| [SeqMoE](https://arxiv.org/abs/2609.12978), arXiv 2609.12978 | Experts predicted several steps ahead, eviction by predicted reuse ("probabilistic Belady"): 96.97 % hits at 45 % of experts on the card against 88.50 % for LRU, at batch 1 | The upper bound for a better eviction on IQ3_S, by replaying a logged route offline | lead | summary of its text, 28 Dec |
| [Ferry](https://arxiv.org/abs/2612.14885), arXiv 2612.14885 | Lossless offloading: missed experts in scratch frames, decayed scores and a next-step forecast for residency, exponent-compressed copies | The frames and the scores are for Radiance's placement; the compression doesn't fit iq codes | lead | summary of its text, 28 Dec |
| [SpecFit](https://arxiv.org/abs/2610.15417), arXiv 2610.15417 | With offloaded experts, verify only the draft tokens whose expert copies pay; 7.0-21.6 % over cached EAGLE-3 | Draft length chosen by copies on IQ3_S; exact | lead | summary of its text, 28 Dec |
| [Specter](https://arxiv.org/abs/2511.14102), arXiv 2511.14102 | A quantized draft that shares the target's routers predicts its experts (top-4 match 90.8 %), copies overlap drafting, hits are computed before misses; 1.50x a token at batch 1 on PCIe 4.0 | Hit-first order in a layer is exact here; prediction needs a drafter that runs the target's routers, which ours don't | lead | summary of its text, 29 Dec |
| [Collision-free hot tier for Engram](https://arxiv.org/abs/2601.16531), arXiv 2601.16531 | The top 100,000 2-grams cover about 55 % of lookup queries (a training-time table change there) | A preloaded set of hot rows for the cold lookup table | lead | summary of its text, 29 Dec |
| [NyoomFloat12](https://neurips.cc/virtual/2026/poster/153072), NeurIPS 2026 | bf16 weights in a fixed 12 bits with a per-matrix list of verbatim values; up to 1.21x a memory-bound GEMV | An escape path for the hyper-connection repack dropped on 19 December | lead | abstract, 28 Dec |
| [Unweight](https://research.cloudflare.com/papers/unweight-2026.pdf), Cloudflare | Huffman-coded bf16 exponents, about 68 % of the size; 40.7 % slower decode at one request on an H100 | Variable-length codes don't pay at one request | background | summary of its text, 28 Dec |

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
| Compensated summation (Kahan) | Carries the rounding error along, so a long sum stays exact | Sums are f32 already; only where a bf16 value is added to again and again, as between layers | the dot-product form is `G4R_CR` (below); between layers not tried | well known |
| Branch prediction | Guess ahead, check, throw away wrong guesses | Draft tokens. A processor also tracks how sure it is, as an adaptive draft depth would | used; depth is next | well known |
| Bounds that rule out most of a search | Skips work that can't win | The output-layer screen ([OPTIMISING.md](OPTIMISING.md), rule 9) | on file | our records |
| Amdahl's law | A part's speed-up counts only by its share of the total | `iq2_xs` is 21 % faster and the Coder has none; `iq2_s` is 9 % faster and it has 20 layers | used | well known |

## Prompt attention

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| ROQ's grouped GQA-16 prefill ([ROQ](https://github.com/willmav5000/ROQ) `fa6a41d`, contributed by sameoldfred) | Its old prompt kernel ran one block per query head, so each key and value was loaded 16 times; the new one runs one block per KV head and loads them once for all 16 heads, same bits. Their figure: attention prefill 1.41-1.63 times faster at 2K-16K on Muse Glimmer | Radiance already does this: its attention kernels are built per group size, and a workgroup covers several tokens and every head of a group over one key and value tile. Read in a 2.9.0-derived copy of the windowed kernel (radiance-ktq); the 2.14.0 bodies (`r4d_attn_paged_gqa8.hip`, `r4d_attn_paged_window.hip`) not read | background | code, 2 Jan |
| Token pairs for sparse prompt rows: stock 2.14.0's `r4d_try_attn_qsa_pair_ghq`, first in radiance-ktq's `libr4d_qwen4_prefill` | Two (or four) consecutive tokens share one wave, and the key pages their selections have in common are loaded once | The Coder's QSA layers past 2,051 tokens run each token alone over its 2,048 chosen keys (`attn_decode_ghq_h256_gqa12_i8`): the 12 heads share the loads, neighbouring tokens load them again. Stock pairs only for groups of 8 at 4-token pages, not our 12. Size it in the prompt trace first: the card's cache may already catch the repeats | lead | ktq's code; 2.14.0's header only, 2 Jan |

## Reading weights while they download

| Source | What it says | What it means here | Use | Read |
|---|---|---|---|---|
| [The FUSE protocol](https://www.kernel.org/doc/html/latest/filesystems/fuse.html), and Linux's `include/uapi/linux/fuse.h` | A file system answered by a program: the kernel sends requests (lookup, getattr, open, read) on `/dev/fuse` and the program writes answers; `fusermount3` mounts it for an ordinary user and passes the device back over a socket (`_FUSE_COMMFD`) | `tools/wstream.py` speaks it directly, read-only, so the converter's mmap of a GGUF waits for downloaded bytes with no plugin change and no library to install | used | docs and header, 29 Dec |
| [HTTP range requests](https://www.rfc-editor.org/rfc/rfc9110#name-range-requests), RFC 9110 | `Range: bytes=a-b` gets a part of a file; `206` and `Content-Range` say which part of how many bytes | Each 32 MiB piece is one request; the total in `Content-Range` must equal the pinned size | used | standard, 29 Dec |
## Named in the research reports, not read here yet

The papers that the reports and research notes in [attempts/history/reports/](attempts/history/reports/README.md) cite and that have no line above. How far each
was read, and what it says, is in the report that names it; nobody has read them here. Before relying on one, read it and give it a line in its section above.

| Source | Named in |
|---|---|
| [Verificarlo](https://arxiv.org/abs/1509.01347), arXiv 1509.01347 | moe-error-budget-and-speed.md, moe-budget notes/metrology-injection.md |
| [Iooss & Prieur](https://arxiv.org/abs/1707.01334), arXiv 1707.01334 | moe-error-budget-and-speed.md, moe-budget notes/metrology-injection.md |
| [arXiv 1712.01048](https://arxiv.org/abs/1712.01048) | moe-error-budget-and-speed.md, moe-budget notes/metrology-injection.md |
| [Moroz et al.](https://arxiv.org/abs/1802.06302), arXiv 1802.06302 | moe-error-budget-and-speed.md, moe-budget notes/number-tricks.md |
| [arXiv 1807.09655](https://arxiv.org/abs/1807.09655) | moe-error-budget-and-speed.md, moe-budget notes/metrology-injection.md |
| [ALWANN](https://arxiv.org/abs/1907.07229), arXiv 1907.07229 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [HAWQ-V2](https://arxiv.org/abs/1911.03852), arXiv 1911.03852 | accuracy-floor notes/budget_allocation_methods.md |
| [ZeroQ](https://arxiv.org/abs/2001.00281), arXiv 2001.00281 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/budget_allocation_methods.md |
| [Nagel et al.](https://arxiv.org/abs/2106.08295), arXiv 2106.08295 | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md |
| [MPQCO](https://arxiv.org/abs/2110.06554), arXiv 2110.06554 | accuracy-floor notes/budget_allocation_methods.md |
| [El Arar et al., Stochastic Rounding Variance and Probabilistic Bounds (SISC)](https://arxiv.org/abs/2207.10321), arXiv 2207.10321 | accuracy-floor notes/numeric_floor.md |
| [Dettmers et al.](https://arxiv.org/abs/2208.07339), arXiv 2208.07339 | accuracy-floor notes/sensitivity_studies.md |
| [FIT](https://arxiv.org/abs/2210.08502), arXiv 2210.08502 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/budget_allocation_methods.md |
| [Kim et al., "Who Says Elephants Can't Run"](https://arxiv.org/abs/2211.10017), arXiv 2211.10017 | moe-error-budget-and-speed.md, moe-budget notes/number-tricks.md |
| [Walking Noise](https://arxiv.org/abs/2212.10430), arXiv 2212.10430 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [arXiv 2302.01382](https://arxiv.org/abs/2302.01382) | accuracy-floor-per-calculation-step.md, accuracy-floor notes/budget_allocation_methods.md |
| [arXiv 2302.05397](https://arxiv.org/abs/2302.05397) | accuracy-floor notes/budget_allocation_methods.md |
| [arXiv 2304.06441](https://arxiv.org/abs/2304.06441) | accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [CLADO](https://arxiv.org/abs/2307.05657), arXiv 2307.05657 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/budget_allocation_methods.md |
| [arXiv 2307.11128](https://arxiv.org/abs/2307.11128) | accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [arXiv 2307.15600](https://arxiv.org/abs/2307.15600) | moe-budget notes/number-tricks.md |
| [arXiv 2308.12066](https://arxiv.org/abs/2308.12066) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md |
| [MoQE](https://arxiv.org/abs/2310.02410), arXiv 2310.02410 | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md |
| [arXiv 2310.16795](https://arxiv.org/abs/2310.16795) | accuracy-floor notes/sensitivity_studies.md |
| [Eliseev & Mazur 2312.17238](https://arxiv.org/abs/2312.17238), arXiv 2312.17238 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [MoE-Infinity 2401.14361](https://arxiv.org/abs/2401.14361), arXiv 2401.14361 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [KVQuant](https://arxiv.org/abs/2401.18079), arXiv 2401.18079 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md and 1 more |
| [Fiddler 2402.07033](https://arxiv.org/abs/2402.07033), arXiv 2402.07033 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [TransAxx](https://arxiv.org/abs/2402.07545), arXiv 2402.07545 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [WKVQuant, arXiv 2402.12065 html](https://arxiv.org/abs/2402.12065), arXiv 2402.12065 | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md |
| [Massive Activations](https://arxiv.org/abs/2402.17762), arXiv 2402.17762 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [QuaRot, arXiv 2404.00456v2](https://arxiv.org/abs/2404.00456), arXiv 2404.00456 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md |
| [arXiv 2404.12556](https://arxiv.org/abs/2404.12556) | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md and 1 more |
| [ar5iv](https://arxiv.org/abs/2405.16406), arXiv 2405.16406 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md |
| [SpecDec++ (2405.19715)](https://arxiv.org/abs/2405.19715), arXiv 2405.19715 | moe-error-budget-and-speed.md, moe-budget notes/drafting-moe.md |
| [QuantMoE-Bench](https://arxiv.org/abs/2406.08155), arXiv 2406.08155 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [QTIP 2406.11235v4](https://arxiv.org/abs/2406.11235), arXiv 2406.11235 | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-rdna4-engines.md |
| [FlashNorm](https://arxiv.org/abs/2407.09577), arXiv 2407.09577 | moe-error-budget-and-speed.md, moe-budget notes/number-tricks.md |
| [FLUTE 2407.10960](https://arxiv.org/abs/2407.10960), arXiv 2407.10960 | moe-error-budget-and-speed.md, moe-budget notes/kernel-shortcuts.md |
| [Mamba-PTQ](https://arxiv.org/abs/2407.12397), arXiv 2407.12397 | accuracy-floor notes/sensitivity_studies.md |
| [Atil et al.](https://arxiv.org/abs/2408.04667), arXiv 2408.04667 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/numeric_floor.md |
| [AdapMoE 2408.10284](https://arxiv.org/abs/2408.10284), arXiv 2408.10284 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md and 1 more |
| [arXiv 2408.11743](https://arxiv.org/abs/2408.11743) | moe-error-budget-and-speed.md, moe-budget notes/kernel-shortcuts.md |
| [SageAttention](https://arxiv.org/abs/2410.02367), arXiv 2410.02367 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [Ada-K 2410.10456](https://arxiv.org/abs/2410.10456), arXiv 2410.10456 | moe-budget notes/gap-pass-placement-state.md |
| [QSpec](https://arxiv.org/abs/2410.11305), arXiv 2410.11305 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [Quamba](https://arxiv.org/abs/2410.13229), arXiv 2410.13229 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [arXiv 2410.17954](https://arxiv.org/abs/2410.17954) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md |
| [ProMoE 2410.22134](https://arxiv.org/abs/2410.22134), arXiv 2410.22134 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [HOBBIT](https://arxiv.org/abs/2411.01433), arXiv 2411.01433 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [v3](https://arxiv.org/abs/2411.02355), arXiv 2411.02355 | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md and 1 more |
| [Super Weight](https://arxiv.org/abs/2411.07191), arXiv 2411.07191 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [arXiv 2411.10958](https://arxiv.org/abs/2411.10958) | moe-error-budget-and-speed.md, moe-budget notes/kernel-shortcuts.md |
| [MoE-Lightning 2411.11217](https://arxiv.org/abs/2411.11217), arXiv 2411.11217 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [Low-Bit Quantization Favors Undertrained LLMs, arXiv 2411.17691 html](https://arxiv.org/abs/2411.17691), arXiv 2411.17691 | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md |
| [arXiv 2412.00099](https://arxiv.org/abs/2412.00099) | shortcuts/test-list.md |
| [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437), arXiv 2412.19437 | moe-error-budget-and-speed.md, accuracy-floor notes/numeric_floor.md and 4 more |
| [MambaQuant](https://arxiv.org/abs/2501.13484), arXiv 2501.13484 | accuracy-floor notes/sensitivity_studies.md |
| [PASA](https://arxiv.org/abs/2503.01873), arXiv 2503.01873 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md |
| [Budzinskiy et al.](https://arxiv.org/abs/2503.10251), arXiv 2503.10251 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/numeric_floor.md and 1 more |
| [Quamba2](https://arxiv.org/abs/2503.22879), arXiv 2503.22879 | accuracy-floor notes/sensitivity_studies.md |
| [Nemotron-H](https://arxiv.org/abs/2504.03624), arXiv 2504.03624 | accuracy-floor notes/sensitivity_studies.md |
| [HybriMoE 2504.05897](https://arxiv.org/abs/2504.05897), arXiv 2504.05897 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [arXiv 2505.03531](https://arxiv.org/abs/2505.03531) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md |
| [MxMoE](https://arxiv.org/abs/2505.05799), arXiv 2505.05799 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/budget_allocation_methods.md and 1 more |
| [arXiv 2505.16056](https://arxiv.org/abs/2505.16056) | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [MoESD (2505.19645v4)](https://arxiv.org/abs/2505.19645), arXiv 2505.19645 | moe-error-budget-and-speed.md, moe-budget notes/drafting-moe.md |
| [Does quantization affect models' performance on long-context tasks?](https://arxiv.org/abs/2505.20276), arXiv 2505.20276 | moe-error-budget-and-speed.md, moe-budget notes/kv-cache.md |
| [EAQuant](https://arxiv.org/abs/2506.13329), arXiv 2506.13329 | accuracy-floor notes/sensitivity_studies.md |
| [Utility-Driven Speculative Decoding for MoE (2506.20675)](https://arxiv.org/abs/2506.20675), arXiv 2506.20675 | moe-error-budget-and-speed.md, moe-budget notes/drafting-moe.md |
| [KVSink](https://arxiv.org/abs/2508.04257), arXiv 2508.04257 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [arXiv 2508.10925](https://arxiv.org/abs/2508.10925) | accuracy-floor notes/publishers_official_releases.md |
| [arXiv 2508.13144](https://arxiv.org/abs/2508.13144) | accuracy-floor notes/numeric_floor.md |
| [MoPEQ](https://arxiv.org/abs/2509.02512), arXiv 2509.02512 | accuracy-floor notes/budget_allocation_methods.md, accuracy-floor notes/sensitivity_studies.md |
| [Ban&Pick](https://arxiv.org/abs/2509.06346), arXiv 2509.06346 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [IMPQ](https://arxiv.org/abs/2509.15455), arXiv 2509.15455 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md |
| [arXiv 2510.05497](https://arxiv.org/abs/2510.05497) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md |
| [Ma et al., Stabilizing MoE RL by Aligning Routers, arXiv 2510.11370v2](https://arxiv.org/abs/2510.11370), arXiv 2510.11370 | accuracy-floor-per-calculation-step.md, moe-error-budget-and-speed.md and 1 more |
| [arXiv 2510.21770, via its Pith page](https://arxiv.org/abs/2510.21770), arXiv 2510.21770 | accuracy-floor notes/sensitivity_studies.md |
| [arXiv 2510.26730](https://arxiv.org/abs/2510.26730) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md |
| [arXiv 2511.13778](https://arxiv.org/abs/2511.13778) | accuracy-floor-per-calculation-step.md, accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [arXiv 2511.22972](https://arxiv.org/abs/2511.22972) | pr-mining/parts/C-hipfire-maya.md |
| [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556), arXiv 2512.02556 | moe-error-budget-and-speed.md, moe-budget notes/kv-cache.md |
| [arXiv 2512.03494](https://arxiv.org/abs/2512.03494) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md |
| [Nemotron 3](https://arxiv.org/abs/2512.20848), arXiv 2512.20848 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/publishers_official_releases.md |
| [Measuring All the Noises of LLM Evals](https://arxiv.org/abs/2512.21326), arXiv 2512.21326 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/numeric_floor.md |
| [mHC](https://arxiv.org/abs/2512.24880), arXiv 2512.24880 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [Liu et al., Speculative Decoding: Performance or Illusion? (2601.11580)](https://arxiv.org/abs/2601.11580), arXiv 2601.11580 | moe-error-budget-and-speed.md, moe-budget notes/drafting-moe.md |
| [Expert-Sample, "Certain Head, Uncertain Tail"](https://arxiv.org/abs/2602.02443), arXiv 2602.02443 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md |
| [arXiv 2602.03495](https://arxiv.org/abs/2602.03495) | moe-error-budget-and-speed.md |
| [SpecMD](https://arxiv.org/abs/2602.03921), arXiv 2602.03921 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [MoE-Spec](https://arxiv.org/abs/2602.16052), arXiv 2602.16052 | moe-error-budget-and-speed.md, moe-budget notes/drafting-moe.md |
| [FA4 paper](https://arxiv.org/abs/2603.05451), arXiv 2603.05451 | moe-error-budget-and-speed.md, moe-budget notes/number-tricks.md |
| [arXiv 2604.15409](https://arxiv.org/abs/2604.15409) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-rdna4-engines.md |
| [arXiv 2604.19884](https://arxiv.org/abs/2604.19884) | moe-error-budget-and-speed.md |
| [TRAM](https://arxiv.org/abs/2605.08231), arXiv 2605.08231 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [arXiv 2606.00206](https://arxiv.org/abs/2606.00206) | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md |
| [VSRAQ](https://arxiv.org/abs/2606.05688), arXiv 2606.05688 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md |
| [arXiv 2606.10493](https://arxiv.org/abs/2606.10493) | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md and 1 more |
| [DeepSeek-V4](https://arxiv.org/abs/2606.19348), arXiv 2606.19348 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [HEAL](https://arxiv.org/abs/2606.21023), arXiv 2606.21023 | accuracy-floor-per-calculation-step.md, moe-error-budget-and-speed.md and 1 more |
| [arXiv 2606.25453](https://arxiv.org/abs/2606.25453) | accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [arXiv 2607.05775](https://arxiv.org/abs/2607.05775) | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md |
| [v1](https://arxiv.org/abs/2607.12266), arXiv 2607.12266 | moe-error-budget-and-speed.md, moe-budget notes/00-first-pass-and-brief.md and 4 more |
| [MXSens](https://arxiv.org/abs/2607.17733), arXiv 2607.17733 | accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [Flat Score, Amplified Failures, arXiv 2607.27275 html](https://arxiv.org/abs/2607.27275), arXiv 2607.27275 | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md |
| [arXiv 2608.04401](https://arxiv.org/abs/2608.04401) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md |
| [Which Decisions Low-Bit Quantization Breaks, arXiv 2608.06564 html](https://arxiv.org/abs/2608.06564), arXiv 2608.06564 | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md |
| [Quantization Degradation in LLMs: A Signal-Noise Perspective](https://arxiv.org/abs/2608.08188), arXiv 2608.08188 | moe-error-budget-and-speed.md, moe-budget notes/metrology-injection.md |
| [arXiv 2608.18261](https://arxiv.org/abs/2608.18261) | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [arXiv 2608.20988](https://arxiv.org/abs/2608.20988) | moe-error-budget-and-speed.md, moe-budget notes/metrology-injection.md |
| [arXiv 2608.26612](https://arxiv.org/abs/2608.26612) | moe-error-budget-and-speed.md |
| [DAMP](https://arxiv.org/abs/2608.27513), arXiv 2608.27513 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/budget_allocation_methods.md and 1 more |
| [arXiv 2608.28003](https://arxiv.org/abs/2608.28003) | accuracy-floor-per-calculation-step.md, accuracy-floor notes/per_site_kernel_precision_prior_art.md and 1 more |
| [arXiv 2609.01660](https://arxiv.org/abs/2609.01660) | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md |
| [Scalable Kronecker-Fisher](https://arxiv.org/abs/2609.02451), arXiv 2609.02451 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [Why Gated DeltaNet Survives 4-Bit Quantization](https://arxiv.org/abs/2609.04098), arXiv 2609.04098 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [KBBQ](https://arxiv.org/abs/2609.08135), arXiv 2609.08135 | moe-error-budget-and-speed.md, moe-budget notes/metrology-injection.md |
| [Accurate Models of AMD Matrix Cores](https://arxiv.org/abs/2609.14845), arXiv 2609.14845 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/numeric_floor.md |
| [Cooper et al.](https://arxiv.org/abs/2609.25624), arXiv 2609.25624 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/numeric_floor.md |
| [arXiv 2609.26621](https://arxiv.org/abs/2609.26621) | accuracy-floor-per-calculation-step.md, moe-error-budget-and-speed.md and 1 more |
| [The KV Cache Is the New Memory Wall](https://arxiv.org/abs/2609.30854), arXiv 2609.30854 | moe-error-budget-and-speed.md, moe-budget notes/kv-cache.md |
| [arXiv 2609.32042](https://arxiv.org/abs/2609.32042) | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md and 1 more |
| [arXiv 2609.33586](https://arxiv.org/abs/2609.33586) | moe-error-budget-and-speed.md, moe-budget notes/kernel-shortcuts.md |
| [alphaXiv abs](https://arxiv.org/abs/2609.33923), arXiv 2609.33923 | moe-error-budget-and-speed.md, accuracy-floor notes/budget_allocation_methods.md and 4 more |
| [arXiv 2609.34866](https://arxiv.org/abs/2609.34866) | accuracy-floor notes/budget_allocation_methods.md |
| [STEPQuant](https://arxiv.org/abs/2609.38169), arXiv 2609.38169 | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md and 1 more |
| [arXiv 2610.00049](https://arxiv.org/abs/2610.00049) | moe-error-budget-and-speed.md, moe-budget notes/kernel-shortcuts.md |
| [Stochastic Rounding in Low-Precision Transformer Inference](https://arxiv.org/abs/2610.01889), arXiv 2610.01889 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/numeric_floor.md |
| [ReplaySSM](https://arxiv.org/abs/2610.13778), arXiv 2610.13778 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md and 1 more |
| [arXiv 2610.15139](https://arxiv.org/abs/2610.15139) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md and 1 more |
| [arXiv 2610.20826](https://arxiv.org/abs/2610.20826) | accuracy-floor-per-calculation-step.md, accuracy-floor notes/sensitivity_studies.md |
| [arXiv 2610.28369](https://arxiv.org/abs/2610.28369) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md |
| [CertMoE](https://arxiv.org/abs/2610.29395), arXiv 2610.29395 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md |
| [Lan](https://arxiv.org/abs/2610.34440), arXiv 2610.34440 | moe-error-budget-and-speed.md, moe-budget notes/drafting-moe.md and 1 more |
| [Cohere](https://arxiv.org/abs/2610.38981), arXiv 2610.38981 | moe-error-budget-and-speed.md, moe-budget notes/drafting-moe.md |
| [arXiv 2610.38983](https://arxiv.org/abs/2610.38983) | moe-error-budget-and-speed.md |
| [LinQuant](https://arxiv.org/abs/2610.39418), arXiv 2610.39418 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md |
| [arXiv 2611.07487](https://arxiv.org/abs/2611.07487) | accuracy-floor-per-calculation-step.md, accuracy-floor notes/budget_allocation_methods.md |
| [arXiv 2611.10165](https://arxiv.org/abs/2611.10165) | accuracy-floor-per-calculation-step.md, accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [Detent](https://arxiv.org/abs/2611.10611), arXiv 2611.10611 | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md |
| [Ostinato](https://arxiv.org/abs/2611.11533), arXiv 2611.11533 | moe-error-budget-and-speed.md, moe-budget notes/expert-placement.md |
| [arXiv 2611.12127](https://arxiv.org/abs/2611.12127) | moe-error-budget-and-speed.md, moe-budget notes/gap-pass-placement-state.md |
| [arXiv 2611.13413](https://arxiv.org/abs/2611.13413) | pr-mining/parts/B-radiance-forks.md |
| [arXiv 2611.22019](https://arxiv.org/abs/2611.22019) | moe-budget notes/gap-pass-rdna4-engines.md |
| [NariQ](https://arxiv.org/abs/2611.26157), arXiv 2611.26157 | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md |
| [Vega-Fafnir](https://arxiv.org/abs/2611.27554), arXiv 2611.27554 | moe-error-budget-and-speed.md, moe-budget notes/drafting-moe.md |
| [arXiv 2611.38324](https://arxiv.org/abs/2611.38324) | accuracy-floor notes/per_site_kernel_precision_prior_art.md |
| [Certunda](https://arxiv.org/abs/2612.12468), arXiv 2612.12468 | moe-error-budget-and-speed.md, moe-budget notes/kernel-shortcuts.md |
| [arXiv 2612.13752](https://arxiv.org/abs/2612.13752) | moe-error-budget-and-speed.md, moe-budget notes/accuracy-tolerance-perplexity.md and 1 more |
| [arXiv 2612.13774](https://arxiv.org/abs/2612.13774) | accuracy-floor-per-calculation-step.md, accuracy-floor notes/budget_allocation_methods.md |
| [Cannot Forget, Cannot Stop: Rounding to Nearest Stalls the Recurrent State of Hybrid Reasoning Models](https://arxiv.org/abs/2612.29580), arXiv 2612.29580 | accuracy-floor-per-calculation-step.md, accuracy-floor notes/numeric_floor.md |
| [arXiv 2612.30441](https://arxiv.org/abs/2612.30441) | accuracy-floor notes/budget_allocation_methods.md |
| [arXiv 2612.31670](https://arxiv.org/abs/2612.31670) | moe-error-budget-and-speed.md, moe-budget notes/error-classes-propagation.md and 1 more |
| [arXiv 2612.37941](https://arxiv.org/abs/2612.37941) | accuracy-floor notes/numeric_floor.md |
| [arXiv 2505.15353](https://arxiv.org/abs/2505.15353) | named without its title |
| [arXiv 2608.15046](https://arxiv.org/abs/2608.15046) | named without its title |
| [arXiv 2612.01085](https://arxiv.org/abs/2612.01085) | named without its title |
| [arXiv 2211.17192](https://arxiv.org/abs/2211.17192) | Leviathan et al. |
| [arXiv 2607.08734](https://arxiv.org/abs/2607.08734) | The Illusion of Equivalency |
| [arXiv 2609.07664](https://arxiv.org/abs/2609.07664) | Accuracy Is Not Enough |
