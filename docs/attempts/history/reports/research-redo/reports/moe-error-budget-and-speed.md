# Spend calculation error only where it buys speed

On packs like these, the engine's calculation error should be held to an absolute KL increment measured on the pack itself. A workable size is about 5 % of the pack's own weight error, never more than about a fifth of the weight-error gap to the next smaller pack, and never below the engine's own noise floor (below that floor the budget is "bit-identical"). On that basis the maintainer's framing is half right. An extra minor loss is small next to an already-compressed pack's error, but it is not cheaper there. Weight-only error adds close to linearly. The same 3-bit KV error cost 1.3x more on 3-bit weights than on full-precision ones. Every agentic study finds a cliff between about 3 and 2 bits, where small extra errors stop being small. Most of the speed on offer costs no error at all. IQ3_S has the same per-token byte floor as the Coder yet runs at 76.6 tok/s against 118.4, because about half its experts live in host RAM behind a PCIe 3.0 link. Exact levers come first: placement (count host reads, gate cache admission, move KV rather than experts), exact bit-level kernel tricks, cheaper verify rows so deeper drafting pays, and launch and dispatch fixes. Only after those come the few error-spending levers worth budgeting: int8 activations (already in use), 8-bit or split K/V cache formats chosen to keep experts on the card, and skipping or biasing toward missed low-rank experts. Quake-style magic-number rsqrt and exp do not pay on a GPU whose transcendentals are single instructions, and by this research's estimate transcendentals are about 0.001 % of a decode step anyway. The quick screen for every shortcut is a paired KL run on the model's own text against a harmless-change control, with vetoes on thin-margin flips, stop-token drift and bias. The slower pre-release check adds full-context KL, long sampled reasoning (output length and cap rate), and small code and agentic tasks with repeats.

## How to read this report

The report separates rules that carry over to any model from the Flash-Next / R9700 / Radiance numbers, and labels every figure by where it came from.

- **[the maintainer]** marks his own measurements: the PC-session state relayed on 24 December, and figures from his gguf-on-radiance repository (`docs/RESULTS.md`, `docs/OPTIMISING.md`, `docs/attempts/`, `docs/NEW-KERNELS.md`, `docs/SERVE.md`).
- **[theirs]** marks another Radiance fork's or project's figure that his repository records but nobody here re-measured.
- **[inference]** marks arithmetic or reasoning done in this research. It is not a measurement.
- **Read status.** Nearly every web page was read through a fetch tool that returns a model-written extract of the page, usually capped at 100-120K characters. "Summary only" means only an abstract or overview page was reached. Source code read line by line is marked "source".
- **Error classes for shortcuts.** E0 = same bits as the reference. E1 = exact in real arithmetic but rounds differently (sum order, fusion, one scale step per block). E2 = an intermediate held in fewer bits (int8 activations, 8-bit KV, fast intrinsics). E3 = work skipped (fewer experts, approximated softmax tails). The maintainer's class 2, "the engine's calculation method", is E1 + E2 + E3. E0 costs nothing in the budget.
- **Traits** that rules depend on: dense or MoE; expert count, expert size and top-k; shared expert or not; attention type (full, sparse/top-k, linear such as Gated DeltaNet, MLA); pack bit width; weight bytes against VRAM; memory bandwidth; PCIe generation; CPU cores and RAM bandwidth.
- **Not readable from this session:** the maintainer's private `number-tricks.md`. A search of the repository's `docs/`, `plugins/` and `mined.toml` for "quake", "0x5f37", "fast inverse" and "schraudolph" found nothing, so the Quake note he mentions lives only in that private file. Section 6.2 rebuilds the argument from public sources.

## 1. An extra loss is small next to the pack, but it is not cheaper on a compressed pack

**Point.** Relative to the pack's own error the extra loss is small, but in absolute terms it costs the same or more on a low-bit pack, and near the 2-bit cliff much more.

**Question.** Does an extra minor loss on top of an already-compressed pack change the output only slightly?

The relative half holds while the pack sits on the plateau and the extra error is small, unbiased and unrelated to the weight error.

The cleanest way to see both halves is the local picture of KL. For small changes to the logits δ, KL ≈ ½ δᵀFδ, where F is a matrix fixed by the reference's own probabilities. Two independent, zero-mean error sources therefore add their KLs, with a cross term that averages to zero ([arXiv 2611.12634](https://arxiv.org/abs/2611.12634), first pass; derivation in the notes). With Flash-Next-like numbers [inference]: a pack at KL ≈ 0.30 plus an engine error of 0.011 gives about 0.311 if the two are independent, a 3.7 % rise. If the two errors pointed the same way, the worst case is (√0.30 + √0.011)² ≈ 0.426, a 42 % rise. Which case holds is measurable (section 2.3). Nothing published has measured it for kernel error against weight error.

| Evidence | What it found | For or against the framing |
|---|---|---|
| KL is additive for small independent errors | A 0.011 engine error is about 4 % of a ~0.3 pack [inference] | For, in relative terms |
| MoE expert layers against dense FFN at equal weight bits | BLEU change at 3 bits −0.38 for experts against −4.34 for dense; at 2 bits −3.14 against −94.76 ([MoQE](https://arxiv.org/html/2310.02410v1)) | For shortcuts that touch only expert matmuls |
| Routing flips from INT4 experts | 37.7-59 % of top-k picks flip at k ≥ 6 but median ΔNLL is 0.0000 (arXiv 2612.13752, first pass) | For: most flips are harmless |
| The maintainer's Qwen3.8-27B pack (KL 0.0044 from its original) | 8-bit KV added nothing measurable; 6-bit KV 0.0001 KL; 4-bit KV about 0.002 [the maintainer] | For at 8 bits; at 4 bits the KV costs about half the pack's own error |
| arXiv 2607.12266 (v1 and v2) | Saturation (the next loss costs less) is a property of activation quantisation; weight-only error is "close to additive" ([v1](https://arxiv.org/html/2607.12266v1), [v2](https://arxiv.org/html/2607.12266v2)) | Against "cheaper on a compressed pack" for weight-only GGUF packs |
| Same KV error on fp16 and on 3-bit weights | nuq3 KV cost 1.32x (7B) and 1.31x (13B) more in ln-PPL on 3-bit weights; joint 4 % above the sum ([KVQuant, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf), arithmetic in the notes) | Against: absolute cost is higher, not lower |
| Decision margins as bits fall | Median surviving margin 0.86 at 4 bits, 0.33 at 3, 0.00 at 2; 38.6 % of positions diverge within 64 greedy tokens at 3 bits ([arXiv 2608.06564](https://arxiv.org/html/2608.06564v2)) | Against near the cliff: thin margins flip under small pushes |
| Agentic cliff | Qwen3.8-27B DeepSWE 84.5 % at 2.5 bpw, 75.7 % at 2.0 ([NariQ](https://arxiv.org/html/2611.26157v1)); Polish tool use 0.716 → 0.045 from 3 to 2 bits ([arXiv 2609.32042](https://arxiv.org/pdf/2609.32042)) | Against for the lowest packs |
| "Silent zone" | Below a KL of 0.064 (Qwen3.6-35B-A3B MoE cohort) KL does not predict task score; above it ρ ≈ −0.80 ([arXiv 2606.19558](https://arxiv.org/html/2606.19558)) | Against: Flash-Next's 1-3-bit packs (Unsloth analogues 0.165-0.396) sit in the zone where KL increments do predict task loss |
| Flat scores, amplified failures | INT4 left τ²-bench scores flat while tool-name hallucination rose 19.5 → 38.3 % of calls ([arXiv 2607.27275](https://arxiv.org/html/2607.27275v1)) | Against: damage hides behind retries |
| One-sided error | MobileNetV2 INT8 top-1 went 0.12 % → 52.0 % from bias correction alone ([Nagel et al.](https://arxiv.org/html/2106.08295v1)) | Against for biased shortcuts |
| bf16 recurrent state with round-to-nearest | Qwen3.5-9B accuracy 85.6 → 70.8 %, outputs 1.27x longer ([arXiv 2611.12127](https://arxiv.org/pdf/2611.12127)) | Against: a tiny per-step error compounds |
| MoE dose response | KL grows as dose^0.63, not dose², so small perturbations cost more than the quadratic rule predicts ([arXiv 2611.12634](https://arxiv.org/abs/2611.12634)) | Against at small doses in MoE |

**What follows for the rules.** Set the budget as an absolute KL increment measured on the pack you serve, not on a higher-bit build, because increments measured on a higher-bit build understate the cost by about 1.3x or more (KVQuant). Express it also as a share of the pack's own error so the user can see it is small. Add an agentic or long-generation gate for packs near the cliff, because KL means hide the thin-margin decisions that break there. Depends on: pack bit width (the cliff sits near 2-2.5 bpw on dense and hybrid 27B models), MoE or dense (expert matmuls tolerate about one bit more), and whether the error is biased.

**Confidence.** High that weight-only error is close to additive and that the 2-bit cliff exists. Medium on the 1.3x figure: two old dense models, PPL to two decimals. Low on anything specific to 1.5-2 bpw hybrid MoE, which no study covers.

**Still open.** No study adds the same engine error to one model at several weight bit widths and measures KL or task loss. That is the direct test of "tolerance by pack size", and it is cheap to run here: one shortcut, two or three packs, the same text (section 10).

## 2. Four error classes, measured apart and added in KL

**Point.** Measure each class as a paired KL increment against an exact reference with the other classes held fixed, add the classes and check the sum, and validate any per-kernel error model by injection.

**Question.** How should the total output error be split into model weights, the engine's calculation method, the exact reference and the KV cache (and recurrent state)? How is each measured on the card, how do they combine, and how is the total attributed back to classes and kernels?

The exact reference is the yardstick, not a target. Within one class, use the marginal at the served configuration. Carry bias apart from noise. Injection runs several doses, with the real kernel as the positive control.

### 2.1 The classes, plus three the evidence adds

- **Class 3, the exact reference.** No BF16 engine is exact. Against an FP32 anchor, BF16 inference flipped 8.0-16.5 % of answers on MCR-Bench, FP16 3.8-6.0 % and FP32 0.00-0.01 %. FP32 everywhere cost 4.2-13.1x per token ([HEAL, arXiv 2606.21023](https://arxiv.org/pdf/2606.21023)). Certified rounding cost 1.6x (H100) and 2.2x (MI300X) of linear-layer time in small-batch decode ([Certunda, arXiv 2612.12468](https://arxiv.org/pdf/2612.12468)). So class 3 defines zero, and each engine's distance from it is a floor, not a fault.
- **Class 1, the pack's weights.** Fixed for a pack. It is the user's choice, and nothing an engine does moves it.
- **Class 2, the engine's calculation method.** Kernels, accumulation, reduction order, int8 activations, bf16 between kernels. Most of a BF16 engine's distance from FP32 comes from downcasting to 16 bits *between* kernels, not from accumulation inside them ([HEAL](https://arxiv.org/pdf/2606.21023)).
- **Class 4, the KV cache.** Written once per token and never changed, so its error does not compound through time; it shows when a long input must be retrieved ([arXiv 2611.38968](https://arxiv.org/pdf/2611.38968)).
- **Added: the recurrent state of linear-attention layers.** It is not KV. Its error is a decayed sum of past errors, with bias tending to b/(1−α) and variance to σ²/(1−α²), so heads with slow decay (α near 1) collect the most ([ReplaySSM, arXiv 2610.13778](https://arxiv.org/pdf/2610.13778)).
- **Added: routing flips in MoE.** They are how class 2 and class 4 errors show up in an MoE. Between two BF16 engines about 10 % of router decisions differ, and replaying one engine's routes halves the MoE engine KL (1.5e-3 → 7.5e-4 on Qwen3-30B-A3B) ([arXiv 2510.11370](https://arxiv.org/html/2510.11370v2)).
- **Added: drafting width.** A verify step of k+1 rows uses different kernels and reduction orders from a one-row step, so greedy text changes at near-ties (60 % of prompts on a 0.6B bf16 model at a 4-token verify width) ([Vega-Fafnir, arXiv 2611.27554](https://arxiv.org/pdf/2611.27554)). The maintainer's own depth 2-3 changed greedy text on 9 and 8 of 18 outputs, traced to attention picking another kernel at 3-4 query rows [the maintainer].
- **Pass/fail, not a budget item: state integrity.** On hybrids, bugs such as rejected drafts left in the recurrent state, or state leaking across packed samples, give large discrete errors ([z-lab/dflash #172](https://github.com/z-lab/dflash/issues/172), [OpenRLHF #1421](https://github.com/OpenRLHF/OpenRLHF/issues/1421), titles only). They belong to a bit-equality test, not to the KL budget.

### 2.2 Measuring each class separately on the card

Every row is one paired KL measurement on fixed text and a fixed mask (model-written tokens), against the same stored reference logits. Report each with its spread, as excess over the floor.

| Class | Measurement on one R9700 | Notes |
|---|---|---|
| Floor F0 | The reference build against itself at batch 1 against 2, at another prompt-chunk size, and across two boots | Everything below F0 is invisible. Dense cross-engine BF16 control: 0.0005 KL ([friendli.ai card](https://friendli.ai/models/malaiwah/Qwen3.8-27B-EXL3-K6-parity)). Recurrent hybrids with hyper-connections: 0.006-0.023 in another fork's note [theirs, unconfirmed] |
| Reference R | The most exact build Radiance can run: FP32-leaning kernels, bf16 or f32 KV, fp32 state, a fixed verify width, deterministic mode. A second reference: llama.cpp on the same GGUF | Flash-Next in BF16 (about 160 GB) does not fit this machine, so BF16 logits must be computed once elsewhere and stored as top-K. Top-256 sparse KL reads about 4 % low ([smcleod.net](https://smcleod.net/2026/04/measuring-model-quantisation-quality-with-kl-divergence/)) |
| Weights W | Pack on R against stored BF16 logits. On the card alone: KL between two packs on R (for example IQ3_XXS against IQ3_S), which measures the gap between packs directly | No KL against BF16 exists for the GSQ-RCO packs. Unsloth's Flash-Next ladder is the nearest analogue ([Unsloth](https://unsloth.ai/docs/models/qwen3.8-flash-next)) |
| Engine E | Served kernels against R, same pack, same KV and state. Per kernel: switch one fast kernel back to its exact form at a time (all-but-one from the served build) | The maintainer's ledger already does this in "harmless-change" units |
| Routing share | Run E twice: routes free, and routes replayed from R | The difference is the routing part of the engine floor |
| KV | i8 against bf16 KV, everything else served, in context bins (1K, 32K, 128K, 246K) | K and V separately if the format allows |
| State | Dtype audit, then fp32 state against served state on long sampled generations: output length, cap rate, pass rate | Teacher-forced KL ranked sensitive state heads wrongly ([arXiv 2611.12127](https://arxiv.org/pdf/2611.12127)) |
| Drafting width | Fixed verify width against width 1, KL and text | Text equality is a gate only within one width |
| Integrity | Bit-equality of state and output after a rejected draft, a prompt split, a second request | Pass or fail |

Then check the sum: KL(served) − F0 ≈ W + E + KV + S. A leftover larger than the spreads means an interaction or a cliff, to be investigated rather than averaged away.

### 2.3 How the classes combine

| Situation | Rule | Evidence | Confidence |
|---|---|---|---|
| Independent, zero-mean errors from different classes | KLs add; logit RMS adds in quadrature (root-sum-square) | KVQuant weight + KV: joint within 0-6 % of the sum ([arXiv 2401.18079](https://arxiv.org/html/2401.18079v6)); the maintainer's ledger: parts' excess 3.07 units against the whole's 2.9, about 94 % of additive [inference from the maintainer's figures, assuming the ledger is linear in KL] | Medium-high |
| Many layers of the same weight class | Close to additive (summed isolated sensitivities off by a median 0.07-0.21) | [SaturQ v2](https://arxiv.org/html/2607.12266v2) | Medium |
| Activation quantisation over many layers | Sub-additive (saturates): the first quantised unit costs most | [v1](https://arxiv.org/html/2607.12266v1) and [v2](https://arxiv.org/html/2607.12266v2); W16A4/W4A4 evidence, not int8 | Medium |
| Biased (one-sided) errors | Add linearly before squaring: n equal biases cost n² in KL; a bias of 5 % of the per-call spread overtakes the random part after about 400 launches, which a 48-layer model reaches within one token | GUM 5.2.2 NOTE 1 ([JCGM 100](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)); [Connolly, Higham & Mary](https://www-pequan.lip6.fr/~tmary/doc/StochRound.pdf); arithmetic in the notes [inference] | High in principle |
| Same extra error on a lower-bit pack | About 1.3x the absolute cost | KVQuant tables (section 1) | Low-medium |
| MoE, small doses | Sub-quadratic: KL ∝ dose^0.63, flips ∝ dose^0.41 | [arXiv 2611.12634](https://arxiv.org/abs/2611.12634) | Medium (one model) |
| Errors re-entering a recurrent state | Compound towards b/(1−α) and σ²/(1−α²) | [ReplaySSM](https://arxiv.org/pdf/2610.13778) | High (mechanism) |
| KV with state on small hybrids | Mildly super-additive (+0.03-0.05 nats at 0.8-2B), about zero at 9B | [arXiv 2611.38968](https://arxiv.org/pdf/2611.38968) | Medium |
| Near a cliff | Strongly super-additive; generations may stop ending | 2-bit "computation collapse" (arXiv 2604.19884, first pass, no link recorded); v1 of 2607.12266 saw termination fail above about 0.45 nats calibration KL on one 30B grid (dropped in v2) | Low for thresholds |

### 2.4 An uncertainty budget in the GUM's shape

**Point.** The Guide to the Expression of Uncertainty in Measurement (GUM) gives the skeleton, but KL must not be fed into it directly.

- **The law of propagation.** For uncorrelated inputs the combined variance is u_c² = Σ cᵢ² u²(xᵢ), with sensitivity coefficients cᵢ = ∂f/∂xᵢ. Correlated inputs add 2 Σ cᵢ cⱼ u(xᵢ, xⱼ). When every pair is fully correlated (r = +1), the combination becomes a plain linear sum, and the uncorrelated formula gives a wrong, too-small answer ([GUM 5.1-5.2](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)). In plain terms: random errors add as root-sum-square, biased or shared errors add linearly.
- **Why not on KL.** KL is a quadratic function of the logit error, so its first derivative at the reference is zero, and the GUM's first-order law would report zero uncertainty. This is the GUM's own "nonlinearity is significant" case (5.1.2 NOTE). Propagate means and covariances to the logit (or final hidden-state) error, then map to KL: E[KL] ≈ ½ tr(FΣ) + ½ mᵀFm, where Σ is the noise covariance and m the bias [derivation in the notes]. The first term gives a clean additive per-kernel budget; the second adds biases as vectors before squaring.
- **Type A and Type B.** Type A inputs come from repeats: tokens, prompts, batch 1 against N, boots. Type B inputs come from analysis: a rounding step of half an ulp has variance ulp²/12, and a rectangular bound of half-width a has a²/3 ([GUM 4.2-4.3](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)).
- **Bias is corrected, not averaged.** The GUM assumes known systematic effects are corrected. For a kernel, "corrected" means the bias was removed in the kernel; otherwise it stays in a separate bias column ([GUM 3.2.3-3.2.4](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)).
- **How many repeats.** A spread estimated from 10 runs is itself about ±24 % uncertain; 50 runs give about ±10 % ([GUM 4.3.2 NOTE](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)). Report expanded uncertainty U = 2u_c for roughly 95 %.
- **Monte Carlo propagation.** Supplement 1 (JCGM 101) says to use Monte Carlo when the model is nonlinear, the output non-Gaussian or one input dominant; for a 95 % interval use at least 2×10⁵ draws, and stop adding draws when twice the standard deviation of each result is below the reporting tolerance δ (half a unit in the last digit reported) ([JCGM 101](https://www.oiml.org/en/files/pdf_g/g001-101-e08.pdf), [BIPM PDF](https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf)). Error-injection runs are these draws. Clause 8, which states how to validate the GUM result against Monte Carlo, could not be reached; the criterion usually quoted (both interval ends within δ) is from recollection and unverified.

A per-kernel record that the future skill can keep, one row per kernel class:

| Column | How measured | Combines as |
|---|---|---|
| Per-call error spread σₖ (relative) | Shadow fp64 on the model's own activations | — |
| Per-call mean mₖ (signed, per channel) | Same | — |
| Calls per token nₖ | From the graph | Random part grows √nₖ, bias part nₖ |
| KL at dose 1, zero-mean injection | Injection, paired, sham subtracted | Additive (variance) |
| KL at dose 1, with the measured bias | Injection | Linear in bias, then squared |
| Dose exponent (¼ to 4) | log-log fit | 2 if smooth; lower near routers |
| KL of the real kernel | Positive control | Must match the row above within ±2u |
| Share of the joint KL | One-at-a-time or Shapley | Sums to the joint KL |

### 2.5 Attributing the total to classes and kernels

- **Between classes, one-at-a-time is enough**, because classes add close to exactly. Report the interaction as joint − Σ parts.
- **Within a class, use all-but-one from the served build** (take one shortcut out). One-at-a-time from the exact build overstates each unit's share wherever the class saturates. If the two estimates agree within their noise, the class is additive and either will do.
- **Shapley values** split interactions fairly and sum to the total; with d switchable classes, 2^d on/off runs give them exactly (64-1,024 runs for 6-10 classes), or random orderings cost about 10-50 × n runs ([Iooss & Prieur](https://ar5iv.labs.arxiv.org/html/1707.01334)). Interaction-aware allocation of this kind lowered PPL by 20-80 % against one-at-a-time baselines at 2-2.5 bits ([IMPQ, arXiv 2509.15455](https://arxiv.org/html/2509.15455v1)).
- **Morris screening** is the cheap first pass: r(k+1) runs (r = 10-20) to drop kernels whose effect is about zero ([Campolongo et al. 2007](https://www.asc.ohio-state.edu/statistics/comp_exp/jour.club/CamCarSal_EngModellingSoftware-2007.pdf)).
- **Sobol variance shares** suit the spread (text, batch, seed), not fixed switches. They say whether a 0.001 KL difference is real.
- **Never rank kernels by their local error.** A tensor's isolated error and its propagated effect ranked tensors with Spearman −0.01 on an MoE ([arXiv 2609.33923](https://alphaxiv.org/abs/2609.33923v2), summary only). The maintainer's 0.4 % per expert output for int8 kernels and 0.6 % for the bf16 chunk solve [the maintainer] are local figures; their budget cost is whatever end-to-end KL says.

### 2.6 Error injection that tests the per-kernel model

**Point.** An injection run tests a theory only if it matches the real error's size, distribution and bias at the place the error really enters, runs several doses, and has the real kernel as a positive control. One dose that agrees can be a coincidence.

1. **State the prediction first**: the predicted KL at dose 1 and the predicted exponent (2 for smooth parts).
2. **Match the real error at its site.** Measure the kernel against a shadow fp64 kernel on the model's own activations: spread, signed mean per channel, correlation within a call and across calls. Inject two arms at the kernel's output: (a) zero-mean noise of matched variance, (b) matched variance plus the measured bias. If (b) is much worse than (a), the kernel is bias-dominated and root-sum-square will fail for it.
3. **Positive control:** swap in the real kernel. The model passes when injected dose 1 ≈ the real kernel within the combined uncertainty.
4. **Dose-response:** doses 0, ¼, ½, 1, 2, 4. Fit log excess KL against log dose. Use high doses to measure the slope when dose 1 sits in the floor.
5. **Negative controls:** a sham run (same code path, zero noise), seed repeats, the maintainer's harmless-change unit, and the batch 1 against N floor. Every result is an excess over the sham.
6. **Additivity test:** inject everything together and compare with the sum of single-kernel KLs, at dose 1 and at dose ¼. Below 1 means saturation; above 1 means bias or correlation.
7. **Agreement:** a predicted-to-measured ratio within 0.8-1.25x, with a bootstrap interval over prompts, and about 95 % of measured points inside the prediction ± 2u. The band is this research's proposal, not a published standard.
8. **Stochastic rounding tools** (Verificarlo, chop, CPFloat) reproduce the size of round-to-nearest error but remove its bias by design, so they under-predict a kernel whose long low-precision sums stagnate ([Connolly, Higham & Mary](https://www-pequan.lip6.fr/~tmary/doc/StochRound.pdf); [Croci et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8905452/); [Verificarlo](https://arxiv.org/pdf/1509.01347)).

Two measured warnings about matching the error:

- **Gaussian noise is not rounding everywhere.** Gaussian noise matched in size to a 4-bit recurrent-state rounding cost +10.03 nats against +1.105 for real rounding, because rounding an already-rounded state adds nothing new; for KV, matched noise (+1.061) was close to real rounding (+1.105) ([arXiv 2611.38968](https://arxiv.org/pdf/2611.38968)).
- **Gaussian probes are a good stand-in for weight rounding's size**, which really is close to independent noise (effective dimension 0.93-0.96 of independent noise across 1,683 tensors), but not for bias or for structured arithmetic error such as shared scales ([arXiv 2609.33923](https://alphaxiv.org/abs/2609.33923v2), summary only).

No paper was found that validates a per-kernel *arithmetic* error model by injection against the real kernel. The maintainer's experiment would be new.

### 2.7 How many tokens a verdict needs

**Point.** Per-token KL is so skewed that its plain mean and standard error mislead; pair the arms, resample by prompt, and report a trimmed mean beside the mean.

- The maintainer's Coder KL against llama.cpp is 0.0110 ± 0.0019 with a median of 0.0003: the mean is about 37x the median [the maintainer].
- On an MoE, the top 5 % of sequences carried up to 24 % of KL, with a tail index of 1.7-2.4 ([arXiv 2611.12634](https://arxiv.org/abs/2611.12634)). Below a tail index of 2, the ordinary bootstrap of a mean is invalid ([Cornea-Madeira & Davidson](https://russell-davidson.research.mcgill.ca/articles/stable.pdf)), so a trimmed mean (whose bootstrap is valid) or a parametric interval is needed.
- Sizing [inference]: if the ± above is one standard error over about 10,500 independent tokens, the per-token spread is about 0.19 nats. Resolving an unpaired difference of 0.001 at two standard errors then needs about 2.9×10⁵ tokens an arm; 0.003 needs about 3.2×10⁴. A paired design on the same tokens needs far fewer, because hard positions are hard for both arms.
- Resample by sequence or chunk, not by token: tokens in one sequence share state.
- Mask and text change the number by up to 3x: one Flash-Next pack scored 0.0224 on model-written tokens and 0.0680 on all positions (StillDeadcode's packs, first pass). Compare like with like.

**Confidence.** High on the GUM and statistics rules; medium on the class-combination rules; the injection protocol is assembled from metrology and quantisation papers and has no published end-to-end example in LLM inference.

**Still open.** JCGM 101 clause 8 and GUM Annex G unread; no published floor for Gated DeltaNet or hyper-connection models; no measurement of the correlation between kernel error and weight error.

## 3. A proposed budget: about 5 % of the pack's own error, in parts

**Point.** The total calculation budget T is the smallest of three limits and is spent greedily on the shortcuts that buy the most speed per unit of KL.

**Question.** What budget, part by part, with how each is measured and what justifies its size?

Every number below is a proposal to be tested by the measurements in section 2.

### 3.1 The rule

- **Limit A, relative to the pack: T ≤ 0.05 × W**, where W is the pack's own KL against BF16 minus the floor. Justification: in the lossy zone where these packs sit (KL well above 0.064), task score tracks KL with ρ ≈ −0.80 ([arXiv 2606.19558](https://arxiv.org/html/2606.19558)). If task loss is roughly proportional to KL there [inference], 5 % of W predicts about 5 % of the pack's quantisation-induced task loss. A pack that costs 2-5 points of task score would lose another 0.1-0.25 points, below the about 1.5-point run-to-run noise of agentic evals ([arXiv 2607.27275](https://arxiv.org/html/2607.27275v1)).
- **Limit B, relative to the next pack down: T ≤ 0.2 × G**, where G is the weight-error gap to the smaller pack a user might drop to. Justification: a shortcut must never make the bigger pack worse than the smaller pack served exactly. A fifth leaves margin for the measurement's own uncertainty. This limit holds only if the engine error is shown not to line up with the weight error: fully aligned, an engine error of 0.008 on a pack at 0.13 would cost (√0.13 + √0.008)² − 0.13 ≈ 0.072, more than a 0.05 gap [inference]. So the cross-pack test (section 10, step 7) is part of the gate.
- **Limit C, the cliff:** no regression beyond noise on a long sampled-generation and agentic check for any pack at or below about 2.5 bpw effective.
- **Floor:** if T is smaller than the measured floor F0, the budget cannot be resolved by KL, and "within budget" means bit-identical to the reference build.

Applied to Flash-Next, using Unsloth's packs of the base model as analogues because no BF16 KL exists for the GSQ-RCO packs ([Unsloth](https://unsloth.ai/docs/models/qwen3.8-flash-next)) [inference]:

| Pack | W (analogue) | G to next pack down (analogue) | T = min(0.05W, 0.2G) |
|---|---|---|---|
| Coder (IQ1_M class, pruned) | about 0.3 (UD-IQ1_M 0.315) | none below | about 0.015, plus the cliff gate |
| IQ3_S | about 0.11-0.16 (between Q3_K_XL 0.107 and UD-IQ3_XXS 0.165) | about 0.03-0.06 | about 0.006-0.010 |

### 3.2 Part by part

Proposed for IQ3_S, with T ≈ 0.006-0.010. Each line is measured as in section 2.2.

| Part | Error class | Proposed size | How measured on the card | Why this size | Uncertainty |
|---|---|---|---|---|---|
| Exact changes (layout, tables, signs, dispatch, launches) | E0 | 0, bit-identical | Checksums, `tests/chain_check.sh`, `tests/claims_check.sh` | Free speed; anything else is a bug | None |
| Each reordering (fusion, one scale step per block, split-K) | E1 | Paired ΔKL interval includes 0 at a resolution of 0.001; ≤ 1.1 harmless-change units; signed mean of Δlog p zero | Paired KL against the build before | No larger than the reduction-order noise the engine already has; paired dense forms measured 1.07 units [the maintainer] | ± the paired interval |
| Int8 activations, per weight type and layer class | E2 | ≤ 0.002 in total; each type alone ≤ 0.3 harmless units beyond the build before | Switch each type alone, KL against the build before | Int8 expert inputs measured 1.2 units [the maintainer]; int8 on `iq4_xs` experts cost 0.055 KL from one layer and was rejected [the maintainer] | Type by type |
| KV cache, 8-bit | E2 | ≤ 0.004 at short context, and no rise beyond its interval from 1K to 246K | i8 against bf16 KV, context bins | q8_0 KV costs 0.013-0.039 KL on Qwen-family models in llama.cpp ([PR #33511](https://github.com/ggml-org/llama.cpp/pull/33511), [localbench](https://localbench.substack.com/p/kv-cache-quantization-benchmark)); only 12 of 48 layers hold KV here | High: The maintainer's i8 KV is the largest item on his ledger (3.8 units) and its absolute size is unresolved (section 3.3) |
| Recurrent state | E2 | 0 KL target: fp32, or bf16 with stochastic rounding | Dtype audit; long sampled runs: output length ratio ≤ 1.02 and cap rate within noise | The damage shows as longer outputs and loops, not as KL ([arXiv 2611.12127](https://arxiv.org/pdf/2611.12127)) | Medium |
| Routing flips | (how E1/E2 show up) | No separate allowance | Route replay, to diagnose only | Flips are mostly harmless; damage is a tail | — |
| Drafting width | E1 | 0 with a fixed verify shape; KL against width 1 ≤ F0 | Fixed-width text gate; KL against width 1 | At T = 0 the drafter decides only how many tokens are accepted [the maintainer] | Low |
| Skipped work: missed low-rank experts (long context, oversize packs) | E3 | ≤ 0.003 over all positions, also reported on the positions where it fired | KL against exact routing on forced positions at 128K and 246K | Strata's tail skip cost 0.003-0.006 on 2-3-bit packs and 0.013 on a 4-bit one ([Strata DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)) | High (other engine, other packs) |
| Reserve | — | ≥ 20 % of T | — | Interactions and the measurement's own spread | — |

### 3.3 What the budget is today: The maintainer's ledger

- **The ledger** measures how far a change moves the output, with a known-harmless change set to 1.0 [the maintainer]: 8-bit KV 3.8; int8 expert inputs 1.2; paired dense forms 1.07; int8 dense rows (switched off) 1.16; everything served 3.9.
- **In absolute terms:** the served Coder is 0.0110 ± 0.0019 KL from llama.cpp on the same GGUF, with top-1 agreement 96.75 % (plain kernels 0.0114) [the maintainer]. That figure already includes llama.cpp's own floor and the hybrid's floor, so it is an upper bound on the engine class against a correct reference.
- **An unresolved conflict.** the maintainer's repository records that the i8 cache moved output about three times as far as a kernel change: KL between builds 0.016 against 0.005, on 48-token greedy texts at short context [the maintainer]. If a harmless change is worth about 0.004-0.005 KL [inference], 8-bit KV alone would be about 0.016, more than the whole server's 0.011 from llama.cpp on another text and mask, and more than the IQ3_S budget proposed above. Either the two errors partly cancel on those texts, or llama.cpp's f16 KV path differs from Radiance's bf16 one. Scoring bf16-KV Radiance against llama.cpp directly settles it, and it is the first measurement to make before KV is budgeted.
- **The Coder's total:** about 0.011 against an analogue W of about 0.3 is about 4 %, inside Limit A [inference].

### 3.4 The zero budget

**Point.** A zero budget is reachable for most of the speed on offer, but only if "zero" means bit-identical to a chosen reference build or indistinguishable from its floor. Zero against the theoretical exact reference costs several times the speed.

- **Kept at zero:** every E0 kernel trick (section 6.1); all placement work (paged experts gave bit-identical output for bf16, FP8 and INT8 experts ([LMSYS Paged Experts](https://www.lmsys.org/blog/2026-12-02-paged-experts)); KV window residency was byte-identical ([RadianceMemory](https://github.com/Code000-211/RadianceMemory))); launch chaining; dispatch fixes; row-invariant kernels; MTP drafting with a fixed verify shape.
- **Lost at zero:** int8 activations, the main decode win for codebook experts (int8 experts about 3x faster a step than exact kernels at 6 token rows) [the maintainer]; the i8 KV cache (capacity, so more experts off the card at long context); one-scale-step-per-block forms such as FACT (about 1 ms a step) [the maintainer]; CPU computation of missed experts, because a CPU rounds differently ([Strata](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)).
- **Zero against FP32:** FP32 everywhere cost 4.2-13.1x per token; HEAL's cheaper repair still cost +70-120 % ([HEAL](https://arxiv.org/pdf/2606.21023)); batch-invariant kernels cost 1.01-1.22x when done well (Detent) and 2.4-5.7x that when done simply ([Detent](https://arxiv.org/pdf/2611.10611)).
- **Recommendation:** publish a "zero build" speed row beside the served one, so the user sees the price of the budget.

### 3.5 Uncertainty

- W and G come from another publisher's packs of the base model, scored by another engine; GSQ-RCO packs may differ by 30-40 % at the same nominal type, as recipes did on Llama 4 Scout ([bartowski](https://huggingface.co/blog/bartowski/llama4-scout-off)).
- The 5 % and 20 % fractions are proposals justified by the arguments above, not by a published standard.
- KL measurement: ± 0.0019 at about 10K tokens [the maintainer]; 0.001 differences need paired designs or about 10⁵ tokens.
- **Still open:** reference logits for Flash-Next BF16 do not exist publicly; the KV conflict above; whether engine error correlates with weight error.

### 3.6 Sensitivity checks on uncertain inputs: the convergence method

**Point.** When an input to the budget can't be pinned down, swing it across its plausible range and see whether the decision changes; the input that moves the decision most is the one to measure next, and the budget has converged when no remaining uncertainty can flip a decision.

This is the engineer's sensitivity check, and measurement science has names for each form of it:

- **One-at-a-time (OAT) sweeps.** Hold every input at its best estimate, move one across its low-to-high range, record the output (here: the allowed calculation error T, or a pass/fail verdict for a shortcut). Sorting the swings by size gives a tornado chart. Cheap, and right when inputs act roughly independently.
- **Switch-over values.** For each input, find the value at which the decision flips (a shortcut stops fitting the budget, or the next pack becomes the better choice). If the switch-over value lies outside the input's plausible range, the decision is robust to that input and it needs no better measurement.
- **GUM sensitivity coefficients and contribution shares.** With c_i = ∂T/∂x_i and standard uncertainty u(x_i), each input contributes c_i²u²(x_i) to the combined variance u_c²(T); the share c_i²u²(x_i)/u_c² ranks what to measure better ([GUM 5.1](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf)). Where the model is nonlinear (the min() in the rule, the square-root alignment term), use Monte Carlo propagation instead, as GUM Supplement 1 says.
- **Morris screening** when there are many inputs (say every kernel switch and every budget fraction): r(k+1) runs with r = 10-20 find the inputs whose effect is about zero so they can be dropped ([Campolongo et al. 2007](https://www.asc.ohio-state.edu/statistics/comp_exp/jour.club/CamCarSal_EngModellingSoftware-2007.pdf)).
- **Sobol indices** when inputs interact or the output is noisy (text, seed, batch): they split the output's variance into each input's share, including interactions ([Iooss & Prieur](https://ar5iv.labs.arxiv.org/html/1707.01334)).

**The convergence loop** [inference, assembled from the above]:

1. List every uncertain input with a plausible low, best and high value, and where the range comes from.
2. Run OAT (or Morris for more than about ten inputs) on the decision, not just on T.
3. Find each input's switch-over value. Inputs whose switch-over lies outside their range are settled.
4. Measure the input with the largest swing better (narrow its range), and repeat from step 2.
5. Stop when no remaining range crosses a switch-over value. The budget is then justified: it holds whatever the remaining unknowns turn out to be. Record the final ranges beside the budget.

**Applied to the IQ3_S budget of section 3.1** [inference; ranges from the sources above]:

| Uncertain input | Low / best / high | Effect on allowed calculation error | Settles it |
|---|---|---|---|
| W, the pack's own KL against BF16 | 0.11 / 0.13 / 0.16 (Unsloth analogues) | Limit A moves 0.0055-0.008: about ±20 % | A BF16 reference recording, or a llama.cpp KLD run against a BF16 GGUF on a bigger machine |
| G, the gap to IQ3_XXS | 0.03 / 0.05 / 0.06 | Limit B moves 0.006-0.012; with W it decides which limit binds | The same recording scored on both packs |
| r, how far engine error lines up with weight error | 0 / small / 1 | **The largest by far.** With r = 0 the allowance is about 0.01 (0.2G); with r = 1 an extra KL e costs e + 2√(W·e), so e must stay near 0.0001-0.0002 to keep within 0.2G: a swing of roughly 50x | The cross-pack test: correlate a shortcut's per-token Δlog p with the per-token log p gap between IQ3_S and IQ3_XXS on the same text (needs no BF16 reference) |
| The 5 % and 20 % fractions | 3-10 % / 10-30 % | Linear in T | A small agentic or code eval at two budgets, to see where task loss shows |
| Engine floor F0 | 0.0005-0.0023 | Sets the smallest budget KL can resolve | Batch-1 vs batch-N and two-boot repeats of the exact build |
| Measurement noise at ~10K tokens | ±0.0019 [the maintainer] | Larger than most single shortcuts | Paired scoring on the same tokens, more tokens, trimmed means |

What this says: before any shortcut is accepted against a non-zero budget, **r is the input to measure first**, because it alone can move the allowance by more than an order of magnitude, and the cross-pack test that measures it is cheap. W and G come second (they move T by tens of per cent). The fractions are judgement calls that the sweep makes visible rather than hides.

The same loop applies to the speed side: hit rate, link speed and CPU expert rate are uncertain inputs to "is CPU execution of missed experts worth building", and section 6.6's break-even (about 12 GB/s of expert bytes processed per token row) is a switch-over value.

## 4. KL on the model's own text is the quick screen; long runs are the release gate

**Point.** Mean KL on model-written tokens is the budget's currency, with thin-margin flips, stop-token drift and bias as vetoes, perplexity as a sanity number only, and long sampled runs and small task evals as the release gate.

**Question.** Which quality measures should be used, what does each measure, what does it cost on one consumer card, how well does it predict task quality for quantised MoE, and what does it miss?

KL is additive, low in variance and cheap. Long runs and task evals catch what teacher-forced scores cannot.

### 4.1 Perplexity in plain words

Feed the model a fixed text one token at a time. At each position, note the probability it gave to the token that actually came next. Perplexity is the exponential of the average of −ln(that probability). It reads as "how many equally likely choices the model felt it was choosing between, on average": 6 means it was as unsure as picking among six options. Lower is better.

Its weakness for engine work is that it looks only at the one correct token. If a change spreads probability around differently but leaves the correct token's probability the same on average, perplexity does not move. Gaussian noise kept perplexity at 5.70 while KL rose from 0.00 to 5.67 and correct top answers fell from 61 to 21 % ([arXiv 2407.09141](https://arxiv.org/html/2407.09141)). A quantised model can even score lower perplexity than its original: Bagel-34B Q4_K_S read about 7 % lower ([llama.cpp PR #5076](https://github.com/ggerganov/llama.cpp/pull/5076), summary). On an MoE, one mixed-precision build beat uniform 4-bit on perplexity (6.525 against 6.764) while losing on MMLU (0.683 against 0.704) ([arXiv 2609.33923](https://alphaxiv.org/abs/2609.33923v2), summary only).

### 4.2 The measures compared

Run costs are [inference] from the maintainer's prompt speeds (798-3,262 tok/s at 32K) and decode speeds (76-127 tok/s): scoring is teacher-forced and runs at prompt speed.

| Measure | What it measures | Cost on one R9700 | Predicts task quality for quantised MoE? | Blind spots |
|---|---|---|---|---|
| Perplexity | Average surprise at the true next token | Seconds to minutes; no reference logits needed | Weakly. ln(PPL ratio) tracks KL across a quant ladder (r ≈ 0.99; [bartowski](https://huggingface.co/blog/bartowski/llama4-scout-off)) but misses symmetric noise | Symmetric noise; can improve while the model drifts; larger uncertainty than KL |
| KL against the original | How far the whole next-token distribution moved, per position (0 = identical) | 65K tokens ≈ 20-80 s an arm, plus stored reference logits | Across a whole ladder, yes (ρ −0.72 to −0.86); among near-baseline quants (KL < 0.064 on a Qwen MoE), no ([arXiv 2606.19558](https://arxiv.org/html/2606.19558)) | Heavy tails; mask- and text-dependent; teacher-forced, so blind to closed-loop drift (state rounding, loops, missing stop) |
| Top-1 agreement and flips | Share of positions where the top choice is unchanged | Free with KL | Flips correlate with KL (Spearman 0.981 on MMLU; [arXiv 2407.09141](https://arxiv.org/html/2407.09141)); uninformative in the silent zone | Ignores confidence changes; the global rate dilutes the thin-margin decisions where damage lives |
| Thin-margin flips, stop and tool tokens | Flips at positions where the reference's top two are close; signed change in end-of-sequence and tool-call probability | Free with KL | Best-aimed offline signal: tool decisions collapse one way (about 96 % of should-call flip to not-call at 3 bits; [arXiv 2608.06564](https://arxiv.org/html/2608.06564v2)); hesitation tokens carry the highest KL ([arXiv 2606.00206](https://arxiv.org/pdf/2606.00206)) | Not validated against multi-turn agent success |
| Signed mean Δlog p and Δp tails | Whether the change is one-sided | Free with KL | Symmetric Δp tails mean noise; a heavier negative tail means real damage ([llama.cpp perplexity README](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md)) | Detects bias, not task loss |
| Tokens to first divergence (greedy) | How long free generation stays identical | 264 prompts × 128 tokens ≈ 34K tokens ≈ 5-7 min | Poorly. Engine noise alone diverges at near-ties (median top-two margin about 1e-5); token agreement 26 % with execution agreement 97.6 % on HumanEval ([arXiv 2609.26621](https://arxiv.org/pdf/2609.26621)) | Punishes harmless changes; meaningful only within one build and width, or as a distribution against a harmless control |
| Long sampled generation: length, cap rate, pass rate | Whether outputs grow, loop or stop ending | 8-32K-token outputs: hours | Catches recurrent-state rounding (outputs 1.07-1.27x longer; [arXiv 2611.12127](https://arxiv.org/pdf/2611.12127)) and termination failure | Needs many samples; sampling variance |
| Small code tests | Pass rate on short programs | Minutes to an hour for 100-200 problems | Directly relevant; differences under about 1 % are unreadable ([Fireworks](https://fireworks.ai/research/llm-quantization-quality-kl-divergence.md)) | Small sets; greedy and sampled differ |
| A few agentic tasks | Multi-turn tool use | Hours to days; 456 episodes a cell in the main study | The real target, but final scores stay flat while failures double; per-call failure rate and success at a small retry budget are the sensitive readouts ([arXiv 2607.27275](https://arxiv.org/html/2607.27275v1)) | About 1.5-point run-to-run noise; sampling seeds vary hugely (8, 49, 48 of 67; [arXiv 2609.32042](https://arxiv.org/pdf/2609.32042)) |

### 4.3 Recommended set

**Quick screen for every shortcut** (minutes; the maintainer's PC session can run it per switch):

- Paired KL on 32-65K model-written tokens, against the build before and against the stored reference, beside a harmless-change control.
- Report mean, 10 %-trimmed mean, median, p99, p99.9, top-1 agreement, the flip rate at thin margins, the signed mean of Δlog p, and the shift in end-of-sequence and tool-token probability.
- For anything touching KV or state: the same in context bins (1K, 32K, 128K, 246K).
- A greedy-text gate within one build and one verify width, as the repository already does.

**Slower pre-release check:**

- Full-context KL in bins.
- Long sampled reasoning and code (8-32K outputs) against an fp32-state reference: output length ratio, cap rate, pass@1.
- A small code test suite, greedy and sampled.
- Multi-turn agentic tasks with at least two repeats: per-call failure, success against retry budget.
- Two requests at once, a long run, and the state-integrity bit tests.

**Confidence.** High that perplexity is a weak gate and that KL screens but does not rank near-baseline quants; medium that thin-margin and stop-token metrics are better aimed; low on any offline predictor of long agentic work, because none has been validated.

**Still open.** No study correlates divergence length or thin-margin flips with multi-turn agent success; no agentic study exists on a 1.5-2 bpw hybrid MoE.

## 5. The time is in experts off the card and in verify rows, not in arithmetic

**Point.** Work on whatever has the most time to give back: on this card that is expert bytes crossing PCIe, then the cost of each extra verify row, then the gap between kernels and their byte floor.

**Question.** Where should optimisation effort go?

Arithmetic shortcuts on memory-bound decode give little.

Ceilings for the Flash-Next Coder on one R9700, all [the maintainer] unless marked:

| Part | Measured | Floor or best known | Most it could give back |
|---|---|---|---|
| Whole step at short context | About 15.5 ms a step (the 1K figures below are from a later trace and build) | About 9.7 ms byte floor (about 63 %) | About a third of the step |
| Experts off the card at long context | 1K 18.8 ms; 128K 25.5 ms (4.8 % off card); 246K 29.6 ms (11 % off); slow expert launches 7.75 ms a step at 246K | 0 with everything resident | About 35 % more tok/s at 246K, 19 % at 128K |
| One extra verify row | About 4.0 ms (dense rows +2.3 ms, int8 expert rows +1.9, second draft round +0.5, from depth 1 to 2) | 1.16 ms on two cards in another fork [theirs]; at most 1.6 ms for the extra experts at 639 GB/s | Decides whether depth 2-3 pays (section 6.8) |
| Launches | About 5-6 µs each; about 1.5 ms a step | Chained 2.9 µs against 4.5 µs | Mostly taken already |
| Engram n-gram table reads from the drive | 2.3 ms a step on a reply's first run, 0.6 on its second (3.1 and 0.5 with two requests) | Scales held in RAM (3 GiB): 0.6-0.8 ms expected | About 1.5 ms on first runs |
| Kernel arguments in VRAM (needs resizable BAR) | Not available on this host | 3.0-3.3 % on an R9700 in hipfire [theirs] | About 3 % |
| Dense rows | 51-64 % of bandwidth; output layer 77 %; draft head 95 % | Single cold matvec 96-98 % elsewhere [theirs] | Pair forms for the remaining types |
| Power and memory settings | COMPUTE profile +1-2 %; long prompts lose 3-4 % to heat | ECC off gave +9 % on another R9700 ([zolotukhin.ai](https://zolotukhin.ai/zinc/docs/amd-gpu-reference/)); memory clock +5 % ([vLLM forum](https://discuss.vllm.ai/t/native-fp8-wmma-support-for-amd-rdna4-rx-9070-xt-r9700-in-vllm/1900.md)) but wrong tokens silently at 1,385 MHz [theirs] | Record ECC state; do not overclock memory |

Rules that carry over, with the traits each depends on:

- **Rule F1, ceilings first.** Rank parts by time minus floor, not by interest ([inference-optimisation method](https://github.com/sybil-solutions/inference-optimisation-skill), as adopted in the maintainer's `docs/OPTIMISING.md`). Depends on nothing.
- **Rule F2, bytes over the link dominate whenever weights exceed VRAM.** A routed miss reads the whole expert over a link about 50x slower than VRAM; a resident expert call took 10.6 µs against 200-1,150 µs for a miss over PCIe [theirs]. Depends on weight bytes against VRAM, PCIe generation, expert size and routing concentration.
- **Rule F3, step ≈ bytes/(η·bandwidth) + launches × cost per launch.** Low-bit packs with small active experts become launch- and fixed-cost-bound before bandwidth-bound; the faster the memory, the lower the fraction of floor reached ([arXiv 2605.30571](https://arxiv.org/pdf/2605.30571v1)). On R9700, llama.cpp reaches about 71-81 % of bandwidth on a dense 27B and 56-61 % on a 35B-A3B MoE ([llama.cpp discussion #21043](https://github.com/ggml-org/llama.cpp/discussions/21043)); the maintainer's Coder at about 63 % is in the same band. Depends on bandwidth, active bytes, launch count, expert width.
- **Rule F4, paths before peaks.** The largest engine-to-engine gaps come from a wrong path: a head-size gate that ran attention on 2 of 64 CUs (2.85x slower decode at 32K; [vLLM Radeon attention](https://vllm.ai/blog/2026-12-14-radeon-attention)); compiler spills (Q2_K prompt kernel 28.2x; [PR #25940](https://github.com/ggml-org/llama.cpp/pull/25940)); a wrong MMVQ/MMQ threshold (15-46 %; [issue #29820](https://github.com/ggml-org/llama.cpp/issues/29820)). List which kernel each operation actually ran first (`tests/claims_check.sh`). Depends on nothing.
- **Rule F5, decode is memory-bound and clock-insensitive.** Decode latency moved −0.7 % to +1.2 % across a 16x clock range on a Blackwell card while prompt latency moved up to +52 % ([arXiv 2501.08219](https://arxiv.org/html/2501.08219)); power caps barely touched decode on an H200 ([arXiv 2605.11999](https://arxiv.org/html/2605.11999)). Fewer instructions help decode only in kernels that are arithmetic-bound by counters. Prompt kernels run at the power limit, where data-dependent power matters (constant inputs read up to 28 % fast here) [the maintainer]. Depends on the kernel's counters.
- **Rule F6, the vector budget per weight word.** At 640 GB/s a CU receives about 3.4-4.3 bytes a clock against 64 single-issue lane operations, so a decode kernel can spend about 60-75 lane operations per 32-bit word of weights before arithmetic sets its speed [inference from [ROCm handbook](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html) and card figures]. A 4-bit word holds 8 weights; a 2-bit word 16, so 2-bit formats have half the per-weight budget. Stock K-quant rebuild (about 9 operations a value) sits right at the line. Depends on bandwidth, CU count, sustained clock, bits per weight.

**Confidence.** High on the maintainer's measured ceilings; medium on the vector-budget arithmetic (third-party rate tables, ISA guide unread).

**Still open.** The 32K slow-launch tail with no experts off the card is unexplained [the maintainer]; host reads are uncounted (`radiance_fleet_host_read_bytes` reads 0) [the maintainer]; board power during batch-1 MoE decode on the R9700 is unmeasured.

## 6. Shortcut catalogue: exact tricks first

**Point.** Exact (E0) tricks are always tried first because they cut instructions, launches or link bytes without changing a bit; error-spending shortcuts pay only in a few places.

**Question.** Which shortcuts give the most absolute speed, at what error, on what kind of model and hardware, and how is each re-measured for a new model?

Reordered (E1) changes cost about the reduction-order floor. Of the reduced-precision (E2) changes, only int8 activations and KV formats pay on a memory-bound card. Skipped work (E3) pays only where it removes link time.

### 6.1 Exact techniques (zero error)

Every entry here keeps the published GGUF encoding: only the work done to read it changes, which the maintainer's rules allow ("only their layout may change"). Gains are the source's, on its hardware. "Here" means gguf-on-radiance on one R9700.

**Number tricks inside the per-weight inner loop.** This is where the maintainer's "software tricks" pay, because decode spends its instruction budget here.

| Trick | What it does for speed | Error | Gain (evidence) | Depends on | Re-measure |
|---|---|---|---|---|---|
| Integer dot on raw codes, then one scale step per block | Multiplies 4 code bytes per instruction (`v_dot4_i32_iu8`) with no conversion; int32 is exact while K × 16,384 < 2³¹, i.e. K < 131,072, every GGUF block [inference] | E0 in the integer part; E1 at the single float step per block | Stock K-quant rebuild about 9 vector ops a value against 1 FMA a value once per sub-block: Mistral-7B Q4_K_M 84 → 114 tok/s on R9700 [theirs]; here FACT about 1 ms a step with no measurable KL [the maintainer] | An integer dot of the code width; activations quantised once per layer (that part is E2) | Counters: VALU busy against memory busy |
| Offsets folded into a precomputed activation sum | A weight minimum or IQ1_M's ±delta becomes scale × sum(x), one dot per 4 activations shared across rows, instead of one op per weight | E0/E1 | Used by llama.cpp for q2_K and IQ1_M ([vecdotq.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/vecdotq.cuh), source) | Formats with mins or deltas | Not tried here; time against the per-weight form |
| Power-of-two scales as exponent adds | IQ2's (0.5 + sc)·0.25 = (2sc+1)/8 and e8m0 scales are exact; only the product with the block's fp16 scale rounds, once | E0 | Fewer multiplies [inference] | Scale encoding | — |
| Small lookup table in registers by byte permute | `v_perm_b32` looks up 4 bytes from an 8-entry table in one instruction; a 16-entry table (IQ4_NL/XS) costs about 1.9 ops a value | E0 | 16-entry tables "negligible overhead" ([ik_llama #8](https://github.com/ikawrakow/ik_llama.cpp/discussions/8)); llama.cpp HIP form ([quantize-unpack.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/quantize-unpack.cuh), source) | ≤ 16 one-byte entries | Ops per value |
| Lattice grids as permute selectors over a pool of distinct values | Four `v_perm_b32` build a matrix-unit operand from a grid entry | E0 | Done here for the prompt kernels [the maintainer] | IQ2/IQ3 grids; matrix-unit paths | LDS bytes per WMMA |
| Grids in LDS, duplicated across banks | Keeps 1-16 KiB tables on chip; duplication removes bank conflicts | E0 | FLUTE: 2-4x over fp16 GEMM at batch < 32 on an A6000 ([arXiv 2407.10960](https://arxiv.org/html/2407.10960)); untested on RDNA4. An IQ2_XXS prompt kernel needed about 600 B of LDS per WMMA against 512 supplied [theirs] | Grid size; LDS bytes per weight; random-index conflicts (about a third of peak on random data [inference]) | rocprofiler LDS bank-conflict counters |
| Signs by multiply-and-mask | Spreads 4 sign bits to 4 bytes with one 24-bit multiply and negates with XOR and add: about 5 ops per 4 bytes against about 14 for llama.cpp's portable HIP form | E0 only because IQ2/IQ3 grid bytes are never zero; a format whose grid can hold 0 would be silently wrong, so guard with a static check [inference] | 9-35 % on gfx1100, a regression for IQ3_XXS down on gfx1151, untuned on gfx1201 [theirs] | Grid can't hold zero; 24-bit multiply at full rate (not confirmed from an AMD document) | Time per arch and per type |
| Sign-bit XOR in the float domain | Flips a decoded bf16/fp16 value's sign bit directly | E0 | 1-2 ops per pair; done here [the maintainer] | Float-domain decode | — |
| Integer-as-float magic constants | Adding an integer to the bits of 1.5·2²³ (`0x4B400000`) makes the float equal 12,582,912 + i exactly for −2²² ≤ i < 2²²; fp16 `0x6400` (1024.0) does the same for 0-1023 | E0 inside the range; outside it the exponent moves and the result is badly wrong, so guard with a static bound on terms per accumulator | Replaced a slow int-to-float instruction on NVIDIA: MoE GEMM 1.26 → 1.35-1.56x over fp16 ([arXiv 2211.10017](https://ar5iv.labs.arxiv.org/html/2211.10017)); Marlin's lop3 form about 1 op a value ([GPTQ-Marlin dequant.h](https://huggingface.co/RedHatAI/quantization/blob/refs%2Fpr%2F3/gptq_marlin/dequant.h)). On RDNA4 `v_cvt_f32_i32` and `v_cvt_f32_ubyte0-3` are full rate ([LLVM SISchedule.td](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/SISchedule.td), source), so the magic form loses for fp32 unless the add is free (a seeded int8 WMMA accumulator) and the subtraction folds into the scale FMA | A slow convert instruction; integer inputs | Seeded accumulator: exact to 32 products in one fork's record [theirs] against 256 by this research's bound [inference]; check which before use |
| Wide-K int8 matrix ops | Two `v_wmma_i32_16x16x16_iu8` act as 16x16x32, so each 128-bit load carries 16 int8 values | E0 (matches hipBLAS int32) | Doubles operand supply ([GPUOpen WMMA guide](https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-2/)) | RDNA4 int8 prompt kernels | — |
| Decode each block once for all token rows | Shares the unpack across verify rows | E0 | 4 % at 1 row, 36 % at 8 rows (Q8_0) [theirs] | Several rows a step | Per verify width |

**Exact rearrangements outside the inner loop.** These are mostly about launches, waits and fixed costs.

| Trick | What it does | Error | Gain (evidence) | Depends on |
|---|---|---|---|---|
| Top-k on raw router logits; softmax over only the k chosen | Softmax is monotone, so selection needs no exp; renormalised top-k softmax equals a softmax over the k chosen logits (10 exps, not 256-512) | E1 (rounding only) | About 0 time in decode, one small kernel instead of several [inference]; llama.cpp's "delayed softmax" ([topk-moe.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/topk-moe.cu), source) | Only valid with renormalised weights; DeepSeek-style selection bias must follow the model's order |
| Exact radix top-k on a monotone float key | Floats read as sorting keys order exactly like the floats | E0 (handle NaN explicitly) | Done in the sampler [the maintainer] | — |
| log2 e folded into the softmax scale | `v_exp_f32` computes 2^x natively, so one constant replaces a multiply a value | E1 (about 1 ulp of the argument) | About 0 in decode [inference] | Native exp2 |
| Online-softmax running maximum | Standard exact rescaling | E0 | — | — |
| RMSNorm scale deferred past the matmul (FlashNorm) | 1/RMS is one scalar per row, so it can be applied to the matmul's output; with int8 activations the codes are identical either way [inference] | E1 (one rounding) | Norm-then-project 12-36 % faster on a T4; fp16 PPL moved 8.0668 → 8.0672 ([FlashNorm](https://arxiv.org/html/2407.09577v4)); about 0 here once launches are chained [inference] | Breaks across a bias or a reference that rounds before the gain; folding the gain into W rewrites weights, which the maintainer's rules forbid |
| Weights laid out in the instruction's order | Layout change only | E0 | hc kernels 38 % less time in int8; reading the weight straight as the A operand +12 % [theirs] | Matrix-unit paths |
| Fix compiler spills and unrolls | Removes scratch traffic | E0 (one Q6_K change reorders a convert: possibly E1) | Q2_K prompt kernel 2.51 → 70.78 TFLOPS, Q6_K 1.90x, R9700 pp512 +36.7 % ([PR #25940](https://github.com/ggml-org/llama.cpp/pull/25940)); here the iq3_s prompt kernel spills 1-3 registers [the maintainer] | Check spills per build |
| Keep grids off the gfx1201 dispatch stall | Launches near multiples of 2,048 waves take about 8 µs longer; capping the grid at 1,792 blocks and looping avoids it | E0 (bit-identical) | −2.1 % summed over 97 decode shapes, up to −27 % at stall sizes, Flash-Next GPU time −0.6 % ([rdna-boosts PR #78](https://github.com/stew675/llama-cpp-rdna-boosts/pull/78)) | gfx1201; sweep block counts per kernel |
| Rows per block and warps per row by row length and verify width | Fills the card on short rows | Bits change with the kernel picked (E1) | MMVQ warps by row length: +16.3 % tg on a 35B-A3B MoE on R9700 ([PR #35190](https://github.com/ggml-org/llama.cpp/pull/35190)); 5-8 columns to MMQ: +44 % at 8 sequences ([issue #29820](https://github.com/ggml-org/llama.cpp/issues/29820)); short-K MoE rows per block −31 % kernel time, about 1 % end to end ([rdna-boosts PR #140](https://github.com/stew675/llama-cpp-rdna-boosts/pull/140)) | Per architecture, per type, per verify width |
| Launch chaining or graph replay | Removes per-launch host cost | E0 | Here 4.5 → 2.9 µs a launch [the maintainer]; CUDA Graphs 1.26x on H100, 1.03x on L4 ([arXiv 2605.30571](https://arxiv.org/pdf/2605.30571v1)) | Many small kernels |
| Row-invariant kernels | Each row its own staging and reduction, so a verify width doesn't change the numbers | E0 across widths | The maintainer's int8 experts already are (`tests/rows_check.sh`) [the maintainer]; far cheaper than full batch invariance | Attention and split-K paths are the usual leftovers |
| Pinned host memory for the expert pool | DMA from pageable memory is slow on HIP | E0 | Strata on R9700: pageable 77.7 against 83.3 tok/s ([Strata](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)) | Host RAM |

**Rule for the skill.** Count vector instructions per weight byte against the card's budget (Rule F6). Prefer, in order: an integer dot on raw codes, an integer sum per block, one float FMA per block, offsets through precomputed activation sums. Spend the remaining budget on table and sign work, where the tricks above pay. Depends on: the ISA having an integer dot of the code width, the code width, table size, and whether the kernel is arithmetic-bound by counters.

### 6.2 Why Quake-style magic-number rsqrt and exp do not pay on this GPU

**Point.** A magic-number trick wins only when a slow transcendental unit is the measured bottleneck of a compute-bound kernel, which batch-1 decode on RDNA4 never is.

On RDNA4 the hardware instruction is one quarter-rate op with about 1 ulp of error, and batch-1 decode spends about 0.001 % of its time on transcendentals [inference].

Issue cycles a value on RDNA4 wave32 [inference from LLVM's GFX12 model, which calls transcendentals "quarter rate" ([SISchedule.td](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/SISchedule.td)), and published error figures]:

| Function | Hardware path | Cycles | Error | Trick | Cycles | Error |
|---|---|---|---|---|---|---|
| rsqrt | `v_rsq_f32` | 4 | about 1 ulp (HIP `rsqrtf` 1 ulp) | shift + integer subtract | 2 | 3.4 % |
| | | | | + 1 Newton step | 6 | 8.8e-4 to 1.75e-3 |
| | | | | + 2 Newton steps | 9-10 | 4.4e-7 to 4.6e-6 |
| exp(x) | multiply by log2 e + `v_exp_f32` | 5 (4 with log2 e pre-folded) | HIP `__expf` 6 ulp | Schraudolph | 2 | ±2-4 %, periodic |
| | | | | FA4-style cubic exp2 | about 6 | 8.8e-5 (bf16 parity) |
| 1/x | `v_rcp_f32` | 4 | about 1 ulp | magic + 2 iterations | 5 | 3.4e-6 |

- **Error by constant:** the best rsqrt constant alone (`0x5F37642F`) is 3.4 % wrong; one Newton step 1.75e-3; one modified step (`0x5F375A86`) 8.76e-4; two modified steps about 6e-7 ([Moroz et al., arXiv 1802.06302](https://ar5iv.labs.arxiv.org/html/1802.06302)). Replacing NVIDIA's rsqrt unit took 9 instructions for about 12 ulp, an accuracy gain that "does not help performance" ([NVIDIA forum](https://forums.developer.nvidia.com/t/weekend-project-exploring-the-feasibility-of-replacing-mufu-rcp-and-mufu-rsq/346566)). An old GPU timing found the Carmack form 2.15x slower than hardware ([Boeing blog](https://adrianboeing.blogspot.com/2009/10/timing-square-root-on-gpu.html)). Schraudolph's exp is up to 3.9 % below and 2.0 % above the true value ([Schraudolph 1999](https://www.mat.uson.mx/~havillam/ca/Common/Approximation-Exponential.pdf)).
- **Where it does pay:** FlashAttention-4 on Blackwell, where the transcendental unit runs at 1/8 rate and the tensor cores are about 512x faster than it; a cubic exp2 matches hardware within one bf16 ulp on 99 % of inputs, and even there only 10-25 % of each softmax row is emulated ([FA4 paper](https://arxiv.org/html/2603.05451v1), [FA4 blog](https://tridao.me/blog/2026/flash4/)). RDNA4's 1/4 rate halves that imbalance.
- **Share of a decode step** [inference]: about 338K SiLU exps, about 25K router exps and about 1,000 rsqrts per Flash-Next token take about 0.15 µs at the card's transcendental rate, against a 15.5 ms step.
- **Why the error would hurt anyway** [inference]: RMSNorm's rsqrt multiplies a whole row by one (1+δ); in attention q and k both carry it, so logits scale by (1+δ)², a temperature change. That is a coherent bias, the kind found 32x more harmful than diagonal noise inside one tensor ([arXiv 2611.12634](https://arxiv.org/abs/2611.12634)). Schraudolph's error depends on the fractional part of x/ln 2, so it does not cancel in softmax normalisation.
- **What engines do:** llama.cpp uses library `expf` and `rsqrtf` in its CUDA/HIP softmax, SiLU, norms and MoE top-k ([softmax.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/softmax.cu), [norm.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/norm.cu), source); the maintainer's kernels use hardware exp2 and `__frsqrt_rn` [the maintainer].

**Rule for the skill.** Replace a hardware transcendental with software only if (a) counters show the transcendental unit is the bottleneck of a compute-bound kernel, (b) the replacement costs fewer cycles than the stall it removes, and (c) its error after the next rounding (bf16, int8) equals the hardware's. Depends on: the transcendental rate against the FMA rate, and whether the kernel is compute-bound. In batch-1 decode on any card with hardware transcendentals, none of the three holds. The one free "exp trick" on AMD is folding log2 e into an existing scale.

### 6.3 Reordered arithmetic (E1)

**Point.** These cost about the reduction-order floor, unless an int8 quantiser or a router downstream amplifies them into visible changes.

| Shortcut | Gain | Error cost | Depends on |
|---|---|---|---|
| FMA contraction (`-ffp-contract=fast`) | 1-5 % a call at 1-2 rows here; refused because it changes bits relative to llama.cpp [the maintainer] | KL not recorded | Whether bit-matching a reference matters |
| Fusion (GEMV + add, gate/up sharing, router softmax + select) | llama.cpp CUDA with concurrent streams +37-43 % on Qwen3-30B-A3B; each fusion alone under 10 % ([discussion #17621](https://github.com/ggml-org/llama.cpp/discussions/17621)); here merging lost 0.3-0.8 % because chaining had already removed the launches [the maintainer] | One fork saw an int8 quantiser amplify a fused reorder: greedy text diverged after 29-42 tokens, logprobs up to 0.40 apart [theirs] | Launch-bound engines only |
| Split-KV (flash-decoding) attention | vLLM on R9700, Qwen3.8-27B at 32K: per-layer attention 4.37 → 0.07-0.10 ms, TPOT 108.4 → 38.0 ms ([vLLM Radeon attention](https://vllm.ai/blog/2026-12-14-radeon-attention)) | Partial-softmax merge in fp32; not quantified | Long context, few KV heads, batch 1 |
| Split-K and tuned tile choices | Varies | `rad-tune` rejected here because its split-K choice changed text [the maintainer] | — |

### 6.4 Reduced precision (E2)

**Point.** Only int8 activations and KV formats buy real decode speed on a memory-bound card; the rest is either a hazard or a prefill tool.

| Shortcut | Gain | Error cost | Depends on | Verdict |
|---|---|---|---|---|
| Int8 activations with a packed int8 dot, decode | Experts about 3x faster a step than exact kernels at 6 token rows [the maintainer] | About 0.4 % relative error per expert output; ledger 1.2 units [the maintainer]; int8 on `iq4_xs` experts 0.055 KL from one layer, rejected [the maintainer]; W8A8 per-token about 99.75 % benchmark recovery on Llama-3.1 ([arXiv 2411.02355](https://arxiv.org/html/2411.02355v3)) | Weight type has an int8 dot; quantise once per layer (a separate quantise launch per GEMV made one copy 0.64 ms a token slower; [nxrt #1758](https://github.com/justinchuby/nxrt/issues/1758)); outlier-heavy activations | Keep; score per type and layer class; check the signed mean; guard the denormal-amax edge case [theirs] |
| Int8 matrix ops for prompts | IQ1_S prompt 179 → 1,275 tok/s at microbatch 64 on an RX 9060 XT (7.1x); about 1.0x at 1-8 rows ([PR #17156](https://github.com/ggml-org/llama.cpp/pull/17156)) | Same as above; Q8_1 activations PPL 8.41 → 8.43 in an RDNA4 int8 prefill ([zolotukhin.ai](https://zolotukhin.ai/blog/2026-07-12-int8-wmma-doubles-rdna4-matrix-rate-q4-k-block-scales-take-half-back/)) | 16 rows or more | Keep for prompts |
| fp16 accumulation or fp16 GEMM output | Small | Overflow: IQ1_M results near 1.3e5 became inf and NaN ([PR #31345](https://github.com/ggml-org/llama.cpp/pull/31345)); an f16 expert path on Flash-Next IQ3_S read KL 0.023 with equal perplexity [theirs] | Low-bit packs with large activations | Never for these packs |
| bf16 between kernels | — | Most of BF16's distance from FP32; an fp32 residual stream alone cut flips 8-17 % → 1.2-2.4 % ([HEAL](https://arxiv.org/pdf/2606.21023)); about 97.6 % of per-logit perturbation came from the LM head, where a gated fp32 recompute cost +1.4 % latency ([arXiv 2609.26621](https://arxiv.org/pdf/2609.26621)) | Where the stream is stored | Keep fp32 in the residual, the final norm and the LM head |
| Fast fp32 intrinsics (`__expf` 6 ulp) | Small on memory-bound kernels | About 3.6e-7 relative, far below a bf16 ulp ([HIP math API](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/math_api.html)) [inference] | — | Allowed if KL shows nothing; not worth a pass |
| Polynomial SiLU, sigmoid, exp | Isolated SiLU 1.27-1.54x; training step +2.7-8.0 % on GB200 ([arXiv 2610.00049](https://arxiv.org/pdf/2610.00049)) | MoE tolerant (Qwen3-30B-A3B PPL 7.648 → 7.655); one dense model 8.73 → 197.7 | Compute-bound work | Not for decode |
| Softmax approximations | FA4 FP8 causal +7.1-12.5 % at 4-32K ([arXiv 2609.33586](https://arxiv.org/pdf/2609.33586)) | +0.09-0.49 % PPL | Prefill-heavy attention | Not for decode |

### 6.5 Skipped work (E3)

**Point.** Skip only experts that would have to cross the link; a global cut in experts is a cliff, and calibrated "adaptive" cuts do not beat a plain static one.

| Shortcut | Gain | Error cost | Depends on |
|---|---|---|---|
| Tail skip of missed low-rank experts (rank 7-10 of 10, only when not resident) | 1.24-1.29x decode with experts in RAM ([Strata](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)); gain bounded by miss time: at most 4.1-7.75 ms a step on the Coder at 128-246K [the maintainer] | KL 0.0126 on a 4-bit pack; 0.003-0.006 on 2-3-bit packs ([Strata](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)) | Miss rate (zero when everything fits), weight in ranks 7-10, top-k |
| Cache-aware routing bias (raise resident experts' router scores, always keep the strongest picks) | Less link traffic | At matched traffic, 4-bit experts with bias had 0.436x the KL of 2-bit experts with original routing; benefits only models with a shared expert ([chiumiento.com](https://chiumiento.com/moe-offloading-cache-prior/), simulated, untimed, summary only) | Shared expert (Flash-Next has one) |
| Expert deferral (late experts added at layer k+2) | Up to 45 % decode by filling the CPU ([KTransformers SOSP'25](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf)) | LiveBench −0.5 % for 6 deferred against −13.3 % for skipping them | A second idle path; untested GPU-only |
| Smart expert reduction (ik_llama `-ser`) | +12 % on an RTX 4080 ([PR #239](https://github.com/ikawrakow/ik_llama.cpp/pull/239)) | PPL ratio about 1.36-1.6 % on a 6-expert model; garbled output on a 2.9 bpw DeepSeek-R1 | Bit width; aggressiveness |
| Static or adaptive top-k cut | k 8 → 1 gave 1.22x at batch 1 on Qwen3-30B in vLLM ([arXiv 2610.28369](https://arxiv.org/pdf/2610.28369)) | k 8 → 6 cost 4 AIME points, 8 → 4 cost 17 ([Ban&Pick](https://arxiv.org/html/2509.06346v2)); no calibrated method beat static k at matched experts ([arXiv 2610.28369](https://arxiv.org/pdf/2610.28369)) | Never globally |
| Expert cap during verification (MoE-Spec) | +10-30 % over EAGLE-3 ([arXiv 2602.16052](https://arxiv.org/html/2602.16052v1)) | Not lossless | Wide draft trees |
| A lower-bit copy of a missed expert (HOBBIT) | Int4 loads up to 4x faster ([HOBBIT](https://arxiv.org/html/2411.01433)) | Within 1 % | A type conversion: forbidden without the maintainer's `rewrites.toml` entry, so evidence only |

### 6.6 Expert caching, prefetch and CPU execution

**Point.** Residency is the lever: a traffic-driven cache with gated admission beats static placement, prefetch is worth little on a slow link, and CPU computation of misses pays only where the CPU's rate beats the link.

- **Dynamic cache.** On an R9700 running the Flash-Next Coder IQ1_M, llama.cpp's `--moe-cache-mib` went 11.0 → 14.5 → 27.6 tok/s at 33 % and 67 % of experts cached (85.0 % and 94.6 % hits), on a host where experts did not fit RAM either ([PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887)). Merge state conflicts between the PR snapshot (open) and secondary write-ups (merged).
- **Hit-rate curve for Flash-Next-class routing.** Simulated per-layer LRU of 512: 69.3 % at 32 slots, 81.5 % at 64, 86.9 % at 96, 90.2 % at 128, 95.6 % at 216, 98.5 % at 384 ([PR #27861](https://github.com/ggml-org/llama.cpp/pull/27861), one user's model). Qwen3-Next-80B missed 12.4 % with 99 of 512 resident, against 80.7 % if access were uniform ([LMSYS Paged Experts](https://www.lmsys.org/blog/2026-12-02-paged-experts)).
- **Admission gating beats eviction formulas on a slow link.** Admitting an expert only after 3 sightings in 16 steps cut uploads about 5x and gave +78 % decode on an RTX 3060 with Flash-Next IQ3_XXS; on PCIe 3.0, two inserts a step was slower than no cache (6.03 against 6.78 tok/s), and a staging slot gave 7.96-8.07 ([PR #27861](https://github.com/ggml-org/llama.cpp/pull/27861)). Eviction should follow staleness or frequency, not plain recency, because each layer's experts are touched once per step in layer order ([SpecMD](https://arxiv.org/html/2602.03921)).
- **Static pinning** helps only with cross-request skew: a frozen popular set lost 28-53 points of hit rate on other text ([LMSYS](https://www.lmsys.org/blog/2026-12-02-paged-experts)). Pin-top changed nothing here at short context, where nearly everything was resident [the maintainer].
- **Prefetch.** Radiance's own 2-slot next-layer prefetch gave 29.0 → 28.0 ms a step on Flash-Next [theirs]. Two forks lost with more (+11.6 % step; −4.1 % decode; 10 % of guesses right) [theirs]. With about 0.35 ms a layer, the link moves about two 2.09 MB experts a layer-time, so extra guesses displace demand misses [inference]. Prefetch and cache are substitutes (AdapMoE: 1.22x with or without cache; [arXiv 2408.10284](https://arxiv.org/html/2408.10284)).
- **CPU computation of misses.** Copying one miss costs B/L = 2.09 MB / 11.9 GB/s ≈ 0.18 ms; the CPU wins when its rate on the pack's types beats the link for the tokens using that expert, so it needs about 12 GB/s of expert bytes for one row and 24 GB/s for two [inference]. Six desktop cores on dual-channel DDR4-2400 streamed about 21-23 GB/s of Q4_K_M weights ([InventiveHQ](https://inventivehq.com/blog/moe-on-cpu-benchmark), summary only). Strata's live split, share copied = L/(L + kR), raised decode 56 → 79 tok/s with 4 workers on one host ([Strata](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)). A per-layer GPU-to-host round trip in a VM might cost 1-2.4 ms a step [inference, unmeasured].

Rules: **P1** dynamic over static when VRAM holds well under all experts; **P2** pin only with cross-request skew; **P3** gate admission and cap turnover on a slow link (81-90 % of promotions undid earlier demotions [theirs]); **P4** pinned memory first on HIP; **C1** build a CPU path only if the CPU rate on the pack's own types, measured in the VM, beats the link at the served draft depth. Depends on: link speed against step time, expert size, routing concentration per conversation, shared experts (they lower locality), CPU cores and DRAM bandwidth. Re-measure from a routing dump replayed offline, a host-read counter, and a CPU micro-bench at 1, 2 and 4 tokens.

### 6.7 KV formats and recurrent state

**Point.** On a hybrid with sparse attention, KV reading is not the bottleneck; KV's cost is the VRAM it takes from experts. So the KV format is a placement dial with a quality price, and the recurrent state is a separate class that must stay at fp32 or bf16 with stochastic rounding.

- **8-bit KV quality:** q8_0/q8_0 KV cost 0.0132 KL (top-1 95.2 %) on one model ([PR #33511](https://github.com/ggml-org/llama.cpp/pull/33511)); 0.024-0.039 on Qwen 3.6 and 0.108-0.377 on Gemma 4 ([localbench](https://localbench.substack.com/p/kv-cache-quantization-benchmark)). Perplexity hid all of it.
- **Keys are the sensitive half.** Keys carry fixed outlier channels: per-token int3 K and V gave PPL 10.87; per-channel K, per-token V 7.05; pre-RoPE keys 6.23 ([KVQuant](https://arxiv.org/html/2401.18079)). On Qwen2.5-7B, 4-bit keys alone took PPL from 9.56 to 220.83 ([KVTuner](https://arxiv.org/html/2502.04420)). q8_0 K with 4-bit V cost less than 4-bit both ([PR #33511](https://github.com/ggml-org/llama.cpp/pull/33511)).
- **KV does not compound; state does.** KV4 cost the same at 256 and 1,024 decode tokens, while 4-bit state grew +1.049 → +1.488 nats ([arXiv 2611.38968](https://arxiv.org/pdf/2611.38968)). INT8 state cost 0.26 nats at 2,048 steps and 0.62 at 32,768 ([arXiv 2610.15139](https://arxiv.org/html/2610.15139v2)). bf16 round-to-nearest state made Qwen3.5-9B outputs 1.27x longer and cut accuracy 85.6 → 70.8 %; Qwen3-Next-80B, the closest relative of Flash-Next, 1.07x longer and −1.3 points (p = 0.10); stochastic rounding restored it at about 2 % end-to-end cost ([arXiv 2611.12127](https://arxiv.org/pdf/2611.12127)).
- **Engines differ on state:** llama.cpp hard-codes F32 for recurrent state and rollback snapshots ([llama-model.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-model.cpp), source); SGLang defaults to fp32 ([SGLang Qwen3-Next](https://docs.sglang.io/docs/basic_usage/qwen3.md)); vLLM's GDN state defaults to the model dtype ([vllm config](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/config.py), source). The reference FLA kernels carry the state in fp32 but round it to bf16 for the inter-chunk matmul, and store the chunk inverse in bf16 ([chunk_delta_h.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_delta_h.py), [chunk_fwd_intra.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk_fwd_intra.py), source). So the maintainer's 0.6 % worst per-step difference in the bf16 64-token chunk solve [the maintainer] matches the reference implementation the model was trained with.
- **Speed is placement** [inference]: one request's full KV at 262K is about 3.5 GiB at i8, read in about 5.8 ms if read whole, but sparse attention reads only selected blocks, and the crossover where KV reading equals weight reading is about 437K tokens. Going from i8 to i4r frees about 1.63 GiB per 256K context, about 830 more resident experts. KV window residency (sink and tail on the card, middle in pinned host memory) cost 3-15 % of decode on two R9700s over PCIe 4.0 and saved 90-97 % of a long sequence's KV VRAM ([RadianceMemory](https://github.com/Code000-211/RadianceMemory)), against +36-57 % step time from experts off the card here [the maintainer].

Rules: **K1** compute the crossover s* = P·w_p / (2·b·L·n_kv·d_h·w_kv) first ([arXiv 2609.30854](https://arxiv.org/pdf/2609.30854)); if it is beyond the served context, choose the KV format for placement and quality, not bandwidth. **K2** on a pack that nearly fits, move KV before experts when attention is sparse. **K3** below 8 bits, cut V before K, and use per-channel, pre-RoPE key scales. **S1** keep the carried recurrent state at fp32, or bf16 with stochastic rounding, validated by output length and cap rate. Depends on: attention type (sparse, dense, linear, MLA), layers that hold KV, key-outlier structure, decay rates near 1, and long-reasoning use.

### 6.8 Drafting

**Point.** Drafting speed is set by per-position acceptance and the cost of each extra verify row; on this card the row costs too much for depth 2-3 to pay, and making the row cheaper is worth more than a smarter depth rule.

- **The staircase rule.** With step time V(k) for k drafts, depth 1 pays when acceptance a > V(1)/V(0) − 1, and depth j pays over j−1 when a^j·V(j−1) > (1 + a + … + a^(j−1))·(V(j) − V(j−1)) ([Lan, arXiv 2610.34440](https://arxiv.org/pdf/2610.34440)).
- **On the maintainer's numbers** [inference]: V(0) = 15.09 and V(1) = 18.81 ms give a break-even of 0.25, so depth 1 always pays; with greedy acceptance 0.905 [the maintainer] the predicted speedup is about 1.53x. Depth 2 costs +5.1 ms [the maintainer], so it pays only if the second position's conditional acceptance exceeds about 0.59 (greedy) to 0.63 (sampled). Recursive MTP heads land at about 0.57-0.78 at position 2 (Qwen3-Next-80B 0.897 / 0.719 / 0.476 at positions 1-3; [Red Hat](https://developers.redhat.com/articles/2026/09/08/optimize-vllm-speculative-decoding-fastmtp-heads)), right at the line, which matches depth 2 losing narrowly here. If the row fell to about 1.6 ms, the threshold would drop to about 0.2 and depth 2-3 should win clearly.
- **The row is mostly not experts.** Dense rows add +2.3 ms per row against +1.9 ms for experts [the maintainer]. Real routing overlap cuts the extra experts: Qwen3-Next-80B touched 25.2 distinct experts a layer over 4 tokens against 38.8 if routing were uniform ([Cohere, arXiv 2610.38981](https://arxiv.org/pdf/2610.38981)).
- **Exactness.** Verify width changes numerics (above). Sampling becomes lossy if a drafter's probability is set to 1 in the accept test (EAGLE implementations; [MoE-Spec](https://arxiv.org/html/2602.16052v1)) or if the decision to verify reads the admitted draft's own probability [theirs].
- **Other drafters:** n-gram lookup costs under 2 % of time and beats learned heads once output copies the prompt (BLEU overlap above about 0.6) ([arXiv 2601.11580](https://arxiv.org/html/2601.11580v2)); here one history-lookup draft gave no gain and four were slower [the maintainer]. Draft trees lost 4.4 % on Flash-Next [theirs].

Rules: **D1** measure V(0..4) and per-position acceptance on code, prose, tool calls, greedy and sampled; **D2** apply the staircase to find the largest depth worth testing; **D3** then sweep a confidence stop; **D4** keep an online fall-back to depth 0 when measured utility falls below 1 (worst-case slowdown 5 % against up to 54 % for a static depth; [arXiv 2506.20675](https://arxiv.org/html/2506.20675v1)); **D5** re-run after any kernel change that cuts row cost. Depends on: expert count and top-k, routing overlap, whether dense rows are compute-bound per row, 16-row matrix tiles, the head type, host issue time, and request count.

### 6.9 The procedure for any shortcut

1. **Estimate the speed** from the ceilings table: the most it can give back is its part's time minus its floor.
2. **Classify the error** (E0-E3) and the class it lands in (engine, KV, state, routing, drafting).
3. **Run E0 first**, gated by bit-identity.
4. **Screen E1-E3 by paired KL** against the build before, with a harmless control, and by the vetoes in section 4.3.
5. **Rank by speed per unit of KL**: ms saved a step (or tok/s gained, served) divided by ΔKL.
6. **Spend the budget greedily** from the best ratio down until T (section 3) is reached, keeping a 20 % reserve.
7. **Check additivity:** measure the chosen set together; the joint must match the sum within its interval.
8. **Verify the error model by injection** (section 2.6) for any shortcut whose cost is predicted rather than measured on the served model.
9. **Accept only by a served A/B**, one change at a time, both forms from one build (the maintainer's `docs/OPTIMISING.md`, rules 4-5).

## 7. IQ3_S worked example: the gap is the link, not the kernels

**Point.** IQ3_S reads the same bytes per token as the Coder, so its slowdown comes from the half of its experts that live in host RAM behind PCIe 3.0, which placement can fix and kernel tricks cannot.

**Question.** Where does IQ3_S's extra time go against the lower packs, what closes the gap so nobody drops a pack for speed, and how much calculation error may be spent against the weight-error difference between packs?

A small, measured routing-error spend may recover more, and stays well inside the quality gap to IQ3_XXS.

### 7.1 Measured speed by pack

All [the maintainer]: v0.1.5, commit `f92870f`, one R9700, PCIe 3.0 x16, a 4-vCPU VM on an i5-7600 with DDR4-2400 dual channel, no resizable BAR, 300 W cap.

| Pack | Weights GiB | Decode tok/s (1 request) | 1 / 2 requests total | Prompt 32K tok/s | 217K-token prompt | KL against llama.cpp, same GGUF |
|---|---|---|---|---|---|---|
| Coder IQ1_M (256 experts) | 27.2 | 118.4 | 114.0 / 156.2 | 3,262 | 131 s | 0.0110 |
| Q2_0 | 34.8 | 120.0 | 102.0 / 145.4 | 2,293 | 160 s | 0.0066 |
| IQ2_XS | 36.2 | 127.3 | 102.6 / 139.6 | 2,068 | 173 s | 0.0109 |
| IQ3_XXS | 43.5 | 98.9 | 72.5 / 89.0 | 1,129 | 251 s | 0.0107 |
| IQ3_S | 50.7 | 76.6 | 52.8 / 60.8 | 798 | 330 s | 0.0128 |

Expert bytes read per token row (MiB): Coder 979, IQ3_S 979, IQ3_XXS 846, IQ2_XS 725, Q2_0 657; byte floors at 639 GB/s: IQ3_S 8.3-9.9 ms a step against the Coder's 8.2-9.8 [the maintainer, `docs/OPTIMISING.md`]. The card has 31.86 GiB.

### 7.2 Where IQ3_S's extra time goes

- **Not the byte floor.** IQ3_S and the Coder have the same types layer for layer and the same expert bytes per row; IQ3_S's 512 experts against the Coder's 256 change only how many exist, not how many are read [the maintainer].
- **Not dequantisation.** The iq3_s int8 gate/up kernel takes 36.8 µs against 34.6 µs for iq3_xxs (about 6 %) [the maintainer], and the Coder has the same iq3_s layers. The dense iq3_s rows without a pair form belong to IQ3_XXS (125 MiB a step) and IQ2_XS (157 MiB), not to IQ3_S (2 MiB).
- **Residency.** [inference] Subtracting the dense bytes read once a step (about 3.8 GiB) leaves about 47 GiB of IQ3_S experts against about 22-24 GiB of VRAM for experts, so about half are resident. Flash-Next-class LRU curves put that at about 95-97 % hits (section 6.6). With 48 layers × 10 routed experts = 480 routed calls a row, 3-5 % misses of about 2.1 MB each cost about 2.6-4.3 ms a row at 0.18 ms a miss. The measured gap is about 4.6 ms a token (13.05 against 8.45 ms a token), so misses plausibly explain most but perhaps not all of it. Radiance does not count host reads (`radiance_fleet_host_read_bytes` reads 0) [the maintainer], so this must be measured before anything is tuned.
- **A useful lever size** [inference]: on this link each percentage point of hit rate is worth about 4.8 misses × 0.18 ms ≈ 0.9 ms per token row.
- **Two requests widen the gap** (60.8 against 156.2 tok/s total, 2.6x, against 1.55x for one request) [the maintainer]. That fits residency: more rows touch a larger union of experts, so more misses [inference].
- **Prompts look link-bound too** [inference, assumes 2,048-token prompt chunks, about 24 GiB of experts on the card, and each off-card expert read once per chunk]: streaming the off-card experts once per chunk at 11.9 GB/s caps prompt speed at about 1,000 tok/s for IQ3_S, 1,460 for IQ3_XXS, 2,660 for IQ2_XS and 3,250 for Q2_0. Measured speeds are 71-79 % of those caps for all four packs (798, 1,129, 2,068, 2,293). The pattern is too regular to be chance, and it points to larger prompt chunks on oversize packs (which the maintainer's later list already suggests) and CPU computation of experts that few tokens in a chunk select (copying a cold expert paid only when 11 or more tokens chose it; [Ostinato, arXiv 2611.11533](https://arxiv.org/abs/2611.11533), first pass).

### 7.3 What closes the gap, in order

| Lever | Error | Expected effect | Evidence | How to test |
|---|---|---|---|---|
| Count host reads; dump routing (layer, token, expert, rank, weight) | None | Makes every other lever measurable | The maintainer's counter reads 0 | Fix the counter or trace the copy engine |
| Replay the dump offline for LRU, decayed LFU, Least-Stale and admission gating at IQ3_S's residency | None | Picks the policy before any build | Admission gating cut uploads 5x, +78 % decode on Flash-Next IQ3_XXS; on PCIe 3.0 two inserts a step lost to none ([PR #27861](https://github.com/ggml-org/llama.cpp/pull/27861)) | Replay, then serve the best two |
| Gated admission, a staging slot, a turnover cap | None | Several points of hit rate, about 0.9 ms a row each [inference] | Section 6.6 | Uploads against evictions a step, and the share of uploads later used |
| Larger prompt chunks on oversize packs; CPU for low-count prompt experts | None (CPU: E1) | Up to about 2x prompt speed if the link cap above is right [inference] | Section 7.2 arithmetic; Ostinato | Prompt speed at 2,048 / 4,096 / 8,192 chunks, VRAM permitting |
| Free VRAM for experts: KV formats or KV off the card at long context | KV: E2; window residency: none | At short context little (KV is small and already lent); at long context about 830 experts per 256K context from i8 → i4r [inference] | [RadianceMemory](https://github.com/Code000-211/RadianceMemory); section 6.7 | Experts off the card and ms a step at 128K and 246K |
| Cache-aware routing bias toward resident experts | E3 (routing changes) | Fewer misses | At matched traffic, a 4-bit pack with biased routing had 0.436x the KL of a 2-bit pack with original routing; works only with a shared expert ([chiumiento.com](https://chiumiento.com/moe-offloading-cache-prior/), simulated) | KL against exact routing, plus a served A/B |
| Tail skip of missed rank 7-10 experts | E3 | Bounded by miss time | 1.24-1.29x for 0.003-0.013 KL ([Strata](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)) | KL on fired and all positions |
| CPU computation of decode misses | E1 | Probably negative here | Needs about 12 GB/s of expert bytes for one row; six desktop DDR4-2400 cores reached about 21-23 GB/s on Q4_K_M ([InventiveHQ](https://inventivehq.com/blog/moe-on-cpu-benchmark)); four vCPUs with IQ unpacking likely less, plus a round trip a layer [inference] | Micro-bench in the VM first |
| Hardware | None | A PCIe 4.0 host halves each miss's cost; resizable BAR about 3 % | Section 5 | The maintainer's call |

**Kernel work alone cannot stop people dropping IQ3_S for speed on this host.** The ceiling, everything resident, is about the Coder's speed (same byte floor); the path there is placement, not arithmetic.

### 7.4 How much error may be spent against the gap between packs

- **The gap.** No KL against BF16 exists for the GSQ-RCO packs. Unsloth's Flash-Next packs suggest about 0.05-0.06 KL between 3-bit packs and 0.06-0.1 between 3-bit and 2-bit ([Unsloth](https://unsloth.ai/docs/models/qwen3.8-flash-next)) [inference]. On DeepSeek-V4.1-Flash, Unsloth's IQ3_S scored half the KL of IQ3_XXS (0.010 against 0.020; [Unsloth](https://unsloth.ai/docs/models/deepseek-v41-flash)), so the gap may be larger in relative terms. **It can be measured on the card** without BF16: KL of IQ3_XXS against IQ3_S on the exact build, same text.
- **The budget.** By section 3, T ≈ 0.006-0.010 for IQ3_S, about a fifth of the gap. A set of shortcuts within T that lifts IQ3_S past IQ3_XXS's exact speed (98.9 tok/s) leaves the user no speed reason to drop. Their choice then rests on context, as the maintainer intends.
- **Check alignment.** Run each error-spending lever on both IQ3_S and IQ3_XXS: if the increment on IQ3_S is much larger than on IQ3_XXS, the errors interact, and the budget must shrink.

**Confidence.** High that the gap is not the byte floor or dequantisation (the maintainer's own figures); medium that misses explain most of it (arithmetic on analogue hit-rate curves); low on the prompt-cap arithmetic's assumptions.

**Still open.** Host reads, the real hit rate at IQ3_S residency, the measured gap G, and the VM's CPU rate on IQ types.

## 8. DeepSeek-V4.1-Flash Coder (ISTA-DASLab): what carries over

**Point.** The method carries over unchanged; most numbers don't. On one consumer card this pack's speed is set by host RAM, the link and the Engram reads, and its pruning is a further weight error that has to be scored on code, not general text.

**Question.** Which rules from the Flash-Next work carry over to ISTA-DASLab's DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder pack, which need measuring again, and what hardware would it need? (No port plan.)

### 8.1 The pack, from its model card

All figures are the card's own, read through a fetch summary of [the model card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF). They are the publisher's claims.

- **Base model:** DeepSeek-V4.1-Flash-1017, 763.2B parameters in all: a 551.9B transformer and 196.6B of Engram lookup tables. 384 routed experts a layer, 6 active per token.
- **Pruning:** 192 of the 384 routed experts in every layer removed. ISTA chose which to keep with RCO, minimising KL between the pruned and unpruned IQ2_XXS builds on calibration data that is only partly described (it includes SVG and three.js generation). One budget per layer, because GGUF stores one expert count for the whole model. The kept-expert list ships with the pack.
- **Bits:** the 280.1B kept parameters average 2.06 bits, in the unpruned IQ2_XXS build's per-tensor types. The card's "about 1 bit" (1.05 bpw) is that size spread over the original 551.9B, so the kernels see a 2-bit-class pack, not a 1-bit one. Dense tensors are "held at higher precision" (the unpruned card lists Q5_K, Q6_K and Q8_0).
- **Files:** transformer 72.12 GB (the unpruned IQ2_XXS transformer is 138.24 GB); Engram tables at IQ4_NL, 4.50 bpw, 110.60 GB, memory-mapped and read one row per token; BF16 vision projector 0.97 GB.
- **Quality:** SWE-bench Verified 77.0 against 81.2 for the FP8/FP4 base (94.8 % kept); LiveCodeBench v6 88.57 against 89.71 (98.7 %). No KL, no perplexity, no BF16 reference. The card says loss outside code, agentic work, long context and vision is "an accepted cost of the method".
- **Not stated:** layer count, attention type, shared experts, MTP, memory needs and speeds. It runs on llama.cpp b11870 or later, and on Strata on one NVIDIA card.

### 8.2 What it shares with the Flash-Next Coder

The two Coder packs are built the same way, which is why the method transfers well:

| Trait | Flash-Next Coder (worked example) | DeepSeek-V4.1-Flash Coder |
|---|---|---|
| Expert pruning | 512 to 256 experts | 384 to 192 experts |
| Active routed experts | 10 (+1 shared) | 6 (shared experts not stated) |
| Transformer on disk | 27.2 GiB | 72.12 GB |
| Fits one 32 GB card | Nearly, at short context | No: well under half |
| Engram n-gram table | 26.8 GiB, on SSD | 110.60 GB at IQ4_NL, on SSD |
| Recurrent layers | 36 Gated DeltaNet of 48 | Not stated |
| Published KL against BF16 | None for the GSQ-RCO pack | None |

### 8.3 Pruning as a further error term

**Pruning belongs to the weight class, but it is domain-dependent, so W has to be measured on the pack's own domain.**

- **Where it sits in the budget:** pruning is fixed by the publisher, like the quantisation, so it adds to the pack's own error W. It is not something the engine spends. Scored on general text, W would be inflated by a loss the card says is accepted, and Limit A (5 % of W, section 3.1) would then allow too much calculation error on code. So score W, and every shortcut, on code and agentic text. The Flash-Next Coder is already scored against the unpruned model in the repo, so this is the same rule.
- **How to measure it without BF16:** KL of the Coder against the unpruned IQ2_XXS build on the same code text gives the pruning part alone. The quantisation part is roughly known from a sibling: Unsloth's UD-IQ2_XXS of DeepSeek-V4.1-Flash-1214 scored 0.064 KL against BF16, code 0.045 ([Unsloth](https://unsloth.ai/docs/models/deepseek-v41-flash)). That is another checkpoint and another recipe, so it is an analogue only [inference].
- **Tasks can't check the budget:** the card's 4.2-point SWE-bench gap is about two standard errors on 500 tasks (one standard error is about 1.9 points at 77 %) [inference]. A budget of 5 % of W predicts a loss of about 0.2 points, far below what any task eval can see. KL on code is the only practical screen, as in section 4.
- **Open, a hypothesis:** with half the experts removed, the router picks among fewer near-equal substitutes. The finding that routing flips are mostly harmless (section 1, router-protection study) came from unpruned models, so a calculation error that flips routing could cost more here. Check it with the route-replay split of section 2.2.

### 8.4 What carries over and what needs measuring again

| Rule | Carries over? | Why, and how to measure it again |
|---|---|---|
| Budget method, error classes, GUM shape, injection protocol, sensitivity loop, quality screen | Yes | Model-independent |
| Budget size | Measure again | W is pruning plus quantisation on code text (8.3). The sibling's IQ2_XXS KL of about 0.06 gives Limit A of about 0.003 [inference], so the engine floor takes a larger share; measure the floor first |
| Exact kernel tricks (section 6.1) | Yes, per type | Experts are IQ2_XXS-family, the same grid-and-sign scheme the repo's `iq2_xxs` kernels decode. Those int8 kernels are correct but not tuned (`docs/OPTIMISING.md`), so tuning them is the main kernel task. At about 2 bits a 32-bit word holds 16 weights, so the per-word instruction count (section 6.1's rule of about 60-75 lane instructions a word) decides whether a kernel is memory-bound. Q8_0 dense needs its own check |
| Placement rules P1-P4, admission gating | Yes, and they matter more | With a 72 GB transformer, under half the experts fit on a 32 GB card. Hit-rate curves never carry over: big-model routing is less concentrated (top 20 % of candidates held 50 % of the mass on DeepSeek-V3 against 65 % on Qwen3, [arXiv 2510.05497](https://arxiv.org/html/2510.05497v5)). Dump routing on code text and fit a curve |
| CPU against copy break-even (section 6.6) | Yes, decisive | Measure the host's expert throughput on the pack's types and the link speed; on a many-core host with multi-channel DDR5, running misses on the CPU is likely the main path [inference] |
| Routing-flip tolerance | Measure again | Top-6 of 192 still flips often (k ≥ 4 in the router-protection study), and pruning may change the harm (8.3). DeepSeek-style sigmoid gates are untested here |
| KV and recurrent-state rules | Measure again | Attention type isn't stated. If it is MLA or DSA-style sparse attention, the key-scale rules change and the indexer's precision matters. With no recurrent layers, the state rules drop |
| Drafting rules | Measure again | MTP isn't stated; the speed model of section 6.8 applies once V(k) and acceptance are measured |
| Engram read path | Measure again, likely larger | See 8.5 |

### 8.5 The Engram read path

**The table is about four times the Flash-Next one, so less of it stays in the page cache, and its reads may set a floor on the step.**

- **Flash-Next today [the maintainer]:** rows not in RAM cost 2.3 ms a step on a reply's first run and 0.6 on its second; each missing row costs two reads (codes and scales). A branch that keeps the scales in RAM is written, not built.
- **DeepSeek Coder:** 110.60 GB at IQ4_NL. On a 128 GB host most of it can't stay cached next to the transformer, so more rows come from the drive each token.
- **An exact speed lever [inference; check against the model code]:** Engram keys come from the input token n-grams, so every row a step needs is known as soon as the token is. All of a step's reads can then be issued together at step start, at full queue depth, instead of one at a time as each layer asks. That changes nothing in the output.
- **To measure:** rows per token and bytes per row (from the GGUF header and a trace), page-cache hit rate against RAM size, the drive's random-read latency at queue depth 1 against 32, and whether the engine issues reads in parallel.

### 8.6 Hardware

**The maintainer's 40 GB VM can't hold the 72 GB transformer, as he says. A useful host needs about 100 GB or more of RAM plus VRAM before any Engram caching, and a fast link or a fast CPU for the experts that don't fit.**

- **All on cards:** 72.12 GB plus KV needs about three 32 GB cards (three R9700s) or two 48 GB cards, with experts split across them, plus RAM for the Engram page cache [inference].
- **One card plus host:** at least 96 GB of RAM (the transformer pinned, plus KV, OS and some Engram cache), ideally 128-192 GB so more of the Engram table stays cached. PCIe 4.0 or 5.0, an NVMe drive with good random reads, and many cores with multi-channel DDR5 for CPU execution of misses [inference]. The card's one-GPU Strata route is this case.
- **Rough speed on one card, to be measured [inference]:** about a third of the experts resident; if hit rates land near 60-70 % (less concentrated routing), each token moves several hundred MB of experts. Over PCIe 3.0 at 12 GB/s that is tens of milliseconds a token, so the link or the CPU sets the speed, not the card's kernels.
- **Unsloth's figure** of about 92 GB of RAM plus VRAM for 2-bit DeepSeek-V4.1-Flash packs fits this Coder's 72 GB transformer better than the unpruned packs, which resolves most of the mismatch the earlier draft noted.

**Confidence.** High that the method transfers and that placement dominates on one card. Low on every number in 8.6, which are arithmetic from file sizes.

**Still open.** Attention type, shared experts and MTP; the split of the 72 GB between dense and expert tensors (readable from the GGUF header); the pruning part of W on code; routing concentration on code text; whether Engram reads can be issued up front in llama.cpp or Strata.

## 9. Map of the solution space for Flash-Next on one R9700

**Point.** Kernels are largely covered and near their floors where measured; placement and verify-row cost are where the open space is; several error-spending ideas are ruled out with reasons.

| Area | Covered (measured here unless marked) | Ruled out, and why | Still open |
|---|---|---|---|
| Expert placement | KV lends unused blocks to experts; pinned host pool; Radiance's 2-slot next-layer prefetch [theirs]; pin-top and profile at short context (no change) | Busy swapping on HIP (lost on AMD in Strata); prefetch beyond the link's free share (two forks lost); global pinning when everything fits | Host-read counter; routing dump and replay; admission gating; staging slots; long-context pin and profile; KV streaming or window residency at 128-246K; CPU misses in the VM |
| Exact kernel work | Int8-dot experts with exact weights; FACT; IQ4DOT; activations in registers (+5.0 %); three rows a wave for short K; scalar row addresses; launch chaining; LDS grids; permute selectors; multiply-spread signs | Merging (lost once chained); non-temporal reads; wave64; dual-issue VOPD; next-row loads; smaller staging | Pair forms for dense q3_K, iq3_s and the output layer (written, not timed); speed of the int8 kernels for iq2_xs, iq2_xxs and iq1_m (right, untuned); iq3_s prompt-kernel spills; gfx1201 stall sweep; offsets via activation sums; LDS bank duplication; int4 matrix ops; dispatch thresholds per verify width; seeded accumulators |
| Reordered arithmetic | Paired dense forms (1.07 units) | FMA contraction (changes bits); `rad-tune` split-K (changed text) | Score FMA contraction by KL rather than by bits |
| Reduced precision | Int8 activations per type; i8 KV | Int8 on `iq4_xs` experts (0.055 KL); fp16 accumulation (overflow); Quake and Schraudolph transcendentals; polynomial activations and softmax approximations for decode (no speed to buy) | Int8 dense rows (1.16 units, switched off); K/V-split and per-channel key formats; sub-8-bit KV as a placement lever |
| Recurrent state | The bf16 chunk solve matches the reference kernels | — | Dtype of the live state and the 20 snapshots; fp32 against served state on long sampled runs |
| Drafting | MTP depth 1 with coupling; adaptive depth 3 ties | Draft trees (−4.4 % [theirs]); one history-lookup draft (no gain); DFlash2 drafter (slower) | Cheaper verify rows, then depth 2-3; the adaptive sweep; per-position acceptance logs; audit of the coupled sampler; fixed verify width for text gates |
| Skipped work | — | Global top-k cuts (cliff); calibrated adaptive k (no better than static) | Miss-only tail skip; cache-aware routing bias; GPU-only deferral |
| Prompts | 2,048 chunk best on the Coder; decode-once-for-three-tiles | 3,072 chunks on the Coder | Larger chunks on oversize packs; the scale-step ceiling of the int8 matrix kernels |
| Host and system | COMPUTE power profile; thermal behaviour | Memory overclock (silent wrong tokens [theirs]) | Kernel arguments in VRAM (resizable BAR); ECC state; Engram scales in RAM (branch exists) |
| Measurement | KL against llama.cpp; harmless-change ledger; op-oracle check | Perplexity as a gate | Stored BF16 reference logits; floor F0; injection harness; cross-pack test; long-generation gate |

## 10. Ranked next steps for the experiment

**Point.** Measure first, then take the exact placement and row-cost wins, then spend error only through the budget.

1. **Instrument the link.** A host-read counter or a copy-engine trace, and a routing dump with ranks and weights. Every placement decision on IQ3_S and at long context waits on this.
2. **Build the measuring harness.** Stored BF16 reference logits (computed once off this machine) or pack-to-pack references; paired KL on model-written tokens; the floor F0 (batch 1 against 2, chunk sizes, boots); trimmed means and sequence bootstrap; the harmless-change control.
3. **Settle the KV conflict and audit the state.** Score bf16-KV Radiance against llama.cpp directly; find the dtype of the GDN state and snapshots; run long sampled reasoning with fp32 state against served. Cheap, and the state is the largest unmeasured quality risk.
4. **Close IQ3_S's residency gap with exact levers.** Offline cache replay, then gated admission and staging slots; larger prompt chunks on oversize packs; KV off the card at long context.
5. **Cut the verify row.** Split the +2.3 ms dense and +1.9 ms expert parts of each extra row; then re-run the depth staircase and the adaptive sweep.
6. **Finish the exact kernel list.** Time the written pair forms; tune the untuned int8 expert kernels; fix iq3_s spills; sweep grid sizes and rows per block at each verify width.
7. **Validate the error model by injection.** Int8 activations, the chunk solve and KV, with bias and zero-mean arms, five doses and the real kernel as control; then the cross-pack test (one shortcut on IQ3_S and IQ3_XXS, or on the Coder and a 4-bit pack) to measure tolerance by pack size and whether engine error lines up with weight error.
8. **Spend the budget.** Miss-only tail skip and cache-aware routing bias on oversize packs; K/V-split formats where KV VRAM buys experts; rank by ms per unit of KL.
9. **Take the system wins.** Engram scales in RAM; resizable BAR and kernel arguments in VRAM; record ECC state and power profile with every result.
10. **Test CPU computation of misses** in the VM with a micro-bench; build it only if it beats the link at the served depth.

Deprioritised: magic-number transcendentals, polynomial activations, fusion, extra prefetch and global pinning.

## Conclusion

The question "how much error may the engine spend" has a sharper answer than "a little, because the pack is already lossy". These packs sit in the zone where KL does predict task loss, extra error is not cheaper there, and the measured price of dropping a pack, about 0.05 KL between 3-bit packs, makes a natural ceiling: spend at most a fifth of it, and only after showing the engine error does not line up with the weight error. For IQ3_S that is roughly 0.006-0.010 KL, comfortably more than the shortcuts that matter need.

The larger change in understanding is about where speed lives. For packs larger than the card, almost none of the gap to the smaller packs is arithmetic: it is bytes over the link, in decode and even more in prompts. That moves the centre of the skill from kernel tricks to measuring and steering residency, and makes the verify row, not the expert union, the key to deeper drafting. The exact bit tricks remain the first thing to apply to every new block type, but the budget's real work will be pricing the few routing and KV levers that trade a little error for keeping experts on the card.

## Corrections made by the second pass

- **arXiv 2607.12266, v1 against v2.** The first pass credited it with "isolate-and-sum overstates 71-376 %", Table 8, an 85-99 % additive share, gpt-oss-120B 90.7 % and a 0.45-nat termination cliff, and read it as direct evidence for the maintainer's framing. Those figures exist only in v1 ("Saturation Makes Quantization Error Additive"); v2 ("SaturQ") dropped them. Both versions say saturation comes from activation quantisation and weight-only error is close to additive (W4A16 median relative error 0.07-0.21 against W16A4 0.35-2.83), so the paper does not support the framing for weight-only packs. Its main regime is W4A4 NVFP4 ([v1](https://arxiv.org/html/2607.12266v1), [v2](https://arxiv.org/html/2607.12266v2)).
- **Table 8's Qwen3-30B-A3B row** reads .060 then **.027**, not .022 (.022 is at four layers already quantised).
- **The termination cliff** is from v1 only, one 30B grid, AIME; treat it as a warning that end-of-sequence failure exists, not as a threshold.
- **Within-class sub-additivity** quoted in the error-combination and metrology notes inherits the same correction: it applies to activation-quantised configurations.
- **"Extra error costs less on a compressed pack"** was replaced by the KVQuant computation: the same KV error cost about 1.3x more on 3-bit weights.
- **arXiv 2609.33923** (Spectrally Flat) was read only as an alphaXiv summary; its probe is calibrated against the exact isolated error, not against end-to-end damage, and its "dose-response" is model size against PPL, not a noise sweep.
- **JCGM 101 clause 8** could not be reached; the validation criterion quoted is unverified.
- **StaVER (arXiv 2612.31670)** is a training-time router and was dropped as a source for the budget.
- **llama.cpp PR #29887's merge state** conflicts between its page snapshot (open) and secondary write-ups (merged).
- **The 94 % additivity of the maintainer's ledger** is this research's arithmetic, assuming the ledger is linear in KL.

## Gaps still open after the second pass

- No study adds the same engine error to one model at several weight bit widths, with KL or task scores (the tolerance-by-pack-size test).
- No measurement of correlation between kernel or engine error and weight-quantisation error.
- No published KL floor (BF16 against itself, batch 1 against N, or chunked against recurrent) on any Gated DeltaNet, Mamba or hyper-connection model; the 0.006-0.023 figure from another fork stays unconfirmed.
- No KL against BF16 for the GSQ-RCO Flash-Next packs, and no public BF16 reference logits.
- No KL-against-context curve for 8-bit KV at 64-256K on any model; no test of KV or indexer-key quantisation on sparse top-k attention.
- No test of 8-bit KV on top of 1-2-bit weights.
- Radiance's recurrent-state and snapshot dtypes, and what its i8, i6r and i4r formats are inside (scale granularity, pre- or post-RoPE keys).
- No offline predictor validated against multi-turn agent success; no agentic study on a 1.5-2 bpw hybrid MoE.
- No published Flash-Next routing overlap at adjacent tokens, hit-rate curve at long context on one card, or prefetch precision for top-10 of 256 or 512.
- No CPU expert throughput for IQ types in a VM, and no HIP round-trip time per layer in a VM.
- No injection study validating a per-kernel arithmetic error model against the real kernel.
- The RDNA4 ISA guide was refused by the network: exact issue rates for `v_dot4`, `v_dot8`, transcendentals and WMMA latencies, and whether gfx12 overlaps transcendentals with other vector work, are unverified.
- No KL figure for any fast exp or rsqrt, fp16 against fp32 accumulation in a quantised GEMV, or bf16 against fp32 intermediates, on AMD.
- GUM Annex G, JCGM 101 clauses 8-9 and JCGM 102 unread.
- The full texts of arXiv 2609.33923, 2609.01660 and 2607.05775 unread.
- The maintainer's private `number-tricks.md` and his 2.13.0 branch notes were not readable from this session.

## Sources

Pages the research notes record as read. Unless marked otherwise, each was read through a fetch tool that returns a model-written extract (often capped at 100-120K characters). "Summary only" = abstract, overview or snippet. "Source" = code read line by line. Items without a link were recorded without one.

### Quality, tolerance and quality measures

- Displacement Is Not Direction — [arXiv 2606.19558](https://arxiv.org/html/2606.19558) (full html)
- Saturation Makes Quantization Error Additive (v1) — [arXiv html v1](https://arxiv.org/html/2607.12266v1); SaturQ (v2) — [arXiv html v2](https://arxiv.org/html/2607.12266v2), [abs](https://arxiv.org/abs/2607.12266)
- Price of Precision — arXiv 2610.15629 (full-PDF summary)
- Accuracy is Not All You Need — [arXiv 2407.09141](https://arxiv.org/html/2407.09141)
- Polish agentic tool use — [arXiv 2609.32042](https://arxiv.org/pdf/2609.32042)
- Two failure modes of quantisation — arXiv 2604.19884
- WKVQuant — [arXiv 2402.12065](https://arxiv.org/html/2402.12065v2)
- Which Decisions Low-Bit Quantization Breaks — [arXiv 2608.06564](https://arxiv.org/html/2608.06564v2) (appendix cut)
- llama.cpp KV-cache discussion — [#23470](https://github.com/ggml-org/llama.cpp/discussions/23470)
- Low-Bit Quantization Favors Undertrained LLMs — [arXiv 2411.17691](https://arxiv.org/html/2411.17691v1)
- MoQE — [arXiv 2310.02410](https://arxiv.org/html/2310.02410v1)
- NariQ — [arXiv 2611.26157](https://arxiv.org/html/2611.26157v1)
- llama.cpp perplexity README — [raw](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md), [mirror](https://huggingface.co/OpenTransformer/llama.cpp-prismml/blob/main/tools/perplexity/README.md)
- bartowski, Llama 4 Scout — [blog](https://huggingface.co/blog/bartowski/llama4-scout-off)
- llama.cpp PR #5076 (KLD) — [PR](https://github.com/ggerganov/llama.cpp/pull/5076) (summary)
- Fireworks, KL and quantisation quality — [page](https://fireworks.ai/research/llm-quantization-quality-kl-divergence.md)
- smcleod, measuring quantisation quality with KL — [post](https://smcleod.net/2026/04/measuring-model-quantisation-quality-with-kl-divergence/)
- Give Me BF16 or Give Me Death (Neural Magic) — [arXiv 2411.02355](https://arxiv.org/html/2411.02355), [v3](https://arxiv.org/html/2411.02355v3)
- Quantized reasoning models think longer — [arXiv 2606.00206](https://arxiv.org/pdf/2606.00206) (PDF summary)
- Nagel et al., quantisation white paper — [arXiv 2106.08295](https://arxiv.org/html/2106.08295v1)
- Dither — [Wikipedia](https://en.wikipedia.org/wiki/Dither)
- Flat Score, Amplified Failures — [arXiv 2607.27275](https://arxiv.org/html/2607.27275v1) (appendices unread)
- Quantization Error Is Spectrally Flat — [alphaXiv abs](https://alphaxiv.org/abs/2609.33923v2), [overview](https://www.alphaxiv.org/overview/2609.33923) (summary only)
- StaVER — [arXiv 2612.31670](https://arxiv.org/abs/2612.31670) (summary only)
- Unsloth, Qwen3.8 Flash-Next — [page](https://unsloth.ai/docs/models/qwen3.8-flash-next); DeepSeek-V4.1-Flash — [page](https://unsloth.ai/docs/models/deepseek-v41-flash)
- ISTA-DASLab DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF — [model card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF) (fetch summary)
- ISTA-DASLab DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF — [model card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) (fetch summary)
- Qwen3.8-27B EXL3 K6 parity — [friendli.ai card](https://friendli.ai/models/malaiwah/Qwen3.8-27B-EXL3-K6-parity)
- Not read (found only): llm-quantization-quality-eval — [repo](https://github.com/ErikWestring/llm-quantization-quality-eval); How Fast Do Agents Rot — [arXiv 2609.01660](https://arxiv.org/pdf/2609.01660); Beyond the Leaderboard — [arXiv 2607.05775](https://arxiv.org/pdf/2607.05775v1)

### How errors combine; engine numerics; routing

- Thinking Machines, Defeating Nondeterminism — [blog](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)
- HEAL — [arXiv 2606.21023](https://arxiv.org/pdf/2606.21023)
- Yuan et al., precision and reproducibility — [arXiv 2506.09501](https://arxiv.org/html/2506.09501v2)
- Stabilizing MoE RL by Aligning Routers — [arXiv 2510.11370](https://arxiv.org/html/2510.11370v2)
- SGLang deterministic inference — [LMSYS blog](https://lmsys.org/blog/2025-09-22-sglang-deterministic/)
- Detent — [arXiv 2611.10611](https://arxiv.org/pdf/2611.10611)
- vLLM batch invariance — [docs](https://docs.vllm.ai/en/latest/features/batch_invariance/)
- PASA — [arXiv 2503.01873](https://arxiv.org/pdf/2503.01873)
- KVQuant — [arXiv 2401.18079](https://arxiv.org/html/2401.18079), [v6](https://arxiv.org/html/2401.18079v6), [NeurIPS 2024 PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/028fcbcf85435d39a40c4d61b42c99a4-Paper-Conference.pdf)
- QuaRot — [arXiv 2404.00456](https://arxiv.org/html/2404.00456v2) (appendix not reached); SpinQuant — [ar5iv](https://ar5iv.labs.arxiv.org/html/2405.16406) (rows mixed in extraction)
- Certain Head, Uncertain Tail — [arXiv 2602.02443](https://arxiv.org/html/2602.02443)
- VSRAQ — [arXiv 2606.05688](https://arxiv.org/pdf/2606.05688); CertMoE — [arXiv 2610.29395](https://arxiv.org/pdf/2610.29395)
- Lu and Ni, second-order KL and routing flips — [arXiv 2611.12634](https://arxiv.org/abs/2611.12634) (html, first pass)
- Router protection across nine MoE families — arXiv 2612.13752 (full-PDF summary, first pass); Launch-bound and substitutable — arXiv 2608.26612 (first pass); RouteLens — alphaXiv (first pass)
- IMPQ — [arXiv 2509.15455](https://arxiv.org/html/2509.15455v1)
- prime-rl PR #3214 — [PR](https://github.com/PrimeIntellect-ai/prime-rl/pull/3214); RL-Kernel RFC #428 — [issue](https://github.com/RL-Align/RL-Kernel/issues/428); vLLM #35288 — [issue](https://github.com/vllm-project/vllm/issues/35288); llama.cpp #19345 — [issue](https://github.com/ggml-org/llama.cpp/issues/19345)
- Titles only: [z-lab/dflash #172](https://github.com/z-lab/dflash/issues/172), [OpenRLHF #1421](https://github.com/OpenRLHF/OpenRLHF/issues/1421), [TRL #8499](https://github.com/huggingface/trl/issues/8499), [Megatron-Bridge #1690](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/1690)
- ROCm Primus GDN/FLA parity guide — [docs](https://rocm.docs.amd.com/projects/primus/en/latest/04-technical-guides/hybrid-models/gdn-fla-parity.html); FLA issue #196 — [issue](https://github.com/fla-org/flash-linear-attention/issues/196)

### Measurement science and error injection

- GUM, JCGM 100:2008 — [Oxford-hosted copy](https://users.physics.ox.ac.uk/~palmerc/Datafiles/BIPM.pdf) (to clause 7), [BIPM DOI page](https://www.bipm.org/en/doi/10.59161/jcgm100-2008e)
- JCGM 101:2008 (Supplement 1) — [OIML copy](https://www.oiml.org/en/files/pdf_g/g001-101-e08.pdf) (to 7.9.2), [BIPM PDF](https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf) (to 8.1.1)
- Stoudt, Pintar and Possolo, Coverage Intervals — [J. Res. NIST](https://nvlpubs.nist.gov/nistpubs/jres/126/jres.126.004.pdf)
- Connolly, Higham and Mary, stochastic rounding — [preprint](https://www-pequan.lip6.fr/~tmary/doc/StochRound.pdf), [eprint](https://eprints.maths.manchester.ac.uk/2763)
- Croci et al., Stochastic rounding — [R. Soc. Open Sci.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8905452/)
- Bias- and variance-aware rounding analysis — [arXiv 2404.12556](https://arxiv.org/pdf/2404.12556)
- KBBQ — [arXiv 2609.08135](https://arxiv.org/pdf/2609.08135)
- Quantization degradation, a signal-noise perspective — [arXiv 2608.08188](https://arxiv.org/pdf/2608.08188)
- Zhou et al., adaptive quantisation — [ar5iv 1712.01048](https://ar5iv.arxiv.org/html/1712.01048)
- Iooss and Prieur, Shapley effects — [ar5iv 1707.01334](https://ar5iv.labs.arxiv.org/html/1707.01334)
- Campolongo, Cariboni and Saltelli, Morris screening — [PDF](https://www.asc.ohio-state.edu/statistics/comp_exp/jour.club/CamCarSal_EngModellingSoftware-2007.pdf)
- Sohier et al., confidence intervals for stochastic arithmetic — [ar5iv 1807.09655](https://ar5iv.labs.arxiv.org/html/1807.09655)
- Verificarlo — [arXiv 1509.01347](https://arxiv.org/pdf/1509.01347)
- Cornea-Madeira and Davidson, parametric bootstrap for heavy tails — [PDF](https://russell-davidson.research.mcgill.ca/articles/stable.pdf)
- Jacobian-guided noise injection — [arXiv 2608.20988](https://arxiv.org/html/2608.20988v1)
- Higham and Mary 2019 (probabilistic rounding error); Beyond atol/rtol — arXiv 2610.38983; Widrow's statistical theory of quantisation; ReaLM — arXiv 2503.24053 (abstract only) (first pass)
- Searched without text: [BSI copy of JCGM 101](https://www.bsigroup.com/contentassets/fb7f1499fa6f43c6b9084be8c2378bc9/iso_iec_guide_98-3_2008_suppl_1_2008e---propagation-of-distributions-using-a-monte-carlo-method.pdf), [Scribd](https://www.scribd.com/document/492491650/JCGM-101-2008-E), [metRology GUM.validate](https://search.r-project.org/CRAN/refmans/metRology/html/GUM.validate.html)

### KV cache and recurrent state

- llama.cpp PR #33511 (NVFP4 KV) — [PR](https://github.com/ggml-org/llama.cpp/pull/33511)
- localbench KV benchmark — [post](https://localbench.substack.com/p/kv-cache-quantization-benchmark)
- ExLlamaV2 cache evaluation — [qcache_eval.md](https://github.com/turboderp-org/exllamav2/blob/master/doc/qcache_eval.md)
- KVTuner — [arXiv 2502.04420](https://arxiv.org/html/2502.04420) (partial)
- NVIDIA, NVFP4 KV cache — [blog](https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/)
- vLLM quantised KV cache — [docs](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html)
- The KV Cache Is the New Memory Wall (survey) — [arXiv 2609.30854](https://arxiv.org/pdf/2609.30854)
- Joint KV-cache and recurrent-state quantisation — [arXiv 2611.38968](https://arxiv.org/pdf/2611.38968)
- Long-context quantisation — [arXiv 2505.20276](https://arxiv.org/html/2505.20276v3) (partial)
- When Dynamic Scaling Fails — [arXiv 2610.15139](https://arxiv.org/html/2610.15139v2) (partial)
- STEPQuant — [arXiv 2609.38169](https://arxiv.org/html/2609.38169) (partial)
- LinQuant — [arXiv 2610.39418](https://arxiv.org/pdf/2610.39418)
- ReplaySSM — [arXiv 2610.13778](https://arxiv.org/pdf/2610.13778) (cut at 100K)
- Lost in Rounding — [arXiv 2611.12127](https://arxiv.org/pdf/2611.12127) (summary)
- llama.cpp source — [llama-model.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-model.cpp), [llama-memory-recurrent.cpp](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-memory-recurrent.cpp) (source)
- vLLM source — [config/cache.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/cache.py), [models/config.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/config.py), [mamba_utils.py](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/layers/mamba/mamba_utils.py) (source)
- flash-linear-attention source — [chunk.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk.py), [chunk_fwd_intra.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk_fwd_intra.py), [solve_tril.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/utils/solve_tril.py), [chunk_fwd.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/chunk_fwd.py), [chunk_delta_h.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/common/chunk_delta_h.py), [fused_recurrent.py](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/gated_delta_rule/fused_recurrent.py) (source)
- SGLang Qwen3-Next usage — [docs](https://docs.sglang.io/docs/basic_usage/qwen3.md) (summary)
- Native top-k sparse attention — [arXiv 2512.03494](https://arxiv.org/html/2512.03494) (summary); NVIDIA sparse attention co-design — [blog](https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/) (summary); DeepSeek-V3.2 — [arXiv 2512.02556](https://arxiv.org/pdf/2512.02556)
- Not readable: INT8-vs-FP8 indexer study — [repo](https://github.com/hamzak-27/deepseek-v32-gtx1650)

### Expert placement, caching, prefetch, CPU execution, expert skipping

- llama.cpp PR #29887 (`--moe-cache-mib`) — [PR](https://github.com/ggml-org/llama.cpp/pull/29887) (snapshot of 6 Oct 2026); write-ups — [developersdigest](https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026), [runaihome](https://runaihome.com/blog/llama-cpp-v0-7-0-moe-cache-gpu-guide-2026/)
- llama.cpp PR #27861 (GPU-resident LRU) — [PR](https://github.com/ggml-org/llama.cpp/pull/27861) (cut at 100K)
- SGLang Paged Experts — [LMSYS blog](https://www.lmsys.org/blog/2026-12-02-paged-experts) (summary)
- Strata — [DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md), [HOW_IT_WORKS.md](https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md), [COMMUNITY_BENCHMARKS.md](https://github.com/Niko1221/Strata/blob/main/docs/COMMUNITY_BENCHMARKS.md) (full)
- RadianceMemory — [README](https://github.com/Code000-211/RadianceMemory) (full); RadianceTP4-Lab — [ds41-place-sched-wave.md](https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/docs/branches/ds41-place-sched-wave.md) (full, raw file)
- KTransformers SOSP'25 — [PDF](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf) (summary); AVX2 tutorial — [doc](https://raw.githubusercontent.com/kvcache-ai/ktransformers/main/doc/en/kt-kernel/AVX2-Tutorial.md); [Phoronix](https://www.phoronix.com/news/KTransformers-0.5.3)
- SpecMD — [arXiv 2602.03921](https://arxiv.org/html/2602.03921); HybriMoE — [arXiv 2504.05897](https://arxiv.org/html/2504.05897); HOBBIT — [arXiv 2411.01433](https://arxiv.org/html/2411.01433); Fiddler — [arXiv 2402.07033](https://arxiv.org/html/2402.07033); Cacheable by Design? — [arXiv 2608.18261](https://arxiv.org/pdf/2608.18261); Eliseev and Mazur — [arXiv 2312.17238](https://arxiv.org/html/2312.17238); MoE-Infinity — [arXiv 2401.14361](https://arxiv.org/html/2401.14361); Not All Models Suit Expert Offloading — [arXiv 2505.16056](https://arxiv.org/html/2505.16056v3); MoE-Lightning — [arXiv 2411.11217](https://arxiv.org/html/2411.11217) (all summary)
- Ostinato — [arXiv 2611.11533](https://arxiv.org/abs/2611.11533); ProMoE — [arXiv 2410.22134](https://arxiv.org/abs/2410.22134); DALI — arXiv 2602.03495; CPU experts at DDR5 bandwidth — [arXiv 2606.10493](https://arxiv.org/html/2606.10493) (first pass)
- Pre-gated MoE — [arXiv 2308.12066](https://arxiv.org/html/2308.12066v3) (cut); AdapMoE — [arXiv 2408.10284](https://arxiv.org/html/2408.10284); ExpertFlow — [arXiv 2410.17954](https://arxiv.org/html/2410.17954v2), [arXiv 2510.26730](https://arxiv.org/html/2510.26730v1) (summary)
- Patterns behind Chaos — [arXiv 2510.05497](https://arxiv.org/html/2510.05497v5) (cut); expert-selection trace dataset — [HF](https://huggingface.co/datasets/core12345/MoE_expert_selection_trace) (summary)
- Cache prior for offloading — [chiumiento.com](https://chiumiento.com/moe-offloading-cache-prior/) (summary)
- Doctor-Shotgun offload guide — [HF blog](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide); llama.cpp issue #19480 — [issue](https://github.com/ggml-org/llama.cpp/issues/19480); ik_llama discussion #164 — [discussion](https://github.com/ikawrakow/ik_llama.cpp/discussions/164) (summary)
- CPU MoE benchmark — [InventiveHQ](https://inventivehq.com/blog/moe-on-cpu-benchmark) (summary)
- Ban&Pick — [arXiv 2509.06346](https://arxiv.org/html/2509.06346v2); Don't Skip the Baseline — [arXiv 2610.28369](https://arxiv.org/pdf/2610.28369); expert reduction on DeepSeek-V3 — [arXiv 2505.03531](https://arxiv.org/html/2505.03531v1); Elbow routing — [arXiv 2608.04401](https://arxiv.org/pdf/2608.04401) (summary)
- ik_llama.cpp — [PR #239 (SER)](https://github.com/ikawrakow/ik_llama.cpp/pull/239), [PR #229 (fused MoE)](https://github.com/ikawrakow/ik_llama.cpp/pull/229), [discussion #562](https://github.com/ikawrakow/ik_llama.cpp/discussions/562), [fork README](https://github.com/RodriMora/ik_llama.cpp)

### Kernels, RDNA4 and engines

- nxrt #1758 — [issue](https://github.com/justinchuby/nxrt/issues/1758); ik_llama #8 — [discussion](https://github.com/ikawrakow/ik_llama.cpp/discussions/8)
- FLUTE — [arXiv 2407.10960](https://arxiv.org/html/2407.10960)
- GPUOpen WMMA guide part 2 — [page](https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-2/)
- llama.cpp PRs and threads — [PR #17156](https://github.com/ggml-org/llama.cpp/pull/17156) and [runaihome summary](https://runaihome.com/blog/llama-cpp-amd-rocm-q2k-speedup-2026/), [PR #25940](https://github.com/ggml-org/llama.cpp/pull/25940), [PR #31345](https://github.com/ggml-org/llama.cpp/pull/31345), [PR #35190](https://github.com/ggml-org/llama.cpp/pull/35190), [issue #29820](https://github.com/ggml-org/llama.cpp/issues/29820), [discussion #17621](https://github.com/ggml-org/llama.cpp/discussions/17621), [discussion #21043](https://github.com/ggml-org/llama.cpp/discussions/21043)
- llama-cpp-rdna-boosts — [README](https://github.com/martino2k6/llama-cpp-rdna-boosts), [PR #78](https://github.com/stew675/llama-cpp-rdna-boosts/pull/78), [PR #140](https://github.com/stew675/llama-cpp-rdna-boosts/pull/140)
- Decode against the memory floor on NVIDIA — [arXiv 2605.30571](https://arxiv.org/pdf/2605.30571v1) (full)
- vLLM Radeon attention — [blog](https://vllm.ai/blog/2026-12-14-radeon-attention) (full); vLLM speculative decoding on AMD — [blog](https://vllm.ai/blog/2026-08-23-speculative-decoding-amd-gpus)
- Polynomial activations — [arXiv 2610.00049](https://arxiv.org/pdf/2610.00049); softmax approximations — [arXiv 2609.33586](https://arxiv.org/pdf/2609.33586); Certunda — [arXiv 2612.12468](https://arxiv.org/pdf/2612.12468)
- AMD R9700 product page — [AMD](https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html)
- Chips and Cheese — [RDNA4 at Hot Chips 2025](https://old.chipsandcheese.com/?p=37225), [RDNA4 out-of-order memory](https://old.chipsandcheese.com/?p=35542), [RDNA3 microbenchmarks](https://old.chipsandcheese.com/2023/01/07/microbenchmarking-amds-rdna-3-graphics-architecture/)
- Power and clocks — [arXiv 2605.11999](https://arxiv.org/html/2605.11999), [arXiv 2501.08219](https://arxiv.org/html/2501.08219) (full)
- ROCm handbook — [RDNA4 dense WMMA builtins](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html), [integer dot builtins](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/cross-arch/arithmetic-ref/dot-integer-builtins.html); rocprofiler-compute — [speed of light](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/conceptual/rdna/system-speed-of-light.html), [memory chart](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/develop/conceptual/rdna/memory-chart.html); HIP math API — [docs](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/math_api.html)
- zolotukhin.ai — [AMD GPU reference](https://zolotukhin.ai/zinc/docs/amd-gpu-reference/), [int8 WMMA post](https://zolotukhin.ai/blog/2026-07-12-int8-wmma-doubles-rdna4-matrix-rate-q4-k-block-scales-take-half-back/), [LM head post](https://zolotukhin.ai/blog/2026-05-16-what-qwen3-151k-lmhead-costs-on-rdna4-decode/) (third-party tables, partly unverified)
- hipfire — [RDNA and WMMA](https://hipfire.dev/learn/rdna-wmma/); rdna4-wmma-guide — [repo](https://github.com/JohnTDI-cpu/rdna4-wmma-guide); vLLM forum, FP8 WMMA on RDNA4 — [thread](https://discuss.vllm.ai/t/native-fp8-wmma-support-for-amd-rdna4-rx-9070-xt-r9700-in-vllm/1900.md)
- LLVM — [GFX12 memory model, PR 98599](https://lists.llvm.org/pipermail/llvm-commits/Week-of-Mon-20240902/1444739.html) (partial)
- ExLlamaV3 — [README](https://raw.githubusercontent.com/turboderp-org/exllamav3/master/README.md), [exl3.md v1.4.4](https://raw.githubusercontent.com/turboderp-org/exllamav3/v1.4.4/doc/exl3.md); QTIP — [arXiv 2406.11235](https://arxiv.org/html/2406.11235v4) (partial); EXL3 against GGUF — [craftrigs](https://craftrigs.pages.dev/comparisons/exl3-vs-gguf-may-2026/)
- R9700 tuning and comparisons — [llama.cpp-r9700-tuning](https://github.com/TheRealBluesun/llama.cpp-r9700-tuning), [deepindeepsea part 4](https://deepindeepsea.github.io/r9700-vllm-blogs/part4-r9700-hip-vs-vulkan.html), [gpuwerk](https://gpuwerk.com/blog/radeon-ai-pro-r9700-vs-rtx-5090/), [Level1Techs](https://forum.level1techs.com/t/vllm-0-23-x-rocm-7-14-upgrade-on-4x-radeon-ai-pro-r9700-50-regression-on-one-model-unaffected-on-another-but-a-free-9-via-kernel-tuning/253460)
- Greedy decoding across precisions — [arXiv 2609.26621](https://arxiv.org/pdf/2609.26621) (partial); FP16 against FP32 in KV-cached decode — [arXiv 2604.15409](https://arxiv.org/html/2604.15409) (low reliability)
- Summary only: Marlin — [arXiv 2408.11743](https://arxiv.org/abs/2408.11743); SageAttention2 — [arXiv 2411.10958](https://arxiv.org/abs/2411.10958); T-MAC — [arXiv 2407.00088](https://arxiv.org/html/2407.00088v2) (to 100K of 120K)
- Not readable here: RDNA4 ISA guide — [AMD PDF](https://amd.com/content/dam/amd/en/documents/radeon-tech-docs/instruction-set-architectures/rdna4-instruction-set-architecture.pdf) (refused by the network)

### Number tricks

- Moroz et al., fast inverse square root — [arXiv 1802.06302](https://ar5iv.labs.arxiv.org/html/1802.06302)
- NVIDIA forum, replacing MUFU.RCP and MUFU.RSQ — [thread](https://forums.developer.nvidia.com/t/weekend-project-exploring-the-feasibility-of-replacing-mufu-rcp-and-mufu-rsq/346566)
- Boeing, timing square root on a GPU — [blog](https://adrianboeing.blogspot.com/2009/10/timing-square-root-on-gpu.html)
- Schraudolph 1999, fast exponential — [PDF](https://www.mat.uson.mx/~havillam/ca/Common/Approximation-Exponential.pdf); float32 form — [jrade gist](https://gist.github.com/jrade/293a73f89dfef51da6522428c857802d)
- FlashAttention-4 — [blog](https://tridao.me/blog/2026/flash4/), [arXiv 2603.05451](https://arxiv.org/html/2603.05451v1) (partial)
- LLVM — [PR 130692 thread](https://lists.llvm.org/pipermail/llvm-commits/Week-of-Mon-20250310/1584154.html), [SISchedule.td](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/SISchedule.td) (source), [commit 569ef8d](https://lists.llvm.org/pipermail/llvm-commits/Week-of-Mon-20231211/1262076.html) (summary)
- llama.cpp CUDA/HIP source — [softmax.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/softmax.cu), [unary.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/unary.cu), [norm.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/norm.cu), [topk-moe.cu](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/topk-moe.cu), [ggml-common.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h), [quantize-unpack.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/quantize-unpack.cuh), [vecdotq.cuh](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/vecdotq.cuh), [vendors/hip.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/vendors/hip.h) (source, `master` at `1d113fe`)
- Who Says Elephants Can't Run (FasterTransformer MoE) — [arXiv 2211.10017](https://ar5iv.labs.arxiv.org/html/2211.10017)
- GPTQ-Marlin dequant.h — [file](https://huggingface.co/RedHatAI/quantization/blob/refs%2Fpr%2F3/gptq_marlin/dequant.h)
- Fast limited-range int/float conversion — [purplesyringa](https://purplesyringa.moe/blog/fast-limited-range-conversion-between-ints-and-floats/)
- FlashNorm — [arXiv 2407.09577](https://arxiv.org/html/2407.09577v4)
- TensorRT-Edge-LLM top-k softmax kernels — [docs](https://nvidia.github.io/TensorRT-Edge-LLM/cpp_api/kernels/moeTopkSoftmaxKernels.html)

### Drafting

- Speculative Decoding: Performance or Illusion? — [arXiv 2601.11580](https://arxiv.org/html/2601.11580v2) (full)
- MoESD — [arXiv 2505.19645](https://arxiv.org/html/2505.19645v4) (full)
- Expert Bytes, Kernel Bandwidth and the Best Draft Length — [arXiv 2610.34440](https://arxiv.org/pdf/2610.34440)
- Utility-driven speculative decoding for MoE — [arXiv 2506.20675](https://arxiv.org/html/2506.20675v1)
- Why SD works better than predicted on sparse MoE — [arXiv 2610.38981](https://arxiv.org/pdf/2610.38981)
- MoE-Spec — [arXiv 2602.16052](https://arxiv.org/html/2602.16052v1)
- DeepSeek-V3 technical report, MTP sections — [arXiv 2412.19437](https://arxiv.org/pdf/2412.19437)
- LMSYS, MTP in SGLang — [blog](https://www.lmsys.org/blog/2025-07-17-mtp)
- Red Hat, FastMTP heads in vLLM — [article](https://developers.redhat.com/articles/2026/09/08/optimize-vllm-speculative-decoding-fastmtp-heads)
- Qwen3.8 MTP community results — [sudoingX/qwen38-mtp](https://github.com/sudoingX/qwen38-mtp)
- dev.to — [Qwen 3.6 MTP on 16 GB](https://dev.to/rosgluk/qwen-36-27b-and-35b-mtp-vs-standard-on-16gb-gpu-42jd), [why MTP doesn't speed up llama.cpp](https://dev.to/alanwest/why-mtp-doesnt-speed-up-your-llamacpp-inference-and-how-to-actually-fix-it-2m2m)
- SpecDec++ — [arXiv 2405.19715](https://arxiv.org/html/2405.19715v3) (threshold values not seen)
- Vega-Fafnir — [arXiv 2611.27554](https://arxiv.org/pdf/2611.27554) (full)

### Method and the maintainer's own records

- Inference-optimisation skill (method) — [repo](https://github.com/sybil-solutions/inference-optimisation-skill)
- The maintainer's repository docs (read only, his figures): `docs/RESULTS.md`, `docs/OPTIMISING.md`, `docs/STATUS.md`, `docs/NEW-KERNELS.md`, `docs/KL.md`, `docs/SERVE.md`, `docs/attempts/` (including the 13, 16, 17, 19 and 22 December rounds), and the relayed PC-session state of 24 December.
