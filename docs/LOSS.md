# Accepting a loss in the calculation

Why a kernel here may round, and how much it may cost. The weights are served as published; the calculation is ours. A faster form
of a kernel may change the last bits of its results, but **it may never move a pack measurably toward the next smaller quant of the
same model.** Ours must not turn an IQ3_S into an IQ3_XXS. This page sets out the rule, the test and the reasons, with sources.

## The rule

Two accounts, kept apart. The pack's error is data: it is the maker's, and we serve it unchanged (AGENTS.md, Where things stay). The
kernels' error is calculation: it is ours to spend, and only where it buys speed ([OPTIMISING.md](OPTIMISING.md), rule 1).

All figures are KL against the same BF16 recording of the original model, on the same positions:

| Symbol | What it is | How it is measured |
|---|---|---|
| W | the pack's own loss | the pack with exact kernels |
| G | the gap to the next quant down | the next smaller quant of the same model, exact kernels, minus W |
| d | what our kernels add | the served build minus the pack with exact kernels, position by position |
| m | the margin | a share of G, written down before the test |

**A build passes** when the upper end of the one-sided 95 % interval of d is below m, and its changes also pass the noise test below.

**The share is set once the scores are in.** It needs the next quant down scored on the recording, and the long-reply checks. Until then,
a build is reported by the smallest margin it would pass, as a share of G and of W, not as a pass or a fail. Two figures bound the
choice:

- **A fifth of G** at most, so that several such changes together stay clearly short of the next level.
- **No finer than the test can resolve.** A margin smaller than about four times the test's own 95 % half-width can't be shown to pass,
  however good the build is (the 4:1 rule of measurement, below).

Where a model has no smaller quant, G comes from the spacing of other publishers' quants of the same model at that
level, measured against the same original, and is marked as borrowed.

## Why a limit relative to the pack

No engine or paper read for this sets a fixed KL limit. Where a limit exists, it is relative to a reference, and that idea is old in three
fields.

| Field | Rule | What it means here |
|---|---|---|
| Numerical analysis | An algorithm whose backward error is about the size of the uncertainty already in its data "produces as good a result as we can expect" ([Higham](https://nhigham.com/2020/08/04/what-is-numerical-stability/)) | The pack's weights are the data. A kernel error well below the pack's own error is the same idea; one that reaches the next level is not |
| Benchmarks | Pass at 99 % or 99.9 % of the reference model's score, with replies 90-110 % of its length ([MLPerf Inference rules](https://github.com/mlperf/inference_policies/blob/master/inference_rules.adoc)); quantized models "recover" over 99 % on average and at least 96 % ([Red Hat](https://developers.redhat.com/articles/2024/10/17/we-ran-over-half-million-evaluations-quantized-llms)) | A limit is a share of what the reference achieves, not one number for every model |
| Measurement | A test's uncertainty should be at most a quarter of the tolerance it checks: 4:1, and 10:1 in MIL-STD-120 of 1950 ([Mitutoyo, TAR and TUR](https://www.mitutoyo.com/webfoo/wp-content/uploads/15005A.pdf)) | Sets how fine the test must be for a given margin |

**Why the gap to the next quant down, not a fixed share of W.** A fixed figure suits no two models: the Coder's spread is over 100 times
the 27B's. The gap between quant levels of the same model is what people already choose by when they pick a pack, so a loss well short of
it is one they would not notice in that choice.

**Why the loss is not cheaper on a small pack.** For small changes KL grows with the square of the error in the logits. If the pack's error
and ours were unrelated, their KLs would add; if they point the same way, ours costs more. Quantization shifts in one model family do
point the same way (cosine 0.91-0.98, [arXiv 2505.15353](https://arxiv.org/pdf/2505.15353)), so the comparison against the original, not
against the exact pack alone, decides acceptance.

## Two comparisons

| Comparison | Answers | Precision | Used for |
|---|---|---|---|
| Against the pack with exact kernels | how far our kernels move the text | fine: it measures d directly | ranking the options; the noise test |
| Against the BF16 original | whether the build sits further from the original | coarse: two large KLs and a cross term between them | accepting the final build against m |

Task scores certify nothing at our scale: holding task accuracy within 2 points takes about 1,855 paired items, and the share of answers
that change runs about 5.4 times the change in the score ([arXiv 2608.15046](https://arxiv.org/pdf/2608.15046)). They are reported with a
paired interval as a check for gross failures, never as the pass.

## Telling loss from noise

A change is judged against what harmless changes give, measured the same way.

- **The floor:** three or more harmless changes (other last bits in one kernel), or fresh boots and request orders where those differ.
  One control is a sample of one. On a vLLM server, batching alone changed 4.7-6.1 % of graded answers; one request at a time
  reproduced every text ([arXiv 2612.01085](https://arxiv.org/pdf/2612.01085)).
- **A control that must fail:** a build made worse on purpose, among the arms. A test that passes it is no test.
- **Paired, by text:** the same texts in every arm, and intervals from resampling whole texts, never single positions. Clustered errors
  on public evaluations ran over three times the naive ones ([Miller](https://www.anthropic.com/engineering/statistical-approach-to-model-evals));
  pairing cut the items needed by 2.3 to 14.7 times ([arXiv 2608.15046](https://arxiv.org/pdf/2608.15046)).
- **Heavy tails:** a few texts carry much of the mean, so a 10 % trimmed mean goes beside the mean.
- **One-sided:** "no difference found" is never a pass. Only an interval that ends inside the margin is. Every result states the smallest
  difference its run could have shown.
- **Decided in advance:** each change's measure, margin, number of texts and controls are written in its record before it runs. With
  several changes, correct across them (Holm's method) and treat the other measures as leads. Looking after every batch and stopping
  when it passes is not allowed.

## What KL can't see

KL is scored on given text, a step at a time. Some losses only show when the model writes on its own:

- **The linear-attention memory** carries an error from step to step. Rounding a model's recurrent state made its replies 7-27 % longer
  in one study (arXiv 2611.12127). A change there also needs long forced texts and long sampled replies: reply length, replies cut off,
  loops.
- **Expert choice:** a tiny error can swap the experts a token uses. Most swaps are harmless; the harm sits in a few texts.
- **Errors that lean one way** do more harm than larger ones that cancel. The signed mean change in log probability, and a heavier
  negative tail of llama.cpp's Δp percentiles ([its perplexity tool](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md)),
  are vetoes whatever the mean says, as are shifts in the end-of-text and tool-call tokens.
- **Long contexts and long replies:** a limit holds only for the kind of text it was set on, so the long-reply runs inform the margin as
  much as the short scores do.

Drafting is not a loss. Verified drafting samples "without changing the distribution" ([Leviathan et al.](https://arxiv.org/abs/2211.17192));
only the wider verify step's other kernels, and a depth rule that reads the draft it admits, need checking.

## What a lossy change must show

1. **Speed first:** a saving when served. A shortcut that saves nothing needs no accuracy test.
2. **Its record, before the run:** measure, margin, texts, controls, expected result.
3. **Against the exact pack:** paired, by text, beside the floor and the control that must fail, in harmless-change units.
4. **Against the original, for the build that ships:** d below m, with its interval and the share of G and W it uses.
5. **Long runs** for anything that touches the linear-attention memory.
6. **Written down,** won or lost, in [attempts/](attempts/README.md), and the published figure in [RESULTS.md](RESULTS.md).

## The Coder

The Flash-Next Coder (the pruned IQ1_M pack) measured against a BF16 recording of the original Flash-Next, 32,359 positions, on the
current scoring: the pack with exact kernels scores W = 0.534 over 29,045 positions. IQ3_S, which has all its experts, scores 0.175;
other publishers' 3-bit packs 0.156 and 0.159. Our kernels add d = 0.0012 as served, 0.0014 with 16-bit linear-attention memory and 0.0039
with 8-bit hyper-connections, each a single run without its interval yet. All three are under 1 % of W.

Its next level down is a community 22 GB pack of the same pruned model (Ninnix96's Qwen3.8-Flash-Next-GSQ-RCO-Coder-22GB, its file
named IQ2_XXS). It keeps the same pruned experts, with many expert weights at Unsloth's IQ1_S, so the gap between the two is quantisation
alone. Its score on the same recording gives the Coder's G, and then its margin.

## Sources

| Source | What it gives | Read |
|---|---|---|
| [Certifying Compressed Language Models (arXiv 2608.15046)](https://arxiv.org/pdf/2608.15046) | Paired tests at a margin declared in advance; sample sizes; churn 5.4 times the net change over 1,707 model-task pairs | most of the text |
| [The Illusion of Equivalency (arXiv 2607.08734)](https://arxiv.org/abs/2607.08734) | Behaviour shifts while accuracy and perplexity hold; a breakpoint at low bit widths | abstract |
| [Where greedy evaluation noise comes from (arXiv 2612.01085)](https://arxiv.org/pdf/2612.01085) | Measured noise floors of a served engine, and how to measure them | summary |
| [Adding Error Bars to Evals (Miller)](https://www.anthropic.com/engineering/statistical-approach-to-model-evals) | Clustered and paired errors; power analysis | article |
| [MLPerf Inference rules](https://github.com/mlperf/inference_policies/blob/master/inference_rules.adoc) | Limits as a share of the reference's score | rules |
| [Red Hat, half a million evaluations](https://developers.redhat.com/articles/2024/10/17/we-ran-over-half-million-evaluations-quantized-llms) | Recovery of quantized models against BF16 | article |
| [Higham, what is numerical stability](https://nhigham.com/2020/08/04/what-is-numerical-stability/) | Backward error against the data's own uncertainty | article |
| [Mitutoyo, decision rules, TAR and TUR](https://www.mitutoyo.com/webfoo/wp-content/uploads/15005A.pdf) | The 4:1 and 10:1 rules | note |
| [A scale for KL in language models (arXiv 2505.15353)](https://arxiv.org/pdf/2505.15353) | Quantization shifts aligned within a model family | most of the text |
| [Accuracy Is Not Enough (arXiv 2609.07664)](https://arxiv.org/pdf/2609.07664) | Divergence and accuracy part ways; no safe threshold | summary |
| [Unsloth Dynamic 2.0](https://unsloth.ai/docs/basics/unsloth-dynamic-2.0-ggufs) | KL as "one of the gold standards" for quant error | page |
| [llama.cpp perplexity tool](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/tools/perplexity/README.md) | KL, Δp percentiles and their uncertainties | README |
| [Speculative decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192) | Verified drafting keeps the output distribution | abstract |
| arXiv 2611.12127 | Recurrent-state rounding lengthens replies | taken from an earlier review, not reopened |
