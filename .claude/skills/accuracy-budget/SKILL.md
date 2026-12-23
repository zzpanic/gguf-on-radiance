---
name: accuracy-budget
description: Build the accuracy budget of a whole model - every place that rounds, how much, how often it is used, and how far the text moves for it - by the published method for measurement uncertainty (the GUM). Use at the start of work on a model or pack, before choosing which kernels may round, or when asked where accuracy is lost.
---

# Build a model's accuracy budget

The method is the *Guide to the expression of uncertainty in measurement* (JCGM 100:2008, clause 8), its eight steps in order. `docs/KL.md` holds the ideas
(accuracy floor, accuracy model); `score-accuracy` scores one shortcut; `plan-a-test` says how many samples.

| GUM step | Here | With |
|---|---|---|
| 1. Relate the result to everything that enters it | The result is how far the text moves: KL and the typical step. List every step of one token that rounds: embedding, each matrix, passing between layers, KV cache, state, attention's cut-offs, expert choice, output layer. Radiance's steps too | the plugin's order of operations |
| 2. Estimate each input | The real activations' shape. Made-up ones give the size only | `RADIANCE_DUMP_BUF` |
| 3. Its uncertainty, by statistics (type A) or otherwise (type B) | A: the kernel's output against a double-precision sum. B: worked out from the number format. Write which | `BENCH_REF=1` with `gemv_bench`; `wmma_check` for int8 experts |
| 4. Which are correlated | Rounding to nearest: independent. Leaning (cut-offs, clamps, tie rules) or one stored value read many times: correlated | read the source |
| 5. The result itself | The text with everything exact | arm `exact` |
| 6. Combine | See below | |
| 7. Widen it to a stated confidence | 95 % ranges, over texts and over **several** harmless changes | `kld_decode.py direct` |
| 8. Report, and say how | The table below, with build, pack, texts and token counts | `docs/attempts/` |

**Count the uses.** A source used n times a token doesn't count once. Its share of the result is

    sensitivity x error of one use x n^0.5     if the errors are independent
    sensitivity x error of one use x n         if they lean the same way

So a small lean that repeats beats a larger error that doesn't. Count per token, from the pack's tensor list: matrices of that type in all layers, times ten for experts; additions to
the running sum between layers; for the KV cache, once when stored and once for every later token that reads it.

**Measure the sensitivity** where it can't be worked out: change one input, hold the rest, see how the result moves (clause 5.1.4). `G4R_NOISE=KIND_TYPE:PERCENT` adds a known error
to one kernel group (test builds, branch `noise-test`); a minus sign makes it lean. Three strengths at least, over a factor of ten.

**Check that the sum holds before using it.** The root of the sum of squares is a straight-line approximation, and the standard says so. Compare "all together" with the
combined parts. If they disagree, as on the Coder (parts make 2.3, together 1.2), don't add: use the curve of each group and find where it leaves the flat part.

**The budget table,** one row a source:

| Source | Uses a token | Error of one use, and its floor | Leans? | Flat up to | Now | Time it could buy, ms |
|---|---|---|---|---|---|---|

Spend where the last column is largest and "now" is well under "flat up to". Don't spend in front of a choice (the expert pick) without a look at how close the calls are.
Nothing carries over to another model or pack. Stop when the table can answer the next decision.
