---
name: accuracy-budget
description: Build the accuracy budget of a whole model - every place that rounds, how much, how often it is used, and how far the text moves for it - by the published method for measurement uncertainty (the GUM). Use at the start of work on a model or pack, before choosing which kernels may round, or when asked where accuracy is lost.
---

# Build a model's accuracy budget

The method is the *Guide to the expression of uncertainty in measurement* (JCGM 100:2008, clause 8), its eight steps in order. `docs/KL.md` holds the ideas
(accuracy floor, accuracy model); `score-accuracy` scores one shortcut; `plan-a-test` says how many samples.

| GUM step | Here | With |
|---|---|---|
| 1. Relate the result to everything that enters it | The result is how far the text moves: KL and the typical step. List every step of one token that rounds: embedding, each matrix, passing between layers, KV cache, state, attention's cut-offs, expert choice, output layer. Radiance's steps too | the plugin's `forward`; `debug-graph: true` |
| 2. Estimate each input | The real activations' shape. Made-up ones give the size only | `RADIANCE_DUMP_BUF` |
| 3. Its uncertainty, by statistics (type A) or otherwise (type B) | A: the kernel's output against a double-precision sum. B: worked out from the number format. Write which | `BENCH_REF=1` with `gemv_bench`; `wmma_check` for int8 experts |
| 4. Which are correlated | Rounding to nearest: independent. Leaning (cut-offs, clamps, tie rules) or one stored value read many times: correlated | read the source |
| 5. The result itself | The text with everything exact | arm `exact` |
| 6. Combine | See below | |
| 7. Widen it to a stated confidence | 95 % ranges, over texts and over **several** harmless changes | `kld_decode.py direct` |
| 8. Report, and say how | The table below, with build, pack, texts and token counts | `docs/attempts/` |

**Work from the whole to the parts:** the model's requirement (its text as close to the original as the published pack allows) gives the budget for the calculation; the KV format is an input
with its own account; the calculation's budget gives each step's share; that gives the kernel. At the end, check the whole once: the served setup's KL against the original beside the same pack's KL run exactly. The two
should differ by less than the noise floor. A figure without its noise floor, texts and number of positions can't settle a small difference, ours or anyone's.

**Keep the four layers apart** (`docs/KL.md`, "The layers of loss"): engine and kernels are calculation, weights and KV format are data;
never add one to the other. Calculate first, then measure to check.

**Write down the model's algorithm first,** as formulas in the order they run, from the plugin's `forward` and checked against the engine's own list (`debug-graph: true` in the
config prints every declared operation and stops before loading weights; it needs the card for a moment). The structure of the budget follows from it; only the numbers are measured.
Never fill in the structure from a count of launches.

**Then see where each source sits in it:**

- **Side by side:** results blended into one, such as the experts picked in a layer (10 of the Coder's 256). With weights w that add to 1, independent errors shrink to
  sqrt(sum of w^2) of one expert's; ten equal ones to about a third. A lean common to all stays as it is. Ten experts are one use, not ten.
- **One after another:** each result feeds the next, as gate and up, then down, or layer after layer. Over n such steps independent errors grow as root n and leaning ones as n, if
  each step passes the error on unchanged. A step can also damp it (averages, gates near 0) or magnify it (a division by something small, a choice).
- **Multiplied together** (gate times up): the relative errors of both enter, as squares.
- **Position:** an error in layer 1 goes through every later layer and every later choice; one in the last layer goes only to the output. The same error in the same kernel type can
  count differently by layer, so test early, middle and late layers apart when a group matters.
- **Kept:** the KV cache and the running state carry an error on to later tokens.

So the entry for a source is: the error of its whole block after blending, how many blocks follow one another (48 layers for the Coder), and what comes behind it.

**Measure the sensitivity** where it can't be worked out: change one input, hold the rest, see how the result moves (clause 5.1.4). `G4R_NOISE=KIND_TYPE:PERCENT` adds a known error
to one kernel group (test builds, branch `noise-test`); a minus sign makes it lean. Three strengths at least, over a factor of ten.

**Check that the sum holds before using it.** The root of the sum of squares is a straight-line approximation, and the standard says so. Compare "all together" with the
combined parts. If they disagree, as on the Coder (parts make 2.3, together 1.2), don't add: use the curve of each group and find where it leaves the flat part.

**The budget table,** one row a source:

| Source | Blocks in a row, and where | Error of the block after blending, and its floor | Leans? | Flat up to | Now | Time it could buy, ms |
|---|---|---|---|---|---|---|

Spend where the last column is largest and "now" is well under "flat up to". Don't spend in front of a choice (the expert pick) without a look at how close the calls are.
Nothing carries over to another model or pack. Stop when the table can answer the next decision.
