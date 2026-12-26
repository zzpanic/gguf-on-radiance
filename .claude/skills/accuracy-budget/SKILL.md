---
name: accuracy-budget
description: Decide where a model may calculate less exactly to run faster, in two tracks - first each step's sensitivity to error, whatever its speed, then speed changes judged against that budget. Use at the start of work on a model or pack, before writing any kernel that rounds, or when asked where accuracy is lost or can be spent.
---

# Spend a model's accuracy budget

The ideas are in `docs/KL.md` (How much may a faster kernel cost?): calculation is ours to spend, weights and KV format are fixed inputs. The frame is the standard for measurement
uncertainty (GUM, JCGM 100:2008, clause 8): write the function down, list each source, find how the result answers to it, combine, state the confidence.

The work runs in two tracks, accuracy first and then speed (`docs/OPTIMISING.md`, Two tracks). The first section below is the accuracy track: it doesn't ask what anything saves. The second is the
speed track, and starts only when the first has a measured chart.

## The accuracy track: once for a model

1. **Write its algorithm down** as formulas in running order, from the plugin's `forward`, and check it against the engine's list (`debug-graph: true` in the config; no weights are
   loaded, but it needs the card for a moment). The structure comes from this, never from a count of launches.
2. **Place each source of error in it:**
   - *side by side*, as the experts picked in a layer: one use, blended, partly cancels;
   - *one after another*, as layers: builds up, as root n, or n if it leans;
   - *in front of a choice*, as the expert pick: a tiny error can change what runs;
   - *kept*, as the running state: carried to later tokens;
   - *last*, as the output layer: nothing softens it.
3. **One table:** part | time now, floor | error now, floor | how much the text minds. The last column comes from a known error turned up (`G4R_INJ`,
   [INJECTION.md](../../../docs/INJECTION.md)), one step at a time, 0.001, 0.002 and 0.004 (or larger
   in the same steps where those can't be seen), scaled so that all steps together make one notional budget. Work out the rough bracket by hand first (`tools/inject/budget.py brackets`).

## The speed track: for each shortcut, in this order; stop at the first no

1. **What could it save, served?** The part's time over its floor, for each pack, then what a stripped kernel saves in a served step (it may write wrong numbers: only the time counts).
   Bench gains often vanish when served. **Under 0.3 ms a step, 2 %: drop it.** An exact trick may be smaller; rounding has to pay.
   Count the cost of converting between formats.
2. **Say now what the score will be read against,** before any score: several harmless changes, each checked to change the output's bytes. A pass limit needs a basis, such as the pack run exactly
   scoring the same against the original. A round number has none: without a basis, report a measurement.
3. **Fake the rounding** in today's kernel, with the model's real numbers (`G4R_INJ` mode `qgrp` or `mant` on the kernel's input), and score it (`score-accuracy`). Check in the scores that the arm differs from the exact one: a
   switch that does nothing looks perfectly safe. Fails: try early, middle and late layers apart, or drop it.
4. **Long replies:** the same on replies as long as those in use, both arms following the same text.
5. **Write the kernel** (`try-kernel-form`, `add-kernel`), then a served A/B. No gain there: take it out.

## At the end

Everything on, once: against the original beside the same pack run exactly. The parts don't add up, so only this run says what the whole costs. Then real tasks.

Then `tools/inject/budget.py sensitivity`: a verdict counts only once it holds over every input's range; otherwise measure the input it names.

Results go in `docs/attempts/`, with build, pack, texts, positions and noise floor. This method stays as it is until one shortcut has been through all the steps.
