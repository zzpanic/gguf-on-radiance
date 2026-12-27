---
name: accuracy-budget
description: Spend a measured accuracy budget on speed - choose a shortcut where the model tolerates error and time is left, prove its time first, then the real rounding, long replies, the kernel, the whole again. Use before writing any kernel that rounds. For where a model can stand error at all, use map-accuracy first.
---

# Spend a model's accuracy budget

The ideas are in `docs/KL.md` (How much may a faster kernel cost?): calculation is ours to spend, weights and KV format are fixed inputs. The frame is the standard for measurement
uncertainty (GUM, JCGM 100:2008, clause 8): write the function down, list each source, find how the result answers to it, combine, state the confidence.

This is the speed track (`docs/OPTIMISING.md`, Two tracks). **The short route is the default:** take the no-cost forms, time each lossy option over them, score its real rounding,
then the whole set. The full map (`map-accuracy`) comes first only when the set is over budget, when there are too many options to score one by one, to rule one out before writing its kernel, or to split a step by layers.

## Choose where to look

Beside each step's share of the budget put its time now, its time floor and the rounding it has already, then sort every step, with the reason:

- **lossy allowed:** time left, tolerant, **and a lever exists**. The rounding may be spent already, or fewer bits save nothing because the kernel waits on memory. Price the lever, not the step;
- **exact only:** time left, but sensitive, or the time is waiting or launches, which no rounding removes;
- **leave alone:** no time left, whatever its tolerance. List roundings that buy no speed too: accuracy to win back.

`tools/tolerance.py chart --trace TRACE.csv --list PACK.list --budget KL` makes this table from a saved trace: price, time, floor and class for each place, and which kernel serves which places.

**The tolerance is the place's, not the kernel's** ([KL.md](../../../docs/KL.md#each-places-tolerance)). A kernel used at several places may want two or more forms; each place takes the cheapest that meets its limit. The first is always the most exact for the
GGUF's weights. **A second form is worth it only if** the faster one saves time served and costs, used everywhere, more than a harmless change or than the budget has: the int8 dense rows don't (0.001 KL over nine places), the 8-bit
hyper-connections might, split by layer. And where the fast form saves no time at a place, exact there is free
accuracy: `tools/tolerance.sh`'s error beside `tolerance.py times` shows it (the dense rows' two outputs, 27 Dec). A place that chooses (router, block choice) is judged by how often its choice changes. **KL per ms saved ranks the candidates,** beside the shortcuts already served. It isn't a pass mark: the
maintainer's total budget decides, and a mark built on one small KL carries all of that KL's error.

The method for any model and engine is the `inference-accuracy` skill; this one adds what is particular here.

## For each shortcut, in this order; stop at the first no

1. **What could it save, served, over the best no-cost form?** Not over the exact kernels: on the Coder's large dense rows the pair sums gave 1.6 of the 2.4 ms that int8 seemed to save. Compare kernel time with "no kernel running" on its own line
   (`tools/tolerance.py times`), and the first arm again at the end. A tensor held in fewer bytes can save time at a step with none left over its floor, and at its neighbours. Then the part's time over its floor, for each pack, then what a stripped kernel saves in a served step (it may write wrong numbers: only the time counts).
   Bench gains often vanish when served. **Under 0.3 ms a step, 2 %: drop it.** An exact trick may be smaller; rounding has to pay.
   Count the cost of converting between formats.
2. **Say now what the score will be read against,** before any score: several harmless changes, each checked to change the output's bytes. A pass limit needs a basis, such as the pack run exactly
   scoring the same against the original. A round number has none: without a basis, report a measurement.
3. **Fake the rounding** in today's kernel, with the model's real numbers (`G4R_INJ` mode `qgrp` or `mant` on the kernel's input), and score it (`score-accuracy`). Check in the scores that the arm differs from the exact one: a
   switch that does nothing looks perfectly safe. Fails: try early, middle and late layers apart, or drop it.
4. **Long replies:** the same on replies as long as those in use, both arms following the same text.
5. **Write the kernel** (`try-kernel-form`, `add-kernel`), **inspect it at each place it will serve** (`tools/tolerance.sh`; a new form is a `[[variant]]` in `tools/tolerances.toml`), then a served A/B. No gain there: take it out.

## At the end

Everything on, once: against the original beside the same pack run exactly. The parts don't add up, so only this run says what the whole costs. Then real tasks.

Then `tools/inject/budget.py sensitivity`: a verdict counts only once it holds over every input's range; otherwise measure the input it names.

Results go in `docs/attempts/`, with build, pack, texts, positions and noise floor. This method stays as it is until one shortcut has been through all the steps.
