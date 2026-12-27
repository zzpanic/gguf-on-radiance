---
name: map-accuracy
description: Chart how much error each step of a model's calculation can stand, whatever its speed - most exact reference, a known error at one step at a time, one common budget, then the weights' error and our own rounding on the same chart. Use for "where can this model lose accuracy", "which step is most sensitive", before any speed work on a new model or pack, and before saying a kernel that rounds is cheap or dear.
---

# Map where a model can stand error

The accuracy track (`docs/OPTIMISING.md`, Two tracks); a worked example of the prediction, not yet checked by runs: `docs/accuracy-budget/by-step.md`. **Nothing here asks what a change would save.** Speed starts afterwards, with `accuracy-budget`.

## 1. The reference

- The most exact run the card allows: our exact kernels, every int8 and pair form off, **`bf16` KV**. This is the one place where the KV cache isn't the served `i8`.
- What it isn't: values passed between steps are still stored in `bf16`, and the pack's weights are the pack's. The original's recording stands for full-precision weights.
- Three or more harmless changes **of different kinds** (three seeds of one kind are one kind), each checked to change the output's bytes. Their spread goes into every error (`analyse.py` does it). Their distance from the reference is the floor. Everything below is read above it.

## 2. The steps

One row a step, in running order, from the tensor list and a trace, not from memory: layers, launches, shapes, weight type, kernel. A kernel used at five steps is five rows. Mark how an error there travels:
*side by side* (blended), *one after another* (builds up), *before a choice* (can change what runs), *kept* (read again by later tokens), *last* (nothing softens it).

## 3. Layer one: each step's sensitivity

1. **Predict first, in writing.** Two routes, and where they disagree is what to measure first:
   - *by hand:* error size, how it grows, the nearest step already measured (`tools/inject/budget.py brackets`, `predict`);
   - *by gradient (Fisher):* for a small error d, KL is about half of d times the output's Fisher matrix times d, so backward passes over sample text give every step's sensitivity at once. It needs a
     framework that can run the model backwards, which this card can't for Flash-Next. It assumes smooth steps and squared growth; experts flip, and we measured powers of 1.0 to 1.8. A ranking, not a result.
2. **Inject,** one step at a time (`G4R_INJ`, `docs/INJECTION.md`): 1, 2 and 4 units on one long forced text, the same for all. **A unit is one `bf16` rounding, taken as 0.2 %** (0.17 % rms), so 0.2, 0.4 and
   0.8 %; storage swallows about half of anything as small as 0.1 %. Most steps show nothing at these sizes: run them at 1, 2 and 4 %, read the units off the fitted line, mark them as read back, and check one directly.
   A step the tool can't reach gets a new injection point, or "not measured" in the chart. Never a neighbour's number without saying so.
   **Then by depth:** the dearest steps again with the error in layers 0-15, 16-31 and 32-47 apart (`layer=` for the model's own places). The theory puts 78 % of the cost in the first third; not tested yet.
3. **Scale.** Every step's mean KL above the floor at **one unit**, added up, scaled to a notional 0.05; again at four units, as steps grow at different rates. A share says how much of the damage would be this step's if every
   step made one `bf16` rounding's error. A yardstick, not the limit or a forecast.
4. **Check the sum:** all steps together, once. If it isn't the sum of the parts, say by how much; the shares are only as good as that.

## 4. Layers two and three: what is spent already

On the same rows, each in KL above the floor and as a share:

- **the pack's weight error** and **the KV format:** fixed inputs, with accounts of their own; no room for our rounding;
- **our calculation:** each served shortcut, measured alone and with the rest, not only predicted.

**Then price each served shortcut: KL per ms saved,** from its served gain. This is the bridge to the speed track: the dearest is the first to take back, and a new one has to beat it.

## Finished when

- every step has a predicted and a measured share, or says "not measured" and why;
- model and measurement are side by side, misses included;
- `tools/inject/budget.py sensitivity` names no input that would change the ranking.

Card runs here are untimed, so builds can run beside them. The chart goes in `docs/KL.md`, the runs in `docs/attempts/`, the laws in `tools/inject/model.toml`.
