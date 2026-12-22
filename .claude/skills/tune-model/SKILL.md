---
name: tune-model
description: Make a model that already runs correctly here faster, one pass at a time - ceiling, placement, settings, kernels, gaps, settle, qualify. Use for "make X faster", "why is it slow at long context", choosing draft depth, KV type or host pool, or asking what to optimise next.
---

# Tune a model

The rules and passes are in `docs/OPTIMISING.md`; follow them in order. They adapt the general
[inference-optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT): if it is installed, use its
references for ceilings and measurement; where it and this repository differ, this repository wins.

1. **Find the pass.** Read the model's column in that page's last table. If pass 0 isn't finished (wrong output, or no KL score and no note
   saying why), do that first.
2. **Say what this pass will answer,** and what result would change a decision, before running anything.
3. **Check the card is free.** Don't stop a server you didn't start. Record power limit, performance level, power profile and build.
4. **Work the pass.** One change at a time, a control on each side, at least three interleaved boots for a served comparison, short and full
   context. Before each idea, search as rule 11 says: `docs/attempts/`, the comments of the kernel to beat, `mined.toml`'s repositories, the web.
5. **Stop** at the pass's "finished when", or after three misses in a row. Don't slide into the next pass: kernels are pass 4, however
   tempting.
6. **Write it down:** results and losers in `docs/attempts/`, the new state in the table, the served config and its docs if a setting won.
   Changing a default is the maintainer's decision.

Report baseline, now and ceiling in one table, then what stops it going further, then what wasn't checked.
