# Kernel experiment: coordination plan (24 Dec 2026)

Goal (the maintainer): a hyper-optimised outcome for Flash-Next on one R9700, with a measured and justified accuracy budget, exhausting the solution space; then a skill that applies to any future model. Target: make IQ3_S fast enough that nobody drops a pack for speed.

Error classes: model weights | engine calculation method | exact reference | 8-bit KV.
Methods: hand bracket first ("The Dish"), theoretical error model per kernel type, injection to validate it, sensitivity checks until conclusions converge.

## Who does what
- Cloud (Claude Duet credit): research, design, code writing, CPU checks, analysis, docs.
- PC session (R9700): every build, GPU run and timing. Reads and writes branches in gguf-on-radiance-private.
- The maintainer: decisions at the gates below.

## Phase 0, running now (in parallel)
- Research report (task: Redo the accuracy budget and speed research in depth).
- Injection design + error model + run plan, branch injection-20261224.
- Shortcut kernels + full inventory, branch shortcuts-20261224.
- PR mining from others' repos, feeding the inventory.
- PC: op-oracle reference check, then WikiText perplexity.

## Phase 1, baselines (PC)
- Each pack's own KL from the original (IQ3_S, IQ3_XXS, IQ2_XS, Q2_0, IQ1_M) using the published BF16 answers and tools/kld_import.py. This sets the budget scale.
- Measurement floor: run-to-run noise, smallest detectable added KL.
- Per-kernel time on IQ3_S against its byte and instruction floors.

## Phase 2, isolation (PC)
- Injection per kernel type at 3+ doses, compared with written predictions.
- Each shortcut alone: op oracle, KL, served timing.

## Phase 3, combination (PC + cloud analysis)
- Validated shortcuts combined; test the combining rule; sensitivity sweep.

## Phase 4, frontier
- Speed vs KL for every pack with and without shortcuts. Keep options that beat the next pack down.

## Phase 5, skill
- Draft from report + results; check transfer against ISTA's DeepSeek variant on paper.

## Gates for the maintainer
1. Accept the error model and run plan before Phase 2 runs.
2. Choose defaults from the frontier.
3. Approve the skill and any release.
