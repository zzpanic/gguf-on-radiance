# The Coder's accuracy budget, step by step

## The run plan (27 Dec, planned)

Outcome: Planned, not run: about 79 untimed runs, 11 hours. Held until the maintainer decides after LiveCodeBench

Track A of [the two tracks](../OPTIMISING.md#two-tracks-accuracy-first-then-speed). The reference is our exact kernels with `bf16` KV; each run forces the same 32,000 WikiText steps (8.5 minutes). Read as
mean KL above three harmless changes. **Doses are 1, 2 and 4 units, a unit being one `bf16` rounding, 0.2 %.** They replace 0.1, 0.2 and 0.4 %, of which 0.1 % is half swallowed by storage (realised 0.05 %, calculated).

| Stage | What | Doses | Runs |
|---|---|---|---|
| 1 | The steps `G4R_INJ` reaches now: token lookup, the mixed input, linear attention's qkv and gate, attention's q and its k and v, output projections, router, expert gate and up, expert down, shared expert, expert sum, write back, output layer in and out | Router, write back and mixed input: 0.2, 0.4, 0.8 %. The rest: 1, 2, 4 %, read back to the units | 50 |
| 2 | Is the reading back right? The dense layers and the experts, and others the fits single out, at small doses directly | 0.4 or 0.8 % | 4 |
| 3 | New injection points: n-gram layer, linear attention's output, attention's output, the output projection split by kind of attention | 1, 2, 4 % | 16 |
| 4 | Every step at once: do the parts add up? | one and four units, and the served rounding | 3 |
| 5 | The real int8 inputs, enlarged, at each place the dense kernel serves | 4 times the served rounding | 6 |

One dose a step comes first, so a full ranking exists after about three hours. The prediction to check is [by-step.md](../accuracy-budget/by-step.md).

**What the laws of 26 and 27 Dec expect at one unit** (typical step's excess over a harmless change): router 0.29, stream 0.17, all dense outputs 0.03, all expert outputs 0.01. Scaled to 0.05 over these four:
0.029, 0.017, 0.003, 0.001.
