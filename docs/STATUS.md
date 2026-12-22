# Where the work stands

Updated 22 December 2026, evening. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700 with Radiance 2.12.0, then a first full set of benchmarks for all five
packs, then a release.

**Now:** about 17.5 ms a step with one request at 1K (107 tok/s) and 23.6 at 128K, against 19.0 and 25.8 this morning. No build from this branch is released;
v0.1.4 is.

## On the card, in order

These four were started by scripts older than `tools/card.sh`, so its `status` doesn't list them.

1. IQ3_XXS experts: our kernel against Radiance's
2. The two waits: n-gram rows read in parallel (`io_uring`), and prompts left out of expert placement (`G4R_HEAT_DECODE=1`)
3. Registers: `G4R_I8_WIDE` off and on for three expert types
4. The new kernels: accuracy, then speed (`G4R_GV_DOTX`, `G4R_GV_LOGITS`, `G4R_I8_XS`)

## Next

1. Judge those results; run radisa on the new kernels.
2. Published benchmarks: the four Flash-Next packs, then the Coder (`tools/measure.sh`). Then RESULTS.md, UNPRUNED.md and the front page,
   which still quote Radiance 2.10.1.
3. The fixed cost of a launch: load the first weights before the chained wait; one launch for matrices with the same input.
4. The expert profile on different text; experts at 128K; the draft head's experts at long context.
5. Take out our hyper-connection rows, now that Radiance's are the default.
6. Tune the four Flash-Next packs, one at a time.

## Waiting for the maintainer

| Decision | Waits for |
|---|---|
| Which new kernels go in the first published set | item 4 on the card |
| Allow `io_uring` in the default container (faster, a little less isolated) | item 2 on the card |
| `G4R_HEAT_DECODE=1` by default | item 2 on the card |
| `G4R_GV_W16=1` by default: helps two requests most | nothing: figures in [attempts](attempts/2026-12-22-radiance-2.12.md) |

## Open from the Radiance move

The NemoChonk files aren't ported, and Flash-Next isn't served on 2.12.0 yet: [ABI-REBASE.md](ABI-REBASE.md).
