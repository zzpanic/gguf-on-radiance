# Where the work stands

Updated 22 December 2026, evening. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700 with Radiance 2.12.0, then a first full set of benchmarks for all five
packs, then a release.

**Now:** about 17.3 ms a step with one request at 1K (109 tok/s) and 23.3 at 128K (83 tok/s), against 19.0 and 25.8 this morning. No build from this branch is
released; v0.1.4 is.

## On the card, in order

`tools/card.sh status` shows what is running.

1. `G4R_HEAT_DECODE=2` against 1 and off, at 1K, 8K and 128K
2. The Coder with the new output layer and `iq4_xs` expert kernels, and with `G4R_GV_W16=1`: speed, then KL

## Next

1. Judge those results; run radisa on the new kernels. Branch `q2_0-ple-20261222` (every Flash-Next tensor in its published form) goes into the
   next long build; then all five packs are made again, since the ones on disk hold a few floats as bf16.
2. Published benchmarks, one pack at a time: make it new on the SSD, test and measure it there, then copy it over the old one. The four Flash-Next
   packs, then the Coder. Then RESULTS.md and the front page, which still have v0.1.4's figures. v0.1.4's plugins read `ple_conv` and
   `ssm_conv1d` as bf16, so they likely refuse a new pack: a server on them moves to the new plugins first.
3. The fixed cost of a launch: load the first weights before the chained wait; one launch for matrices with the same input.
4. The n-gram wait, 1.6 ms a step: `io_uring` was not the cause.
5. The expert profile on different text; experts at 128K; the draft head's experts at long context.
6. Take out our hyper-connection rows, now that Radiance's are the default.
7. Tune the four Flash-Next packs, one at a time, from pass 1 of [OPTIMISING.md](OPTIMISING.md). None has been served on 2.12.0 yet.

## Waiting for the maintainer

| Decision | Waits for |
|---|---|
| Which new kernels go in the first published set | item 2 on the card; all are faster in the bench |
| `G4R_HEAT_DECODE` by default: +18 % tok/s at 128K, but `=1` costs 2 % at 1K | item 1 on the card: whether `=2` avoids the cost |
| `G4R_GV_W16=1` by default: helps two requests most, and the new kernels need it on wide matrices | item 2 on the card |

## Later

- NemoChonk-Nano: paused. Its plugin's files aren't ported to 2.12.0, and two of its tensors need a kernel
  ([record](attempts/2026-12-21-nemochonk-nano.md)).
- Read what Radiance changed since 2.9.0 in the kernel files ours came from (`g4r_kernels.hip`, `g4r_hc.hip`): fixes first.
- With the next plugin edit, since each of these means a kernel rebuild:
  - the importer's "no kernel" message and two comments name pages that have moved;
  - licence texts into one `LICENSES/` folder, a file a licence (`Apache-2.0.txt`, `MIT.txt`), in place of the copies in the plugin and
    vendor folders. `LICENSE`, `NOTICE` and `THIRD_PARTY.md` stay at the top. Check that `tools/package.sh` still ships them;
  - `NOTICE` lists Radiance only up to 2.11.0: add 2.12.0.
