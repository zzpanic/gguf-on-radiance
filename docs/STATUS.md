# Where the work stands

Updated 23 December 2026, evening. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700. Since 24 December this is an experiment in kernel tuning: how close to the card's limits can
every kernel of the five models get? No release date; a release happens when there is something worth having.

**Now:** v0.1.5 is released, made on 2.12.0 (it runs on 2.12.1 too). Branch `radiance-2.13-20261223` moves to Radiance 2.13.0 (plugin ABI 53). All five models are benchmarked from commit `f92870f`: Coder 118.4 tok/s and 156.2 with two requests (v0.1.4: 96.0 and 127.1),
Q2_0 120.0, IQ2_XS 127.3, IQ3_XXS 98.9, IQ3_S 76.6 ([RESULTS.md](RESULTS.md)).

## Next

1. **2.13.0 build,** then its kernel tests and a boot.
2. **Time what is written:** `G4R_WM_FORM` (prompts), `G4R_NGRAM_SCALES=1`, `G4R_GV_W16=2`, and a deeper adaptive draft.
3. **A quick bench for one kernel:** build one weight type's kernel alone, both forms side by side, in a minute or two in place of a 40-minute build.
4. **A ceiling for every kernel,** prompts included, which have none: bytes over 639 GB/s, matrix-core rate (`tests/wmma_peak.cpp`), LDS bytes a WMMA, and the
   fixed 5-6 us a launch. One table: time, floor, most it could give back, for all five models.
   First candidates, from [what others changed](attempts/2026-12-24-kernel-experiment.md): cheaper second and later token rows, one launch for dense matrices that
   share an input, expert decode without a barrier in its loop, and one norm a stream in the drafter.
5. **Then the loop** ([OPTIMISING.md](OPTIMISING.md)), from the top of that table down. A kernel is finished within a few per cent of its floor, or after three
   misses in a row; every try goes in [attempts/](attempts/README.md).
6. Resizable BAR: the maintainer turns on Above 4G Decoding on the host; then the Coder measured with the kernel arguments in VRAM and in host memory
   (`RADIANCE_AQL_HOST_KARGS=1`) in one boot, and the other four estimated.

## Later

In order of promise, after a pass through the sources in `mined.toml` (22 December). Look in `attempts/` first: half of an idea has often been tried.

1. **Make the second and later token rows cheaper; then draft deeper.** A row costs us about 4.0 ms (8.0 for two more, 15.6 for the step), against 1.16 in
   RadianceDARTree's notes for Flash-Next on two cards. At 639 GB/s its extra experts need at most 1.6. Trace steps of 2 and 4 rows side by side: where
   do the other 2.4 go? Other engines run this model best at depth 3 (39, 44.5, 49.8, 48.4 tok/s at 1-4 on Strix Halo), where the step itself is slower.
2. **MTP up to depth 3 while the head is sure:** `draft-depth: adaptive`, coupled, `draft-depth-max` 3, sweeping `draft-depth-stop` (0.5, 0.7, 0.85, 0.95),
   `-lag` (0, 1) and `-stat` on sampled requests, one and two at once. Radiance multiplies the chain's confidences; Strata tests each draft alone at 0.5,
   and that lost 4.5 % on one of its own cards. The rule may only read earlier drafts, never the one it admits, or sampling goes wrong. Then KL.
3. **The n-gram wait is rows read from the drive:** 2.3 ms a step on a reply's first run and 0.6 on its second, 3.1 and 0.5 with two requests
   (the v0.1.5 build, traced 23 December). A row not in RAM costs two reads, its codes and its scales. Branch `rows-ngram-20261223` has a switch that
   keeps the scales in RAM (3 GiB; 0.6-0.8 ms expected) and one for wider dense launches from three token rows on. Neither is built; next is its run 2.
4. **Kernel arguments in VRAM** (needs resizable BAR; the board's manual lists the BIOS option, the VM part is untried): hipfire measured 3.0-3.3 % on an
   R9700 at 512 to 32K of context. Without it, ask upstream to keep a replayed step's arguments in VRAM.
5. **Prompts:** int8 matrix kernels reached 38-42 of about 55 TOPS on Strix Halo, held back by the scale step, not by memory (RadianceMemory). Work out
   the same two figures for ours. Bigger chunks only on the packs larger than the card: 3072 was slower on the Coder.
6. **Images:** nothing useful in the sources. Time one, small and full size, before deciding anything.

What the sources rule out is in [22 December's log](worklog/20261222-worklog.md).

- Take out our hyper-connection rows and `G4R_MOE_SPLIT`; the DFlash2 code in `qwen4exp_gguf`; the expert profile on other text; the other three Flash-Next packs, tuned one at a time ([OPTIMISING.md](OPTIMISING.md)).

- NemoChonk-Nano: paused. Its plugin's files aren't ported to 2.12.0, and two of its tensors need a kernel
  ([record](attempts/2026-12-21-nemochonk-nano.md)).
- Read what Radiance changed since 2.9.0 in the kernel files ours came from (`g4r_kernels.hip`, `g4r_hc.hip`): fixes first.
