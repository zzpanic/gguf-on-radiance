# Where the work stands

Updated 24 December 2026. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700. Since 24 December this is an experiment in kernel tuning: how close to the card's limits can
every kernel of the five models get, within an accuracy budget that may be zero? No release date; a release happens when there is something worth having.

**Now:** v0.1.5 is released, made on 2.12.0 (it runs on 2.12.1 too). Branch `radiance-2.13-20261223` moves to Radiance 2.13.0 (plugin ABI 53). All five models are benchmarked from commit `f92870f`: Coder 118.4 tok/s and 156.2 with two requests (v0.1.4: 96.0 and 127.1),
Q2_0 120.0, IQ2_XS 127.3, IQ3_XXS 98.9, IQ3_S 76.6 ([RESULTS.md](RESULTS.md)).

## Next

1. **Price each kernel type's error by injection** ([INJECTION.md](INJECTION.md)): build branch `claude/project-thread-q8ysus`, run `tests/inject_gpu_check.sh`,
   then the stages of [the run plan](attempts/2026-12-24-injection.md) in order. Each arm's expected result is written there before it runs.
2. **2.13.0 boot** of the Coder. The build is done, and the prompt expert kernels pass against llama.cpp.
3. **Serve what is written:** `G4R_WM_PREFETCH=0` (prompts; 2-4 % on the bench), `G4R_NGRAM_SCALES=1`, `G4R_GV_W16=2`, and a deeper adaptive draft.
3. **IQ3_S's speed is experts copied from RAM, not its kernels** ([SHORTCUTS.md](SHORTCUTS.md)): about 8.5 ms of its 24.2 a step, more than all kernel gaps together (5.8).
   Written, not built: `G4R_ROUTE_LOG` (a routing log, untimed) for `tools/route_study.py`, then `G4R_TOPK=8`, `6` served on IQ3_S and scored; `G4R_I8_NLP` (exact). Test list in the shared folder.
4. **Expert decode of `iq2_xs`, `iq2_xxs` and `iq1_m`,** never tuned, on the quick bench (`tests/quick.sh`).
   `G4R_I8_BITS=1` (signs by a byte permute, the same bits) is 2-21 % faster at two token rows on all six table types. Next: serve it, then 2-byte
   grid entries for `iq1_m`, `iq2_xs` and `iq2_xxs` (levels 8, 25, 43 from codes).
   Log power with each served test: prompts run at the 300 W limit, so a kernel with less arithmetic may also raise the clock.
5. **A ceiling for every kernel,** prompts included, which have none: bytes over 639 GB/s, matrix-core rate (`tests/wmma_peak.cpp`), LDS bytes a WMMA, and the
   fixed 5-6 us a launch. One table: time, floor, most it could give back, for all five models.
   First candidates, from [what others changed](attempts/2026-12-24-kernel-experiment.md): cheaper second and later token rows, one launch for dense matrices that
   share an input, and expert decode without a barrier in its loop.
6. **Then the loop** ([OPTIMISING.md](OPTIMISING.md)), from the top of that table down. A kernel is finished within a few per cent of its floor, or after three
   misses in a row; every try goes in [attempts/](attempts/README.md).
   `G4R_I8_BITS` gained nothing on the Coder with one request. It gets one more served test, on IQ2_XS (0.23 ms expected); no gain there, and it comes out.
7. **Int8 dense rows, the first shortcut through the [accuracy budget](KL.md#where-accuracy-has-gone-already):** `G4R_GV_I8=4` saves 0.47 ms a step with one request and 1.2 with two, for 0.0008 KL on
   WikiText-2 and no change in perplexity. Off; **waits for the maintainer: on by default?** Then int8 prompt experts.
8. **Error over a chain of kernels:** the same text through llama.cpp and here, compared layer by layer. Single kernels and the whole model have a reference
   check, what lies between has none.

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
4. **Kernel arguments in VRAM** (needs resizable BAR: the host has the room, the card's window is 256 MB; left off for now by the maintainer, a known fixed cost): hipfire measured 3.0-3.3 % on an
   R9700 at 512 to 32K of context. Without it, ask upstream to keep a replayed step's arguments in VRAM.
5. **Prompts:** int8 matrix kernels reached 38-42 of about 55 TOPS on Strix Halo, held back by the scale step, not by memory (RadianceMemory). Work out
   the same two figures for ours. Bigger chunks only on the packs larger than the card: 3072 was slower on the Coder.
6. **Images:** nothing useful in the sources. Time one, small and full size, before deciding anything.

What the sources rule out is in [22 December's log](worklog/20261222-worklog.md).

- Take out our hyper-connection rows and `G4R_MOE_SPLIT`; the DFlash2 code in `qwen4exp_gguf`; the expert profile on other text; the other three Flash-Next packs, tuned one at a time ([OPTIMISING.md](OPTIMISING.md)).

- NemoChonk-Nano: paused. Its plugin's files aren't ported to 2.12.0, and two of its tensors need a kernel
  ([record](attempts/2026-12-21-nemochonk-nano.md)).
- Read what Radiance changed since 2.9.0 in the kernel files ours came from (`g4r_kernels.hip`, `g4r_hc.hip`): fixes first.
