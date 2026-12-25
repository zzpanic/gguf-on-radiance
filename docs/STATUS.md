# Where the work stands

Updated 25 December 2026. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700. Since 24 December this is an experiment in kernel tuning: how close to the card's limits can
every kernel of the five models get, within an accuracy budget that may be zero? No release date; a release happens when there is something worth having.

**Now:** v0.1.5 is released, made on 2.12.0 (it runs on 2.12.1 too). Branch `radiance-2.13-20261223` moves to Radiance 2.13.0 (plugin ABI 53). All five models are benchmarked from commit `f92870f`: Coder 118.4 tok/s and 156.2 with two requests (v0.1.4: 96.0 and 127.1),
Q2_0 120.0, IQ2_XS 127.3, IQ3_XXS 98.9, IQ3_S 76.6 ([RESULTS.md](RESULTS.md)).

## Next

1. **The kernel push** (24 Dec, [its record](attempts/2026-12-24-kernel-push.md)): every candidate ranked against its part's gap, the zero-loss ones (same bits) written behind
   switches, the lossy ones ranked by ms saved per 0.001 KL. Its run plan is the order of work on the PC; it starts with the wave-sum guard and the SWMMAC bench.
2. **Price each kernel type's error by injection** ([INJECTION.md](INJECTION.md)): `tests/inject_gpu_check.sh`, then [the run plan](attempts/2026-12-24-injection.md)'s stages in order.
3. **2.13.0 boot** of the Coder. The build is done, and the prompt expert kernels pass against llama.cpp.
4. **Serve what is written:** `G4R_WM_PREFETCH=0` (prompts; 2-4 % on the bench), `G4R_NGRAM_SCALES=1`, `G4R_GV_W16=2`, and a deeper draft:
   the [drafting push](attempts/2026-12-24-drafting-push.md) has its runs in order (3- and 4-row dense kernels, the DFlash2 tap, a depth cost table).
5. **IQ3_S's speed is experts copied from RAM, not its kernels** ([SHORTCUTS.md](SHORTCUTS.md)): about 8.5 ms of its 24.2 a step, more than all kernel gaps together (5.8).
   Written, not built: `G4R_ROUTE_LOG` for `tools/route_study.py`, then `G4R_TOPK=8`, `6` served on IQ3_S and scored; `G4R_I8_NLP` (exact).
6. **Expert decode of `iq2_xs`, `iq2_xxs` and `iq1_m`,** never tuned, on the quick bench (`tests/quick.sh`). `G4R_I8_BITS=1` (same bits) is 2-21 % faster at two
   token rows on the bench and gained nothing served on the Coder; one more served test on IQ2_XS (0.23 ms expected), or it comes out.
7. **The card queue of 24 December** (maintainer: go): the Coder scored against the original's public recording; then the cloud's kernel push, injection tests, shortcut
   switches and drafting push, each by its own plan. Int8 dense rows (`G4R_GV_I8=4`) are on by default on this branch since the maintainer's yes; the published speeds are from before it.
8. **Our own kernels for stock's parts** ([record](attempts/2026-12-24-stock-kernels.md)): `G4R_HC=4` (2.13.0's hc form G with the write folded in, about 100 launches fewer
   a step) and `G4R_GDN_RG=1` (the linear attention's update writes the GGUF's head order, 36 regroups fewer), both the same bits, 0.3-0.6 ms expected together. Its run
   plan joins the queue's shortlist; hyper-connections are already at their byte floor, and the small bf16 rows have no same-bits fold.
8b. **Exact mode** (`G4R_CR`, [EXACT.md](EXACT.md)): every output of our matrix kernels the true sum rounded once, the same bits in any form. Passes on the CPU, compiles;
   [its run plan](attempts/2026-12-25-exact-mode.md#the-run-plan-for-the-pc) starts with the card check `cr_gpu_check`, then speed and the scoring against the original.
9. **Error over a chain of kernels:** the same text through llama.cpp and here, compared layer by layer. Single kernels and the whole model have a reference
   check, what lies between has none.

## Later

In order of promise, after a pass through the sources in `mined.toml` (22 December). Look in `attempts/` first: half of an idea has often been tried.

1. **Make the second and later token rows cheaper; then draft deeper** (now Next 2). A row costs us about 4.0 ms (8.0 for two more, 15.6 for the step), against 1.16 in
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
