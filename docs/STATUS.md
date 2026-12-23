# Where the work stands

Updated 23 December 2026, afternoon. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700 with Radiance 2.12.0, then a release, v0.1.5, with all five models remade,
checked and benchmarked.

**Now:** all five are done, from commit `f92870f`, and every check passed. Coder 118.4 tok/s and 156.2 with two requests (v0.1.4: 96.0 and 127.1),
Q2_0 120.0, IQ2_XS 127.3, IQ3_XXS 98.9, IQ3_S 76.6 ([RESULTS.md](RESULTS.md)). The settings and plugin sources are final for v0.1.5: a change means a new
build, every check and every benchmark again.

## Next

1. Package, unpack somewhere new, start a server from it.
2. Resizable BAR: the maintainer turns on Above 4G Decoding on the host; then the Coder measured with the kernel arguments in VRAM and in host memory
   (`RADIANCE_AQL_HOST_KARGS=1`) in one boot, and the other four estimated. v0.1.5 publishes the speeds without it.
3. The Coder's new pack replaces the live one on the main drive, with the live server's plugins and settings (approved 22 December). The old pack
   goes only after the live server has answered from the new one.

## Waiting for the maintainer

Publishing v0.1.5: nothing is merged to `main`, tagged or released before the maintainer's word.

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

- **First after the release:** move `NOTICE.radiance` and `THIRD_PARTY.md` to `third_party/`, with the comments and scripts that name them (it changes the sources, so with the next build).
- After the release: take out our hyper-connection rows and `G4R_MOE_SPLIT`; the DFlash2 code in `qwen4exp_gguf`; the expert profile on other text; the other three Flash-Next packs, tuned one at a time ([OPTIMISING.md](OPTIMISING.md)).

- NemoChonk-Nano: paused. Its plugin's files aren't ported to 2.12.0, and two of its tensors need a kernel
  ([record](attempts/2026-12-21-nemochonk-nano.md)).
- Read what Radiance changed since 2.9.0 in the kernel files ours came from (`g4r_kernels.hip`, `g4r_hc.hip`): fixes first.
