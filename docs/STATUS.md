# Where the work stands

Updated 22 December 2026, evening. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700 with Radiance 2.12.0, then a release, v0.1.5, with all
five models remade, checked and benchmarked: the Coder and Flash-Next Q2_0, IQ2_XS, IQ3_XXS and IQ3_S (maintainer, 22 December).

**Now:** 15.6 ms a step with one request at 1K (121 tok/s), 18.4 at 128K (104), 23.7 with two requests (160 in total); v0.1.4 took 19.0, 25.3 and
29.2. Q2_0: 17.1 at 1K (112) and 15.8 at 128K (124). The settings and plugin sources are final for v0.1.5: a change means a new build, every
check and every benchmark again.

## Running

One pack at a time, from one commit: make it on the SSD, compare it with the GGUF, score it, serve it as shipped, benchmark it, copy it over the old one.
Q2_0, IQ2_XS, IQ3_XXS, IQ3_S, then the Coder. `tools/card.sh status` shows what the card is doing.

## Next

1. The figures into RESULTS.md, the front page, the system RAM table and the release notes: every `@@` mark.
2. Package, unpack somewhere new, start a server from it.

## Waiting for the maintainer

Publishing v0.1.5: nothing is merged to `main`, tagged or released before the maintainer's word.

Approved on 22 December: once the Coder's new pack has passed every check, it replaces the old one on the main drive, together with the live
server's plugins and settings. The old pack goes only after the live server has answered from the new one.

Decided on 22 December: `G4R_I8_LEAN`, `G4R_OVERLAP`, `G4R_GV_TIGHT`, `G4R_GV_LOGITS`, `G4R_GV_DOTX` and `G4R_HEAT_DECODE=2` are on by default,
`G4R_GV_W16` off.

## Later

In order of promise, after a pass through the sources in `mined.toml` (22 December). Look in `attempts/` first: half of an idea has often been tried.

1. **Make the second and later token rows cheaper; then draft deeper.** A row costs us about 4.0 ms (8.0 for two more, 15.6 for the step), against 1.16 in
   RadianceDARTree's notes for Flash-Next on two cards. At 639 GB/s its extra experts need at most 1.6. Trace steps of 2 and 4 rows side by side: where
   do the other 2.4 go? Other engines run this model best at depth 3 (39, 44.5, 49.8, 48.4 tok/s at 1-4 on Strix Halo), where the step itself is slower.
2. **MTP up to depth 3 while the head is sure:** `draft-depth: adaptive`, coupled, `draft-depth-max` 3, sweeping `draft-depth-stop` (0.5, 0.7, 0.85, 0.95),
   `-lag` (0, 1) and `-stat` on sampled requests, one and two at once. Radiance multiplies the chain's confidences; Strata tests each draft alone at 0.5,
   and that lost 4.5 % on one of its own cards. The rule may only read earlier drafts, never the one it admits, or sampling goes wrong. Then KL.
3. **The n-gram wait, 1.6 ms a step.** What is known: a GGUF's table is read in place through the page cache, not by Radiance's direct reader, so
   `io_uring` could not have helped; its rows are asked for together (`core/runtime/rowprefetch.h`); locking the whole table in RAM gained only 0.3 % (14
   December), and asking a step ahead lost. So it is probably the hand-over between card and CPU, not the drive. Time the ids' arrival, the lookup and the
   upload apart. **And measure text the server has never seen:** our tests repeat theirs, so its rows are in RAM already, while about half the rows of
   new text are not. If that costs more, turn on the draft pass's hint, which our plugin leaves off for this table as if it were always in RAM.
4. **Kernel arguments in VRAM** (needs resizable BAR; the board's manual lists the BIOS option, the VM part is untried): hipfire measured 3.0-3.3 % on an
   R9700 at 512 to 32K of context. Without it, ask upstream to keep a replayed step's arguments in VRAM.
5. **Prompts:** int8 matrix kernels reached 38-42 of about 55 TOPS on Strix Halo, held back by the scale step, not by memory (RadianceMemory). Work out
   the same two figures for ours. Bigger chunks only on the packs larger than the card: 3072 was slower on the Coder.
6. **Images:** nothing useful in the sources. Time one, small and full size, before deciding anything.

What the sources rule out is in [today's log](worklog/20261222-worklog.md).

- After the release: take out our hyper-connection rows and `G4R_MOE_SPLIT`; the DFlash2 code in `qwen4exp_gguf`; the expert profile on other text; the other three Flash-Next packs, tuned one at a time ([OPTIMISING.md](OPTIMISING.md)).

- NemoChonk-Nano: paused. Its plugin's files aren't ported to 2.12.0, and two of its tensors need a kernel
  ([record](attempts/2026-12-21-nemochonk-nano.md)).
- Read what Radiance changed since 2.9.0 in the kernel files ours came from (`g4r_kernels.hip`, `g4r_hc.hip`): fixes first.
