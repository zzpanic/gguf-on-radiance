# Where the work stands

Updated 22 December 2026, evening. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700 with Radiance 2.12.0, then a release, v0.1.5, with all
five models remade, checked and benchmarked: the Coder and Flash-Next Q2_0, IQ2_XS, IQ3_XXS and IQ3_S (maintainer, 22 December).

**Now:** about 17.3 ms a step with one request at 1K (109 tok/s) and 23.3 at 128K (83 tok/s), against 19.0 and 25.8 this morning. No build from
this branch is released; v0.1.4 is. The plugin sources are frozen for v0.1.5: a change to them means a new build and every check again.

## On the card, in order

`tools/card.sh status` shows what is running.

1. The Coder with `G4R_I8_LEAN`, `G4R_OVERLAP`, and all the winners together, with and without `G4R_GV_W16`
2. An IQ3_S pack made with an earlier release, on the new plugins
3. The release build's checks (`checks.toml`)
4. The new Q2_0 pack: the same switches and `G4R_GV_DOTX`, speed and KL

## Next

1. IQ2_XS, IQ3_XXS and IQ3_S started once each from the hard disk with the shipped configs, and the system RAM table checked against them.
2. One commit with the final settings; from it, one pack at a time: make it on the SSD, compare it with the GGUF, score it, benchmark it, copy it
   over the old one. Q2_0, IQ2_XS, IQ3_XXS, IQ3_S, then the Coder. Then RESULTS.md, the front page and the `@@` marks in
   [the release notes](releases/v0.1.5.md).
3. Copy the new packs over the old ones on the main drive; the Coder's only with the maintainer's word, together with the live plugins.
4. Package, unpack somewhere new, start a server from it. Publishing is the maintainer's decision.

## Waiting for the maintainer

The Coder's new pack on the main drive with the live plugins, and publishing: each when the runs are done.

Decided on 22 December: `G4R_I8_LEAN`, `G4R_OVERLAP`, `G4R_GV_TIGHT`, `G4R_GV_LOGITS`, `G4R_GV_DOTX` and `G4R_HEAT_DECODE=2` are on by default, `G4R_GV_W16` off.

## Later

- **First after the release: does radiance-ktq's 2048-wave cliff hit our dense kernels?** It found launches of (2048k - 32, 2048k] waves up to 5.3
  times slower and pads past them. Our 10240x2560 dense launch is exactly 5 x 2048. Bench: one block more, nothing else changed.
- **Expert placement for the packs that don't fit the card** (Q2_0, IQ2_XS, IQ3_XXS, IQ3_S): count expert misses a step first. The DeepSeek fork's
  slot counts gained 1.1 % there, but they are constants in Radiance 2.12.0's own source, so trying them means asking upstream, not a setting here.
- One launch over two small matrices with the same input and type (the shared expert's gate and up), the kernel otherwise unchanged. Trace first:
  `G4R_OVERLAP` may already hide the cost.

- After the release: take out our hyper-connection rows and `G4R_MOE_SPLIT`; the DFlash2 code in `qwen4exp_gguf`; the n-gram wait (1.6 ms a
  step); the expert profile on other text; the other three Flash-Next packs, tuned one at a time ([OPTIMISING.md](OPTIMISING.md)).

- NemoChonk-Nano: paused. Its plugin's files aren't ported to 2.12.0, and two of its tensors need a kernel
  ([record](attempts/2026-12-21-nemochonk-nano.md)).
- Read what Radiance changed since 2.9.0 in the kernel files ours came from (`g4r_kernels.hip`, `g4r_hc.hip`): fixes first.
