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

- **First after the release: does radiance-ktq's 2048-wave cliff hit our dense kernels?** It found launches of (2048k - 32, 2048k] waves up to 5.3
  times slower and pads past them. Our 10240x2560 dense launch is exactly 5 x 2048. Bench: one block more, nothing else changed.
- **Expert placement for the packs that don't fit the card** (Q2_0, IQ2_XS, IQ3_XXS, IQ3_S): count expert misses a step first. The DeepSeek fork's
  slot counts gained 1.1 % there, but they are constants in Radiance 2.12.0's own source, so trying them means asking upstream, not a setting here.
- **MTP up to depth 3, only where the draft head is sure:** `draft-depth: adaptive` with `draft-coupling: on`, sweeping `draft-depth-stop` (0.5, 0.7,
  0.85, 0.95) on sampled requests, one and two at once. Strata ships this with a stop of 0.5. On 18 December depth 3 tied depth 1 here at the
  default stop, which was never swept; two more token rows cost 10.1 ms then and 8.0 now. Settings only; then KL.
- **Prompts:** work out the compute ceiling, then trace one on Q2_0, which copies more experts. Bigger chunks (`max-num-batched-tokens` 4096) only on the
  packs larger than the card: 3072 was slower on the Coder (19 December). **Images:** time one, small and full size, before deciding anything.
- **The n-gram wait (1.6 ms a step):** `io_uring` changed nothing, so perhaps it isn't the read but the round trip: the CPU can't look a row up until the
  card has given it the token. Test: time the token's arrival, the read and the upload apart. If so, fetch the rows of the draft's likeliest tokens early.
- **Kernel arguments cross the PCIe link at every launch,** because the card's window is 256 MB (no resizable BAR). A refetch cost 0.85 us in a bench,
  so at most about 0.9 ms a step over 1,100 launches. Routes: resizable BAR on the host (the board's
  manual lists the BIOS option it needs; the VM part is untried), or asking upstream to keep a replayed step's arguments in VRAM.
- One launch over two small matrices with the same input and type (the shared expert's gate and up), the kernel otherwise unchanged. Trace first:
  `G4R_OVERLAP` may already hide the cost.

- After the release: take out our hyper-connection rows and `G4R_MOE_SPLIT`; the DFlash2 code in `qwen4exp_gguf`; the expert profile on other text; the other three Flash-Next packs, tuned one at a time ([OPTIMISING.md](OPTIMISING.md)).

- NemoChonk-Nano: paused. Its plugin's files aren't ported to 2.12.0, and two of its tensors need a kernel
  ([record](attempts/2026-12-21-nemochonk-nano.md)).
- Read what Radiance changed since 2.9.0 in the kernel files ours came from (`g4r_kernels.hip`, `g4r_hc.hip`): fixes first.
