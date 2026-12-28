# Where the work stands

Updated 29 December 2026. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700. Since 24 December this is an experiment in kernel tuning: how close to the card's limits can
every kernel of the five models get, within about KL 0.02 of the exact kernels as guidance? No release date; a release happens when there is something worth having.

**Now:** v0.1.6 is released (28 Dec), on the Radiance before this branch's (ABI 53): Coder 139.4 tok/s and 186.6 with two requests in BetterBench, v0.1.5 124.4 and 163.2 the same day ([RESULTS.md](RESULTS.md),
[notes](releases/v0.1.6.md)). The faster path is on for all five packs, within the guidance on accuracy.

## Waits for the maintainer

- **Streamed packs, the PC run** (the maintainer, 29 Dec: streaming is the usual way a pack is built): `tools/wstream.py build PACK` is written and passes on made-up data in the cloud; its [run sheet](attempts/2026-12-29-streamed-packs.md#run-sheet-for-the-pc) streams Hy4.1-flash IQ2_XXS and compares it with the local pack. No card.
- **Nothing on accuracy:** about KL 0.02 on long sessions is the maintainer's guidance, not a limit ([KL.md](KL.md#the-total-about-002-as-guidance)). v0.1.6's settings use 0.007 to 0.016, by pack.

## Next

0. **Hy4.1-flash IQ2_XXS, the next model** (the maintainer, 28 Dec; branch `hy41-20261228`, kept in the private repository): it answers, 20.3 ms a step against a floor of 11.9, a 16,000-token prompt at 1,420 tok/s, KL against llama.cpp 0.0023 on chat, and on raw text no further off than llama.cpp is from itself ([record](attempts/2026-12-28-hy41-flash.md)).
   Its draft model works (66.8 tok/s with 2 drafts, 51.4 without), and so do pictures, with the tower in RAM. The yardstick is llama.cpp on the same file (the maintainer, 29 Dec). The maintainer skips the hidden-code test (29 Dec). Next: the experts at 3 token rows (8 of the 10.4 ms a draft check adds). On this branch it runs on Radiance 2.14.0 (ABI 54) with the same text and speed, drafting with upstream's own code; released and served models stay where they are. ISTA's other three builds: only `q2_K` lacked a kernel, now written for Q2_K_XL and Q3_K_S behind `G4R_Q2K=1`, not yet on a card (its [run sheet](attempts/2026-12-28-hy41-flash.md#run-sheet-for-the-card)); RAM for each in [SERVE.md](SERVE.md#hy41-flash-istas-four-builds).
1. **After v0.1.6: attention in one launch and the folded prompt kernels** (branches `attn-one-launch-20261227`, `prompt-fold-20261227`): written and benched; a full build, a KL score and a served timing are left.
2. **What nobody has measured, in this order** (the maintainer, 27 Dec: all of it). Card scripts in `trial/`, outside the repository.
   - **Reading a prompt:** no score covers it. 30 texts against prompts with every matrix output rounded once (`G4R_CR=2`): harmless changes first, then today's kernels, then 8-bit prompt experts (`G4R_WM_I8`, branch `prompt-i8-20261227`).
   - **Steps priced by theory alone:** the n-gram layer, attention's output and its choice of blocks, the experts' sum; each needs an injection point. Linear attention's state is done: f16 is safe, nothing coarser ([record](attempts/2026-12-28-prompts-and-copies.md)).
     Then the own error of Radiance's three: hyper-connections, router, state.
   - **A prompt trace on today's build:** attention's 4.7 s has no floor, and up to 13 % is waiting.
3. **`i8` KV on the 132 short texts again:** 24 December's figure and 27 December's contradict each other ([record](attempts/2026-12-24-injection.md)).
4. **8-bit dense inputs only at qkv, gate and q** ([record](attempts/2026-12-27-skill-trial.md)): built, no time lost, 0.12 ms a step gained with two requests. On in v0.1.6 (`G4R_GV_I8_WIDE`, `G4R_GV_TIGHT=2`,
   `G4R_GV_TIGHT_RPW`): about 0.010 KL on long sessions instead of 0.0128.
5. **`hc_lds_barrier` in `g4r_hc.hip`:** an explicit wait for local memory, as stock 2.13.0 writes it. Only `G4R_HC=1`, `2`, `4`, `5` use it.
6. **IQ3_S's speed is experts copied from RAM, not its kernels** ([SHORTCUTS.md](SHORTCUTS.md)): about 8.5 ms of its 24.2 a step. `G4R_I8_NLP` (exact) is written, not built. The copies themselves are parked: the maintainer sees little left to gain on this hardware (28 Dec).
7. **Expert decode of `iq2_xs`, `iq2_xxs` and `iq1_m`,** never tuned, on the quick bench. `G4R_I8_BITS=1` gained nothing served on the Coder; one more served test on IQ2_XS, or it comes out.
8. **Copied drafts are on for the Coder** (up to 3, [record](attempts/2026-12-28-prompts-and-copies.md)), not tried on the other four.
   Deeper drafts from the head itself stay off: a second one must be accepted 58 % of the time and gets 61 % on sampled text ([drafting push](attempts/2026-12-24-drafting-push.md)).
9. **The draft head's experts on the card:** on the Coder after a long prompt they are copied on nearly every step, about 0.5 ms ([record](attempts/2026-12-28-prompts-and-copies.md)). First: does a Radiance setting reach it?
10. **Error over a chain of kernels:** the same text through llama.cpp and here, compared layer by layer.

## Later

In order of promise, after a pass through the sources in `mined.toml` (22 December). Look in `attempts/` first: half of an idea has often been tried.

1. **Make the second and later token rows cheaper; then draft deeper** (Next 7). A row costs us about 4.0 ms (8.0 for two more, 15.6 for the step), against 1.16 in
   RadianceDARTree's notes for Flash-Next on two cards. At 639 GB/s its extra experts need at most 1.6. Trace steps of 2 and 4 rows side by side: where
   do the other 2.4 go? Other engines run this model best at depth 3 (39, 44.5, 49.8, 48.4 tok/s at 1-4 on Strix Halo), where the step itself is slower.
2. **MTP up to depth 3 while the head is sure:** `draft-depth: adaptive`, coupled, `draft-depth-max` 3, sweeping `draft-depth-stop` (0.5, 0.7, 0.85, 0.95),
   `-lag` (0, 1) and `-stat` on sampled requests, one and two at once. Radiance multiplies the chain's confidences; Strata tests each draft alone at 0.5,
   and that lost 4.5 % on one of its own cards. The rule may only read earlier drafts, never the one it admits, or sampling goes wrong. Then KL.
3. **The n-gram wait:** 1.25 ms a step on text never seen, nothing on text seen before. A cache of rows saves nothing: 7 of 107,000 cold reads. Asking for the last token's rows before the draft pass lost 1.6 % on 13 December (`Q4G_NGRAM=ahead`).
4. **Kernel arguments in VRAM** (needs resizable BAR: the host has the room, the card's window is 256 MB; left off for now by the maintainer, a known fixed cost): hipfire measured 3.0-3.3 % on an
   R9700 at 512 to 32K of context. Without it, ask upstream to keep a replayed step's arguments in VRAM.
5. **Prompts:** int8 matrix kernels reached 38-42 of about 55 TOPS on Strix Halo, held back by the scale step, not by memory (RadianceMemory). Work out
   the same two figures for ours. Bigger chunks only on the packs larger than the card (Next 8).
6. **Images:** nothing useful in the sources. Time one, small and full size, before deciding anything.

What the sources rule out is in [22 December's log](worklog/20261222-worklog.md). Mined since: [kernel time left on each pack](attempts/2026-12-28-kernel-time-left.md) (first a trace of each), and small exact ideas from [others' code](attempts/2026-12-28-outside-code.md), 0.3-0.7 ms a step together. Bench first: do launches of exactly 256 blocks stall 6-11 us? Every int8 expert launch of Hy4.1-flash has that size in both saved traces, so a trace can't tell; two tests on the Coder say no. The fair target for a further token row is about 2 ms on one card, not 1.16.

- Take out our hyper-connection rows and `G4R_MOE_SPLIT`; the DFlash2 code in `qwen4exp_gguf`; the expert profile on other text; the other three Flash-Next packs, tuned one at a time ([OPTIMISING.md](OPTIMISING.md)).

- NemoChonk-Nano: paused. Its plugin's files aren't ported to 2.12.0, and two of its tensors need a kernel ([record](attempts/2026-12-21-nemochonk-nano.md)).
- Read what Radiance changed since 2.9.0 in the kernel files ours came from (`g4r_kernels.hip`, `g4r_hc.hip`): fixes first.
