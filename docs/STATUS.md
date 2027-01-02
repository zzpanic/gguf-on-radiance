# Where the work stands

Updated 2 January 2027. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700. Since 24 December this is an experiment in kernel tuning: how close to the card's limits can
every kernel of the five models get, within about KL 0.02 of the exact kernels as guidance? No release date; a release happens when there is something worth having.

**Now:** v0.1.11 (1 January 2027): v0.1.7's plugins on Radiance 2.14.0 (plugin ABI 54), with two drafts a step and `prefix-resume: nearest` in all five Flash-Next configs, all five timed again ([record](attempts/2027-01-01-radiance-settings.md)). Hy4.1-flash is the second model family (56.9 tok/s). Packs are built as they download, each byte once ([RESULTS.md](RESULTS.md), [notes](releases/v0.1.11.md)). The faster path is on for all five Flash-Next packs, within the guidance on accuracy.
The live server still runs v0.1.6, on the Radiance before this one, with the same two settings on the Coder and IQ2_XS.

## Waits for the maintainer

- Nothing on accuracy: about KL 0.02 on long sessions is the maintainer's guidance, not a limit ([KL.md](KL.md#the-total-about-002-as-guidance)). v0.1.6's settings use 0.007 to 0.016, by pack.

## Next

0. A stopped streamed build that carries on; **connect the early expert copies in `hyv4flash_gguf`** (`xp_next`, up to about 1 ms a step, no kernel build, [record](attempts/2026-12-28-reference-mining.md)); the experts at 3 token rows (8 of the 10.4 ms a draft check adds on Hy4.1-flash, [record](attempts/2026-12-28-hy41-flash.md)). The yardstick for KL is llama.cpp on the same file.
1. **Kernel code already written, for the next kernel build** (the maintainer, 29 Dec: no rebuild for v0.1.7). All off by default, each on its own branch; they go into one build, then each is checked, timed and scored alone, and a loser comes out:
   - attention in one launch (`attn-one-launch-20261227`): prompts 1.4 % faster served, KL unchanged ([record](attempts/2026-12-28-prompts-and-copies.md));
   - folded prompt kernels (`prompt-fold-20261227`): dense rows 7 to 21 %, experts 0 to 11 % on the bench ([record](attempts/2026-12-27-fast-set.md#prompt-kernels-with-the-small-scale-folded-into-the-weight-27-dec)); not served or scored;
   - 8-bit prompt experts (`prompt-i8-20261227`): -9 to +57 % on the bench, no pattern; no prompt score yet;
   - the Coder's faster dense forms for IQ2_XS, Q2_0 and IQ3_XXS (`claude/project-thread-s79dai`), five switches, never built ([record](attempts/2026-12-27-other-packs.md));
   - fewer masked loads and the launch-size pad (`claude/project-thread-i34iog`), untimed, likely 0 ([record](attempts/2026-12-25-launch-and-loads.md)); tools rather than speed: errors injected into linear attention's state (`inject-state-20261227`), and gate and up of two types in one layer (`claude/project-thread-ezq3dy`).
2. **What nobody has measured, in this order** (the maintainer, 27 Dec: all of it). Card scripts in `trial/`, outside the repository.
   - **Reading a prompt:** no score covers it. 30 texts against prompts with every matrix output rounded once (`G4R_CR=2`): harmless changes first, then today's kernels, then 8-bit prompt experts (`G4R_WM_I8`, branch `prompt-i8-20261227`).
   - **Steps priced by theory alone:** the n-gram layer, attention's output and its choice of blocks, the experts' sum; each needs an injection point. Linear attention's state is done: f16 is safe, nothing coarser ([record](attempts/2026-12-28-prompts-and-copies.md)).
     Then the own error of Radiance's three: hyper-connections, router, state.
   - **A prompt trace on today's build:** attention's 4.7 s has no floor, and up to 13 % is waiting. It also sizes token pairs for the Coder's sparse prompt rows: past 2,051 tokens each token loads its chosen keys alone, and stock pairs tokens only for groups of 8, not our 12 ([REFERENCES.md](REFERENCES.md#prompt-attention)).
3. **`i8` KV on the 132 short texts again:** 24 December's figure and 27 December's contradict each other ([record](attempts/2026-12-24-injection.md)).
4. **From the mining reports, cheap first** (full list: [SHORTCUTS.md](SHORTCUTS.md#from-others-pull-requests)). *Checks:* the 256-block stall on the bench; 2.14.0's own GGUF prompt kernels against ours; step time from 1 to 8 token rows; two identical requests at 200K. *Small exact speedups:* the experts' sum inside a neighbouring launch; four tiles a block for prompt experts; dense rows from two token rows without shared memory; two cuts in the linear-attention update. *Drafting:* the count from a measured cost table and from recent acceptance.
5. **`hc_lds_barrier` in `g4r_hc.hip`:** an explicit wait for local memory, as stock writes it. Only `G4R_HC=1`, `2`, `4`, `5` use it. In the same file, four bare `blockIdx.y` lines need `g4r_block_y()` ([record](attempts/2026-12-28-reference-mining.md)).
6. **IQ3_S and IQ3_XXS are experts copied from RAM, not their kernels** (measured 30 Dec, [record](attempts/2026-12-30-kernel-assessment.md)): expert kernel proper 3.2–3.6 ms a step on both, up to 6.2 ms (IQ3_S) and 4.6 ms (IQ3_XXS) a step waiting inside the launch. `G4R_I8_NLP` (exact) is written, not built. The copies themselves are parked: the maintainer sees little left to gain on this hardware (28 Dec).
7. **Expert decode of `iq2_xs`, `iq2_xxs` and `iq1_m`,** never tuned, on the quick bench. `G4R_I8_BITS=1` gained nothing served on the Coder; one more served test on IQ2_XS, or it comes out.
8. **Copied drafts are on for the Coder** (up to 3, [record](attempts/2026-12-28-prompts-and-copies.md)), no gain on Hy4.1-flash, not tried on the other four.
   Two drafts a step from the head itself are on since v0.1.11, all five packs; a third gains on agent turns and loses 14 % on chats with two requests ([record](attempts/2027-01-01-night-on-the-card.md#more-than-one-draft-from-the-draft-head)). Open: two requests at once are 6 to 8 % slower than on 28 December on the Coder, IQ2_XS and IQ3_S, with settings, Radiance and voltage all changed between; not taken apart.
9. **The draft head's experts on the card:** on the Coder after a long prompt they are copied on nearly every step, about 0.5 ms ([record](attempts/2026-12-28-prompts-and-copies.md)). First: does a Radiance setting reach it?
10. **Error over a chain of kernels:** the same text through llama.cpp and here, compared layer by layer.

## Later
In order of promise, after a pass through the sources in `mined.toml` (22 December). Look in `attempts/` first: half of an idea has often been tried.

1. **Make the second and later token rows cheaper; then draft deeper** (Next 4 and 8). A row costs us about 4.0 ms (8.0 for two more, 15.6 for the step), against 1.16 in
   RadianceDARTree's notes for Flash-Next on two cards. At 639 GB/s its extra experts need at most 1.6. Trace steps of 2 and 4 rows side by side: where
   do the other 2.4 go? Other engines run this model best at depth 3 (39, 44.5, 49.8, 48.4 tok/s at 1-4 on Strix Halo), where the step itself is slower.
2. **MTP up to depth 3 while the head is sure:** `draft-depth: adaptive`, coupled, `draft-depth-max` 3, sweeping `draft-depth-stop` (0.5, 0.7, 0.85, 0.95),
   `-lag` (0, 1) and `-stat` on sampled requests, one and two at once. Radiance multiplies the chain's confidences; Strata tests each draft alone at 0.5,
   and that lost 4.5 % on one of its own cards. The rule may only read earlier drafts, never the one it admits, or sampling goes wrong. Then KL.
3. **The n-gram wait:** 1.25 ms a step on text never seen, nothing on text seen before. A cache of rows saves nothing: 7 of 107,000 cold reads. Asking for the last token's rows before the draft pass lost 1.6 % on 13 December (`Q4G_NGRAM=ahead`).
4. **Kernel arguments in VRAM** (needs resizable BAR: the host has the room, the card's window is 256 MB; left off for now by the maintainer, a known fixed cost): hipfire measured 3.0-3.3 % on an
   R9700 at 512 to 32K of context. Without it, ask upstream to keep a replayed step's arguments in VRAM.
5. **Prompts:** int8 matrix kernels reached 38-42 of about 55 TOPS on Strix Halo, held back by the scale step, not by memory (RadianceMemory). Work out
   the same two figures for ours. Bigger chunks only on the packs larger than the card ([OPTIMISING.md](OPTIMISING.md)).
6. **Images:** nothing useful in the sources. Time one, small and full size, before deciding anything.

What the sources rule out is in [22 December's log](worklog/20261222-worklog.md). Mined since: [kernel time left on each pack](attempts/2026-12-28-kernel-time-left.md) (first a trace of each), and small exact ideas from [others' code](attempts/2026-12-28-outside-code.md), 0.3-0.7 ms a step together. Bench first: do launches of exactly 256 blocks stall 6-11 us? Every int8 expert launch of Hy4.1-flash has that size in both saved traces, so a trace can't tell; two tests on the Coder say no. The fair target for a further token row is about 2 ms on one card, not 1.16.

- Take out our hyper-connection rows and `G4R_MOE_SPLIT`; the DFlash2 code in `qwen4exp_gguf`; the expert profile on other text; the other three Flash-Next packs, tuned one at a time ([OPTIMISING.md](OPTIMISING.md)).
- NemoChonk-Nano: paused. Its plugin's files aren't ported to 2.12.0, and two of its tensors need a kernel ([record](attempts/2026-12-21-nemochonk-nano.md)).
- Read what Radiance changed since 2.9.0 in the kernel files ours came from (`g4r_kernels.hip`, `g4r_hc.hip`): fixes first. From radiance-ktq's checks, still not ours: `rad-schemas` over our kernels and stock's with 0 disagreements, the packaged tarball tried on the stock image, the sources' hash inside each `.so`.
