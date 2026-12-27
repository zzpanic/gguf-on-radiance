# Where the work stands

Updated 27 December 2026. Rewritten as things change; the history is in [worklog/](worklog/).

**Goal:** Flash-Next Coder as fast as possible on one R9700. Since 24 December this is an experiment in kernel tuning: how close to the card's limits can
every kernel of the five models get, within an accuracy budget that may be zero? No release date; a release happens when there is something worth having.

**Now:** v0.1.5 is released, made on 2.12.0 (it runs on 2.12.1 too): Coder 118.4 tok/s and 156.2 with two requests in BetterBench ([RESULTS.md](RESULTS.md)). Branch `final-20261226` is the candidate for v0.1.6, on Radiance 2.13.0 (plugin ABI 53).
Its **B fastest** set is 14-20 % faster than the same build with today's switches with one request, 16 % with two, for a KL of 0.0039 on WikiText-2 ([record](attempts/2026-12-27-fast-set.md)). Four exact extras are on for the Coder.

## Waits for the maintainer

- **v0.1.6, on the KL results:** the faster path on the Coder and IQ3_S, each against its exact kernels, the full BF16 model and llama.cpp on the same steps. Running since 27 December. LiveCodeBench is no longer the
  hold point (maintainer, 27 December); it stays ready and paused. The 8-bit hyper-connections (`RADIANCE_HC_QUANT_E4M3=1`) are in the faster path, and ship or not with it.
- **The accuracy plan** ([79 runs, 11 hours](attempts/2026-12-27-accuracy-by-step.md)): after that decision.

## Next

1. **v0.1.6, being prepared on `release-v0.1.6`:** the faster path is on for the Coder and IQ3_S (maintainer, 27 December) and off for the other three. Left: IQ3_S's and llama.cpp's KL, the checks in `checks.toml` on
   the release build, every config served (IQ3_S's RAM first: the scales take 3 GiB more), BetterBench on v0.1.5 and v0.1.6 on the same day, and the figures marked `@@`.
   **Not in v0.1.6; the next target after it (maintainer, 27 December):** the new kernels for Q2_0, IQ2_XS and IQ3_XXS, written in the cloud (branch `claude/project-thread-s79dai`), tested for speed and for whether they make sense.
2. **`i8` KV on the 132 short texts again:** 24 December's figure and 27 December's contradict each other ([record](attempts/2026-12-24-injection.md)).
3. **The accuracy plan's new injection points:** n-gram layer, linear attention's output, attention's output. Can be written before the plan is run. Two of its runs could test the claim that early layers cost far more than late ones.
4. **`hc_lds_barrier` in `g4r_hc.hip`:** an explicit wait for local memory, as stock 2.13.0 writes it. Only `G4R_HC=1`, `2`, `4`, `5` use it.
5. **IQ3_S's speed is experts copied from RAM, not its kernels** ([SHORTCUTS.md](SHORTCUTS.md)): about 8.5 ms of its 24.2 a step. `G4R_I8_NLP` (exact) is written, not built.
6. **Expert decode of `iq2_xs`, `iq2_xxs` and `iq1_m`,** never tuned, on the quick bench. `G4R_I8_BITS=1` gained nothing served on the Coder; one more served test on IQ2_XS, or it comes out.
7. **Deeper drafts** ([drafting push](attempts/2026-12-24-drafting-push.md)): two drafts with B fastest gave 149 tok/s with one request, against 137 with one.
8. **Error over a chain of kernels:** the same text through llama.cpp and here, compared layer by layer.

## Later

In order of promise, after a pass through the sources in `mined.toml` (22 December). Look in `attempts/` first: half of an idea has often been tried.

1. **Make the second and later token rows cheaper; then draft deeper** (Next 7). A row costs us about 4.0 ms (8.0 for two more, 15.6 for the step), against 1.16 in
   RadianceDARTree's notes for Flash-Next on two cards. At 639 GB/s its extra experts need at most 1.6. Trace steps of 2 and 4 rows side by side: where
   do the other 2.4 go? Other engines run this model best at depth 3 (39, 44.5, 49.8, 48.4 tok/s at 1-4 on Strix Halo), where the step itself is slower.
2. **MTP up to depth 3 while the head is sure:** `draft-depth: adaptive`, coupled, `draft-depth-max` 3, sweeping `draft-depth-stop` (0.5, 0.7, 0.85, 0.95),
   `-lag` (0, 1) and `-stat` on sampled requests, one and two at once. Radiance multiplies the chain's confidences; Strata tests each draft alone at 0.5,
   and that lost 4.5 % on one of its own cards. The rule may only read earlier drafts, never the one it admits, or sampling goes wrong. Then KL.
3. **The n-gram wait:** 0.6 ms a step is left with the scales in RAM (`G4R_NGRAM_SCALES=1`). `G4R_NGRAM_LOG=2` and `tools/profile/ngram_cache_sim.py` say what a cache of whole rows would save; under 0.2 ms at 1 GiB, drop it.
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
