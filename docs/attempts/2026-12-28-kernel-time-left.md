# 28 December 2026: kernel time still open on the five packs

The maintainer's ask: are there any savings still to be had in the kernel space, on any of the five models? Worked out in the cloud from the records, with no
card and no build. Out of scope, by the maintainer's decision of 28 December: the experts copied from system RAM over PCIe (parked as hardware-bound), and
fewer or reused experts (turned down). The n-gram rows' wait on the drive and the host's time between steps aren't kernel time either; they are named
once and left out of the sums.

**Sources, newest first.** Every figure says which it comes from.

- *PC, 28 Dec:* the PC's own session messages of today (v0.1.6 build, not pushed): the faster path (n-gram scales in RAM, 8-bit hyper-connections, f16
  linear-attention state) timed on Q2_0 and IQ2_XS; "five of the eight 8-bit dense steps exact again at no cost" with `G4R_GV_I8_WIDE=1`,
  `G4R_GV_TIGHT=2` and `G4R_GV_TIGHT_RPW=1`; the 6-bit hyper-connection check (no group of 16 fits, so it is closed). Read from its messages, not
  from its files: the switch `G4R_GV_I8_WIDE` isn't in any pushed branch.
- *Trace, 26 Dec:* the Coder's B fastest trace, one request, two token rows, 13.6 ms a step ([fast set](2026-12-27-fast-set.md), "kernel time").
- *Map, 27 Dec:* the Coder's steps sorted into exact-only and lossy-allowed (`docs/attempts/2026-12-27-lossy-and-exact.md` on branch
  `claude/project-thread-fcky5r`). It is the Coder's map; the other packs' roles by type aren't recorded, so it is carried over to them as a guess.
- *Packs, 27 Dec:* the coverage review of the other four packs (`quant-coverage/kernel-coverage-by-quant.md` in the shared folder) and the switches
  written for them (`docs/attempts/2026-12-27-other-packs.md` on branch `claude/project-thread-s79dai`, paused by the maintainer). Its per-pack figures
  are **est.** from the Coder's benches, before `G4R_GV_TIGHT` and the faster path, and none of the three packs has been traced.
- [SHORTCUTS.md](../SHORTCUTS.md) and [the reference mining of today](2026-12-28-reference-mining.md) for every candidate's status.

"Open" below means: not served, not queued, not written behind a switch, and not ruled out. "Written" means a switch exists and waits for a build,
a timing or a score. *Exact* = the same bits; *near-exact* = only the order of a sum changes; *lossy* = rounds. Under a budget of zero only exact counts.

## The short answer (28 Dec)

Outcome: Some is left, but less than it looks: most of the time above the floors is either already written behind switches waiting for a card run, or has no known cure. New, unwritten kernel work adds up to about 0.4-0.9 ms a step on the Coder and IQ3_S, all exact or near-exact; the biggest single piece is IQ2_XS's dense iq4 rows, up to about 1.8 ms est., and it is written (`claude/project-thread-s79dai`)

- **The Coder and IQ3_S** (the same kernels): about 3.3 ms a step of kernel time sits above the floors. About 0.3-0.6 ms of it is covered by
  written switches (`G4R_GV_HOLD`, `G4R_GV_W16=2`). Ideas not yet written add about 0.4-0.9 ms between them, each 0.05-0.3 ms. About 1-1.5 ms more,
  mostly in the routed experts at two token rows and in launch costs, has no candidate today: the first needs a trace to say why, the second resizable
  BAR (parked by the maintainer) or Radiance's own code.
- **IQ2_XS, Q2_0 and IQ3_XXS:** their biggest kernel gaps are the dense types the Coder hardly has (iq4_xs and iq4_nl, q3_K, iq3_s) and their output
  layers. All but the output layers are covered by the five switches written on 27 December, never built. About 1.5-2.6 ms a step each, est.
- **Biggest single piece:** IQ2_XS's 1,216 MiB of dense iq4 rows, up to about 1.8 ms of a 15.6 ms step (est.). Then Q2_0's 476 MiB of dense q3_K,
  about 1.1 ms of 14.4. Both are written; the first exact switch for each may lose on registers, and the int8 one rounds.
- **Prompts are the largest gap by ratio:** on the Coder at 135K the expert kernels take 13.2 s against a floor of 3.6, the dense rows 11.7 against
  4.5. The exact items there are small (2-4 %, part-full tiles up to about 2.6 s); the big one, int8 matrix cores, rounds, and another project found
  its exact form slower on this card.
- **The first step for all of it is a trace,** one boot each of IQ2_XS, Q2_0 and IQ3_XXS with v0.1.6, and one of the Coder's routed experts at two
  token rows. No build, no score; the maintainer's call.

## The Coder, and IQ3_S with it (28 Dec)

Outcome: About 3.3 ms above the floors in kernels; 0.3-0.6 written, 0.4-0.9 open in small exact pieces, about 1-1.5 without a candidate

IQ3_S has the Coder's type in every tensor, so every row here applies to it as well, in the same ms; its step is longer because of the expert copies
(out of scope). Times: *trace, 26 Dec* (B fastest, 13.6 ms). Floors and class: *map, 27 Dec*. v0.1.6 changes some of these rows (TIGHT=2 and RPW at
three and four rows, five dense steps back to exact, *PC, 28 Dec*); none has been re-traced.

| Part | ms now | Floor | Left | Already covered | Still open (not written) | Class by the map |
|---|---|---|---|---|---|---|
| Routed experts: gate and up, silu, down, gather | 2.12 + 0.11 + 1.77 + 0.18 | 2.5-3.0 | 1.1-1.6 | int8 inputs, served; `G4R_DOWN_RGPI=50`, served; `G4R_I8_BITS` gave 0 served; `G4R_I8_NLP` written (about 0: iq4_nl downs already at memory speed) | 2-byte grid entries for iq2_s, about 0.05; the combine over more blocks, under 0.1 (Strata #11923). **About 1 ms with no candidate:** the bench puts these types at 91-100 % of memory speed at four tokens, yet the trace at two rows takes 4.2 ms against 2.5-3.0 | lossy allowed, its lever spent; the rest exact |
| Output projections, both kinds | 1.61 | 0.93 | 0.68 | int8 inputs, served; `G4R_GV_HOLD=2` written, untimed (0.3-0.6 est., but 199-202 VGPRs); `G4R_GV_W16=2` written, not built (two requests) | dense rows sharing an input in one persistent launch, decoded once (project-maya #1413): 0.1-0.5, 0.1 likely | int8 past layer 16 only; exact before |
| Linear attention: qkv, gate | 1.30 + 0.70 | 1.11 + 0.60 | 0.29 | as the row above | as the row above (the 12 same-type `qkv` pairs) | exact in layers 0-15 |
| Linear attention: update and regroup (stock) | 0.41 + 0.08 | 0.35 (0.18 in f16) | 0.2-0.3 | f16 state in v0.1.6's faster path (rounds); the GGUF-order update gave nothing served | two workgroups a head, Radiance's VS form: up to half the update, unmeasured | exact only |
| Shared expert (iq4_xs) | 0.47 | 0.23 | 0.26 | `G4R_GV_HOLD` covers iq4_xs (written); int8 iq4 rows judged at 0.05 ms, below noise | inside the routed launch at its own type (ExLlamaV3 #627): 0.1-0.2 | exact only; the fold is near-exact |
| Router and expert glue | 0.29 + launches | 0.10 | about 0.2 after launches, 0.7 with them | folds into neighbours lost (B3-B5, B13) | router, top-k and plan in one launch (Strata 10818): about 0.1, Radiance's code | exact only |
| Small bf16: `ssm_ab`, `qsa_qk`, `ple` (stock) | 0.39 | 0.20 | 0.2, nearly all launches | | `ssm_ab` inside the update's prologue: 0.1-0.15 | exact if the split is kept |
| Hyper-connections (stock, 8-bit) | 0.75 + 0.24 | 1.0 | none | 8-bit weights in v0.1.6; the 6-bit exact form closed today (*PC, 28 Dec*: no group fits) | one fence and one atomic a block (ExLlamaV3 #755): small | lossy now; at its floor |
| Attention: index, q, k, v, core | 0.17 + 0.39 + 0.27 | 0.06 + 0.45 + ? | about 0.1 | | launches in Radiance's code, under rule 10 | exact only |
| Output layer | 0.84 | 0.82 | 0.02 | finished | the greedy-only screen (Strata #11966) helps no sampled request | exact only |
| Draft head | 0.57 | 0.40 | 0.17 | rescored 2-bit head, served: finished | | |

**Left out of the sums, not kernels:** the n-gram rows' wait, 0.6 ms (the drive; a row cache is being measured first), and the host between steps,
0.2 ms (resizable BAR, parked).

**Each further token row** (two requests, or a deeper draft) costs about 4.0 ms; the dense arithmetic is 1.3 of it against a floor of 0.3-0.5
([drafting push](2026-12-24-drafting-push.md)). `G4R_GV_TIGHT=2` and `RPW` are in v0.1.6; `G4R_GV_W16=2` is written. Nothing else is open there.

**Sum:** about 12.6 ms of kernels against about 9.3 of floors, so about 3.3 ms. Written: 0.3-0.6. Open: about 0.4-0.9 (the column above, likely
ends). Without a candidate: the routed experts' 1 ms, and about 0.5 of launch costs, of which resizable BAR might take 0.3-0.5 (est., never measured here; below).

## IQ2_XS, Q2_0 and IQ3_XXS (28 Dec)

Outcome: Each has about 1.5-2.6 ms a step of kernel gaps est., nearly all in dense types the Coder hardly has, and all but the output layers written behind switches never built

Step times with v0.1.6's faster path (*PC, 28 Dec*, short prompt, one request): IQ2_XS 15.6 ms (120 tok/s), Q2_0 14.4 ms (132 tok/s); IQ3_XXS was
being timed (v0.1.5: 98.9 tok/s). All three are larger than the card, so a share of each step is expert copies (out of scope). Gaps: *Packs, 27 Dec*,
est., before `G4R_GV_TIGHT` and the faster path.

| Pack | Part | Gap, est. | Covered by (all written, off, not built) | Open | Exact or lossy |
|---|---|---|---|---|---|
| IQ2_XS | dense iq4_xs and iq4_nl, 1,216 MiB | up to 1.8 | `G4R_GV_HOLD` (may lose on registers), `G4R_GV_XS12` (served, never timed here); `G4R_GV_I8X=iq4_xs,iq4_nl` | | HOLD and XS12 exact; I8X lossy, and allowed by the map only on output projections past layer 16, not on early `qkv` or the shared expert |
| IQ2_XS | experts iq2_xxs (11 layers) and iq1_m (3) | 0.23 | `G4R_I8_BITS` (its last served test), `G4R_I8_XXS` to re-time ours against stock | 2-byte grid entries, 0.1-0.2; expert decode with no barrier in the loop | exact |
| IQ2_XS | dense iq3_s, 157 MiB | 0.4 | `G4R_GV_HOLDX`, `G4R_GV_UNI`; `G4R_GV_I8X=iq3_s` | | exact; I8X lossy |
| IQ2_XS | output layer iq4_xs, 322 MiB | 0.2 | pair form served, never timed on this pack | a timing first; then exact work only | exact only |
| Q2_0 | dense q3_K, 476 MiB | 1.1 | `G4R_GV_HOLDX`, `G4R_GV_UNI`; `G4R_GV_I8X=q3_K` | | exact; I8X lossy |
| Q2_0 | dense iq4_xs and iq4_nl, 424 MiB | 0.6 | as IQ2_XS | | as IQ2_XS |
| Q2_0 | output layer q5_K, 417 MiB | 0.3 | pair form served, 71 % of memory speed on the bench at two rows | exact work only, as on the Coder | exact only |
| Q2_0 | dense q2_0, 63 MiB | 0.2 | `G4R_GV_HOLDX`, `G4R_GV_UNI`; `G4R_GV_I8X=q2_0` | | exact; I8X lossy |
| Q2_0 | experts, all q2_0 | none | at memory speed on the bench | | |
| IQ3_XXS | dense iq4, 409 MiB | 0.6 | as IQ2_XS | | as IQ2_XS |
| IQ3_XXS | dense iq3_s, 125 MiB | 0.35 | as IQ2_XS | | as IQ2_XS |
| IQ3_XXS | output layer q5_K | 0.3 | as Q2_0 | as Q2_0 | exact only |
| IQ3_XXS | experts iq2_xs (10 layers) and iq2_xxs (9) | 0.25 | as IQ2_XS | as IQ2_XS | exact |
| IQ3_XXS | dense K-quants, 1,244 MiB | | int8 rows served; five of the eight steps back to exact in v0.1.6 at no cost (*PC, 28 Dec*) | | lossy where still int8 |

**Not checked:** which role has which type in these packs (`tools/roles.py` on `rad-info -v`, step 1 of the 27 December run sheet). It decides where the
int8 rows would land, and so what the map allows. The gaps are the Coder's bench shares applied to these bytes; a trace of each pack replaces them.

## Prompts (28 Dec)

Outcome: The largest gap by ratio, but the exact items are small; the big lever rounds and may not pay on this card

Coder at 135K tokens, about 42 s in all ([SHORTCUTS.md](../SHORTCUTS.md)): experts 13.2 s against a floor of 3.6, dense 11.7 against 4.5,
hyper-connections 3.8 against 1.0.

| Candidate | Class | Status | Most |
|---|---|---|---|
| No early weight reads (`G4R_WM_PREFETCH=0`, and `G4R_WM_NOPF_TYPES` for the other packs' types) | exact | written | 2-4 % of the expert kernels (bench) |
| Tiles left part-full by skewed routing | exact | open | up to about 2.6 s at 135K |
| f16 scales by the conversion instruction | exact | open | a few per cent, and power |
| Our own prompt kernels for iq3_xxs and iq2_xxs experts (stock's run today: IQ3_XXS 15 layers, IQ2_XS 11) | exact | open, days of work | unknown: time those packs' prompts first |
| Int8 matrix cores, experts and dense | lossy | open | Strata +16-20 % on IQ3 packs; RDNA boosts found its exact int8 form for K-quant dense 0.3-6.1 % slower on gfx1201 |
| Bigger prompt chunks | exact (settings) | done in v0.1.6 where they passed: IQ3_XXS 4,096, IQ2_XS 4,096 (+38 %), IQ3_S 3,072 (*PC, 28 Dec*) | |

## What was counted as covered (28 Dec)

Outcome: Served, in v0.1.6, written, or ruled out: listed so the coverage can be checked

- **Served before v0.1.6, all five packs:** int8 experts (`G4R_I8`, `LEAN`, `HOLD=3`, `WIDE`, `TRI`), the dense pair forms (`FACT=2`, `IQ4DOT`,
  `DOTX`, `LOGITS`, `TIGHT=1`), int8 dense rows (`G4R_GV_I8=4`, q4_K-q6_K), `PAD`, `FENCE`, `XS12`, `DOWN_RGPI=50`, draft rescoring, `OVERLAP`, `K56`.
- **In v0.1.6 (*PC, 28 Dec*, not pushed):** the faster path (n-gram scales in RAM, 8-bit hyper-connections, f16 state) on all five; `G4R_GV_TIGHT=2`,
  `RPW=1` and `I8_WIDE` putting five dense steps back to exact; bigger prompt chunks where they passed; copied drafts on the Coder.
- **Written, waiting for a card run:** `G4R_GV_HOLD`, `G4R_GV_W16=2`, `G4R_I8_NLP`, `G4R_I8_BITS` (last test on IQ2_XS), `G4R_WM_PREFETCH=0`; on branch
  `claude/project-thread-s79dai` `G4R_GV_I8X`, `G4R_GV_HOLDX`, `G4R_GV_UNI`, `G4R_WM_NOPF_TYPES`, `G4R_I8_XXS`; `G4R_TOPK` (turned down).
- **Ruled out:** our hyper-connection rows against stock's; the 6-bit exact hyper-connection form (no group fits, *PC, 28 Dec*); folds that add registers
  (B3-B5, B8, B13); non-temporal reads; int8 iq4_xs experts (KL 0.055); int4 inputs; 2-byte grids for iq3_s and iq3_xxs; signs on the activation;
  24-bit multiplies; several wave sums at once; anything that rounds in the output layer; narrower inputs for experts and output projections (they wait
  on memory); the tricks listed under "Software tricks" in [SHORTCUTS.md](../SHORTCUTS.md).
- **Out of scope here:** expert copies from RAM and everything about placement and prefetch; fewer or reused experts; the n-gram wait; resizable BAR.

## Resizable BAR and the launch cost (28 Dec)

Outcome: Never measured on this card: BAR has stayed at 256 MiB in every served run, so nobody knows whether a launch gets cheaper with it. The 0.3-0.5 ms figure is hipfire's 3 % applied to our step, not a measurement

The maintainer's follow-up: is the kernel launch penalty the same with resizable BAR as before?

- **Served today:** no BAR. Every recorded run is in a QEMU guest with a 256 MiB window ([RESULTS.md](../RESULTS.md)), and Radiance then keeps kernel
  arguments in host memory and leaves chaining off; we force chaining on with `RADIANCE_AQL_HOST_CHAIN=1` (served, 11 % faster at depth 0, 12 Dec).
  The host was looked at on 23 December, read only: it boots UEFI and the card offers a 32 GB BAR, but Above 4G Decoding and the VM's window were
  never changed (worklog of 23 Dec); the maintainer has left it off since. Nothing in the PC's messages of 28 December says it changed.
- **What was measured, all with BAR off:** a launch costs 5-6 us before it moves a byte ([LESSONS.md](../LESSONS.md)); dependent tiny kernels 2.9 us
  apart in a HIP microbench, the same with `HIP_FORCE_DEV_KERNARG` 0 or 1, and 0.85 us more a kernel when its arguments are fetched again after a flush
  ([levers, R1](2026-12-19-levers.md)). That microbench used HIP's own launch path, not Radiance's, and forcing device arguments through a 256 MiB window
  is not the same as resizable BAR, so it doesn't answer the question.
- **What the 0.3-0.5 ms rests on:** hipfire measured 3.0-3.3 % on an R9700 at 512 to 32K of context with arguments in VRAM (theirs); 3 % of 13.6-15.5 ms
  is 0.4-0.5 ms. Spread over about 1,048 launches a step, that would be about 0.3-0.5 us less a launch: less than a tenth of the 5-6 us. So **expected:
  the launch penalty mostly stays; only the argument fetch over PCIe goes.** An estimate, not a result.
- **What it does to the figures above:** of the Coder's 1-1.5 ms "no candidate", about 0.5 is launch cost. Resizable BAR would be the candidate for
  0.3-0.5 of it (est.), a host setting with no accuracy cost and no kernel work; the rest of the launch cost stays, and the routed experts' 1 ms is untouched.
  The same holds for every pack: they launch the same kernels.
- **The run that settles it:** with Above 4G Decoding on and the VM's window enlarged (the maintainer's step), one boot of the Coder with arguments in
  VRAM against `RADIANCE_AQL_HOST_KARGS=1` (arguments back in host memory), as an A/B of several rounds, plus one trace of each to read the gap between
  launches. Before that boot: read stock 2.13's `aql.cpp` for the HDP flush readback and the order of replayed packet headers (RadianceTP4-Lab's fixes),
  and note the host's amdgpu version, since resizable BAR on amdgpu older than 7.3.8 has a stale-TLB bug (Strata #11835; 27 Dec review). A replayed step
  that reads arguments before they land would show as rare wrong text, so the A/B checks text as well as time.

## What it would take (28 Dec)

Outcome: One trace each first; then the paused three-pack build, which already holds most of the written forms

1. **Traces, no build, no score:** one boot each of IQ2_XS, Q2_0 and IQ3_XXS on v0.1.6, kernel by kernel against the bytes, to replace the est.
   figures above; and the Coder's routed experts at two token rows, launch by launch, to find where its 1 ms goes.
2. **The paused three-pack branch** (`claude/project-thread-s79dai`): its run sheet's role list, build, benches and served timings. Exact forms first
   (`HOLD`, `HOLDX`, `UNI`, `XS12`); `G4R_GV_I8X` only after `roles.py` shows which roles the map lets it touch, iq4_xs scored alone first.
3. **The Coder's written forms:** `G4R_GV_HOLD` on the bench with its register count, `G4R_GV_W16=2` built and timed with two requests.
4. **New code, smallest first by cost:** `ssm_ab` in the update's prologue and two workgroups a head (stock kernels taken into the plugin, or upstream);
   the shared expert inside the routed launch; the persistent shared-input dense launch. Each is 0.1-0.3 ms.
