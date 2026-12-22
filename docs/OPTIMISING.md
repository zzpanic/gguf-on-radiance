# Optimising a model: rules and passes

How to make a model fast here, in order. [NEW-KERNELS.md](NEW-KERNELS.md) holds the detail: the card's limits, what won, what lost. This page
says when to use it.

The general method comes from the [inference-optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT, Sybil Solutions contributors), a hill-climbing
method for any model server. Rules 2, 3, 4 and 10 follow it: ceiling first, cheapest lever first, one change with controls on both
sides, stop after three misses. The passes are its loop, split up for this repository; the rest is our own experience.

## Rules

1. **Right before fast.** A change gives the same bits, or its difference is measured and written down. A sudden big win is a bug until shown otherwise.
2. **Know the ceiling first.** Work on whatever has the most time to give back: time a step, minus its floor. Not on what is most interesting.
3. **Cheapest first.** Where things sit in memory, then settings, then kernels. A kernel costs days and then upkeep.
4. **One change at a time,** switchable, both forms from one build, with a control on each side.
5. **A bench can reject a change; only the server can accept it.** Several 0.1-0.3 ms bench wins vanished when served.
6. **Measure what people will run.** The model's own shapes, weights not already in cache, sampled text as well as greedy, full context as well as short.
7. **Nothing carries over.** A setting tuned for one model, pack or Radiance version is a first guess for the next.
8. **Every win has to pay its upkeep.** A switch, a kernel or a copied file is checked again at every Radiance version. If stock is as
   fast, use stock. If a form loses, take it out of the source: a switched-off kernel is still compiled, in a build that already takes 40 minutes.
9. **Write down what lost, and why.** Reopen it only for a new fact, as with the output-layer screen: dropped for want of an exact limit,
   reopened when one turned up.
10. **Know when to stop.** Below about 0.1 ms a step is noise. A kernel within a few per cent of its floor is finished. Three misses in
    a row end a pass.
11. **Search before you build.** Someone has probably hit a hard bottleneck before and written it down. Before a new kernel or a long test, read,
    in this order: `docs/attempts/`, the source comments of the kernel you want to beat, the repositories in `mined.toml` (new commits
    first), then the web. Check each claim on our own trace: a note can be true and still not be our problem. Record what was searched.

## Passes

Finish one before starting the next: each changes what the later ones should choose. Each ends with something written down.

| Pass | Question | Do | Finished when |
|---|---|---|---|
| **0. Works** | Is the output right, and good enough to be worth speeding up? | Kernels against llama.cpp, text, a code found at full context, KL against the original | All right, KL known, baseline speed recorded |
| **1. Ceiling** | Where does a step's time go, and how low could it be? | Bytes a token, PCIe reads, a floor for each kernel, one profile | A table: part, time, floor, launches, most it could save |
| **2. Placement** | Is the right data on the card? | KV type, what leaves the card, which experts stay, at short **and** full context | No cheaper way to cut PCIe reads is left |
| **3. Settings** | What suits this model? | Draft depth and coupling, the kernel switches, prompt batch, requests at once | Each chosen by a served test |
| **4. Kernels** | Which kernels are furthest from their floor? | Missing fast paths first, then the largest entry in pass 1's table | What is left is near its floor, or not worth a pass |
| **5. Between kernels** | What is lost in the gaps? | Chaining, launches, waits on the host | Gaps explained. Expect little: merging mostly lost here |
| **6. Settle** | Did passes 4 and 5 change the best settings? | Repeat pass 1's profile and pass 3 | Nothing moves |
| **7. Qualify** | Would we ship it? | Clean build, full context, several requests, a long run, KL again if any bits changed | Results and limits written down, losing switches removed |

Go back when a fact changes: a different pack returns to pass 0, more context or less RAM to pass 2.

## When Radiance changes

Maintenance is a short run of the same passes, after the steps in [ABI-REBASE.md](ABI-REBASE.md):

- **Pass 0:** same answers, same checksums for kernels we didn't touch, same draft acceptance or a reason for the change.
- **Pass 1:** profile again. Has stock caught up with one of our kernels? Then remove ours (rule 8).
- **Pass 3:** only the settings whose code changed.
- **Pass 7:** before anything ships.
- **Re-time every kernel of ours that outranks a stock one** (a higher priority for the same op, type and rows) against the new
  stock kernel. Radiance's pull requests say what changed; many are "closed" because they were merged by hand. Missed for `hc` at
  2.10-2.12: stock gained matrix-core forms for the Coder's shape while our 2.9.0 copy kept serving. The overlaps at 2.12.0:
  `hc_read` / `hc_write_read` (being timed), `q5_K` and `q6_K` dense rows (`G4R_GV_K56`; timed on 2.12.0, ours wins), `iq3_xxs` and
  `iq2_xxs` experts at 1-4 rows (`g4r_moe_xxs_gemv`; stock's changed, **not re-timed**; `iq3_xxs` is 17 of the Coder's 48 layers), `iq4_nl` prompt rows
  (stock's matrix-core kernel still leaves that type out).

## Where each model is (21 December 2026)

| Pass | Flash-Next and the Coder | NemoChonk-Nano IQ2_XS |
|---|---|---|
| 0 | Right. **KL not measured** | Kernels right at its shapes. Model not run yet. **KL not measured: do it first,** a 2-bit pack by others was called too lossy |
| 1 | Profiled (attempts README, "Step 1's table, corrected"): a step's floor is 8.4-9.9 ms of 18.5. Largest gap: stock's dense `q6_K`/`q5_K` rows, 2.0 ms and most of the idle; then experts, our dense rows (1.3) and `hc` (1.0) | Worked out on paper; expert kernels benched (1.9 ms a token, under 0.4 to gain) |
| 2 | **Open at long context:** 18.8 ms a step at 1K, 29.6 at 246K | Open: likely the largest lever |
| 3 | Done on the Coder. The draft head's norm is grouped again (Radiance 2.12.0 reverted 2.11.0's flat norm for lost acceptance, upstream issue #1469); the `G4R_MTP_GROUPED_NORM` switch is gone. Open: the Coder's acceptance on 2.12.0 against the 2.11.0 runs | Open: draft depth first |
| 4 | Expert kernels done. Open: dense rows (51-64 % of bandwidth), the fixed LDS variable, `iq4_xs` experts | Later. Idle lanes in the up kernels are known |
| 5 | Done: merging lost | - |
| 6, 7 | v0.1.3 shipped; v0.1.4 waits on its notes | - |

**Next, after the Coder's pass (22 Dec):** tune the four unpruned Flash-Next packs (IQ3_S, IQ3_XXS, IQ2_XS, Q2_0), each from Pass 1.
The Coder's switches are a first guess there (rule 7), and these packs keep more experts in host memory. Start with the `iq3_xxs` /
`iq2_xxs` expert kernels against stock 2.12.0's.

### What each Flash-Next pack asks of the kernels (22 Dec, from the packs' own tables)

MiB read a step. Dense and `hc` rows are read once whatever the token rows; experts are for one token row (top 10 of each layer), and
a second row adds between none and all of that again. Floors at the measured 639 GB/s.

| | Coder | IQ3_S | IQ3_XXS | IQ2_XS | Q2_0 |
|---|---|---|---|---|---|
| Experts, one row | 979 | 979 | 846 | 725 | 657 |
| gate and up, layers | iq2_s 20, iq3_xxs 17, iq3_s 10, iq4_xs 1 | same | iq3_s 13, iq2_s 10, iq2_xs 10, iq2_xxs 9, iq3_xxs 6 | iq2_s 34, iq2_xxs 11, iq1_m 3 | q2_0 48 |
| down, layers | iq4_nl 39, q2_0 9 | same | q2_0 30, iq4_nl 18 | q2_0 48 | q2_0 48 |
| Dense q4_K, q5_K, q6_K (`FACT`) | 1814 | 1814 | 1244 | 90 | 382 |
| Dense iq4_xs, iq4_nl (`IQ4DOT`) | 203 | 203 | 409 | 1216 | 424 |
| Dense with no pair form | 2 | 2 | iq3_s 125 | iq3_s 157 | **q3_K 476**, q2_0 63 |
| Output layer | q6_K 497 | q6_K 497 | q5_K 417 | iq4_xs 322 | q5_K 417 |
| `hc` (bf16) and draft head | 1390 | 1390 | 1390 | 1390 | 1390 |
| Floor, ms a step at 1 to 2 rows of experts | 8.2-9.8 | 8.3-9.9 | 7.5-8.9 | 6.7-7.9 | 6.6-7.6 |

- **Every type has a kernel, and every main expert type an int8 one,** except the single `iq4_xs` gate and up layer (exact kernel).
- IQ3_S has the Coder's types layer for layer; only its expert count differs (512 against 256).
- `hc` and the draft head are the same in all five, so stock's `hc` kernels should help all of them.
- **Missing:** a pair form for dense `q3_K` (Q2_0 pack) and `iq3_s` (IQ3_XXS, IQ2_XS), and for the output layer in any type.
- `IQ4DOT` matters most on IQ2_XS, where iq4_xs is two thirds of the dense bytes. The int8 expert kernels for
  `iq2_xs`, `iq2_xxs` and `iq1_m` are right (packs served with their needle test on 21 Dec), but nobody has tuned their speed.

## Where a measurement goes

- A kernel bench, a trace or a short served A/B: `docs/attempts/README.md`, wins and losses alike.
- A pack's published speed: `tools/measure.sh NAME speed` from a clean checkout and build of a commit, which fills its row in
  [RESULTS.md](RESULTS.md). Never an A/B's figure: the prompts, passes and settings differ.
- When a default changes, every published row measured before it is out of date: re-run it, and update the Radiance version and
  commit named above the table with it.
