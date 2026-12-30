# 30 December 2026: the kernels, measured on all five packs

The maintainer's ask: now the analysis tools work, assess the kernels. CPU only: the five `v016-*` traces
(`wt-race/trace/`, 28 Dec, v0.1.6 on Radiance 2.13.0, one switch set for all five — the default served config),
the v0.1.6 plugin `.so`, and the source. No card, no build. This is the trace the 28 December record
([kernel time left](2026-12-28-kernel-time-left.md)) asked for first; its estimates for the four packs are
now measurements. Kernel code is unchanged since v0.1.6 (v0.1.7–v0.1.9 are pack-building only), so these
traces describe the kernels in v0.1.9 too.

Outcome: two families are the step — `gg_i8` (experts) and `gg_gemv` (dense), 60–70 % of it on every pack.
Most of the apparent headroom on IQ3_S and IQ3_XXS is not kernel time: it is expert weights copied from
system RAM, waiting inside the launch. The dense rows have a real gap on all five packs. The output layer
is at its floor for q6_K and about 160–190 µs above it for q5_K and iq4_xs. In the compiled kernels there
is nothing new to fix: no spills in the decode-hot kernels, no sunk wave-sum suspects, and at most eight
quarter-rate multiplies in a decode loop. The one structural suspect is register pressure in the gate/up
expert kernels, which run at 10–12 waves of 16.

## A step at two token rows (µs)

Outcome: `gg_i8` and `gg_gemv` are 60–70 % of every step; dense is 1.4–2.1 ms above the 639 GB/s floor on all five packs, confirming the 28 December estimates.

From `row_cost.py` on each trace (steps within 25 % of the median, so stalls are out). Floors from
[OPTIMISING.md](../OPTIMISING.md)'s MiB-per-step table at the measured 639 GB/s — an upper bound on the
headroom, since a decode shape may not reach that rate.

| | Coder | IQ2_XS | IQ3_S | IQ3_XXS | Q2_0 |
|---|---|---|---|---|---|
| experts | 3739 | 3506 | 7662 | 5943 | 2995 |
| dense layers | 4542 | 3944 | 4667 | 4300 | 4233 |
| hyper-connections | 1110 | 1180 | 1145 | 1183 | 1164 |
| output layer | 836 | 672 | 836 | 844 | 857 |
| draft pass | 698 | 600 | 653 | 647 | 539 |
| linear attention | 371 | 347 | 373 | 357 | 339 |
| router | 292 | 411 | 406 | 406 | 404 |
| attention | 296 | 296 | 314 | 305 | 300 |
| the card waits | 1488 | 1441 | 1851 | 1675 | 1437 |
| **step** | **14453** | **13675** | **19087** | **16808** | **13262** |

Dense floors (dense MiB ÷ 639): Coder 3.16 ms, IQ3_S 3.16, IQ3_XXS 2.78, IQ2_XS 2.29, Q2_0 2.11 — so dense
sits 1.4–2.1 ms above the floor everywhere, confirming the 28 December estimates (IQ2_XS iq4 rows ~1.8 ms,
Q2_0 q3_K ~1.1 ms; measured here as 1.65 and ~0.8 ms of the q3_K kernel alone). The switches written for
this on 27 December (`claude/project-thread-s79dai`) are still unbuilt; nothing new is needed to know where
the time is.

## The experts: kernel time or copies?

Outcome: IQ3_S and IQ3_XXS are copy-bound, not kernel-bound — expert kernel proper 3.2–3.6 ms a step on both, up to 6.2 and 4.6 ms a step waiting inside the launch; the Coder waits 0.11 ms.

`pack_profile.py` splits expert launches into the kernel's own time and the time beyond 1.8× the kernel's
quick quarter (a launch still waiting on its copy). Expert kernel proper is steady across packs —
2.5–3.6 ms a step. The wait is not:

| waiting for copied experts, ms a step | reply 1 | reply 2 | reply 3 |
|---|---|---|---|
| Coder | 0.11 | 0.03 | 0.24 |
| IQ2_XS | 1.25 | 0.36 | 0.88 |
| IQ3_S | 6.24 | 2.32 | 4.01 |
| IQ3_XXS | 4.60 | 1.33 | 3.19 |
| Q2_0 | 0.89 | 0.24 | 0.68 |

IQ3_S is the known case (512 experts; [STATUS.md](../STATUS.md) Next 6). IQ3_XXS is the same shape and was
not named: its expert kernel proper is 3.2–3.3 ms, at the Coder's level, and up to 4.6 ms a step is waiting.
The per-call figures agree: `gg_i8_lean_kernel<5>` (iq4_nl downs) takes 36 µs a call on the Coder and
77 µs on IQ3_S for the same kernel and type — the launch waits for the copy. Prompt reading shows the same:
the last whole prompt (17 chunks) is 10.0 s on the Coder (8 % waits) but 30.1 s on IQ3_S (52 % waits),
16.3 s on IQ3_XXS (37 %), 13.4 s on Q2_0 (35 %) and 11.0 s on IQ2_XS (12 %). This is placement (pass 2),
parked 28 December as hardware-bound; the kernels are not the problem here. (These prompts are ~1K tokens;
the 135K prompt trace in Next 2 is still open.)

## The output layer

Outcome: q6_K is at its floor (605 GB/s, gap 45 µs); q5_K and iq4_xs leave ~0.16–0.19 ms a step.

One call a step, `gg_gemv_kernel` for q6_K/q5_K, `gg_gemv_exact_kernel` for iq4_xs. Bandwidth from the
trace durations and the MiB table:

| pack | type | MiB | µs | GB/s | floor @639 | gap |
|---|---|---|---|---|---|---|
| Coder, IQ3_S | q6_K | 497 | 841 | 605 | 796 µs | 45 µs |
| IQ3_XXS, Q2_0 | q5_K | 417 | 847–862 | 504 | 668 µs | 179–194 µs |
| IQ2_XS | iq4_xs | 322 | 675 | 489 | 516 µs | 159 µs |

The q6_K form is at its floor. The q5_K and iq4_xs forms (the `LOGITS` pair forms) leave ~0.16–0.19 ms a
step — small, but the only output-layer gap, and it is measured now rather than estimated.

## The compiled kernels (v0.1.6 `.so`, `kernel_static.py` + `isa_rules.py`)

Outcome: nothing new to fix in the decode-hot kernels — no spills, no sunk wave sums, at most eight quarter-rate multiplies in a loop; the gate/up expert kernels at 10–12 waves (register pressure) are the one suspect.

- **No spills** in any decode-hot kernel (`gg_i8_lean`, `gg_gemv_exact`, the float `gg_gemv`). The 225
  spilling instances in the `.so` are prompt and other-MR forms (e.g. `gg_gemv_kernel<0, 2, …, 4>`, 7
  vspills); the decode q4_K form `<0, 1, …, 12>` has none.
- **No sunk wave sums**: 0 of 1,434 kernels with lane exchanges have suspects (after the branch-reset fix;
  before it, `gg_gemv` alone showed 80 of 80).
- **Quarter-rate multiplies**: at most 8 in a decode loop (`gg_gemv_exact_kernel<1>` iq4_xs); the 128-count
  kernels are `gg_wm` prompt kernels. `s_wait_loadcnt 0` appears at most once in a hot loop.
- **Occupancy**: the gate/up expert kernels are the only hot ones under 16 waves — `gg_i8_lean_kernel<3>`
  (iq3_s) 122 VGPR, 10 waves; `<2>` (iq2_s) and `<6>` (iq3_xxs) 115–117 VGPR, 12 waves; `<17>` (q2_0U)
  106 VGPR, 12 waves. The down kernels run at 16 waves. This matches the 28 December note that the bench
  reaches 91–100 % of memory speed at four tokens while the trace at two rows is ~1 ms above the floor:
  register pressure is a suspect for the two-row gap, not a proven cause — a form that sheds ~20 VGPRs
  would be the test, and it has not been written.
- Stock kernels (`hc_*`, `router_gemm_topk_scatter`, `moe_gemm_q`, `r4d_gdn_recurrent_update`) are not in
  the plugin `.so`, so these tools say nothing about them; they total ~2.2 ms a step (hc 1.1, router 0.4,
  gdn 0.38, glue 0.3) and stay stock's to tune.

## The waits that are not kernel time

Outcome: n-gram waits are a cold-first-reply and 32K-context effect (median 1.8–2.7 ms a step cold, 4–44 µs warm); slow steps in the spread are stalls, not slower kernels.

`ngram_wait.py`: the first reply (rows from the drive) waits a median 1.8–2.7 ms a step; the second
(warm) 4–44 µs; the third, at 32K context, 0.35–1.43 ms. `step_spread.py` p99 steps (29–46 ms against
medians of 14–20 ms) are these stalls, with idle 1.6–2.4 ms a step — not slower kernels. The card waits
line in the step table above is this effect averaged over replies.

## What this changes

Outcome: the 28 December record's first step (a trace of each pack) is done and its estimates hold; IQ3_XXS joins IQ3_S as copy-bound; no new kernel work is justified by the compiled evidence.

- The 28 December record's first step — a trace of each pack — is done; its per-pack estimates are now
  the measurements above, and they hold.
- IQ3_XXS joins IQ3_S as copy-bound (Next 6 covers both now, in the worklog).
- The output-layer gap is q5_K and iq4_xs only, ~0.16–0.19 ms a step; q6_K needs nothing.
- No new kernel work is justified by the compiled evidence. The open items are the ones already listed:
  the five written dense switches (never built), the two-row expert gap (no candidate; occupancy suspect
  untested), and the parked copies.