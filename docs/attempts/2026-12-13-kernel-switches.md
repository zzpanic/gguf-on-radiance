# 13-14 December 2026: the first kernel switches

The reference and the keep rule for these rounds:

A record of the speedup ideas that were tried, or written and then set aside, so they aren't tried again by
accident. Every result is for Flash-Next Coder on one R9700, Radiance 2.9.0, dev at `b4fdbf7`, served at
MTP depth 1 with forced chaining (`RADIANCE_AQL_HOST_CHAIN=1`) and `Q4G_I8=1`, unless the entry says otherwise.

**Reference (H0, 13 Dec 2026):** `build/ab-i8` (b4fdbf7), code 89.9 / prose 81.1 / tool 87.3 / long 77.1 tok/s,
**geomean 86.03**, about 20.2-21.4 ms a step, round spread 0.13 % (3 rounds resolve about 0.29 %). Every
change has to match H0's depth-1 output byte for byte. The keep rule (Patrick, 13 Dec) has no minimum gain: a switch
is kept when its kernel bench is faster beyond that bench's own spread and ms a step is not slower than H0 beyond
H0's spread. With no kernel bench, ms a step must drop beyond the spread.

Kept, so not listed here: B1 (three down rows a wave, `Q4G_I8_TRI`, 86.61, +0.7 %), B2-W (gate_up row loads issued
together, `Q4G_I8_WIDE`, 86.32, +0.3 %), B19.h3 (gate_up activations held in registers, `Q4G_I8_HOLD=3`, 91.40, +5.0
%) and HC1 (the plugin's hc rows with the prologue loaded up front, `Q4G_HC=2`, 88.21, +1.5 %). B19.h3 and HC1 were
measured on top of B1 and B2-W; all four together are the 14 Dec release default (`history/RELEASE-2026-12-15.md`).
The final config adds G7, drafter rescoring (`Q4G_DRAFT_RERANK=1`): 1.856 tokens a step against 1.749, acceptance 85.4
% against 74.7 %, the same text (14 Dec, the drafter round below). v0.1.1 adds draft coupling (`draft-coupling: on`,
18 Dec, below): on sampled requests acceptance rose from 66 % to 76-79 % and one request from 91.6 to 97.3 tok/s, with
greedy text unchanged.

v0.1.2 adds no speed: it drops four scheduler settings and enlarges the host-RAM prefix cache (19 Dec, below).

Where things live: the switch commits (hashes below) are in main's history, most of them from the merged `g9-stack`
and `g10-stack` branches, each behind a runtime switch that was off by default. On 21 Dec 2026 the switched-off forms
were taken out of the source (OPTIMISING.md rule 8), so they no longer compile; the commits named here still hold them,
and so does `maintenance` at 98fc050, the last commit before they went. Code that was never merged is copied
into `patches/` here; no other branch is needed. `build/...` paths and the write-ups in the "shared folder" are on the
author's machines and not published. "Patrick" is the repository's owner, whose calls these were.

## The 13 Dec sitting (build 6d6a9b2, each switch served alone against H0)

Outcome: 14 switches served alone: none kept. Folds and prefetch that add registers lost

All of these were byte-identical to H0. The kernel benches ran afterwards (second round, below); B2-1's and B10's
bench numbers aren't recorded here, and both stay off in the release.

| Idea | Switch (env) | Served result | Why dropped | Code |
|---|---|---|---|---|
| Every switch on at once (yolo) | all below, B1 included, drafter left out | 82.23 (-4.4 %), 0.7-0.96 ms a step slower; acceptance unchanged | All switches off on the same build gave 85.92, matching H0, so the switches cost the time, not the build | `tools/g9` yolo mode |
| B2-1, gate_up first-row loads issued early | `Q4G_I8_EARLY=1` | 85.89 (-0.2 %), within spread, so level; VGPRs unchanged (95 / 106 / 95) | Not proven either way; stays off | `b0d8178` |
| B2-2, next-row loads (double buffer) | `Q4G_I8_PIPE=1` | Not served: its kernel bench was slower (second round, below) | Over the register budget, 123-127 VGPRs; the older Q4G_PIPE was slower on the same kernel | `b0d8178` |
| B3, routed silu_mul folded into the expert down's staging | `Q4G_FOLD_SILU=1` | 85.38 (-0.8 %), 0.11-0.17 ms slower | int8 down kernel +20 VGPRs (75-86 to 96-106), so fewer waves; a fold saves about 0.04 ms with chaining on | `39ce125` |
| B4, shared act_mul folded into its down's staging | `Q4G_FOLD_SHACT=1` | Not run alone; on only inside B13.b4 and the yolo run | Went with B13.b4 | `a1c4aba` |
| B5, regroup read folded into ssm_out | `Q4G_FOLD_REGROUP=1` | 85.75 (-0.3 %), 0.06-0.08 ms slower | Up to +25 VGPRs (iq2_s); costs more than the launch it removes | `3943529` |
| B6.early on q4_K, dense first loads issued together | `Q4G_GV_EARLY=1` | 85.78 (-0.3 %), 0.04-0.06 ms slower; q4_K 64 to 83 VGPRs | Slower; the iq4-only form lost too (second round, below) | `3443844` |
| B6.next on q4_K, next weight group loaded before the current one decodes | `Q4G_GV_NEXT=1` | 83.17 (-3.3 %), about 0.6-0.7 ms slower; q4_K 64 to 83-99 VGPRs | Largest single loss: registers cut waves, and decode is already bandwidth-bound; the iq4-only form lost too (below) | `9b84f18` |
| B7.ahead, n-gram rows fetched a step ahead | `Q4G_NGRAM=ahead` | 84.69 (-1.6 %), 0.29-0.34 ms slower on code, prose and tool, 0.05 ms on long | The look-ahead sits on the step's path | `6643587` |
| B7.lock, n-gram table locked in page cache | `Q4G_NGRAM=lock` | 13 Dec: stopped with `mlock error: Cannot allocate memory` after 0.25 of 23.84 GiB. 14 Dec: +0.3 % | It pins about 24 GiB of host memory and needs a permanent memory-lock change on the host; dropped by Patrick on 14 Dec | `af1e12b` |
| B8.moe, non-temporal expert weight reads | `Q4G_NT_MOE=1` | 85.66 (-0.4 %) | At depth 1 two token rows read the same weights; non-temporal reads throw that reuse out of L2 and the Infinity Cache | `0828531` |
| B8.dense, non-temporal dense weight reads | `Q4G_NT_DENSE=1` | 85.75 (-0.3 %), 0.05-0.07 ms slower | As B8.moe | `0828531` |
| B9, host pool and VRAM placement | serve options only (expert stats and profile, vision tower to RAM, smaller pool) | Not run then | Dropped untested by Patrick; the expert profile was run on 19 Dec (below) | shared folder `coder-builds/g5-placement/README.md` |
| B10, iq2_s experts stored as two-block super-blocks at load | `Q4G_IQ2S_SB2=1` | 85.88 (-0.2 %), level; int8 kernel 96 to 105 VGPRs (16 to 12 waves a SIMD) | Occupancy cost larger than the layout gain; stays off | `16bedf9` |
| B13.b4, shared gate and up in one launch, with B4 | `Q4G_FOLD_SHGU=1 Q4G_FOLD_SHACT=1` | 85.66 (-0.4 %) | Slower; B13 alone and B4 alone were optional and not run | `5e85b67` (+ `a1c4aba`) |

The singles' losses overlap: on code they add up to 1.43 ms, but the all-on run lost 0.96 ms. The lesson from B1
against the rest: fitting a kernel to its shape (filling idle lanes) won, while prefetch and folds that add
registers lost.

## The 13 Dec second round (kernel benches, then the winners served)

Outcome: iq4 early and next loads, three rows a wave, one quantise a layer: none kept

| Idea | Switch (env) | Result | Why dropped | Code |
|---|---|---|---|---|
| B6 on the iq4 types only (iq4_xs, iq4_nl), early loads | `Q4G_GV_EARLY=1 Q4G_GV_TYPES=iq4_xs,iq4_nl` | Served 85.97, level with H0 | No gain | `g9-stack` |
| B6 on the iq4 types only, next-group loads, and both together | `Q4G_GV_NEXT=1` (with or without `Q4G_GV_EARLY=1`), `Q4G_GV_TYPES=iq4_xs,iq4_nl` | Kernel bench slower; not served | Slower | `g9-stack` |
| B14.r3, dense iq4_nl rows three a wave | `Q4G_GV_ROWS=3` | Kernel bench slower; not served | Slower (B14.r2, two a wave, gained nothing either: 14 Dec, below) | `g9-stack` |
| B16, token rows quantised to int8 once a layer instead of once a launch | bench only (`Q4G_I8_SKIPQ` sized it) | 0.3 µs a step saved, inside the 0.6-1.9 µs run spread (`tools/archive/g9/quant_cost.sh`) | Too small to measure, so no patch | `tools/archive/g9/quant_cost.sh` |
| B17, cheaper unpack instructions in the int8 kernels | not written | The trace showed the unpack isn't where the time goes | Nothing to gain | |

## The 14 Dec round (G11; built on g9-stack 3278047 and 6dd89f4)

Outcome: Holding gate_up activations in registers won (`HOLD=3`, +5 %); the other forms of it, CU mode and hc grids dropped

Served on top of the release switches of the time (B1 and B2-W), three rounds a form, every output byte-identical to
H0. Control: 87.03 tok/s geomean on 3278047 and 86.91 on 6dd89f4. The kernel benches ran first against the release
kernel; a form that lost there was not served.

| Idea | Switch (env) | Result | Why dropped | Code |
|---|---|---|---|---|
| B19.h1, gate_up activation scales held in registers | `Q4G_I8_HOLD=1` | Kernel bench flat (2 of 9 rows slightly faster); not served | h3, which holds more, won | `84fe2cf` |
| B19.h2, scales and the first unit's int8 activations held | `Q4G_I8_HOLD=2` | 90.34 (+3.8 %) | Below h3 (91.40, kept) | `84fe2cf` |
| C1, int8 expert kernel in CU mode (two SIMDs a block) | `Q4G_I8_CU=1` | +2.6 % alone, nothing on top of B19.h3 | C1 does not apply while B19 is on: those launches stay in the normal mode | `84fe2cf` |
| SGB.1, set step schedules in the matrix-core prompt rows | `Q4G_WMMA_SGB=1` | -0.2 % served, prefill -0.2 to -0.8 % | No prefill gain, which was its point | `3278047` |
| SGB.2, as SGB.1 with vector work between the WMMAs | `Q4G_WMMA_SGB=2` | Kernel bench mixed (1 row faster, 2 slower, 1 flat); not served | No net gain | `3278047` |
| B18, dense rows at N <= 1024 in four-wave blocks | `Q4G_GV_W4=1` | Kernel bench slower or flat; not served | Slower | `8e51292` |
| B14.r2, dense iq4_nl rows two a wave | `Q4G_GV_ROWS=2` | +0.06 % in the all-off run on its own build | Inside the spread: the 13 Dec gain was the build's | `g9-stack` |
| HC0, the plugin's hc rows with Radiance's kernels copied as they are | `Q4G_HC=1` | Flat; `tests/hc_bench.sh` matched libr4d byte for byte | A check, not a speed form: it proved the rows | `3c1eae9` |
| HC2, hc kernel A and the up-mix as one grid at 1-7 rows | `Q4G_HC=3` | +0.4 % (on B1 and B2-W) | Faster at 1-4 rows, slower at 7; HC1 is simpler and nearly as fast | `3c1eae9` |
| HC2f8, the one grid up to 8 rows | `Q4G_HC=3 Q4G_HC_FMAX=8` | +0.4 %, slower at 8 rows | As HC2 | `3c1eae9` |
| Prompt batches of 4096 tokens | serve setting | Out of memory at boot | 3072 was tried on 19 Dec (below) and is slower | settings only |

## The 14 Dec drafter round (on the release 37133fd; builds 6f32943 and earlier on the drafter branch)

Outcome: Rescoring the draft won (G7). Fewer draft experts, depth 2-3 and history lookup lost

Served on the test host with the release default switches, MTP depth 1 unless the row says otherwise, measured with
`tools/archive/drafter/accept/accept_sweep.sh` against plain depth 1 (R) on the same build. Geomean of the code, prose,
tool-call and long prompts; text compared with R's, 18 outputs a config. The run sheet is
`tools/archive/drafter/RUNBOOK.md`, the plan behind it `tools/archive/drafter/DRAFT-COST-PLAN.md`.

| Idea | Switch (env) or setting | Result | Why dropped | Code |
|---|---|---|---|---|
| D1, the draft pass routes to fewer experts | `Q4G_DRAFT_TOPK=6`, `4` | 87.42 and 90.26 against R's 90.49 (round 2) | No gain. Round 1 crashed in `moe_gather` (the routing rows were not contiguous); fixed in `6ace7ca` | `73df59c`, `6ace7ca` |
| MTP depth 2 and 3 | `num-speculative-tokens: 2`, `3` (i8m4 build) | 81.2 and 86.4 against depth 1's 90.7 on the same build; text changed in 9 and 8 of 18 | Slower, and the output differs from depth 1 | settings only |
| Int8 expert passes of 4 token rows for depth 2 and 3 | `Q4G_I8_QUAD=1` (i8m4 build, `-DQ4G_I8_MAXM=4`) | 87.6 and 89.8 at depth 2 and 3 | Still below depth 1, and depth 2-3 change the text | `d95e75c` |
| D6, history lookup in place of the head's one draft | `draft-suffix: on`, `draft-suffix-max: 1` | The same text as depth 1, no gain | No gain | settings only |
| History lookup, up to 4 drafts | `draft-suffix-max: 4` | Slower; all 18 outputs changed | Slower, and it verifies more rows | settings only |
| Draft-head re-encodings h2c, h2s, hx | converter variants (shared folder `coder-builds/g7-drafter`) | Not served | Each needs a second full copy of the pack (about 57 GiB); not run | not in this repo |

Kernel time a step at depth 0, 1, 2 and 3 (round 1, `trace_diff.py`): 13.6, 17.6, 22.9 and 26.2 ms. The step from
depth 0 to 1 was mostly the dense rows (+1.55 ms) and the int8 expert rows (+1.48 ms) taking a second row.
