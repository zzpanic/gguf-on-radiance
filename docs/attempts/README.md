# Tried and dropped: tests and code attempts on Flash-Next Coder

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

| Idea | Switch (env) | Result | Why dropped | Code |
|---|---|---|---|---|
| B6 on the iq4 types only (iq4_xs, iq4_nl), early loads | `Q4G_GV_EARLY=1 Q4G_GV_TYPES=iq4_xs,iq4_nl` | Served 85.97, level with H0 | No gain | `g9-stack` |
| B6 on the iq4 types only, next-group loads, and both together | `Q4G_GV_NEXT=1` (with or without `Q4G_GV_EARLY=1`), `Q4G_GV_TYPES=iq4_xs,iq4_nl` | Kernel bench slower; not served | Slower | `g9-stack` |
| B14.r3, dense iq4_nl rows three a wave | `Q4G_GV_ROWS=3` | Kernel bench slower; not served | Slower (B14.r2, two a wave, gained nothing either: 14 Dec, below) | `g9-stack` |
| B16, token rows quantised to int8 once a layer instead of once a launch | bench only (`Q4G_I8_SKIPQ` sized it) | 0.3 µs a step saved, inside the 0.6-1.9 µs run spread (`tools/archive/g9/quant_cost.sh`) | Too small to measure, so no patch | `tools/archive/g9/quant_cost.sh` |
| B17, cheaper unpack instructions in the int8 kernels | not written | The trace showed the unpack isn't where the time goes | Nothing to gain | |

## The 14 Dec round (G11; built on g9-stack 3278047 and 6dd89f4)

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

## The 17 Dec round (G10; branch g10-stack, built on the release 2.10.1 plugins)

Served three boots a form, interleaved, on the default Flash-Next Coder config (MTP depth 1, int8 KV, two slots);
every one of the 15 boots gave the same text as the 2.10.1 `Q4G_HC=2` reference (8 of 8 requests). Control:
`Q4G_I8_UNI=1`, now the default, at 18.61 ms a step (18.57, 18.61, 18.61); UNI off was 18.66 (the first boot, 21.38,
was a warm-up outlier). Gaps under 0.1 ms are inside the boot-to-boot spread. Results are in `build/g10/run2/`
(`ref-r*-*.json`, `wavebench.txt`).

| Idea | Switch (env) | Result against UNI at 18.61 ms a step | Why dropped | Code |
|---|---|---|---|---|
| G10.unip, expert weight base pointer held in scalar registers (Radiance's `uniform()`) | `Q4G_I8_UNI=1 Q4G_I8_UNIP=1` | 18.56 ms (18.57, 18.56, 18.56), 0.3 % faster, inside the spread; VGPRs 1-2 lower, SGPRs about 2 higher, no spills | Too small to measure; stays off. Safe to turn on, but not a win to claim | `82866d8` |
| G10.waves10, gate_up int8 kernels pinned to 10 waves a SIMD | `Q4G_I8_UNI=1 Q4G_I8_WAVES=10` | 18.56 ms (18.56, 18.56, 18.49), level; the big form (162 to 144 VGPRs) spills 13 slots, small forms unchanged | No gain, and it spills on the big form | `82866d8` |
| G10.waves12, the same pinned to 12 waves | `Q4G_I8_UNI=1 Q4G_I8_WAVES=12` | 18.62 ms (18.62, 18.63, 18.57), level; big form 120 VGPRs with 57-61 spill slots | No gain, and heavy spills; 14 (96 VGPRs, 105-111 spills) was compiled but not served | `82866d8` |
| G10.w64, expert kernels built for wave64 (whole file, `-mwavefrontsize64 -DQ4G_W64_BENCH`) | bench only: `tests/moe_bench_w64.sh`, `tests/moe_bench_w64_ab.sh` | Kernel bench, 5 types by 5 shapes, 3 rounds: outputs byte-identical to wave32, geomean 0.9975 of wave32, single shapes 0.88-1.10; not served | Flat overall, mixed per shape, and it needs a wave64 build of the whole plugin: a per-function wave64 kernel fails because the always-inline helpers require wavefrontsize32 (`build/g10/run/w64-attempt.patch`) | `82866d8` |

## The 17-18 Dec attention, gap and chaining round (on the 2.10.1 plugins)

Served on the default Flash-Next Coder config of the day (MTP depth 1, int8 KV, two slots, `Q4G_HC=2`), greedy, three
interleaved boots a form; text compared byte for byte on 10 requests (four short prompts twice, a long prompt twice)
and on 7 prompts of 744 to 3,351 tokens. Control: 18.77 ms a step at depth 1 (median of 3 boots), 133.1 tok/s total
with 2 requests. Scripts: `tools/archive/attn/`.

What the kernel trace measured (`rocprofv3 --kernel-trace`, depth 1, about 2 % tracing cost): 18.5 ms a step with
about 1.0 ms idle between kernels, of which about 790 µs is 3.5 µs gaps beside Radiance's own unchained q6_K and q5_K
dense rows and about 550 µs the hand-off between steps. Against the card's 640 GB/s, a step moves its bytes at about
46-49 % of peak (a floor of about 9.5-10.4 ms at 85-90 %); the logits head runs at about 77 %, the draft head at
about 95 % and the dense rows at 51-64 %.

| Idea | Switch (env) | Result | Why dropped | Code |
|---|---|---|---|---|
| Verify rows below the sparse-attention bound issued as one-row queries, so each row's sums depend only on its own position (meant to make depth 2 give depth 1's text) | `Q4G_ATTN_ROWS=1` | Depth 1: 18.79 ms a step, level; the 10 requests unchanged, but 3 of the 7 length prompts (744-1,799 tokens) changed. Depth 2 with it matched depth 1 on 5 of 10 and 1 of 7 | It does not make depth 2 match depth 1 (the text still differs below 1,024 tokens and past 2,051), and at depth 1 it changes short-context text | `patches/attn-rows-switch.patch` |
| Radiance's own q6_K and q5_K dense decode rows chained | `RADIANCE_DS41_CHAIN=1` (a Radiance switch) | Text identical (10 of 10, 7 of 7); 18.50 against 18.52 ms a step, 2 requests 132.0 against 133.3 tok/s (medians of 3 boots). The trace showed the gaps gone, but the chained calls ran 6-9 % slower | No gain | settings only; `tools/archive/attn/run6` |

## The 18 Dec round (row scaling and drafting; v0.1.1's build fd5831c)

Built on main `78696ef` with the 2.10.1 plugins; served on the default config of the day (MTP depth 1, two slots,
the i8m4 build), the card to itself. Control: 18.38 ms a step greedy at depth 1 (one boot), 23.96 ms at depth 2;
sampled requests (temperature 1.0, top_p 0.95, top_k 20, fixed seeds) 91.6 tok/s at one request and 123-127 tok/s
total at two, 66 % of drafts accepted. Kernel benches with `tests/gemv_so_bench.cpp`, which times a built plugin's
dense row (or Radiance's) without recompiling the kernels. Every same-bits form kept its checksums or text. Scripts:
`tools/archive/rows/`; results in `build/rows/run/` on the test host.

What the round measured: the dense decode rows are compute-bound per token row, not bound by memory. Each extra token
row adds about 12-16 µs on a 21 MB weight (the step from 2 to 3 rows about +25 %), because every weight value takes a
separate multiply and add per row (`-ffp-contract=off`, which keeps llama.cpp's rounding) and the compiler pairs none
of them (no `v_dual` or packed ops in the dense kernel). MTP depth 2 costs 5.1 ms a step more than depth 1: dense rows
+2.3 ms for the same bytes, the int8 expert rows +1.9 ms, the second draft +0.5 ms. Two requests at depth 2 make 6 token
rows, over the i8m4 build's int8 cap of 4, so the experts fall to the exact kernels (about 22 ms a step against 6.9 ms).

Kept: draft coupling (`draft-coupling: on`, `fd5831c`). The architecture plugin had refused Radiance's coupling over a
GGUF output layer; with `Q4G_DRAFT_RERANK=1` the head's reranked top 8 is what the coupled proposal reads. Sampled:
acceptance 66 % to 76-79 %, one request 91.6 to 97.3 tok/s, two 123-127 to 130-136 tok/s, the same time a step; greedy
text identical (10 of 10, 7 of 7).

| Idea | Switch (env) or setting | Result | Why dropped | Code |
|---|---|---|---|---|
| One weight row a wave at 3+ token rows | `Q4G_GV_RPW=1` | Kernel bench 3-35 % slower, same bits | Slower | `fd5831c` |
| Rows a wave chosen by token rows: 2 at 2 rows, 4 at 3+ | `Q4G_GV_RPW_M2=2`, `Q4G_GV_RPW_M3=4` | Kernel bench slower at 2 rows for every type but iq4_xs (+8 %); 4 a wave slower at 3-4 rows, about 5 % faster at 6; same bits | The built-in rule is best overall | `fd5831c` |
| The plugin serves the q5_K and q6_K dense decode rows (a copy of Radiance's, chained) | `Q4G_GV_K56=1` | Text identical (10 of 10, 7 of 7); 18.75 against 18.38 ms a step at depth 1, 24.45 against 23.96 at depth 2 (one boot each). Kernel bench, q6_K 10240x2560: 44.2 against Radiance's 42.9 µs at 1 row, 56.3 against 55.0 at 2 | Slower: the copy uses 80 VGPRs against 72, and chained calls run 6-9 % slower | `fd5831c` |
| Fused multiply-add in the dense rows (sizing only) | `-DQ4G_FMA` build (`tests/build_variants.sh fma`) | Kernel bench 1-5 % faster a call at 1-2 token rows, about 10 % at 3; about 0.3 ms a step | Changes the bits (out under the no-accuracy-loss rule), and small | `fd5831c` |
| MTP depth 2, sampled | `num-speculative-tokens: 2` | 87.0 tok/s at one request (52 % of drafts accepted), 92-94 total at two | Slower than depth 1, and the text differs from depth 1 | settings only |
| MTP depth 2 with draft coupling, adaptive depth, or coupling with block verify | `draft-coupling: on`, `draft-depth: adaptive`, `draft-verify: block` | 94-96.5 tok/s at one request (62-63 %), 94-99 total at two | Below coupled depth 1 (97.3 and 130-136) | settings only |
| MTP depth 3, adaptive depth | `num-speculative-tokens: 3`, `draft-depth: adaptive` | 97.6 tok/s at one request (59 %), 92-93 total at two | Level with coupled depth 1 at one request, far below at two | settings only |
| Int8 experts up to 16 token rows, for two requests at depth 2 | i8m16 build (`-DQ4G_I8_MAXM=16 -DQ4G_HC_MAXM=16`), `Q4G_I8_ROWS=16` | Two requests at depth 2: 44 to 33.9 ms a step; coupled, 124-128 tok/s sampled and 133-136 greedy, against coupled depth 1's 130-136 and 134-137 | Only ties depth 1 greedy and loses sampled; depth 2 changes the text | settings and build only |

## The 19-20 Dec lever sitting (Radiance 2.10.1, plugins `fd5831c`, `-DQ4G_I8 -DQ4G_I8_MAXM=4`)

Reference for this sitting: v0.1.1's default config with the larger prefix cache and `reasoning-effort: low`, depth 1,
a 700-token greedy decode at 18.3-18.6 ms a step (363 steps, 1.93 tokens a step, accepted 336/363), conc 2 about 135
tok/s. Text gates: the 300-token greedy hash `20184dd7630e39e1` and the 600-token `d8754f73b343d67c`. Every A/B below
is interleaved rounds with the arms rotated, from one build for the arms that compare (a plain rebuild of the same
source ran 0.15 ms a step slower than the served `.so` with no switch on, so never compare across builds). The raw
numbers are in a ledger on the test host, under the lever names given. No kernel or plugin change here was kept.

Kept, both settings in v0.1.2's default config: the scheduler keys' removal (first row), and the larger host-RAM prefix
cache (`prefix-cache-mib: 7168`, `prefix-cache-ttl: 0`, `checkpoint-slots: 30`;
[CONCURRENCY.md](../CONCURRENCY.md#the-elastic-kv-pool-two-full-length-requests) has its figures).

| Idea | Switch / how | Result | Why dropped | Code |
|---|---|---|---|---|
| Scheduler keys (busy-prefill-chunk 1024, prefill-interleave auto:0.25, prefill-room-gate, preempt-wait-ms 30000) in the Flash-Next Coder YAML | the four YAML keys | A 50K-token prompt landing 3 s into a 600-token decode, 4 rounds: 16.8 chunks/s with the keys, 31.9 without; p99 gap 476 against 227 ms; longest gap 548 against 732 ms | Worse than the defaults on this model. **Kept: removed from the default config in v0.1.2** (Patrick, 19 Dec) | ledger `g2-sched` |
| Verify attention as one-row queries | `Q4G_ATTN_ROWS=1` | Two rounds looked 2 ms faster at 128K and 249K; 6 interleaved rounds: 128K 24.95 against 24.98 ms, 249K 30.78 against 30.77; text identical, 300-token hash identical in 12 boots | Noise: the first boot of each arm ran 0.7-1.2 ms slow | ledger `g3-rows` |
| Host pool page-locked in the harness | `prlimit` memlock raised for the test shell (it capped at 4.9 GiB so the 9.15 GiB pool was half locked) | 5 rounds: 18.77 locked against 18.55 capped, 1K context 18.96 against 18.98, 128K 25.49 against 24.95; inside the spread | No effect, so earlier lever numbers are not distorted by the cap | ledger `g4-pin` |
| Needle test through the host tier | `build/levers/needle.py` | Message hashes identical after eviction from VRAM and reload from the host tier (98K `c8a6a3c159c2`, 248K `82e72df63a09`; 96K of 98K tokens from cache) | A correctness gate that passed, not a lever | not in the ledger |
| The 600-token gate and "text drift" | `texthash600.py`; repeated and streamed requests | 600-token hash `d8754f73b343d67c` in all 10 pin boots; non-streamed and streamed repeats gave one hash each; the varying context-run hashes were prompts built from repo files that grew (fix: freeze the document). 90+60+16 repeat runs: no divergence. One unexplained case: two different 600-token streams back to back after another request, 1 of about 15 boots | Not reproduced; the 300-token gate is too short to see run-to-run differences, so run both gates in a fresh boot and treat a differing long stream as unproven, not failed | ledger `g4-drift`, `g6-drift` |
| Lever 6, VOPD pairing in the plugin (post-link patcher) | patcher rewrites mul+add pairs into `v_dual` in the linked `.so` | Bit-exact; 6 rounds: 18.290 (served) against 18.315 (patched) ms a step, paired +0.015; conc 2 137.8 against 137.5; text gates identical | No gain: the dense rows are not limited by VALU issue slots, so the 0.5-1.5 ms estimate does not hold. The patched `.so` is not served | `patches/vopd-postlink-patcher.py`, `patches/vopd-census.py`; ledger `g5-vopd` |
| R3, the plugin built with Radiance's repeatable VOPD compiler setting | `-DRAD_HIP_VOPD_REPEATABLE=ON` (no source change; worktree at `fd5831c`) | 1,095,549 `v_dual` against 0 in the served `.so`; bits unchanged; 4 rounds V minus S -0.01 -0.04 -0.07 -0.08 (median -0.055 ms, 0.3 %); conc 2 135.9 against 134.6; gates and acceptance identical | Inside the noise; not served. The SDK compiler may not pair repeatably, so a served build would also need that check | ledger `r3-vopd` |
| stew675 RDNA4 launch tricks: one-block grid pad, pre-wait L2 touch, int8 grid cap 248 | `Q4G_GRID_PAD=8`, `Q4G_PF_SELF=1`, `Q4G_I8_GRID=248` | 4 rounds, 5 arms, w4 ms a step: control 18.26, pad 18.28, L2 touch 18.35 (+0.075), grid 18.28, all three 18.335 (+0.08); conc 2 135.4-136.6; text gate identical in all 20 boots, 336/363 | No gain. The stall is real in a microbench (+9 µs at exactly 1280 and 1536 blocks) but chained serving hides it. Long-context A/B not run (no arm earned it) | `patches/dec19-launch-and-lds-switches.patch`; ledger `g7-stew` |
| stew675 GDN verify-step launch folds | none | Not written | Not applicable: Radiance runs GDN as one launch | |
| Verify attention profile (traced, depth 1 against depth 0, frozen document at 1K / 32K / 128K / 246K) | `rocprofv3` kernel traces | ms a step d1 18.81 / 22.22 / 25.54 / 29.55, d0 15.09 / 16.5 / 17.61 / 19.39; the attention kernels cost the same at both depths (+0.14 ms on the critical path at 246K); the extra is in the `gg_i8` expert kernels, +6.2 ms a step at 246K and +1.9 ms at 1K | Not a lever: it located the cost. Verify attention is not it | ledger `g8-vattn` |
| Expert kernel slowdown with context: does the KV scan evict expert weights from cache or TLB | `moe_bench` with `EXPERT_DECOY_MB` and `EXPERT_FIXED` (a scan of n MB before every launch) | iq2_s 1280x2560, 2 rows, 20 experts: after 0.25 / 1 / 4 / 6 GB scans the kernel moved +0.1..+4.9 / -2.3..+2.0 / -1.0 / +0.3 µs on 67-72 µs alone | Eviction refuted (at most 0.4 ms a step of the 6.2). The bench keeps every expert in VRAM, so it could not show the likely cause, experts read from host RAM: see "Why decode slows with context" below | `patches/dec19-moe-bench-decoy.patch`; ledger `g11-expert-ctx` and its correction |
| R1, kernel arguments in host memory (ReBAR off): skip the post-wait scalar flush on dense rows | `Q4G_WAITVEC=1` | Microbench: dependent tiny kernels 2.9 µs with or without the flush, `HIP_FORCE_DEV_KERNARG` 0 or 1 alike; a refetch after the flush costs 0.85 µs a kernel. 4 rounds against control (control drifted 18.26 to 18.43): W 18.365, S 18.39; W minus control +0.08 -0.02 -0.07 -0.06 | Noise (median -0.04); text and acceptance identical; no `chain_scalar_audit` in this tree, so not safe-audited either | `patches/dec19-launch-and-lds-switches.patch`; ledger `r1-kernarg` |
| R2, `rad-tune` on Flash-Next Coder's shapes | tuned file in a scratch home | 23 shapes, all on Radiance's own GEMMs (bf16 m16 and m64, lm-head w2a8, rowtopk), none of the plugin's kernels; 18.375 against 18.39 ms | Rejected: the tuned file changes the text (300-token `3b719cc1dbe8efe0`, 600-token `50f5372dcc8b54aa`, accepted 333/366) because it picks split-K widths, and gains nothing | ledger `r2-radtune` |
| R4, lossless repack of the hc weights (exponent window) | standalone ceiling test only | Exponent entropy 2.7-3.3 bits of 8; the hc tensors 1.292 GB, ideal 0.876 GB. A 13.33-bit form (8-bit sign and mantissa plane plus a 5-bit exponent window, no escapes): hc_down shape 14.42 to 13.78 µs (-4 %), hc_up shape 14.36 to 12.18 µs (-15 %), about 0.27 ms a step (1.5 %) at best | Not built: a per-tensor window misses 0.85 % of values and 1.6 % of 64-value groups spread over 32 exponents, so it needs an escape path, a second 0.88 GB copy of the hc tensors out of KV capacity, and new read_aw and up_mix kernels. Reopen only if the engine can lay the hc weights out at load | `patches/hc-exponent-repack-ceiling.hip`; ledger `r4-hcrepack` |
| R5, per-shape dense forms (rows a wave) | bench `gemv_so_bench` on the served `.so`; then `Q4G_GV_RPW_M2_IQ4XS=1` | Bench: only iq4_xs at 2 rows with 2 weight rows a wave wins (-1.69 / -3.57 / -4.36 µs at N 6144 / 10240 / 12288, about 0.09 ms a step); everything else under 0.7 µs; W4 never. Served, 4 rounds, same build: switch on minus off +0.17 +0.04 +0.09 +0.05 (median +0.07 ms); text and acceptance identical in 12 boots | Slower in the chain than in the bench. Not served | `patches/dec19-launch-and-lds-switches.patch`; ledger `r5-pershape`, `r5-iq4xs-rpw2` |
| R6, activation-stage LDS caps the waves | `Q4G_LDS_PAD` probe; `Q4G_XBF16=1` (bf16 staging, widened on read) | Occupancy by LDS is real: iq4_xs N=10240 at 2 rows 47.7 / 51.9 / 59.2 / 76.4 µs at +0 / 8 / 16 / 32 KB. The bf16 form gives the same bits (36 checksums) but is slower where it matters (48.19 to 54.31 µs at N=10240, 31.85 to 38.19 at N=6144) | Slower; not served | `patches/dec19-launch-and-lds-switches.patch`; ledger `r6-lds` |

The same two days also settled these. Served figures are medians of interleaved boots, and text was byte-identical
unless the row says otherwise:

| Idea | Switch / how | Result | Why dropped |
|---|---|---|---|
| The busiest experts kept on the card | `expert-profile` from measured decode counts; the same plus `expert-pin-top 0.6` | 18.22 and 18.22 against 18.21 ms a step | No gain on short prompts, where nearly every expert is on the card already. Not tested at long context |
| Radiance's weight prefetch on one card (it is gated to two) | one-line patch lifting the gate (`Q4G_PF1=1`), not kept | 18.48 against 18.21 ms | Slower |
| Radiance's q6_K and q5_K rows chained, traced | `RADIANCE_DS41_CHAIN=1` | The gaps go, the rows get longer by as much; 18.76 ms both ways | The gap is waiting for the previous result, not launch cost |
| Draft head over a shortlist of token ids | sized from 2,990 greedy tokens | Ids under 24,576 cover 88.6 % of tokens, under 98,304 99.93 %. The larger list would save about 0.17 ms (0.9 %) | Not built: it needs a new draft-head row and a fallback |
| Two weight rows a wave on the q6_K head | `Q4G_GV_K56=1 Q4G_GV_RPW_M2=2` | The head alone 782 against 852 µs; served 18.91 (K56 alone 18.48) against 18.22 ms | Slower overall |
| A screen before the full verify head | sized only | At most 0.65 ms, all of it bytes | No exact bound on the skipped rows, so the text could change. **21 Dec: one exists** (leftover-error lengths, [NEW-KERNELS.md](../NEW-KERNELS.md) section 7), so this is open again |
| Recurrent-state copies on rejected steps; faster MTP block | traced | 0.04 ms or less; the block's own kernels about 0.25 ms | Too small |
| Decode rows' experts in a pass of their own in mixed steps | `Q4G_MOE_MIXED_SPLIT=1` | With a 30K-token prompt landing beside a decode: 18.52 against 18.29 s. The decoding request's text varies from run to run either way | No gain |
| Prompt batches of 3072 tokens | `max-num-batched-tokens: 3072`, `checkpoint-interval: 3072` | 16K prompt 5.7 against 4.8 s, 32K 9.9 against 9.6, 64K 19.5 against 19.1; the text changes | Slower |
| Row blocks of the prompt expert GEMM | 2 or 4 tiles a block instead of 3 | 2 tiles 3-4 % slower, 4 tiles 1-2 % slower. That kernel is 52 % of prefill time | 3 is best |
| Three and four requests at once | i8m16 build, four slots | 158-160 tok/s in total at four, against 128-142 at two ([CONCURRENCY.md](../CONCURRENCY.md#three-and-four-requests-19-dec-2026)) | Small gain, half the context |
| `Q4G_I8_UNIP=1` again | | 18.23 against 18.17 ms | No gain |
| Retraining the MTP head on Flash-Next Coder | sized only | Guess: 3-8 points of acceptance (2-5 %). 8M tokens of hidden states are about 40 GB | Not started: it needs a training setup |

What the sitting shows: nothing in the launch path, the compiler setting or the dense forms is worth serving; the
candidates that looked 0.1-0.3 ms better in a bench came out level or slower in the chain, or were not built.

### Why decode slows with context

The likely cause is **experts read from host RAM over PCIe 3.0**: the KV pool lends up to 3,564 expert slots
to the weights and takes them back as a request's KV grows, and the displaced experts are then in the host pool. The
depth-1 and depth-0 traces of `g8-vattn`, re-read launch by launch (about 95 `gg_i8` launches a step; own time is the
time after every earlier-started kernel has ended):

| Context | Experts off the card (estimate) | Own time, median | Launches over 120 µs, depth 1 | Same, depth 0 | Step, depth 1 |
|---|---|---|---|---|---|
| 1K | 0 % | 41 µs | 0.3 a step, 0.06 ms | 0.2, 0.03 ms | 18.81 ms |
| 32K | 0 % | 43 µs | 4.0 a step, 0.97 ms | 2.1, 0.43 ms | 22.22 ms |
| 128K | 4.8 % | 45 µs | 12.7 a step, 4.11 ms | 5.2, 1.26 ms | 25.54 ms |
| 246K | 11.0 % | 49 µs | 21.8 a step, 7.75 ms | 9.3, 2.40 ms | 29.55 ms |

- The typical launch barely changes; the slow tail carries about all of the growth in expert time (3.90 to 11.52 ms a
  step at depth 1). One 2.09 MB expert takes about 0.18 ms over the link (11.9 GB/s measured).
- An earlier test points the same way at short context: after two 246K sessions, short requests ran 21-23 ms a step
  while the finished sessions' KV stayed on the card, and 18.3 ms with `prefix-cache-ttl: 10`, which released it.
- Not proven: `radiance_fleet_host_read_bytes` reads 0 at every sample, so host reads have not been counted. The
  off-card share is arithmetic from the boot log's slot counts, and it does not explain the tail at 32K.
- Ceiling if the whole tail went away: about 35 % more tok/s at 246K and 19 % at 128K. Only part is reachable, since
  the KV needs the room.
- Left untested: expert placement (`expert-profile`, `expert-pin-top`) at 128K and 246K. The 19 Dec run used only short
  prompts, where nearly every expert fits on the card.

## The 21 Dec review round (branch `claude/project-thread-3gb117`, built on Radiance 2.11.0)

The [WORKLIST-2026-12-21-coder.md](WORKLIST-2026-12-21-coder.md) steps, run in its order from the branch's
`tune-model` skill. Build (worklist step 0, part 1): `tests/build_variants.sh i8` from this branch into `build/cmake-i8`
in the worktree (never over the saved release kernels), against the 2.11.0 SDK per Patrick's ruling. All four plugins
compile — the ABI-REBASE tick "all plugins compile" predates `5e0d843`: `qwen4exp_gguf` failed in
`g4r_float_types.h` (`decl_wf` called `decl_w` unqualified; `decl_w` lives in `rad::arch`, and braced shape lists
do not deduce through a template pack). Fixed as its own commit, `d1c0e66`, no behaviour change. The card window
for step 0 came from pat (21 Dec evening): llama-swap stopped with `sudo systemctl stop llama-swap`, everything
below run on the quiet card, the service started again after.

| Idea | Switch / how | Result | Why kept / left open | Code |
|---|---|---|---|---|
| Step 0 build + correctness gates | `tests/build_variants.sh i8` on the branch; `chain_check`, `so_tests` bench checksums vs the saved release, each switch alone | **PASS.** Builds on 2.11.0 after `d1c0e66` (one-token scope fix, `qwen4exp_gguf`). `chain_check`: 210 chained of 541 kernels, 0 loads before flush / after acquire; scratch memory only in the 3 `gg_wm_kernel` forms (prefill WMMA), none in `gg_i8_kernel`. Checksums on the card, identical in all of: 4 dense gemv types (q4_K, iq4_xs, iq4_nl, iq2_s at 6144x2560, M=1); 5 expert types (iq2_s/iq3_s/iq3_xxs/q2_0 at 1280x2560, iq4_nl at 2560x640, 1 token, 10 experts) both exact (I8=0) and int8 (I8=1), v0.1.4 `.so` (`q4g-radiance-2.10.1-fd5831c`) vs the new build; and with `G4R_GV_W16`, `G4R_GV_FENCE`, `G4R_MOE_SPLIT` each set alone. Fix C1 moved nothing on bench data, as promised; side note: int8 experts beat exact at the bench medians (iq2_s 38 vs 56 us) | gates passed; the switch-off build serves exactly what v0.1.4 serves, so steps 1-7 ride it | ledgers `build/step0/`, `build/step0b/` (53 runs; card window: llama-swap stopped with `sudo systemctl stop llama-swap`, started again after; two test-tool fixes were needed: `tests/so_shim.cpp` row-name fallback for v0.1.4's old `q4g_*` registrations, `tests/so_tests.sh` passing `Q4G_*` through as well) |
| Step 1: pass-1 ceiling table for the Coder (replaces the review's estimate table) | CPU only: `tools/profile/trace_excl.py` on the frozen 1K depth-1 trace (`build/attn/prof/run5/out-t1a`), `tools/archive/rows/prof/shapes.py`, tensor map from `tools/gguflib.py` over both IQ1_M GGUF shards (download complete, 29.6+28.8 GB) | Done — the table below. Own time 17.39 ms a step over an 18.53 ms span (1048 launches a step, idle 1.0 ms). Largest gap: the exact `iq2_s` expert rows, 10× over their bytes floor | keeps the worklist order: step 4's launch-split evidence sits above step 3's dense gap | ledger `wt/build/` (g1-tensors.txt, iq2s-tensors.txt, iq2s-gemv-calls.txt) |
| Step 2: the expert tail at long context (pass 2) | unchained traced boot + counters + settings A/B | **Trace, counters and A/B all done (21 Dec night).** See "Step 2's trace", "Step 2.3 counters" and "Step 2.4's A/B" below | The tail is not in the kernels; the A/B's `expert-profile` arm wins at every depth beyond the spread; no paged expert is read in place from host at any depth (the gauge is 0) | ledgers `wt/build/step2/` |

### Step 1's table

**Superseded, 22 Dec: rows 1 and 5 below are wrong. Use "Step 1's table, corrected" after the review of the 2.11.0 run.**

Bytes are the served pack's (`rad-info -v` on `qwen3.8-flash-next-coder-iq1_m.rad`, 57.23 GiB): the pack keeps GGUF-native
quants everywhere — experts as separate per-expert tensors with int8 activations (`gg_i8`), dense rows at their GGUF
sizes (`i6*i8` for q6_K), `hc` as bf16 — and the GGUF's merged per-layer expert tensors split to one tensor per expert.
Floors at 90 % of 640 GB/s. One open question hangs over the table (row 5): stock's dense-row own time cannot move the
pack's dense bytes at 640 GB/s, so the card's real rate on those rows is not yet pinned. Step 2.3's counters (21 Dec
night) half-settle it: the gemv family streams its full weight bytes per launch (bench FETCH_SIZE ≈ the tensor's
bytes, M=2 ≈ M=1, no staging traffic beyond the weights), so a full read's floor is real and the stock row's
0.61 ms own time is chain-wait attribution, not the read — until the stock kernel is counted directly (the served
boot deadlocks under `rocprofv3 --pmc`; "Step 2.3 counters" below).

Own time, `trace_excl.py`, median of the last 60 steps of `out-t1a` (performance level `manual`; times at
`profile_*` levels are not comparable):

| Part | Own us a step | Launches a step | Bytes a step | Floor ms | Most it could save |
|---|---|---|---|---|---|
| Expert `iq2_s` gate/up, exact kernel `gg_gemv_kernel<2,…>` | 3594 | 128 | ~210 MB (20 layers × top-10 × ~1.05 MB gate+up; gate tensor 138 MB, 0.54 MB/expert) | 0.36 | 3.2 ms — 10× over floor, the step's biggest gap. Launch shapes: 40 at 320 blocks (gate tensors: 256×640 rows / 512 a block ✓) then 26@80, 22@1280 (up tensor rows 256×2560 / 512 ✓), 21@64, 14@768, 5@1536 — 88 further rounds over the same tensors, step 4's split cost seen directly |
| Expert down, int8 (`gg_i8_kernel<5,…,520>` ×39, `<4,…,520>` ×9) | 1639 | 48 | ~401 MB (39 layers `iq4_nl` 900 KB/expert, 9 `q2_0` 0.46) | 0.70 | 0.9 ms |
| Expert gate/up, int8 (`gg_i8<2,708>` ×20, `<6,708>` ×17, `<3,708>` ×10) | 2236 | 47 | ~564 MB | 0.98 | 1.2 ms; the same grids step 4 splits |
| Dense rows in our kernel: `iq4_xs` (35+42 launches, 1.84 ms, floor 0.96 — 1.9×), `q4_K` (47, 0.93 vs 0.33 — 2.8×), per-layer `token_embd` rows `iq4_nl` (47@320 blocks, 0.27 vs ~0.08) | 3043 | ~170 | ~0.9 GB (token_embd 338 MB read once a step; attn rows) | 1.6 | 1.4 ms — step 3's range |
| Dense `q6_K`/`q5_K` GGUF rows | 613 | ~105 | pack sizes now read (`rad-info -v` on the served `.rad`, 57.23 GiB, RAD2): `i6*i8`-coded q6_K 1.88 GB (attn_qkv 20.5 MB at 10240x2560 ×22, ssm_out 12.3 MB at 2560x6144 ×29, attn_gate 8.4 MB ×14, attn_q, attn_output, attn_k/v, output 497 MB), u5-coded q5_K 0.35 GB — the pack keeps GGUF-native sizes, not a smaller copy | floor ≥ 3.9 ms at 640 GB/s | **unresolved contradiction:** these rows are stock's in the served config (`gemm_nt_ggml_qk256_gemv`, priority 58, `Q4G_GV_K56` off), whose trace own time (0.61 ms) cannot move those bytes at 640 GB/s. Either the card's real rate is far above 640 GB/s or the dense rows are not fully read per step at 1K. Settle with step 2's `profile_standard` counters before trusting any floor verdict on stock rows |
| `hc` bf16 rows (`q4g_hc_up_mix` 97, `read_aw` 94, …) | 3031 | ~194 | 1.26 GB (4 × 48 tensors of 6.55 MB, bf16) | 2.2 | 0.8 ms — near floor |
| Linear-attn/GDN, attention, router, gather, act (`r4d_gdn` 674, attention at 1K 116, router 304, gather+act+silu ~400) | ~1500 | ~150 | state sizes not sized at 1K | mostly small | attention grows with context — step 2's range |

Answers to step 1 item 4 (the 13 Dec question):

- Pack sizes read: `rad-info -v` on the served `.rad` (`wt/build/rad-info-v.txt`, 140,403 lines — the pack stores
  experts as separate per-expert tensors, 900.25 KB down `iq4_nl` etc.; the GGUF merges them into one tensor per
  layer). GGUF and pack agree on bytes per layer: the pack keeps GGUF-native quants (`i6*i8` for q6_K).
- The model's `iq2_s` tensors are exactly the 40 expert gate/up tensors (`blk.N.ffn_gate_exps.weight` and
  `ffn_up_exps.weight` for 20 layers, shape (256, 640, 2560)); the second shard adds none. There are **no dense
  `iq2_s` tensors**. All 128 `gg_gemv_kernel<2,…>` calls a step run over expert tensors through the non-MOE
  dense form (40 first-round launches + 88 follow-up rounds), and step 3's switch reaches them, but the follow-up
  rounds are step 4's cost, not step 3's.
- The dense `q6_K`/`q5_K` types are absent from `gg_gv_pf_type()` **and** from `gg_launch_gemv`'s type switch
  on this branch (it existed in v0.1.4: `Q4G_GV_K56=1` in the 18 Dec rows-scale branch routes them into
  `gg_gemv_kernel<9>/<10>` — it lost to stock's then, and the review's "Not written" table refers to that loss).
  Before step 3: the type lists need `GG_Q5_K`/`GG_Q6_K` (this branch dropped them again — check with the
  worklist's author which is intended), and row 5's contradiction above wants settling first: if stock is already
  reading these rows near the card's real ceiling, step 3's wins lie only in the `iq4_xs`/`q4_K` rows.
- Expert counts settle against the trace by type: down `iq4_nl` ×39 and `q2_0` ×9 layers, gate/up `iq2_s` ×20,
  `iq3_xxs` ×17, `iq3_s` ×10, `iq4_xs` ×1 — one `gg_i8` launch per layer matches the trace's 39/9/20/17/10, and
  `iq4_xs`'s one layer runs the MOE form (1 launch, 99 us, near floor).

Order check (rule 2): the table puts step 4's second-round cost (88 launches a step on `iq2_s`, and the same
grids under the int8 rows) above step 3's dense gap (1.9-2.8× over floor, ~1.6 ms to win). The worklist order
(3 before 4) stands only because step 4 is host-only and cheap; both stay.

### Step 2's trace (unchained, 21 Dec night)

One boot, `RADIANCE_AQL_HOST_CHAIN=0`, rocprofv3 kernel trace, the step-0 build, the default config
(`serve/coder-default.yaml` + `coder-default.env` + `Q4G_I8_ROWS=4`), frozen document (a snapshot of the
2767 files `ctx_decode2.py`/`needle.py` filter from the source tree, pinned for the round; it differs from
g8-vattn's gone scratchpad doc — depth and method identical, gates are within-round). Worklist 2.1's gates
verified in the serve log: `expert prefetch on: 2 copies a routed layer by DMA, ring 12.47 MiB`, and
`chained launches: off`. No `--deterministic` anywhere. Depths 1K/32K/128K/246K; ledger `build/step2/tr/`
(trace CSV 508 MB, `analysis-s2a-own.txt`, `families-s2a.txt`). The traced unchained ms/step (28.88/23.68/
25.03/26.19) is not comparable with g8-vattn's chained numbers or with served times — the trace's job was
the launch structure, and the A/B's boots (untraced) give the times.

**The tail is not in the kernels.** Unchained, a `gg_i8` launch's duration is its own: p50 38-40 µs at every
depth, totals 4.04/3.82/4.19/4.51 ms a step, and the >120 µs tail nearly vanishes — 1.4/0.4/1.6/2.9 launches
a step carrying 0.29/0.06/0.32/0.66 ms, against the chained read's 21.8 a step carrying 7.75 ms at 246K.
No slow launch overlapped any copy, prefetch or KV kernel on the other queues (zero of 751 at 246K; the
expert-prefetch DMA queue runs ~0.14-0.18 ms a step, flat with context), and the gap before a slow launch is
no larger than before a fast one (263 vs 243 µs at 246K — the gap is the rest of the step's queue-2 work).
The g8-vattn "expert tail" was chain-wait attribution: a chained `gg_i8`'s own time includes the wait behind
the chain, and at 246K that wait was large. Unchained, the expert kernels are fast at every depth.

**Where the 246K step actually goes** (unchained own time, ms a step; launch counts flat, so these are
per-launch slowdowns, not more launches):

| Part | 1K | 246K | Δ | Notes |
|---|---|---|---|---|
| `gg_gemv` dense rows | 8.10 | 7.95 | −0.15 | flat |
| `gg_i8` experts (ours) | 4.04 | 4.51 | +0.47 | 95 launches a step, 42.5→47.5 µs each |
| `hc` hyper-connections | 3.18 | 3.19 | +0.01 | flat |
| stock MoE `moe_gemm_q_kernel` | 0.05 | 0.86 | **+0.81** | 1 launch a step, 52→860 µs (×16.7) |
| stock MoE `moe_down_dec_kernel` | 0.03 | 0.46 | **+0.43** | 1 launch a step, 30→460 µs (×15) |
| QSA sparse attention (`qsa_score_mx`+`qsa_merge`+`qsa_local`) | 0 | 1.04 | **+1.04** | 13 launches each a step, 0 at 1K/32K: the path switches on at 128K+; `KV-STREAMING.md`: `qsa_score` reads every complete `kv_qsa_bkey` block each step (208 MiB at 262K) |
| stock `iqr_gemv_kernel` | 0.06 | 0.26 | +0.20 | 4 launches a step, 14.5→64 µs (×4.4) |
| GDN linear attn, router, gather, elementwise | ~1.4 | ~1.5 | ~0 | flat (`r4d_gdn` 0.68 both) |

The three stock MoE/IQR kernels are Radiance's (`libr4d/r4d_moe.hip`), and the trunk's experts are all ours
(95 `gg_i8` a step) — the 1-a-step counts point at the **draft head's expert path** [inference, not proven:
who calls them at decode was not traced]. If the draft head's experts sit in the host pool at long context
(the KV pool's ceiling grows with context), each draft reads them over PCIe — which would explain a fixed
shape getting 15× slower. The step-2.4 arm the trace suggests: `draft-expert-placement: host` (the key exists
for exactly this: "the drafter's experts fit beside a trunk that already fills the card").

**Consequences for step 2.4.** The `place-shadow-slots: 8` / `place-turnover-floor: 8` arm **cannot run as
written**: neither is a key of radiance 2.11.0 (the parser refuses `place-shadow-slots` with "is not a key";
no such flag in `--help`, no such string in the binary) — the mover's slot counts are compile-time constants
(`RAD_PLACE_SHADOW_SLOTS` 32, `RAD_PLACE_TURNOVER_SLOTS` 3×moves−32). Recorded, not run. The expert-profile
arms stand: the profile is built (`--expert-stats` at 128K+246K, `profiles/ep-long.json`, 49 layers × 256
experts, 499,200 decode picks). The trace does not rule a placement win out — served mode is chained, and
the A/B measures served ms a step — but it says where to look first.

### Step 2.4's A/B (settings, interleaved, 21 Dec night)

`boot2.sh`: the step-0 build, the runtime image 2.11.0, the served config and env verbatim
(`RADIANCE_AQL_HOST_CHAIN=1` kept — the A/B measures served times), `ctx_decode2` at 1K/128K/246K on the
round's frozen document, three interleaved boots per arm after one discarded warm-up. Arms: `ctl` (default),
`prof` (+ `expert-profile: /profiles/ep-long.json`, the measured decode counts), `prof6` (+ `expert-pin-top
0.6`), and `drafthost` (+ `draft-expert-placement: host` — the trace's suggestion, added beyond the worklist;
the key exists in 2.11.0: "host pins them in the host pool before any strategy runs"). The stats boot that
made the profile ran **unchained** by a script bug (the env file's chain line was stripped before the fix);
the profile JSON is unaffected — expert counts don't depend on chaining. Ledger `build/step2/tr/`
(`ctx-s2{c,p,d,f}{1,2,3}.txt`, `ab2-summary.py`).

Median ms a step (3 boots each; the spread column is min-max within the arm):

| Arm | 1K | 128K | 246K | spread (1K/128K/246K) | Δ vs ctl (1K/128K/246K) |
|---|---|---|---|---|---|
| ctl | 21.43 | 23.80 | 24.34 | 0.07 / 0.06 / 0.05 | — |
| prof | 21.06 | 23.13 | 23.86 | 0.05 / 0.14 / 0.27 | **−0.37 / −0.67 / −0.48** |
| prof6 | 21.11 | 23.11 | 23.88 | 2.54 / 0.11 / 0.05 | −0.32 / −0.69 / −0.46 |
| drafthost | 29.18 | 25.42 | 25.52 | 4.60 / 0.44 / 0.09 | +7.75 / +1.62 / +1.18 |

- **`prof` wins at every depth, beyond the spread** (3-6× it): the worklist's pass criterion
  ("ms a step lower at 128K and 246K beyond the spread, 1K not slower") is met. `prof6` is indistinguishable
  from `prof` (its 1K spread is one outlier boot, 23.63 vs 21.09/21.11): pin-top 0.6 adds nothing measurable
  over the plain profile at these depths.
- **Text gates:** the needle at 246K (seed 777, identical doc every arm) returns all three codes exactly in
  all four arms, same message hash `a47ff9079366`; the ctx text hashes are identical across arms at every
  depth (`cc7652a8c9`/`91e78502ca`/`7ced2ed364`) — no arm changes a bit.
- **Fit (CONCURRENCY.md):** every arm's boot plan is the ctl's — experts 17.83 GiB, kv cache 7.38 GiB,
  "backs 2 sequences all at 262144 tokens at once" (drafthost: experts 17.93 GiB, the drafter's 1.21 GiB
  moved to the host pool, KV unchanged). Two full-length requests still fit in all four arms.
- **`drafthost` loses, decisively at 1K** (+7.75 ms median; its best boot is still +3.9): pinning the
  drafter's experts in the host pool makes every draft read them over the link, at every depth. This
  refutes the trace's easiest reading — the 246K draft-head slowdown is **not** fixed by host placement, so
  the draft experts were not simply being read from host in the default config; what slows them 15× there is
  open (step 2.3's counters are the next look). Its 1K time is bimodal across boots (25.31 vs 29.18/29.91,
  same config, same plan, same output hash) — recorded, not explained; the loss holds in every boot.
- **Not promoted:** `prof` is a config win, not a source switch — the promotion line (serve config + SERVE.md)
  is the maintainer's call, per the worklist's record rule.

### Step 2.3 counters (21 Dec night)

The question: are the displaced experts read in place over the link at 246K? Three routes were tried; one
completed, one is blocked, and the third re-ran the 13 Dec step that couldn't measure with the lessons
it now has.

**Route 1 — the served gauge, no profiler, `profile_standard`: done.** `counters2.sh` phase 1: the served
boot (chained, `expert prefetch on`) decodes 1K→246K with `/metrics` sampled 77 times.
`radiance_fleet_host_read_bytes` (a software count of chunks `out && hloc==kAtBase` — weights mapped for
in-place host reads; `dev_page_live_bytes`, paging.cpp:1363) is **0 at every sample** at both depths
(`vram_bytes` constant 33,482,808,900). No paged chunk is read in place from host at any depth: the
displaced experts are copied into VRAM by the prefetch DMA queue. (The run's own times, 57.83/68.52 ms a
step, are at `profile_standard` and not comparable with `manual`.) Ledger `build/step2/tr/metrics-s2cnt.txt`.

**Route 2 — the served PMC counters: blocked.** `rocprofv3 --pmc` on the served boot deadlocks the device;
the engine's 60 s watchdog kills the boot, and the last attempt hung the server in `kfd_wait_on_events`
(container killed). Five combinations, all blocked at `profile_standard`:
- `FETCH_SIZE GL2C_EA_RDREQ` (two counters): rocprofv3 SIGSEGVs at start.
- `FETCH_SIZE` alone, chained: the device stalls in `r4dchain_fill16` (64 packets behind).
- `FETCH_SIZE` alone, unchained: the same stall.
- `FETCH_SIZE` alone with `--kernel-exclude-regex r4dchain_fill16`, chained and unchained: the stall
  stands, and on the second attempt 177 kernels were still active (queue-sync timeout, server hung).
Ledger `build/step2/tr/serve-s2c{,u}.log`, `serve-s2c3{,u}.log`. Excluding the stuck kernel does not help:
it is a rocprofv3 × live-chain-pipeline interaction, not a counter mis-configuration.

**Route 3 — the bench counters (T2 pattern, standalone kernels, no server, `profile_standard`): done.**
`counters-bench.sh` plus the gemv re-run (the T2 case strings' `table`/`env` suffixes are case kinds of the
old `gemv_bench_DQ4GI8` binary; the current `build/so/gemv_bench` takes `TYPE N K M`), then `counters-t2.sh`
with the rest of T2's set:
- The three-counter set `FETCH_SIZE GL2C_HIT GL2C_MISS` SIGSEGVs rocprofv3 in every case: the multi-counter
  SIGSEGV reproduces off-pipeline too — a profiler bug on gfx1201 (SDK 2.11.0), not served-specific.
- `FETCH_SIZE` alone works everywhere and reads **nonzero** — the 13 Dec T2 "everything reads 0" was the
  performance level: 0 at `manual` (the Radiance 2.11.0 note), nonzero at `profile_standard`. Per-launch
  FETCH_SIZE (KiB-scale units) matches T2's byte bookkeeping, so the kernels stream the full weight bytes
  per launch and the second token row comes from cache (M=2 ≈ M=1):

| Bench (10 experts / one matrix, M rows) | Kernel | FETCH_SIZE median | T2 weight bytes |
|---|---|---|---|
| moe iq2_s 1280x2560, M1 | `gg_i8_kernel<2,R4dUnchained>` | 10,310 | ~10.5 MB |
| moe iq2_s 1280x2560, M2 | same | 10,315 | ~10.5 MB |
| moe iq4_nl 2560x640, M2 | `gg_i8_kernel<5,R4dUnchained>` | 9,028 | ~9.2 MB |
| gemv q4_K 640x2560, M2 | `gg_gemv_kernel<0,1,false,…>` | 917 | ~0.9 MB |
| gemv iq4_nl 2560x640, M2 | `gg_gemv_kernel<5,1,false,…>` | 903 | ~0.9 MB |

n = 4254 (moe) / 4258 (gemv) launches each; `__amd_rocclr_copyBuffer` (the table copies) reads 3.0-10.5 KiB.
Ledger `build/step2/tr/bench-pmc/`, `counters-bench.log`.

`counters-t2.sh` then re-ran the 13 Dec T2 step that couldn't measure, with the lessons: every T2 counter
singly (the multi-counter sets SIGSEGV rocprofv3, on- and off-pipeline), `profile_standard` (counters read 0
at `manual`), the bench route (the served boot deadlocks under `--pmc`). All 40 runs (8 counters × 5 cases)
completed. Per-launch medians:

| Counter | moe iq2_s 10 experts | moe iq4_nl 10 downs | gemv q4_K 640x2560 | gemv iq4_nl 2560x640 |
|---|---|---|---|---|
| FETCH_SIZE (KiB) | 10,310 (M1) / 10,315 (M2) | 9,028 | 917 | 903 |
| GL2C_MISS | 41,344 (M1) / 41,364 (M2) | 36,313 | 3,678 | 3,652 |
| GL2C_HIT | 64,480 (M1) / 65,799 (M2) | 74,456 | 9,250 | 11,777 |
| GL2C_EA_RDREQ | 41,241 (M1) / 41,262 (M2) | 36,109 | 3,668 | 3,612 |
| SQ_INSTS_VALU | 5,164,190 | 3,224,750 | 886,080 | 1,135,040 |
| SQ_INSTS_SALU | 1,472,490 | 1,613,700 | 393,600 | 766,080 |
| SQ_INSTS_LDS | 358,710 | 135,500 | 33,920 | 126,400 |
| SQ_WAVES | 1,840 | 2,000 | 640 | 2,560 |
| GRBM_GUI_ACTIVE | 145,833 | 114,280 | 64,602 | 45,800 |

Ledger `build/step2/tr/t2/`, `counters-t2.log`. What it answers:
- **T2's main question is settled:** per-launch FETCH_SIZE is the full weight bytes, and M=2 ≈ M=1 — the
  second token row comes from cache and the kernels only stream weights; no fetched staging or activation
  traffic (the GL2C counters' extra over the weight bytes are in-cache re-reads: L2 hits exceed misses,
  ~1.5× in the expert kernels and ~2.5× in the dense ones, while fetched bytes stay at the weight count).
- **GL2C_EA_RDREQ is the external/DRAM path, not host/PCIe:** it equals the L2 misses to within 1 % in every
  kernel, so L2 misses reach DRAM 1:1 and the weight stream is L2-cold per launch (misses ≈ the weight
  bytes in 256-B units: 41,344 × 256 B ≈ 10.6 MB ≈ T2's ~10.5 MB). It cannot count in-place host reads —
  the gauge (route 1) is the host-read answer.
- **The instruction mix is unpack/multiply-heavy:** VALU is 57-66 % of VALU+SALU+LDS per dispatch (SALU,
  the loop and addressing overhead, is 20-40 %; LDS small), so the kernels are busy issuing, not idle
  waiting on loads — GRBM_GUI_ACTIVE (per-dispatch active cycles, 45.8k-145.8k) is the time to check
  against, in its own units.
- `WRITE_SIZE` is still not offered at `profile_standard` (as at `manual`), so write traffic stays unmeasured.

**What step 2.3 settles so far.** (a) Displaced experts are not read in place over the link at any depth —
the gauge is 0, the prefetch queue copies them — so the 246K draft-head slowdown is not "reading them from
host" in the default config either (consistent with `drafthost`'s loss; what slows them 15× there is still
open). (b) Row 5 of step 1's table is half-settled: the bench proves the gemv family streams its full
weight bytes per launch (no staging or activation traffic beyond the weights), so the dense rows' floor is
real — the served stock row's 0.61 ms own time cannot be that read at 640 GB/s (2.2 GB in 0.61 ms is
3.6 TB/s), and keeps the trace's chain-wait caveat until the stock kernel itself is counted. (c) The level
gate is confirmed: counters need a `profile_*` level. The 13 Dec T2 row below is re-run and settled with
these lessons (`counters-t2.sh`: every T2 counter singly, `profile_standard`, the bench route) — see the
counter table above.

### Step 3: dense rows in 16-wave blocks, `G4R_GV_W16=1` (21 Dec night)

The W16 form (commit `55442ca`: at 2 or more token rows, 16 waves a block share one staged copy of the token
rows; dense rows of q4_K, iq4_xs, iq4_nl and iq2_s, bf16 outputs) was extended to **q5_K and q6_K** (pat's
ruling, restoring K56's dense-row service with the PF forms). The extension touched the dispatch surfaces
**and** the two type-indexed host tables — the round's `launch refused` error: `kGgTypes` and `gg_tab_bytes`
lacked the two new entries, so `gg_type("q5_K")` returned null and the launch died `RAD_E_DTYPE`. Both added;
guarded by the NEW-KERNELS.md section-4 line naming the type's five registration surfaces. Build
`cmake-i8-s3` (Radiance 2.11.0 SDK): `g4r_kernels.so` 24,565,568 B, sha256
`30cf5f76799f99a5d650266e013c43fbcc111179cdcfa0d2a6c8fe60a4038d20`; `host_check.sh` (524,288 checks per new
type) and `chain_check.sh` (234 of 589 chained, 0 ordering violations) pass; smoke at 2 rows, q5_K 167.5 →
139.7 µs (−16.6 %), q6_K 158.0 → 155.6 µs (−1.5 %), checksums identical off/on.

**Compiler report (step 3.1).** 258 `gg_gemv_kernel` instantiations (all in co0), aggregate `vgpr 61–216`,
`sgpr ≤ 107`, `static lds ≤ 16`, and **`vgpr_spill_count` 0 in every one** — no spill in the weight loop
anywhere. Reading the mangled names: `r4dchain`/`R4dUnchained` are marker structs (r4d_chain.h:33), so the
`LiN` that follows them is the **PF** parameter (0 plain, 1 fence, 2 W16, 3 fence|W16), not the chain — and a
per-instantiation key must include the **MOE** bit, since MoE and dense instantiations share (T, RPW, PF, CH,
OT) and collide. **PF does not change register allocation**: for every (T, RPW, MOE, CH, OT) the four PF
values are identical. The W16 form (16 waves a block, `__launch_bounds__` 512):

| type | RPW 2, PF 2 | RPW 2, PF 3 | gate ≤ 96 |
|---|---|---|---|
| q6_K (210 B/sb) | 112 | 112 | not met |
| q5_K (176 B/sb) | 143 | 143 | not met |
| q4_K (144 B/sb) | 99 | 99 | not met |
| iq4_nl (18 B/sb) | 95 | 95 | met |
| iq4_xs (136 B/sb) | 160 | 160 | not met |
| iq2_s (82 B/sb) | 216 | 216 | not met |

The ≤ 96 gate is met only by iq4_nl (95): q4_K (99), iq4_xs (160) and iq2_s (216) do not clear it, nor do the
two extended types (143, 112). With register pressure flat across PF and above the gate, the W16 speedup
below is **not an occupancy
effect**: the shared staged copy of the token rows moves the activation reads from per-wave L2 traffic to one
LDS copy per block, while the weight stream is unchanged (T2: full weight bytes per launch, L2-cold).

**Bench (step 3.2).** 48/48 cases (6 types × 2 shapes × M 1–4, off/on, 5 alternating rounds), all checksums
identical across arms; M 1 unchanged by construction (W16 only at M ≥ 2). At 2 rows, µs:

| type | 10240×2560 off → on (spread) | 2560×6144 off → on (spread) |
|---|---|---|
| q6_K | 158.06 → 155.66 (−2.40; 0.10) | 111.26 → 108.60 (−2.66; 0.11) |
| q5_K | 167.66 → 139.60 (−28.06; 0.19) | 97.46 → 91.17 (−6.29; 0.18) |
| q4_K | 133.97 → 124.02 (−9.95; 0.24) | 88.83 → 76.43 (−12.40; 0.16) |
| iq4_nl | 128.49 → 111.22 (−17.27; 0.26) | 89.05 → 75.61 (−13.44; 0.09) |
| iq4_xs | 108.53 → 109.24 (+0.71; 0.46) | 82.95 → 74.28 (−8.67; 0.02) |
| iq2_s | 128.50 → 107.66 (−20.84; 0.73) | 150.09 → 112.12 (−37.97; 0.12) |

**Pass met**: q6_K, the type with the most bytes (210 B/superblock), is faster at 2 rows beyond its own spread
on both shapes. Outliers recorded, not passed on — slower beyond their spreads: q5_K 2560×6144 M3 +6.55
(spread 0.24) and M4 +4.77 (0.16), q5_K 10240×2560 M4 +3.36 (1.18), iq4_xs 10240×2560 M2 +0.71 (0.46) and
iq4_xs 2560×6144 M3 +4.74 (0.29).

**Served A/B (step 3.3).** `ab3.sh`: the step-3 build on the 2.11.0 runtime, default served config,
`Q4G_I8_ROWS=4`, `G4R_GV_W16` unset vs `=1`; one discarded warm-up boot, then 3 interleaved off/on boots;
`ctx_decode2` (one request) and `ctx_decode2x2` (two concurrent) at 1K/128K. Median ms a step (3 boots each;
spread is min-max within the arm):

| leg | 1K off → on (spread) | 128K off → on (spread) |
|---|---|---|
| one request | 58.63 → 58.55 (−0.08; 0.04 / 0.03) | 61.81 → 61.72 (−0.09; 0.10 / 0.02) |
| two requests | 77.61 → 77.01 (−0.60; 0.16 / 0.01) | 81.36 → 80.96 (−0.40; 0.29 / 0.11) |

Text hashes identical across arms for all four cases. **Pass met**: the one-request ms a step is lower at 1K
beyond its spread (0.08 > 0.04) and not higher at 128K (−0.09); the two-request leg is clearly faster
(−0.60 / −0.40), consistent with W16 engaging at M ≥ 2 — a one-request decode is M = 1, so its small delta is
secondary. The two 128K requests fit together (no OOM) but return empty content in both arms
(`e3b0c44298`) — the two-request 128K window sits at the context/KV edge; consistent across arms, so it does
not affect the comparison.

**Harness note.** `ctx_decode2x2.py` had never run end-to-end; it failed three times in a row, each failure
costing a full card boot (an unclosed paren at the final `print`, `os.getsize` where the API is
`os.path.getsize`, and a generator that unpacked the content strings into the token count). Cause: the script
was written but never compile-checked before its first card use. Guard: `ab3.sh` now `py_compile`s both decode
scripts before any boot. A fourth failure was the A/B driver itself: `ab3.sh` was edited **while it was
running** (the guard added mid-execution); bash re-read the shifted file and re-ran a function-local `$tag`
reference in top-level scope (`tag: unbound variable`). Guard: finish every edit to a script before it starts.

Ledger `build/step3/tr/` (`ctx-s3{w,o1,o2,o3,n1,n2,n3}.txt`, `ctx2-s3*.txt`, `serve-s3*.log`), `ab3-summary.py`.

**Promotion:** the switch's default stays off; the W16 served win (above all the two-request leg) is the
maintainer's call to promote.

### Review of the 2.11.0 run, steps 0-5 (22 Dec), before the move to 2.12.0

Read against the ledgers, not the session notes. What holds, what doesn't, and what the 2.12.0 redo changes.

- **Every served run from 22:07 on 21 Dec ran on a card whose memory path was capped at about a quarter of its
  bandwidth** (corrected 22 Dec; this bullet first blamed the claim change below). The step-2 counter boot
  (`s2cnt`, 22:07, the step-0 build, no plugin change) decoded at 57.8 ms a step against 21.1-21.4 for the same
  build minutes before, and every later served boot, steps 3 and 4 on every build, ran at 58.2-58.7. The counter
  scripts (`counters2.sh` and the three after it) set `profile_standard` and on exit wrote `manual` back. That
  does not undo `profile_standard`'s clock limits: the card stayed at `manual` with the data-fabric clock held at
  its lowest level (313 MHz while 100 % busy), and on 22 Dec a plain read of a VRAM-sized buffer still ran at
  158.9 GB/s (a buffer inside the 64 MB Infinity Cache: 1,860 GB/s). The level file was last written at 22:48:18,
  three seconds after the last of 300 kernel `failed to disable PTL` messages (16:15-22:48, the counter sessions).
  Separately, LACT has applied nothing since the 20 Dec boot (its config names the card at PCI 00:07.0; it is at
  00:08.0). So steps 3 and 4's served deltas (−0.08/−0.60 ms, −0.27 ms) were measured on a capped card and are
  not served results.
- **Step 3's claim change was real, and its served cost is unmeasured.** `7fb8a6d` put q5_K and q6_K into
  `cGemv256`, the default gemv row, at stock's priority 58: with every switch off the plugin claimed stock's
  q5_K/q6_K dense decode rows (kernel selection `g4r_kernels 932, libr4d 1664` against the step-0 build's
  `769, 1827`), every checksum the same. Fix: `3e00246` (their own row behind `G4R_GV_K56=1`, as v0.1.4).
  Guard: `tests/claims_check.sh` (`e49d837`); on the step-3 build it fails on exactly that line. Why it wasn't
  seen: step 0's gates are kernel checksums, which can't see a claim, and no served comparison against the build
  before ran.
- **Step 3's one-request pass was inside the noise anyway:** −0.08 ms at 1K is under rule 10's 0.1 ms, whatever
  its spread. The record's "pass met" for that leg doesn't hold. The two-request leg (−0.60) was beyond it, on
  the capped card.
- **Step 3's build hash is not the served binary's.** The record gives `30cf5f76…` (24,565,568 B); the
  `g4r_kernels.so` in `cmake-i8-s3` that the bench (00:40) and the A/B (01:30) loaded is `862402fc…`
  (24,565,728 B), relinked at 23:49 (`cmake-i8-s3c.log`) after the hash was taken.
- **Step 4's two-request text flip was not the split.** Boot `s4n2` (split on) returned other text on both
  requests (`c6fed1ba35`/`0517a4872b`); the notes put it down to the split's summation order. But all 13 bench
  cases give the same checksum off and on (M 1, 2 and 4), so the split computes the same bits for a given batch.
  `s4n2` also took 262 decode steps against 267-268 in every other boot, and the off arm itself moved between
  267 and 268 steps with the same text: `ctx_decode2x2.py` starts both requests on two threads at once, so which
  steps they share varies boot to boot. The likelier cause is the batch alignment, not proven. Either way, a
  two-request leg's text hash is only a gate if the arrival is fixed; the one-request legs carry the text gate.
- **Step 4's bench is internally sound and externally unexplained.** The null first run (every case flat) was
  `tests/moe_bench.sh`'s hand-kept `-e` list, which lacked `G4R_MOE_SPLIT`; fixed for good in `7fe8776` (every
  `G4R_*`/`Q4G_*`/`EXPERT_*` through an env file). The corrected run's off/on pairs are valid against each other,
  but its absolute times are about twice step 0's for the same kernel and checksum (iq4_nl 2560x640, 1 token,
  10 experts, int8: 50.3 us there, 22.5 us in step 0b): a different binary (`moe_bench.sh` compiles the kernels
  into the bench; `so_tests.sh` loads the built `.so`) and `G4R_I8_TRI/WIDE/HOLD` set. Not resolved; the redo
  runs both harnesses on one case.
- **Step 0's W16 gate tested nothing:** `G4R_GV_W16` engages only at two or more token rows, and every dense case
  ran at M=1. Step 3's bench (M 1-4, checksums identical) covers it later. The ledgers hold 65 runs (45 in
  `step0/`, 20 in `step0b/`), not 53. The first pass's expert mismatches against v0.1.4 were the int8 setting
  (v0.1.4 reads only `Q4G_*`); step 0b, with it set per side, matches at both settings.
- **Step 5 holds:** the disassembly settles it ("not needed"); the switch is out (`1391f2b`).
- **Step 2 holds** (its A/B ran on the step-0 build: `prof` wins at every depth on 2.11.0).
- **Not the round's, found on the way:** `rad_qsa.h` was changed by `5e0d843` and still marked `same`
  (`manifest.py check --radiance` catches it; fixed in its own commit).

The 2.12.0 redo (below) starts again at step 0, with the gates made stricter: claims, M=2 cases, 2-token expert
cases, and the served comparison against v0.1.4 that the 2.11.0 move never ran.

### Step 0 on 2.12.0 (22 Dec)

**PASS: the 2.12.0 build answers and runs like v0.1.4.** One pack and one config (`serve/coder-default.yaml`,
`Q4G_I8_ROWS=4`), every switch off. R = v0.1.4 on Radiance 2.10.1, O = the 2.11.0 round's step-0 build on 2.11.0,
N = this branch (`e49d837`) on 2.12.0.

Card: 69 of 69 checksum comparisons identical (R/O/N; N against N with `G4R_GV_W16` or `G4R_MOE_SPLIT`), and q5_K/q6_K
8 of 8 between R and N (O has no such kernel). `chain_check` 210 of 541, 0 and 0. `claims_check` 26 rows; `G4R_GV_K56=1` adds
exactly the one row. `gemv_bench` times of identical code differ 3-6 % between builds: every slow case is a kernel whose
code straddles a 64 KiB boundary of the code object (a correlation over six types, not yet shown by moving one kernel).

Served: 3 interleaved boots an arm after a discarded one, greedy, median ms a step (min-max), VRAM 639.1 GB/s before and after:

| | R | O | N |
|---|---|---|---|
| 1K, one request | 19.05 (19.04-19.06) | 21.15 (21.13-21.36) | 19.03 (19.02-19.05) |
| 128K, one request | 25.32 (25.21-25.38) | 23.54 (23.52-23.57) | 25.29 (25.27-25.29) |
| 1K, two requests | 29.18 (29.08-29.91) | 30.13 (30.07-30.23) | 28.98 (28.95-29.83) |
| Drafts accepted, 1K | 237 of 262 | 228 of 272 | 235 of 264 |
| Drafts accepted, 128K | 240 of 259 | 241 of 259 | 237 of 262 |
| 128K prefill, s | 42.4 | 41.9 | 42.0 |

One-request text is identical on all three at both depths. The 246K needle is exact on R and N, same message hash.

Open:

- **2.11.0 was 2.1 ms slower at 1K and 1.8 ms faster at 128K,** both far beyond the spreads. Not explained. Its draft
  head used the flat norm, and its boots moved fewer experts (first cycle: 6,570 demotions against 7,984 on N); neither is
  shown to be the cause. The 128K gain is worth finding: it is as large as any gap in step 1's corrected table.
- **The two-request text is no gate.** `ctx_decode2x2.py` hashes only the answer, which is empty when the 500 tokens go
  to reasoning (`e3b0c44298` is the hash of nothing), and R disagrees with itself between boots.

### Step 1's table, corrected (22 Dec)

The first table read stock's kernel names with our type numbers. `libr4d` and this plugin both have a
`gg_gemv_kernel<T, ...>`; in stock's enum (`libr4d/r4d_ds41_ggml.hip`) 1 is q5_K and 2 is q6_K, in ours 1 is iq4_xs and
2 is iq2_s. Ours carry a sixth template argument (`..., 0>`), stock's five. The trace's 128 `gg_gemv_kernel<2,...>` calls
a step match the pack's 128 dense q6_K tensors at every row count (40 of 2560, 26 of 640, 22 of 10240, 21 of 512, 14 of
6144, 5 of 12288), and the one `float` call is the 248,320-row output layer. So there is no 10x gap on `iq2_s`, there are
no "88 follow-up rounds", and the q6_K/q5_K contradiction (row 5) is gone.

Same frozen trace (`out-t1a`, depth 1, 1K), bytes from the pack's own inventory, floors at the 639 GB/s measured by
`tests/vram_bw.sh`:

| Part | Whose kernel | Own ms | GB | Floor ms | GB/s reached | Gap ms |
|---|---|---|---|---|---|---|
| Dense q6_K (128) and q5_K (35), unchained | **stock** | 4.70 | 1.70 | 2.67 | 362 | **2.0** |
| Experts, int8 (95) and one exact | ours | 3.97 | 1.00 to 1.96 | 1.57 to 3.07 | 252 to 494 | 0.9 to 2.4 |
| `hc` | ours | 3.03 | 1.28 | 2.01 | 423 | 1.0 |
| Dense q4_K, iq4_xs, iq4_nl (136) | ours | 1.93 | 0.41 | 0.64 | 213 | 1.3 |
| Output layer, q6_K | **stock** | 1.05 | 0.52 | 0.82 | 496 | 0.2 |
| Draft output head, 2-bit | **stock** | 0.29 | 0.17 | 0.27 | 606 | 0.0 |
| GDN, router, attention, gather, activations | both | 2.4 | small | - | - | not bandwidth |
| Idle between kernels | - | 1.00 | - | - | - | 1.0, about 0.79 of it beside stock's unchained rows |

The expert range is the overlap between the two token rows' experts, which nothing has counted: 10 distinct a layer if
they agree, 19.6 if routing were random. A step's floor is therefore 8.4 to 9.9 ms against an 18.5 ms span, 45 to 54 %.

What it changes in the worklist:

- **The largest gap is stock's q6_K/q5_K dense rows,** 2.0 ms plus most of the idle. No step aimed at them: step 3
  added them late, and its served test ran on the capped card. `G4R_GV_K56=1` with `G4R_GV_W16=1` serves them with our
  chained kernels. K56 alone lost on 18 Dec, before W16 existed; the pair is unmeasured on a healthy card. It goes first.
- **Step 4 (`G4R_MOE_SPLIT`) lost its main evidence,** the follow-up rounds. It may still help the int8 expert grids.
- **Step 3 for q4_K, iq4_xs and iq4_nl stands** (1.3 ms, the lowest rate in the table).
- **Steps 6 and 7 (chain polling) can reach only about 0.2 ms** of the idle; chaining the q6_K/q5_K rows addresses the rest.
- **Long context (step 2) is a separate gap** and isn't in this 1K table.

Stock's q6_K rows by shape, same trace (own time, median of 60 steps; 2 token rows):

| N x K | MB | Calls a step | us | GB/s | Over the floor, ms a step |
|---|---|---|---|---|---|
| 2560 x 6144 | 12.9 | 40 | 38.2 | **338** | **0.72** |
| 10240 x 2560 | 21.5 | 22 | 50.7 | 424 | 0.37 |
| 640 and 512 x 2560 | 1.3, 1.1 | 47 | 7.8, 7.1 | 173, 151 | 0.26 |
| 6144 x 2560 | 12.9 | 14 | 26.3 | 490 | 0.09 |
| 12288 x 2560 | 25.8 | 5 | 52.3 | 493 | 0.06 |

The same bytes take 45 % longer as few wide rows. Two candidate causes, neither tested: 320 workgroups against about 256
resident, so a nearly empty second round; and stock's chunked path, which re-stages the token rows behind a barrier for
each chunk of K when they don't fit in LDS whole (`KC`, `libr4d/r4d_ds41_ggml.hip`). Splitting K may help this shape only.
Ruled out: the gfx1201 stall on workgroup counts that are multiples of 256 (rdna-boosts INVARIANTS r413; tried on our
kernels 19 Dec, no served gain). The shapes that hit it, 768, 1280 and 1536 groups, are the faster ones.

### Step 3 on 2.12.0: the dense rows' switches (22 Dec)

One build (`e49d837`), switches only, 3 interleaved boots an arm after a discarded one, 1K context, VRAM 639.1 GB/s before
and after. Median ms a step (min-max):

| Arm | One request | Against off | Two requests | Against off |
|---|---|---|---|---|
| off | 19.06 (19.04-19.07) | | 27.12 (26.93-27.22) | |
| `G4R_GV_W16=1` | 19.14 (19.13-19.14) | +0.08 | 26.85 (26.82-27.51) | -0.27, inside the spread |
| `G4R_GV_K56=1` | 19.17 (19.16-19.20) | +0.11 | 27.53 (27.45-27.64) | +0.41 |
| both | **18.80** (18.75-18.81) | **-0.26** | **26.80** (26.80-26.82) | **-0.32** |

**The pair wins, 1.4 % a step; neither does alone.** The switches interact: W16 reaches the q6_K and q5_K rows only when K56
gives them to us. One-request text is identical in every boot. Not checked: long context, the 246K needle, a long run.
Both stay off by default until those are done.

### Wide dense rows staged whole: lost (22 Dec)

`G4R_GV_WHOLE=1` (`35731c0`, taken out after) let a pass stage its token rows whole up to 64 KiB of LDS instead of in
chunks past 36 KiB. `gemv_bench`, 2560x6144, 2 token rows, us (control repeated within 0.5 %; same checksums throughout):

| Type | MB | Chunked | Whole | Chunked, 16 waves | Whole, 16 waves |
|---|---|---|---|---|---|
| q6_K | 12.9 | 39.8 | 43.9 | **34.5** | 34.8 |
| q5_K | 10.8 | 43.2 | 49.4 | **35.3** | 38.5 |
| q4_K | 8.8 | 39.2 | 45.1 | **31.1** | 33.9 |

Fewer blocks fit at 54 KiB each, which costs more than the restaging. **q4_K takes as long as q6_K with a third fewer
bytes:** these rows are held back by arithmetic, not by memory, as radiance-gguf-pack says (NEW-KERNELS.md).

### K-quant dense rows with the scale applied once: `G4R_GV_FACT` (22 Dec)

For q4_K, q5_K and q6_K, `sum(x (a q + o)) = a sum(x q) + o sum(x)` over each eight values, after llama.cpp and
radiance-gguf-pack (NEW-KERNELS.md). The weights are unchanged; the last bits of the output are not. The maintainer
agreed to try it, to be judged by KL against llama.cpp on the original GGUF.

- **`=1`, f32 token rows: no gain at 2 rows** (q6_K 2560x6144 41.7 us against 40.8), 2-5 % at 1 row, 5-9 % at 4. Less
  arithmetic, the same LDS reads. LDS gives 64 bytes a clock a CU, which is the likely second limit (inferred from `=2`).
  Four units in flight instead of two was tried on it and lost on most shapes (47.4 us there).
- **`=2`, bf16 token rows and `v_dot2_f32_bf16`: wins.** Half the LDS bytes, two values an instruction; stock does this for
  iq1_s and iq2_xxs. The checksums equal `=1`'s, so the bf16 step itself loses nothing. bf16 staging alone lost on 18 Dec
  (R6) because each value was widened again.

`gemv_bench`, 2 token rows, us:

| Type, N x K | Served form, 16 waves | `=2` | `=2`, 16 waves |
|---|---|---|---|
| q6_K 10240x2560 | 52.1 | **43.2** | 44.1 |
| q6_K 6144x2560 | 35.0 | **29.4** | 29.6 |
| q6_K 2560x6144 | 34.4 | 32.2 | **29.9** |
| q6_K 640x2560 | 10.6 | **9.3** | 9.5 |
| q5_K 10240x2560 | 59.1 | 44.5 | **44.4** |
| q4_K 10240x2560 | 53.9 | 43.6 | **43.2** |

Error against a double-precision CPU sum (`BENCH_REF=1`) equals the served form's on all three types. A token row's bits
don't depend on the others: 0 outputs differ over 21 cases (`BENCH_ROWS=1`; 2, 4 and 11 rows).

Served, 1K context, one build (`8d72171`), 3 interleaved boots an arm after a discarded one, 639.1 GB/s before and after.
Median ms a step (min-max):

| Arm | One request | tok/s | Two requests | tok/s |
|---|---|---|---|---|
| off | 18.98 (18.88-18.99) | 99.8 | 27.06 (26.99-27.14) | 140.0 |
| K56 + W16 | 18.64 (18.64-18.66) | 101.6 | 26.71 (26.66-28.22) | 141.8 |
| K56 + `FACT=2` | **17.99** (17.97-18.01) | 105.7 | 25.63 (25.62-26.35) | 147.2 |
| K56 + `FACT=2` + W16 | 18.03 (18.02-18.07) | 105.4 | **25.27** (25.02-25.29) | 149.3 |

About 1 ms a step (5 %). The text differs from the served form's, as it must; acceptance is the same (236 of 263 against
235 of 264).

128K context, one request, same method: off 25.79 (25.78-25.83), `FACT=2` **25.04** (24.98-25.04), with W16 25.09
(25.07-25.11): 0.75 ms, 3 %. Prefill 42.2, 42.4 and 42.6 s. The 246K needle is exact in both forms, with the served
form's message hash.

KL of generated text against llama.cpp (b12738, Vulkan) on the original GGUF (`tests/kld_decode.py`; llama.cpp's KV f16, ours the
served i8). 264 standard texts (164 HumanEval prompts, 100 WikiText-2 paragraphs), 48 greedy tokens each, top 20 plus a rest bucket;
+- is a 95 % bootstrap over texts:

| | Served form | `FACT=2` (K56 on) |
|---|---|---|
| KL, all steps | 0.01174 +- 0.00211 | 0.01237 +- 0.00228 |
| Median | 0.00030 | 0.00032 |
| Same top token as llama.cpp | 96.93 % | 96.60 % |
| HumanEval / WikiText-2 | 0.0032 / 0.0238 | 0.0028 / 0.0257 |
| KL, the 8,156 steps with the same text so far | 0.00731 | 0.00755 |

**The difference on the same past is +0.00024 +- 0.00065: none measurable.** 160 of 264 texts are identical. An earlier pass
over 48 texts from Radiance's own sources said the same (+0.00069 +- 0.00231). On those 48, MTP off changes no bit; the i8 KV cache
moves the output about three times as far as this kernel does (KL between builds 0.016 against 0.005; which of i8 and bf16 is nearer
llama.cpp is not scored yet). Not covered: long context.

## Earlier write-offs

| Idea | Result | Why dropped | Code |
|---|---|---|---|
| B11, smaller MTP drafter (the head's 512 routed experts re-encoded) | Not run; expected about 0.2 % [guess] | Patrick kept the current drafter (13 Dec) | `d62de23`, `93cbfb2` (`tools/g7`); shared folder `coder-builds/g7-drafter` |
| DFlash2 drafter, 3 and 7 tokens | 55.9 and 33.1 tok/s (12 Dec, unchained), well below MTP | Patrick stays with MTP (13 Dec). The tap fix (layer output averaged over the hc streams) was written but never run | `patches/dflash2-tap-mean.patch` (applies at b4fdbf7, `RADIANCE_DF2_TAP=mean`) |
| B12, adaptive MTP depth | Not run. Radiance 2.9.0 has it as settings; `draft-depth: adaptive` does nothing adaptive at temperature 0, and `draft-window: adaptive` could only choose depth 0 or 1 | Depth 2-3 and depth 0 both change the text against the depth-1 reference; likely gain 0 on code and tool, 0-3 % on prose [guess] | settings only; shared folder `coder-builds/g8-adaptive/README.md` |
| MTP depth 2 and 3 | 66.0 and 65.2 tok/s unchained against 82.5 at depth 1; 81.7 and 80.8 with the int8 cap at 4 | Slower, and the output differs from depth 1 | settings only |
| int8 token cap 4 | Built, not served: depth 2 and 3 only tie depth 1 | No gain; out under the no-accuracy-loss rule | |
| Fused MoE step B (one quantise a token, SwiGLU in the gate_up epilogue) | Bit-identical, about 1 % slower unchained; tested again 12 Dec | Not kept (run R5 dropped) | `patches/moe-fuse-0001-step-B.patch` (`Q4G_MOE_FUSE=b`), then `patches/moe-fuse-0003-step-B-fixes.patch`, without which it doesn't load in a server (step B alone, without step A) |
| Fused MoE step A (shared expert folded into the routed launches) | Runs the shared expert in int8 | Failed the accuracy gate | `patches/moe-fuse-0002-step-A.patch` (needs step B) |
| Occupancy hint for the fused kernels | Spilled the step B kernels to scratch in the cloud compile | Not worth a run | `-DQ4G_I8F_WAVES=1` in step B's patch |
| Software-pipelined row loads on the exact kernel (Q4G_PIPE) | Slower | Register pressure | earlier work, not kept |
| Expert kernel grid cap 256 to 1024 or 4096 | No change, or slower | No gain | earlier work, not kept |
| Spill fix by volatile kernarg reload | 20 % slower | Rejected | earlier work, not kept |
| Spill fix by a per-item record | Spills halved, no speed change | Dropped as a build of its own; 0002 only if the SDK compiler shows spills in `gg_i8_kernel` | `patches/spill-0001-gemv-per-item-record.patch`, `patches/spill-0002-i8-per-item-record.patch` |
| LDS swizzle | Not built | Cannot raise resident rows at these shapes | |
| Regroup fusion (first try) | Sized at 0.4-1.5 % of a step | Dropped as small; came back as B5, which lost (above) | `3943529` |
| Chained matrix-core (wmma) prefill kernels | Not built | Prefill kernels never launch at chain heights | |
| 20 GiB host pool | Prompts 10-20 % slower | Pool set back to 4 GiB (8 GiB since 16 Dec, for two full-length requests) | settings only |
| Host pool A/B for a longer context (run R4) | Not run | The context stays at 262,144 (Patrick, 13 Dec) | |
| Prefill profile, chained (run R6) | Not run then; done on 19 Dec (below) | | |
| Resizable BAR | Not possible | The BAR stays at 256 MiB on this host | |
| int8 activations on dense rows, int8 matrix cores for prefill, expert kernels that reorder sums | Not tried | Out under the no-accuracy-loss rule (output must stay byte-identical) | |

## Tests that couldn't measure

| Test | Result | What it means | Where |
|---|---|---|---|
| Cache counters on the expert and dense benches (T2 of `tools/archive/g9/CACHE.md`, 13 Dec) under `rocprofv3 --pmc` in `radiance-sdk:2.9.0` on gfx1201 | `FETCH_SIZE`, `GL2C_HIT`, `GL2C_MISS`, `GL2C_EA_WRREQ` and `GL2C_EA_WRREQ_64B` read zero on every dispatch; `WRITE_SIZE` isn't offered | These counters can't size cache traffic at level `manual`, which is why 13 Dec read zero. **21 Dec: cause settled and the step re-measured** ("Step 2.3 counters" above): `profile_standard` + each counter singly + the bench route, 40/40 runs — FETCH_SIZE = the full weight bytes per launch (M=2 ≈ M=1, second token row from cache), L2 misses ≈ the weight bytes and EA_RDREQ ≈ misses (the external/DRAM path, not host/PCIe), L2 hits exceed misses (in-launch re-reads, no fetched staging traffic), VALU-heavy instruction mix. Still unmeasured: write traffic (`WRITE_SIZE` not offered at any level) and the served kernels themselves (the served boot deadlocks under `--pmc`) | `tools/archive/g9/CACHE.md` T2 |

## Earlier write-ups

`history/` keeps documents as they stood when later ones replaced them: the repository's README of 13 Dec 2026
(every check, A/B and audit note of the build up to then) and of 17 Dec 2026 (the v0.1.0 README, whose results
section compared the 13-16 Dec runs), the roadmap of 12 Dec 2026, the release notes of 13-15 Dec 2026
(`RELEASE-2026-12-15.md`, before the per-version notes in `docs/releases/`) and the steps that filled the 14 Dec
release's numbers (`FILL-G12-2026-12-14.md`).

## Reviews

Candidates from reading the code, not yet tried: [REVIEW-2026-12-21-coder.md](REVIEW-2026-12-21-coder.md) (Flash-Next Coder,
ranked, with what to build and measure), and its patches as a worklist for the card: [WORKLIST-2026-12-21-coder.md](WORKLIST-2026-12-21-coder.md).
When one is tried, its row goes in the tables above.

## Adding an entry

One row for each idea: what it was, its switch, the measured result against the reference of the day (say which),
why it was dropped, and where the code lives. Copy the code into `patches/` when it isn't on a
published branch (a patch, or the script or bench itself).

### `hc` research before any code (22 Dec)

Reading only: nothing below is built or timed. The gap is about 1.0 ms a step (3.03 against a 2.01 ms floor); each matrix is
6.55 MB, 10.3 us at 639 GB/s, and took 14.4 us in R4's bench.

- **Where the cost may be [inferred].** The up kernel (`wave_dot_lds_rows`) writes every bf16 weight to LDS, reads it back one
  value at a time, reads `d` as f32 once per token row, and does one f32 multiply-add a value. The down kernel with `G4R_HC=2`
  already loads its weights transposed (`load_tr_b128`), without the staging, but still multiplies one value at a time.
- **Candidate: `v_dot2_f32_bf16` in both**, with `d` held in LDS as bf16 (it is already rounded to bf16) in the down kernel's
  transposed layout, so the up kernel loses its staging too. Per 8 weights and two token rows, its LDS traffic would fall from
  96 bytes to 32. The 64-value tail (320 = 256 + 64) needs its own form; stock found one wide staged load there 4.6 % slower.
- **Nobody has it:** no `dot2` in stock's hc files or in the hc kernel of RadianceQwen4, RadianceDeepSeek41, RadianceErnie55 or
  RadianceDARTree.
- **Second candidate: one launch a mixer.** saber-engine (`docs/QWEN4-HC.md`): split 28.30, fused 23.87 us at 1 row, 5 % a step,
  bit-identical, with the sum reduced in LDS, compact bf16 `d` and the next 8 operand pairs preloaded; its tests ran on two
  cards. Our own one-launch form (HC2) had none of those and lost to HC1.
- **Accuracy.** llama-cpp-rdna-boosts dropped `v_dot2_f32_bf16` for dense bf16 on Flash-Next IQ3_S: KLD 0.0130 against a 0.005
  limit. The reference there is another kernel's exact bits, and every other summation order it tried read about the same
  (0.012-0.013), so that limit asks for identical bits; it doesn't show which order is nearer exact arithmetic. This model
  turns any last-bit change into about that much KL. An hc form would change bits, so it needs f64 errors and `kld_decode`.
- **Found afterwards in Radiance's pull requests (22 Dec): stock may already have the better kernel.** #1226 (closed as "manually
  merged", in the 2.12.0 source) gives bf16 hyper-connections the matrix-core forms G and B3 at hc 4, n 2560, lr 320, one to eight
  rows, with `W_up` loaded before the chain wait. That is this model's shape. Our rows (`G4R_HC=2`) are a copy of 2.9.0's per-row
  kernels and take priority over them. To test before writing more: `G4R_HC=0`, and with `RADIANCE_HC_WRITE_READ=0` (#1344 measured
  5 % for that on an R9700 with Qwen4-35B on 2.10; #1362 has since changed it). Forms G and B3 give other last bits, so KL applies.
  **The lesson:** when moving to a new Radiance, re-time every kernel we override against the new stock one.

### iq4 dot rows, expert profile, and both with 16 waves, served (22 Dec)

2.12.0, `G4R_GV_K56=1 G4R_GV_FACT=2` in every arm, three interleaved boots, ms a step (tok/s):

| Added | 1K | 128K | Two requests (after the 128K one) |
|---|---|---|---|
| nothing | 17.99 (105.7) | 24.50 (78.8) | 27.67 (136.4) |
| `expert-profile` | 17.82 (106.7) | 24.05 (80.3) | 27.47 (137.4), within noise |
| `G4R_GV_IQ4DOT=1` | 17.75 (106.3) | 24.15 (79.3) | 27.28 (138.3) |
| both and `G4R_GV_W16=1` | 17.79 (106.1) | 23.80 (80.5) | 26.69 (141.4) |

The profile changes no text with one request. `IQ4DOT` does, and has no KL yet; bench: 25-28 % faster on the 10240 x 2560 rows, 5-11 %
on the others. The profile was recorded on this same kind of document, so it may flatter itself. Needle exact at 250K with all on.

### `hc`: Radiance 2.12.0's own kernels replace ours (22 Dec)

Bench (`tests/hc_bench.sh`, `hc_write_read`, i8 output, us a launch): HC1 20.6 / 23.4 / 31.4 / 47.0 at 1 / 2 / 4 / 8 rows, stock
19.3 / 19.3 / 20.5 / 22.0. Served, `K56` + `FACT=2` in every arm, three interleaved boots, ms a step (tok/s):

| | 1K | 128K | Two requests |
|---|---|---|---|
| ours, `G4R_HC=2` | 18.04 (105.4) | 24.61 (78.5) | 27.79 (135.8) |
| **stock, `G4R_HC=0`** | **17.53** (107.2) | **23.62** (81.4) | **26.54** (143.3) |
| stock, `RADIANCE_HC_WRITE_READ=0` | 17.52 (107.3) | 23.63 (81.4) | 26.76 (142.1) |

One of stock's six 1K boots read 18.29; the other five 17.50-17.53. Needle exact at 250K. The split write gives the same text and no
speed, so it stays at Radiance's default. Default changed on the maintainer's word; KL against llama.cpp is running. The pair and
one-launch forms written the same day (`G4R_HC_UP2`, `_DN2`, `_ONE`) tie with stock at 2 rows and lose from 4, except one launch at
1 row (16.5 against 19.3 us, no drafting).

The bench's row check never ran before today (its one-row launches had no scratch, so it reported `rc`) and its new f64 columns were
read after that check had overwritten the outputs; both repaired. Then every form passes at 1, 2, 4, 7 and 8 rows: a row's bytes
don't depend on the others, the one-launch form gives the two launches' bytes, and all, stock included, have the same error against
f64 to four digits (x 2.9e-3, bf16's own rounding).

### Registers and waves across every kernel (22 Dec, static)

`tests/kernel_static.py` reads the built .so (599 kernels, CPU only, about a minute): registers, waves a SIMD they allow (steps of 24
registers, 1,536 a SIMD, at most 16), spills, and the instruction mix of the hottest loop. It says where to look, not what is slow:
LDS and memory also limit waves, and the pinned-wave tries (G10) gained nothing. Chained, two token rows:

| Kernel | Registers | Waves | Lead |
|---|---|---|---|
| Dense q6_K, `FACT=2` | 104 | 12 | 8 registers from 16 waves; the largest dense type in the Coder and IQ3_S |
| Dense q5_K, `FACT=2` | 105 | 12 | 9 from 16 waves |
| Dense q4_K, iq4_nl, iq4_xs in the pair form | 93, 80, 90 | 16 | none (iq4_xs was 160 registers, 9 waves) |
| Dense iq3_s | 215 | 7 | no pair form; 125-157 MiB a step in IQ3_XXS and IQ2_XS |
| Dense q3_K | 153 | 9 | no pair form, 1,868-instruction loop; 476 MiB a step in Q2_0 |
| Output layer q5_K, iq4_xs | 143, 160 | 10, 9 | pair forms exist for dense rows of both types but aren't wired to the output layer |
| Expert gate and up iq3_s, int8, served form | 135 | 10 | 110 (12 waves) with `G4R_I8_WIDE=0`; to bench |
| Expert gate and up iq2_s, iq3_xxs, iq2_xs, iq2_xxs, iq1_m, q2_0 | 119, 114, 120, 109, 112, 104 | 12 | iq2_xs is on the edge; q2_0 is 8 from 16 waves |
| Expert down iq4_nl, q2_0 | 82, 84 | 16 | none |
| Expert gate and up iq4_xs, exact | 165 | 9 | one layer in the Coder and IQ3_S; no int8 form |

Vector spills: three forms of the iq3_s prompt kernel (`gg_wm_kernel`, 256 registers, 8-16 bytes of scratch), in no decode kernel.
Dual-issue instructions: none in any hot loop; a post-link patcher for that was tried and lost (above).

### KL of stock's hc and of the iq4 dot rows (22 Dec)

264 standard texts, 48 greedy tokens each, scored by llama.cpp; the difference is over steps with the same past.

| Build | KL mean | Top token agrees | Difference, same past |
|---|---|---|---|
| `G4R_GV_FACT=2`, our hc | 0.01237 +- 0.00228 | 96.60 % | |
| the same, stock's hc (`Q4G_HC=0`) | 0.01110 +- 0.00184 | 96.84 % | -0.00028 +- 0.00064 against the row above |
| the same, plus `G4R_GV_IQ4DOT=1` | 0.01095 +- 0.00187 | 96.75 % | +0.00001 +- 0.00047 against the row above |

No measurable loss from either. Both are the Coder's default. Long context isn't covered.

### Headroom, stock's hc and every accepted dense form plus `W16` and an expert profile (22 Dec, traced)

One request at 1K, ms a step. "Alone": unchained durations. Floor: the bytes read at 639 GB/s.

| Part | Alone | Floor | Above the floor | Bandwidth reached |
|---|---|---|---|---|
| Dense rows | 5.21 | 3.31 | 1.9 | 63 % (q6_K 71, q5_K 68, iq4_xs 52, q4_K 47, iq4_nl 26) |
| Experts (int8) | 3.59 | 1.6-3.2 | 0.4-2.0 | 45-90 % (not known how many experts the two token rows share) |
| hc | 2.83 | 2.0 | 0.8 | 71 % |
| Output layer (stock's q6_K) | 1.01 | 0.82 | 0.2 | 81 % |
| Linear attention update | 0.71 | - | - | |
| Draft head (stock) | 0.29 | 0.27 | 0.0 | 94 % |
| Everything else | 1.9 | - | - | |
| The card idle, chained | 1.9 | 0 | 1.9 | |

The step is 18.0 ms chained; the parts add to 15.5 alone. Two things a median step hides (`tools/profile/step_spread.py`):

- **1.6 ms of the idle is one wait,** in 209 of 249 steps: the first n-gram (`ple`) layer, about 77 kernels in, waits for the
  step's rows of the 26.8 GiB n-gram table, which the CPU reads from the pack's mapping. The same at 128K (1.4 ms).
  Likely cause, read from the code and under test: podman's default seccomp profile refuses `io_uring` (the serve log: "io_uring
  refused"), so Radiance 2.12.0 reads each row it hasn't cached with its own direct `pread`, one after another. Direct reads skip
  the page cache, so a table locked there wouldn't help (B7.lock's +0.3 %, on 2.9.0). Radiance's docs/DOCKER.md asks for a profile that allows it.
- **After a 128K prompt the first steps are slow.** 54, 58, 55, 52, 48, 72 ms, then falling to about 19 over some 150 steps:
  median 20.6, mean 22.9 (24.6 over the whole reply). The int8 experts take the difference: 15.2 ms in the slowest 60 steps,
  4.8 in the fastest. They read experts from host RAM over the link until the engine has moved the reply's experts into VRAM.
  The profile was on, so it doesn't cure this. A long reply gets close to the 1K speed; a short one after a long prompt doesn't.

### radisa over the whole plugin (22 Dec)

[radisa](https://github.com/Code000-211/radiance-rdna4-isa-suite) `ec779d8` (Code000) on the af8fc7b build, in a container with no
network and no card: 599 kernels, 4,527,490 instructions, **no errors**: no missing wait, hazard, barrier or register-range bug.
The 197 warnings, all looked at:

| Warning | Kernels | Verdict |
|---|---|---|
| Scalar registers spilled | 154 (`gg_gemv_kernel`, exact expert forms among them) | Up to 48, parked in vector registers, 0 bytes of memory. Nothing to fix |
| A vector register read before anything wrote it | 40 (`gg_i8_kernel`: iq4_nl, q2_0, iq2_xxs, iq2_xs) | A copy of an array slot the type doesn't use. In all 40 the next instruction to touch the copy overwrites it. Harmless |
| Vector registers spilled | 3 (the iq3_s prompt kernel) | 1-3 registers, 8-16 bytes. Real but small; prompt only |

It takes the GPU code object, not the .so: cut the bundles out first, or it checks 0 kernels and says INCOMPLETE. It doesn't check
arithmetic, or this release's new forms, which need their own run.

### Hardware counters: the kernels wait for memory, not arithmetic (22 Dec)

`profile_standard`, one bench launch at two token rows, weights too large for the card's cache. Arithmetic: vector-instruction
cycles over the launch's cycles on 128 SIMDs. The counts cover the whole card: the wave count equals the launch's (10,240 for
1,280 blocks of 8). The tool's own `VALUBusy` reads four times this, past 100 %, so it's scaled wrongly for this card.

| Kernel | Arithmetic busy | Memory units busy |
|---|---|---|
| Dense q6_K 10240x2560, before / `FACT=2` | 46 / 31 % | 87 / 89 % |
| Dense q6_K 2560x6144, `FACT=2` | 23 % | 82 % |
| Dense iq4_xs 10240x2560, before / `IQ4DOT` | 54 / 36 % | 79 / 83 % |
| Experts iq2_s gate and up, int8 | 36 % | 71 % |
| Experts iq4_nl down, int8 | 26 % | 73 % |

- The pair forms cut the arithmetic by a third and it is far from full. Less arithmetic still will gain little: look at loads in
  flight, launch start and end, and the gaps between launches.
- `LDSBankConflict` reads 33-74 (iq4_nl experts highest, dense iq4_xs 0 before and 39 after). Its unit isn't known here, and
  there are few LDS instructions, so it's a lead, not a finding: the int8 activations sit 32 bytes a lane apart, which puts 32
  lanes on part of the banks.
- The counters work under `profile_standard`; under the served `manual` level they read 0 (August).

### Every dense launch costs about 5-6 us before it moves a byte (22 Dec, unchained trace)

Rows at K 2560, both dense forms and `W16` on, median us: q6_K 26.0 at N 6144, 39.6 at 10240, 46.1 at 12288. A line through them is
642 GB/s plus 5.9 us, so the kernel streams at the memory's full rate and the shortfall is the fixed part. The other types:

| Type | Streams at | Fixed |
|---|---|---|
| q6_K | 642 GB/s | 5.9 us |
| q5_K | 578 GB/s | 5.6 us |
| iq4_xs | 570 GB/s | 5.5 us |
| q4_K | 484 GB/s | 4.6 us |

A step has about 299 dense launches: roughly 1.5 ms of the 1.9 the dense rows lose. About 165 of them are the shared expert's and
other matrices of about 1 MB, 5.6-7.1 us each where the bytes need 1.5-2. The same bytes cost 4 us more as 2560x6144 than as
6144x2560. Chaining overlaps some of the fixed cost; how much isn't measured. Untried: first weight loads before the chained wait,
and one launch for matrices that share an activation.
