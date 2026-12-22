# Code review for speed: Flash-Next Coder, 21 Dec 2026

A read of the plugin source and this repository's own measurements, looking for what to try next on Flash-Next Coder
(`serve/coder-default.yaml` and `.env`, one R9700). Done with the `tune-model` skill and [OPTIMISING.md](../../OPTIMISING.md),
without the card: **nothing here was built, run or timed.** Base: branch `claude/project-thread-137db2` at `d5ceba9`.

Candidates 2-5 and fixes C1, C3 and C4 are now commits behind switches or build variants, in the order to test them in
[WORKLIST-2026-12-21-coder.md](WORKLIST-2026-12-21-coder.md).

Every figure is marked. **M** is a measurement already recorded in this repository, with where it is. **E** is
arithmetic or a guess made for this review, from the code and those measurements. No raw traces or ledgers are
committed (they stay on the test host), so the per-kernel figures below are the ones the docs quote.

## Where the Coder stands

The skill says to start at the first unfinished pass ([OPTIMISING.md](../../OPTIMISING.md), last table):

- **Pass 0: KL is not measured.** Same-bits candidates below don't need it. Any candidate that changes bits (marked
  "changes bits") waits for a KL score of the current build first.
- **Pass 1 is half done:** profiled, but the kernels were never compared with their floors. Measurement M1 below
  finishes it from traces already on the test host.
- **Pass 2 is open at long context,** and it comes before kernels in the order of work. It is also the largest
  measured loss. It is candidate 1.

## Pass 1 from the recorded figures

A depth-1 step at 1K context is 18.2-18.8 ms (M: attempts, 17-20 Dec) and moves about 5.6 GB (E: the 18 Dec lever
checklist). The floor uses 90 % of 640 GB/s (576 GB/s).

| Part | Bytes a step | Time a step | Share of peak | Floor at 90 % | Most to gain | Source |
|---|---|---|---|---|---|---|
| Routed experts, int8 kernels | 1.98 GB (E: 19.6 distinct x 48 layers x 2.1 MB) | 3.90 ms own time (M) | about 79 % (E) | 3.44 ms | about 0.45 ms | M: `g8-vattn` trace, attempts "Why decode slows" |
| Dense rows (ours and Radiance's q5_K/q6_K) | 1.6 GB (E) | 3.9-4.9 ms (E from M) | 51-64 % (M) | 2.8 ms | **1.1-2.1 ms** | M: 17-18 Dec trace |
| hc mixes (bf16) | 1.29 GB (M: R4) | about 2.8 ms (E: 14.4 µs a matrix (M: R4 bench) x about 192 calls) | about 73 % (E) | 2.2 ms | about 0.5 ms | R4 |
| Output layer, q6_K | 0.52 GB (E) | about 1.06 ms (E) | 77 % (M) | 0.9 ms | 0.15 ms, or up to 0.65 ms with an exact screen | M: 17-18 Dec trace; attempts 19 Dec |
| Draft head, 2-bit | 0.18 GB (E) | 0.29 ms (M) | 95 % (M) | | none | drafter plan |
| Idle between kernels | | about 1.0 ms (M) | | | 0.79 ms is waiting on the previous result beside Radiance's q5_K/q6_K rows (chaining them made the rows longer by as much, M); 0.55 ms is the step hand-off, in Radiance | M: 17-18 Dec, 19 Dec traces |
| MTP block's own pass | | 1.5-2.0 ms (E, never split) | | | unknown | drafter plan D0 |

At 246K context the same step takes 29.55 ms (M), and the expert launches over 120 µs carry 7.75 ms of it (M).

The second token row costs the dense rows 1.55 ms and the experts 1.48 ms (M: 14 Dec drafter round). For the dense
rows, part of that has a cause in the code: see candidate 2.

## Ranked candidates

In the order to try them. Gains are per depth-1 step at 1K unless the row says otherwise. "Same bits" means the
change moves no sum and no rounding, so `tests/rows_check.sh`, the kernel checksums and the 300- and 600-token text
gates must come out identical.

| # | Candidate | Where | Expected gain | Bits | Effort | Risk |
|---|---|---|---|---|---|---|
| 1 | Find, then cut, the expert tail at long context | serve settings; no code first | up to 7.75 ms at 246K and 4.11 at 128K (M ceiling); a part of it is reachable | same | settings, then measure | low |
| 2 | Dense decode rows in 16-wave blocks at 2-4 token rows | `gg_gemv_kernel`, `gg_launch_gemv_t`, `gg_gemm` (`g4r_kernels.hip`) | 0.2-0.6 ms (E) | same | small, one build | medium: a bench win can vanish served (R5) |
| 3 | Int8 expert grids: never more items than blocks | `gg_moe` launch arithmetic (`g4r_kernels.hip`) | 0.1-0.5 ms (E, uncertain) | same | host code only | low |
| 4 | A scheduling fence between the dense rows' loads and their sums | `gg_row` (`g4r_kernels.hip`) | 0-0.3 ms (E) | same | small; check the ISA first, no build | low |
| 5 | Shorter chain poll period for wide grids | `R4D_CHAIN_SLOW` (`r4d_chain.h`, our copy) | 0.05-0.1 ms (E) | same | a `-D` flag, no source change | low; near the noise |
| 6 | Exact screen before the output layer | a plugin q6_K head row plus a screening copy | up to 0.65 ms (M sizing, attempts 19 Dec) | same, by an exact bound | large | needs your ruling on the screening copy |
| 7 | Draft head over a shortlist of ids | draft head row and a fallback | about 0.17 ms (M sizing, attempts 19 Dec) | text the same, acceptance may move | medium | low |
| 8 | Int8 kernel for the `iq4_xs` expert layer | `g4r_i8_*` | 0.05-0.1 ms (E) | changes that layer's bits | medium | needs KL |

### 1. The expert tail at long context (pass 2)

**What is known (M, attempts "Why decode slows with context").** The typical expert launch hardly changes with
context (median own time 41 to 49 µs from 1K to 246K). The growth is a tail of launches over 120 µs: 0.3 a step at
1K, 21.8 at 246K, carrying 7.75 ms. About 11 % of experts are estimated to be off the card at 246K, and one 2.09 MB
expert takes about 0.18 ms over the 11.9 GB/s link. Depth 0 has 9.3 such launches a step, so the draft row's extra
experts cost about 5.35 ms of the 7.75 (E, by subtraction).

**What is not known.** Whether a slow launch reads its expert in place from host memory, waits for a copy, or is
held up by work on another queue. `docs/attempts/patches/trace-expert-tail.py` keeps queue 2 only and prints what ran
elsewhere without timing it, and "own time" in a chained step still includes a wait on the chain. The host-read
counter read 0 at every sample.

**Measure, then try, on the card (in this order):**

1. One trace at 246K with `RADIANCE_AQL_HOST_CHAIN=0`, so each kernel's duration is its own. Extend the tail script
   to time the other queues' work in the same window: copies, Radiance's expert prefetch, anything overlapping a
   slow launch.
2. The serve log should say `expert prefetch on`, and the run must not be `--deterministic` (NEW-KERNELS section 7,
   "What Radiance already does").
3. The host-read counters at a `profile_*` performance level (they read 0 at `manual`).
4. Settings A/B at 128K and 246K, three interleaved boots each, text gates at long context: `expert-profile` with
   `expert-pin-top` (never tested past short prompts); `place-shadow-slots: 8` with `place-turnover-floor: 8` (1.1 %
   shorter steps on ds41, same output).

Accept a setting on step time at 128K and 246K with short-context time not worse. A setting that keeps experts on the
card by shrinking the KV pool also changes how long two full-length requests fit: check CONCURRENCY.md's two-request
run before taking it.

### 2. Dense decode rows in 16-wave blocks

**The code.** `gg_gemv_kernel` (via `g4r_gemv_body.inc`) gives each 8-wave block 8 weight rows and stages the token
rows into LDS as f32 with a pad of one eighth (`gg_xbuf`). At K 2,560:

| Token rows | LDS a block | Blocks a WGP (128 KB) | Waves a SIMD |
|---|---|---|---|
| 1 | 11.6 KB | 11 | 16 (cap) |
| 2 (depth 1) | 23.1 KB | 5 | **10** |
| 3 | 34.6 KB | 3 | 6 |
| 4 (two requests, chunked) | 36.9 KB | 3 | 6 |

So the second token row alone takes the dense rows from 16 waves a SIMD to 10 (E, from the code). R6 measured the
same kernel's sensitivity to this: iq4_xs N 10,240 at 2 rows ran 47.7 / 51.9 / 59.2 / 76.4 µs with 0 / 8 / 16 / 32 KB
added (M). At an assumed K of 2,560 that kernel reads 13.9 MB, so 47.7 µs is about 46 % of peak (E).

**The change.** Make the block's wave count (`GW`, already a constant in the body) a template parameter and launch
16 waves (512 threads) at 2 or more token rows, behind a switch (say `G4R_GV_W16=1`). One staged copy then serves 16
weight rows: at 2 rows, 5 blocks of 16 waves fit a WGP, which is the cap of 16 waves a SIMD; at 3-4 rows, 12. Each wave
computes its row exactly as now, so the bits don't change. Block counts at N 2,560 / 6,144 / 10,240 / 12,288 become
160 / 384 / 640 / 768.

**Why it isn't a loser already.** R6's bf16 staging also halved the LDS and lost, but it added a widening to every
weight in the loop; this keeps the loop as it is. B18 tried smaller blocks (4 waves), R5 two weight rows a wave
(more registers). Larger blocks are not in the ledger. If this gains nothing, occupancy above 10 waves is not the
lever, and the dense rows go to a thread trace (M3).

**Measure.** `tools/archive/rows/bench/sob.sh` on q4_K, iq4_xs and iq4_nl at the Coder's N and K, 1-4 token rows, checksums
identical; compiler report for VGPRs (must stay at or under 96 for 16 waves). Serve only if the bench wins beyond
its spread at 2 rows, then three interleaved boots each way from one build, 1K and 128K.

### 3. Int8 expert grids with no second round

**The code.** `gg_moe` caps the int8 grid at 256 blocks and picks the row groups a work item (`rgpi`) as
`ceil(L x nrg / 256)`, where `L = min(n_expert, rows)`. The kernel then runs `n_live x ipe` items with a
grid-stride loop, so whenever that is over 256 a few blocks take a second item after the rest are done. With the
bench shapes this repository uses for the Coder (`iq2_s 1280 x 2560`, `iq4_nl 2560 x 640`, top 10):

| Launch | Live experts | Items now | Second-round items | With the change |
|---|---|---|---|---|
| gate_up, 2 token rows (depth 1) | 20 | 260 | 4 | 240 |
| gate_up, 2 token rows | 19 | 247 | 0 | 228 |
| down, 2 token rows | 20 | 260 | 4 | 240 |
| gate_up or down, 4 token rows (two requests) | 40 | 280 | 24 | 240 |
| gate_up or down, 4 token rows | 38 | 266 | 10 | 228 |

The two verify rows pick 19.6 distinct experts on average (E: 18 Dec checklist), so most depth-1 layers have 20
live experts and hit the second round. How much it costs depends on how many blocks are resident. If the hold-3
gate_up form is near the 162 VGPRs G10 recorded for its big form, it fits about 9 waves a SIMD (E), the grid already
runs in about two rounds, and the four extra items start only after a slot frees.

**The change.** Choose `ipe = floor(256 / L)` and `rgpi = ceil(nrg / ipe)`, so `n_live x ipe` can never pass the
grid. For the three-rows-a-wave downs (`G4R_I8_TRI`), round `rgpi` up to a multiple of 3: at `rgpi` 25 the last of
9 passes uses 1 row group of 3; at 27 all 9 are full. Rows are independent of which block computes them (the code says
so), so the bits are the same. Behind a switch, default off. The exact expert kernel uses the same arithmetic.

**Not a loser already.** "Expert kernel grid cap 256 to 1024 or 4096" (earlier write-offs) gained nothing, but it
also tripled the blocks and their staging. This keeps 256 blocks.

**Measure.** `moe_bench` at the Coder's shapes with 2 token rows, timing 20 live experts against 19: without a tail
the step should be about 5 % (E); a larger jump is the tail. Then the switch on and off in the bench, then served.

### 4. A fence between the dense rows' loads and their sums

`gg_row` issues `UF` units of loads in one `gg_for`, then decodes them in the next. Nothing stops the compiler from
moving the loads down to their first use, which leaves fewer in flight. ktq measured 4-row decode 15 % slower
without such a fence (NEW-KERNELS section 7). **First, without the card:** disassemble the saved v0.1.4 `.so`
(`tools/archive/rows/prof/gv_isa.py`) and count the `global_load` / `buffer_load` before the first `s_wait_loadcnt` in the
weight loop of `gg_gemv_kernel` for q4_K, iq4_xs and iq4_nl. If all `UF x RPW` loads already come first, drop this.
If not, add `__builtin_amdgcn_sched_barrier(0)` between the two `gg_for`s behind a switch (same bits), check VGPRs,
and bench as in 2. It goes in the same build as 2 and 3.

### 5. Chain poll period

`r4d_chain_wait` polls every 64 clocks 8 times, then every 16 x 64 clocks for grids over 64 blocks (dense rows and
int8 experts). A wide grid therefore starts on average about 0.2 µs late after its predecessor ends (E at about 2.4
GHz). Radiance's comment records Flash-Next at tp 2 with 8 and 4 in place of 16 as 0.16 % and 0.25 % better (theirs).
One build each with `-DR4D_CHAIN_SLOW=8` and `4`; same bits; served only, three boots each. Expect the noise level
(0.1 ms); keep only a clear gain.

### 6. Exact screen before the output layer (reopened)

The attempts sized it at up to 0.65 ms, all bytes, and dropped it for want of an exact bound; NEW-KERNELS section 7
now has one (leftover-error lengths). Three things stand in the way: the q6_K head is Radiance's, and our copy of
that row was slower (K56); the screen needs a small derived copy of the head in VRAM, which the weights rule may or
may not allow (your ruling, recorded in `rewrites.toml` or AGENTS.md); and the sampler must never see a skipped
row's value. Bring it in only after 1-3.

### 7. Draft head shortlist (D5)

Sized on 19 Dec: ids under 98,304 cover 99.93 % of 2,990 greedy tokens, saving about 0.17 ms. Needs a head row over
the list and a fallback when the true token is outside it. Greedy text can't change (the verify decides); acceptance
must be measured, sampled and greedy.

### 8. Int8 for the `iq4_xs` expert layer

One layer's gate_up runs the exact kernel (OPTIMISING pass 4). `iq4_xs` decodes to `iq4_nl`'s values with a 6-bit
scale per 32, so the int8 dot is `iq4_nl`'s with another scale read. Changes that layer's bits (int8 activations, as
every other expert layer already has): text gates and KL. Small gain; last.

## Measurements to take first

These rank the list above better than more reading can. None needs a build.

- **M1, finish pass 1** (CPU only, from the 1K `g8-vattn` trace on the test host): `tools/profile/trace_excl.py` own time
  for every kernel, grouped by name and grid (`tools/archive/rows/prof/shapes.py`), beside each launch's bytes from the GGUF
  tensor list. That gives the table above with measured floors per kernel, and splits the dense rows into ours and
  Radiance's.
- **M2, the open 13 Dec question:** which tensors make the 128 exact `iq2_s` `gg_gemv_kernel` calls a step in that
  trace (tools/archive/g9/NEXT.md, part 4). They are dense rows on the exact kernel, so they belong in candidate 2's bench.
- **M3, one thread trace of a dense row** (`rocprofv3 --att`, iq4_xs N 10,240, 2 rows), only if 2 and 4 gain
  nothing: memory waits, LDS waits or dependent adds.

## Correctness findings (not speed)

| # | Finding | Where | What to do |
|---|---|---|---|
| C1 | The int8 quantiser's scale `127 / am` is infinite for `0 < am <` about 3.7e-37, so `v * inv` is infinite or NaN and goes to `(int)rintf(...)` with no clamp before it. That conversion is undefined in C++ and LLVM may treat it as poison; on the card it most likely saturates and the clamp after it holds. Such a block contributes about 1e-35, so no visible effect is expected | `g4r_i8_body.inc` line 87 | Treat `am` under `127 / FLT_MAX` as zero (q 0, scale 0), as boosts does. Changes bits only in such blocks; put it in the same build, checked by the checksums |
| C2 | Radiance's `q8_pack4` clamps before converting, but when `inv` is infinite a zero value becomes NaN and `fmaxf(NaN, -127)` gives -127. Again a block with amax under 3.7e-37 | `r4d_q8.h` (our copy), used by the int8 forms in `g4r_hc.hip` | The Coder's GGUF rows read bf16 activations, so its hc path most likely doesn't take the int8 form (not checked in a trace). Radiance's own file: an upstream issue, per AGENTS.md |
| C3 | NEW-KERNELS section 7 still points two rows at `G4R_HC=3` (the in-kernel handshake flush, and "we have a one-launch form, +0.4 %"). That form is gone: `g4r_hc.hip` says 3 now reads as 2 | `docs/NEW-KERNELS.md` | Mark both rows not applicable; the handshake flush applies only if a one-launch hc form comes back |
| C4 | The chain wait backs off (`s_sleep`) but has no upper bound, so a lost predecessor hangs the queue (boosts: on RDNA 4 that can need a reset) | `r4d_chain_wait_impl` (`r4d_chain.h`) | A bounded wait that traps after about 0.5 s, in debug builds only |

**Checked and fine:** every chained kernel calls `r4d_chain_done` after its body, with early returns only inside
inline bodies (hc, dense, int8, embed, rerank, regroup); the tiled and matrix-core kernels that do return early are
not chained, and both refuse a `grid.y` over 65,535 instead of skipping rows; the scalar-cache flush is present; the
dynamic LDS regions are `aligned(16)`; `s_nlive` is written by every block before use.

**Still only test items** (from section 7, not code faults): an unwritten or -1 expert id through `expert_tiered` and
the int8 kernels; `rows_check` outputs filled with a sentinel first; compare tools failing on empty input.

## Section 7 leads weighed and set aside

- **Expert weight prefetch on one card:** already off (gated to two cards); lifting the gate was slower (19 Dec).
- **hc block counts against 64:** the hc launch comment records grids of 40, 80 and 160 performing the same; HC2's
  one-grid form and R4's repack lost. The hc mixes' 0.5 ms (E) stays open with no new lever found.
- **The fixed LDS variable** (`s_nlive`, 4 bytes) beside the aligned dynamic region in the int8 and exact expert
  kernels: the misalignment mechanism doesn't apply here. Moving it into the dynamic region is harmless and could
  ride in the same build, but no gain is expected.
- **Non-temporal reads, VOPD, prefetch, folds, pinned waves, wave64, grid padding, rad-tune, R4 repack, iq4_xs two
  rows a wave:** lost already (this folder's README).

## Build and measure plan for 2-4 (and C1)

One plugin build from a new directory, never over saved release kernels: candidates 2, 3 and 4 each behind its own
switch, default off, with C1 in the same build (it moves no bits outside denormal blocks). Then:

1. `tests/chain_check.sh` and `tests/so_tests.sh` on the build; checksums identical with every switch off and on.
2. Kernel benches for each switch alone at the Coder's shapes, 1-4 token rows.
3. Served, one switch at a time against the same build with it off: three interleaved boots each, 1K and 128K,
   300- and 600-token text gates in fresh boots, two requests at once.
4. Write each result into this folder's README, kept or dropped.

Candidate 5 needs builds of its own (a compile flag). Candidate 1 needs no build.

## Not checked

- No GGUF header was read, so the Coder's exact tensor types and shapes are assumed from the benches' commands.
- Radiance 2.11.0's source (expert prefetch, `--kv-resident`, chain code) was not read.
- Radiance's own q5_K/q6_K rows and the MTP block's kernels were not reviewed; they are stock.
- Every gain above is an estimate until benched and served on the card.
