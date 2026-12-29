# Part B: Radiance forks and tools on the R9700 (PR mining, 24 Dec 2026)

Read through git only (PR heads via `refs/pull/*/head`, branch tips, notes files at the default branch). Everything quoted as a gain is
**theirs**, on their machines (mostly 2-4 x R9700 at 210-270 W, PCIe 4.0/5.0, TP2/TP4, IQR/fp8 `.rad` containers, not GGUF). None of it
was run here. "Ours" was checked by grepping `plugins/`, `docs/` and `tools/attempts.py find`.

PRs scanned: Code000-211/Radiance 53, RadianceHy4Flash 182, RadianceSwap 32, RadianceErnie55 16, RadianceMemory 2,
radiance-rdna4-isa-suite 10, R9700Training 82, Pearcenator/RadianceDeepSeek41 1. Branches checked: RadianceTP4-Lab (45 commits since our
`bf94700`), RadianceQwen4 (7 PR branches), radiance-gguf-pack, RadianceDARTree, NemoArch (nothing since our read).

## Code000-211/RadianceHy4Flash (182 PRs; most merged notes/measurement PRs; 25 unmerged)

Hy4-Flash (MLA, sink attention, Engram n-gram tables, IQR experts) on 2-4 R9700. Its `notes/backlog/closed/` and `measurements/` hold
about 130 measured items; I read the opening of every one and about 15 in depth. Our `read` was already `f570def` (= main), but `took`
names only five findings, so the kernel items below are new to our records.

| Idea | Source, state, date | What it does | Their figure (theirs) | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| **Matrix cores from 3 token rows, dot path only to 2** | `notes/backlog/closed/K-31.md` (merged note, PR #312, 2026-11-26) | Tried keeping `sudot4` dot runs up to 3-4 rows in the IQR expert kernel, and fewer, wider blocks. Both lost at every verify height | Dot path work grows 16 x 4 `sudot4` a unit per row; the WMMA tile is flat to 16 rows. Kernel streams codes at 92-98 % of 640 GB/s (u4) and 80-86 % (u3) | exact (pins compared byte for byte) | **New.** Our decode band uses per-row dot/FMA paths to 16 rows; WMMA only past 16 (`attempts/2026-12-16-concurrency.md`) | **High**: our extra row costs 1.3 ms of dense arithmetic (`attempts/2026-12-23-rows-and-ngram.md`) |
| Tight run-tile grid for expert gate_up | `measurements/tight-grid.md`, issue #315 (merged) | Launch `min(bound, T/2+64)` tile blocks; a block walks tiles `x, x+G, ...` | DFly2 c8 verify (T=512): -0.71 ms a pass; same grid on down was 0.2-0.5 ms slower and dropped | exact | New | Low: matters at hundreds of rows, ours at 1-16 |
| Routed down: two column tiles a block (prefill) | `measurements/K-54.md` (merged) | One block computes two N tiles, reusing the staged activation tile | `moe_gemm_q` down -4.5 % on a 70K prompt; gate_up untouched | exact | New for our prompt expert kernels (`g4r_wmma.hip`) | Medium |
| Deeper weight prefetch (third unit) | `closed/K-06.md` (merged) | Hold two units in flight in decode GEMV/m16 | Slower: pushes forms over the `R4D_WAVES(6)` 256-VGPR cap | exact | Matches our lesson | (confirms) |
| One descriptor load per block | `closed/K-07.md` | Hoist the expert run search | Nothing faster; slower where block count limits. Gate_up at 1 row 43.4 us for 14.8 MB (floor 26) | exact | n/a | Low; useful as a comparison: their IQR expert decode is ~60 % of floor at 1 row |
| Non-temporal weight fetches (`R4D_NT_WEIGHTS`) | PR #366, open, 2026-11-30; `measurements/K-32.md` | `__builtin_nontemporal_load` on all decode weight reads | +0.57 % slower nospec c1 (distributions do not overlap), c8 noise | exact | Tried, lost (NEW-KERNELS row "Non-temporal weight reads") | (confirms) |
| Flatten `copy2d16` grid for narrow rows | PR #253, closed unmerged, 2026-11-24 (`K-47`, upstream issue #57) | Grid-stride over `w16*height` pieces instead of a block per row | 128-byte rows: chained 142 -> 8.4 us (17x), byte-identical; wide rows 0.6 us slower unchained | exact | Our n-gram rows go through stock `copy2d16` (10 KB); not checked whether 2.13 has this | Low-medium: look at the copy's own time in a trace first |
| Chained form for the quantising gather | PR #363, open, 2026-11-30 | `moe_gather_inv_i8g` gets `r4d_chain_wait/done` so neighbours launch ahead | measured, numbers in the PR's note only | exact | n/a (we use the bf16 gather) | Low |
| `kv_rot` epilogue as a template parameter | PR #365, open | A never-taken runtime branch moved the loop schedule: bf16 prefill sink rows 16-52 % slower until split | as stated | exact | **Lesson, new:** an unused runtime branch in a hot loop can cost double digits; check our switches compiled as runtime branches inside loops | Medium (lesson) |
| f64 to f32 in a pool norm and trig | PR #165, closed unmerged (F-17) | f64 runs at 1/16 rate on RDNA4; 3.6 us of a 13.6 us launch | Sum error 500x under a bf16 step still raised mean KL 0.236 -> 0.296 via **near-tie top-k flips that grow with context** | lossy | **Lesson, new** for `accuracy-budget`: an error just before a discrete selection (our router top-10) costs far more than its size | Medium (lesson) |
| Grouped junction rows | PR #188, closed (K-46) | Groups of 4 rows in the hc kernels | 255-256 VGPR, prefill junction +101 %, decode -2.5 % | exact | n/a | (confirms register lesson) |
| Draft-only-what-the-rule-can-take | `closed/D-07.md` | Skip draft rounds past the depth cut | Draft pass 0.38 ms cheaper but 13 % fewer tokens a step at c1: -9 % tok/s | exact | n/a | Low; warns against a cheap "stop drafting early" |
| Confidence head / expert-aware verify depth | `closed/D-12.md`, `closed/D-13.md` | Use the drafter's confidence head, or each draft row's expert misses, to price verify depth | D-12: +0.7-0.9 % at c8 (bar 2 %); D-13: a routing oracle saves only 0.7 %, a real predictor 0.1 % | exact | Relevant to STATUS Later 2 | Low: don't build expert-aware depth pricing |
| Engram step-start prefetch by layer deadline | `measurements/M-18.md`, PR #333 merged (SlackTier, arXiv:2611.13413) | Start the n-gram gather at step start, per-layer placement (early layer in RAM, later on disk) | nospec c8 +3.0 %, coupled c1 -0.66 ms; nospec c1 +0.11 ms worse; gain is the prefetch, not the pinning | exact | Our n-gram read already starts after the first kernel; we have one n-gram layer | Medium: the per-layer deadline idea only if the read can start earlier than `ngram_ids` |
| N-gram table on a huge-page tmpfs | `measurements/B-02.md` | `ngram-placement: ram=/dev/shm/...` with `huge=always` | Start 36 -> 22 s; decode unchanged | exact | n/a | Low (start time only) |
| 2Q probation area / higher heat bar | PR #343 closed (M-02), PR #250 closed (M-05) | Admit first misses into lent slots; raise `min_gain` at high residency | M-02: link h2d +8-55 %, c8 -3 %; M-05: promotions -25-60 % but decode -1.0-1.3 % | exact | n/a | Low: both lost, keep heat defaults |
| Pinned pool on 4 KiB pages; host DRAM locality | `closed/reg4k.md`; `measurements/pcie-h2d.md` | THP vs 4 KiB pinned pool; where H2D bandwidth goes | reg4k flat; two cards on one memory region share DRAM (16-18 GB/s each), zero-copy kernel read beat SDMA (41-48 vs 33-37 GB/s together) | exact | Our link is PCIe 3.0 (~13 GB/s), so the link, not DRAM, is likely the cap | Low |

## Pearcenator/RadianceTP4-Lab (no PRs; 45 commits since our `bf94700`, to 2026-12-23)

The richest source of **upstream Radiance PR numbers** (codeberg, unreadable here). `docs/carried_prs.json` and `docs/merges/2026-12-23-v2.13.0.md`
say which are in 2.13.0 and which are not. Titles are theirs; figures are on their TP4 rig.

**Not in 2.13.0 (carried by them), relevant to us:**

| Upstream PR | What | Their figure | Ours | Fit |
|---|---|---|---|---|
| **#1652** (applied as `0ce55ea`, W0) | GGML multi-row decode for M = 17..48 | "212/212 unit, MRVERDICT 50/50", no speed given | Our decode band ends at 16 rows | Medium: matters for two requests x deeper drafts; re-time ours against it if it lands |
| **#1672** | `r4d_ggml_wmma_moe` walks only live experts at every decode height (sharded) | DS4.1 TP4 118.8 -> 124.0 tok/s | Our prompt expert kernels are ours; check whether ours walks dead experts | Medium |
| **#1673** | `MADV_NOHUGEPAGE` after `pin_pieces` locks host memory, to stop khugepaged stalls | "prevents 0.1 s+ all-card stalls when 4 KiB pages sit in pinned ranges" | Not in our records | **High**, cheap: we pin ~GBs of experts in 40 GB RAM; look for 0.1 s step outliers ("a median hides rare waits") |
| **#1681** | Lock ROCr shared host ranges; warn when `vm.compact_unevictable_allowed=1` | they set it to 0 in sysctl | Not in our records | **High**, a host setting (maintainer decides) |
| **#1493** | Pin the n-gram table's host copy alongside its disk read | cold RAM Engram load about halved | n/a | Low-medium (start/cold reads) |
| **#1430** | Helper-thread Engram gather-ahead (being split out upstream as "engram-gather-ahead") | carried inside the DS4.1 stack | Our n-gram wait is 2.3 ms a step on a first run | **Medium-high**: watch for the standalone PR |
| **#1561** | Choose the prefill chunk from host-tiered expert traffic, with mid-chunk resume checkpoints | not stated; adds `RadBatch::ckpt_next` | STATUS Later 5: "bigger chunks only on packs larger than the card" | Medium |
| **#1680** | `--prefill-staging off` (already in our `mined.toml` next) | DS4.1 64K prefill +16.2 %, ERNIE 16K +17.4 % (TP4) | listed | (known) |
| #1657 | Windowed decode rows for sliding layers | neutral on TP4 | n/a (no sliding layers) | none |

**In 2.13.0 (dropped by them as merged):** #1637 (DMA queue soft limit 512 -> 2048), #1638 (KV loan pre-reclaim), #1577 (explicit kernel-argument
struct padding; we already clear padding in `plugins/g4r_kernels/r4d_emit.h`), #1596 (coupled MTP `row_topk` fast path ignored shortlist ids:
a v2.12.0 regression costing ~60 % on coupled draft-vocab decode, on Mistral models), #1515, #1575, #1576, #1582, #1587-#1595 (TP4, vision,
NemoChonk). **#1637 and #1596 touch our path**: on the 2.13.0 boot (STATUS Next 1), check the expert copy queue depth and that coupled drafting
on Flash-Next is not hit by #1596's bug (it names Mistral only).

**Other findings there:**

- Their **Flash-Next TP4 config** (`configs/tp4-qwen38-flash-next.yaml`, IQR container, all in VRAM): `num-speculative-tokens: 9`, `draft-depth:
  adaptive`, `draft-depth-stop: 0.88`, `draft-depth-lag: 1`, `draft-depth-load: on`, `draft-suffix: on`, `draft-verify: traversal`,
  `weight-prefetch: off`, 322-346 tok/s. A starting point for STATUS Later 2's sweep; their rows are cheap (4 cards), ours are not.
- Their **issue #2**: Flash-Next TP2 fell from 319.9 tok/s on 2.10.1 to 247.6 on 2.11.0, and is 330.7 on 2.13.0 (their measurement, exact SHAs
  mapped in the issue, not readable here). Worth comparing with our own 2.10.1 -> 2.11 numbers before blaming our kernels for a step change.
- "Profundus" `1f1115e052`: pin the drafter's experts in VRAM ("pinned hot 97 -> 193 = 96 drafter + 97 trunk"). If the Flash-Next MTP head
  routes to experts that live in host RAM, this is a placement idea (pass 2). Not checked here.
- `RADIANCE_HC_QUANT_E4M3=1` (hyper-connection weights in fp8) is their default for Flash-Next: a requantisation, **not allowed** by our rules.

## Code000-211/RadianceQwen4 (PR branches `pr/1`..`pr/5`, 2026-12-15, one commit each on 2.9.0; our `read` 7ccd5c4 has them in main)

| Idea | Source | What | Their figure | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| **hc on 64 CUs: fold the 4-row inject projection into tile 0 (68 -> 64 workgroups)**, and **one ticket-dispatched grid for down + up** | branch `pr/2-libr4d-hc-bf16-wmma-tile0-nt` (`fc53ef4`), `libr4d/r4d_hc_bf16.hip` | 68 workgroups on a 64-CU card leave a second wave of 4; folding removes it. Blocks take an atomic ticket: low tickets do the down part, later ones the up part, so up's weight loads overlap down's latency; "bit-identical to the two launches, removes 80 chain barriers a pass"; NT stores for prefill combine at >= 256 rows | 0-ULP claimed; speed not in the commit | exact | We serve stock's hc (faster than ours); our own one-launch HC2 lost (+0.4 %) without the overlap. **Not known whether 2.13.0 stock has this** | **High** if stock lacks it: hc is 2.85 ms a step at 1 row in all five packs, floor ~2.3 |
| GDN decode "VS=2/4" value split, auto only when N*H <= 8 | `pr/4`, main `74f8ea2` | Split value heads across more blocks when few heads run | "0-ULP parity"; VS=1 faster at H=16 | exact | Our linear attention is stock's (0.49 ms at 1 row, +0.28 a row) | Medium: check heads a step at TP1 against their rule |
| Precomputed router inverse map, cold-cache IQR dispatch, tight pack grid cap | `pr/3` | Router writes the expert inverse map directly | not stated | exact | n/a for GGUF experts | Low |

## Code000-211/RadianceErnie55 (16 PRs; 3 merged, 3 closed and merged by hand, 10 open)

Our `read` 872fcba = main; the open PRs are new.

| Idea | Source, state | What | Their figure | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| `moe_gather` form for **top_k = 10** | PR #13, open, 2026-12-12 (`34ab3ca`) | Stock had a compile-time slot count and 8 columns a lane only for top_k 16; adds a top-10 instance, chained and plain | not stated | exact (same body) | We use stock's gather; Flash-Next is top-10, so it takes the generic form | Low-medium: a few us a layer at most; check its time in a trace |
| `uint4` hc_enter / hc_write | PR #9, open | 8 bf16 a lane, hc=4 unrolled, gains in registers not LDS | not stated | exact | stock path | Low-medium (hc_write is small next to the hc matrices) |
| `binary_bf16` vec8 | PR #13 | 128-bit residual add/mul | "bit-identical to binary_kernel" | exact | stock path | Low |
| Global pointers (`address_space(1)`), `readfirstlane` on per-expert constants | PR #9 | `global_load` with SGPR base instead of `flat_load` | not stated | exact | **Have it** (`g4r_dev.h`, `r4d_common.h`, `g4r_hc.hip`) | (known) |
| Weights and tables loaded before the chain wait | PR #16, open | Move `r4d_chain_wait` after the first weight fetch in IQR GEMV/m16 | "zero extra VGPRs" | exact | Have it (from radiance-gguf-pack, `mined.toml`) | (known) |
| Idle cards report PCIe Gen 1 in `current_link_speed` | PR #1 merged (`adeb25f`) | Read `max_link_speed` when idle | n/a | n/a | No tool of ours reads it | Low (note for any link check script) |

## Code000-211/Radiance (53 PRs; 9 merged, 2 squashed, 42 unmerged, most Oct 2026)

| Idea | Source, state | What | Their figure | Output | Ours | Fit |
|---|---|---|---|---|---|---|
| **Dot path beats the m16 WMMA kernel only up to 3 rows** | PR #52, closed unmerged, 2026-10-25 (`49232b8`, `43909f4`) | Shared-expert i8a8 down row with `v_dot4_i32_iu8`, M = 1..3 | -8.2 to -14.7 % a launch at M=1-3 (18/18 rounds); at M=4 it lost to `gemm_i8a8_nt_m16` (5.35 vs 5.23 us), so capped at 3 | exact | int8 weights, not our types | (supports the K-31 crossover: 3-4 rows) |
| Pipeline the hc write's stream loads | PR #5, closed unmerged | Load stream c+1's h and gain before storing stream c (the compiler can't reorder across possibly aliasing stores) | throughput "NOT RUN"; source claims +8-12 % bandwidth | exact | stock hc path | Low-medium |
| CED predictive MoE prefetch (contrib, audit) | PR #73, open, 2026-11-01 | Projects next-layer experts from hidden state, prefetches over PCIe | audit lists 7 defects and "the PCIe 5 premise that measurement contradicts" | exact | We prefetch with stock's queue | Low (audit says it did not hold) |
| GDN query reload from LDS | PR #6, closed | Re-read q/k from LDS to free 64 VGPRs | never run on a card | exact | n/a | Low |
| 64-wide sampler plan | PR #9, closed | Narrow candidate plan when every row fits | "no gain claimed" | exact | n/a | Low |

## Smaller repos

- **RadianceSwap** (32 PRs, all merged, multi-model serving, German titles): titles and a few bodies only; no kernel ideas beyond what `mined.toml` has.
- **RadianceMemory** (2 PRs, README/paper): nothing new.
- **radiance-rdna4-isa-suite** (10 PRs, merged Nov): radisa now compiles only changed kernels (#1), works with Radiance's LLVM 24 (#2), checks `s_wait_alu`,
  barriers, `s_endpgm`, VGPR range, D16 (#4). Still not run here (`mined.toml` next).
- **R9700Training** (82 PRs; no licence, ideas only): titles only. Training adjoints, LoRA on the rotated int8 trunk; nothing for decode kernels.
- **RadianceDeepSeek41** (1 PR, #1 open, 2026-12-16): coded_u4 four-rank collective under uneven shards: TP only, not relevant.
- **radiance-gguf-pack, RadianceDARTree, NemoArch**: no commits since our `read`.

## Ideas worth acting on, in order

1. **Matrix cores (WMMA) for decode at 3-16 token rows**, dense rows first, then experts (Hy4 K-31, Radiance #52, hipfire's flat 1-16 row note
   already in NEW-KERNELS). Exact with bf16/f32 accumulation in the same order per tile, near-exact otherwise. Targets STATUS Later 1.
2. **Host-memory stalls**: upstream #1673 (`MADV_NOHUGEPAGE` after locking) and #1681 (`vm.compact_unevictable_allowed=0`), with Hy4 #338's
   mlock. Look first for 0.1 s step outliers in our long served runs.
3. **hc tile-0 fold (68 -> 64 workgroups) and ticket-dispatched down+up** (Qwen4 `pr/2`): first check whether stock 2.13.0 already has it.
4. **N-gram gather-ahead** (upstream #1430, to be split out; Hy4 M-18's step-start prefetch): for the 2.3 ms n-gram wait.
5. **Upstream #1652 / #1672** (GGML rows to 48, live-expert walk): re-time our kernels against them when they land; until then, check that our
   prompt expert kernels skip experts with no rows.

## Lessons this contradicts or updates

- **NEW-KERNELS, "Non-temporal weight reads ... tested, lost"**: confirmed by Hy4 K-32 (PR #366): +0.57 % slower served, null at c8, R9700 TP2.
- **LESSONS, "A form that needs more registers usually loses"**: confirmed twice (Hy4 K-06 third prefetch unit over the 256-VGPR cap; K-46 groups at
  255 VGPR, prefill +101 %).
- **LESSONS, "the table-type expert rows wait for arithmetic"**: refined. Hy4's IQR expert kernel streams at 92-98 % of bandwidth at 4-bit and 80-86 %
  at 3-bit: arithmetic per unit stays fixed as bits drop, so the lower the bits the more a kernel turns arithmetic-bound. Ours at 2-bit fits.
- **LESSONS (Accuracy), "Follow the order of the calculation"**: add Hy4 F-17 (PR #165): an error 500x below a bf16 step raised KL 0.236 -> 0.296
  through near-tie top-k flips that grew with context. Errors feeding a discrete selection (the router) are the most expensive kind.
- **STATUS Later 1** ("where do the other 2.4 ms go"): K-31 and #52 point at per-row dot arithmetic as the reason a dense row costs 1.3 ms, and at
  WMMA from 3 rows as the fix.
- **STATUS Later 2** (MTP depth sweep): TP4-Lab serves Flash-Next with stop 0.88, lag 1, load on (theirs, 4 cards); Hy4 D-12/D-13 say
  drafter-confidence and expert-aware depth pricing add under 1 %.
- **New lesson candidate**: an unused runtime branch in a hot loop moved the schedule and cost 16-52 % (Hy4 PR #365). Switches inside kernels should
  be template parameters, which our "losing switches removed" rule partly covers.
- **mined.toml `RadianceTP4-Lab` next** ("prefill-staging off (PR #1680)"): now joined by #1673, #1681, #1430, #1561, #1652, #1672; `read` can move to `03e1141`.
- **mined.toml `RadianceHy4Flash` next** ("MoE and expert-tier findings in notes/"): done for this pass; the open PRs #363, #365, #366 are the only new code.

## Not read

- **Upstream Radiance on codeberg.org** (blocked): every upstream PR above (#1430, #1493, #1515, #1561, #1577, #1596, #1637, #1638, #1652, #1657,
  #1672, #1673, #1680, #1681, and the rest) is known only by TP4-Lab's one-line summary and figures. Whether 2.13.0 has Qwen4's hc tile-0 form is
  not known.
- PR descriptions and review threads on GitHub (no API, pages blocked); WebSearch was not used. Only commit messages, diffs and committed notes.
- Hy4Flash: about 115 of its ~130 notes read only to their first lines; the MLA, sink, indexer, TP collective and engine items skipped as not ours.
- R9700Training and RadianceSwap: titles only. Radiance fork PRs #14-#58 (cost model, scheduler, telemetry; 1-184 commits each): titles only.
- Ernie55 PRs #4-#6 (closed, merged by hand into main, which we had read) and #5, #7, #12, #14, #15 (TP collectives): stat only.
