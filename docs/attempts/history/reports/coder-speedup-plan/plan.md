# Coder speedup plan

Qwen3.8 Flash-Next Coder (GGUF experts, bf16 hc mixes) on one R9700, Radiance 2.9.0, plugin repo at b4fdbf7.
Draft of 12 Dec 2026, from results already in hand, revised the same day after the forced chaining run and your two limits: **the BAR cannot change, and the base
model's weights stay as they are** (the drafter's may change; reordering weights in memory at load is fine because
the values stay the same).
**Nothing here was run.** Revision 4 (13 Dec) adds the host's depth-0 per-op profile (section 0b) and its chained
plain timings; the next host runs are in host-runs.md beside this file. Revision 5 (13 Dec) applies the maintainer's
decisions (section 0c): forced chaining is served, no change may cost accuracy, and the context stays at 262,144.
Revision 6 (13 Dec) sets the maintainer's build order (0f), the cloud groups and one host sitting (0g), and the dev build
(b4fdbf7) as the only reference; measuring is paused while the builds are written.

Marks used: **[m]** measured on the host, **[e]** estimate from measured parts, **[g]** guess.

## 0. The short version

- **Where it stands (13 Dec sweep, section 0d) [m].** Depth 1 with forced chaining is the serving setting: 90.0 / 81.0 / 87.1 tok/s
  (code / prose / tool) and 77.4 on the long prompt, 20.2 ms a step. Depth 0: 64.9 / 64.8 / 64.5 / 62.7, 15.3 ms.
  Measured on the dev build (b4fdbf7, `build/ab-i8` on the host). Figures elsewhere marked "12 Dec" or "unchained" are older.
- **Build order (the maintainer, 13 Dec, section 0f).** Plugin-only changes, routed experts first: B2 (early expert loads),
  B1 (down rows), B6 (dense rows), the folds B5, B4 and B3, the n-gram lookup (B7), then B8 to B12. Work pauses
  before the hc item, which needs Radiance's code. No Radiance patch, and every build must keep the dev build's
  depth-1 output byte for byte.
- **Cloud first, then one host sitting (section 0g).** The cloud writes every patch behind a switch that is off by
  default; one sitting of about 3 h runs them all on at once first (the yolo run), then each alone, then stacked
  (host-runs.md, section S).
- **Expected [g].** B1 to B6 together about 0.9-2.1 ms a depth-1 step, code from 90 to roughly 94-99 tok/s. The
  paused hc fast forms would add 0.7-1.3 ms [e].
- **Which build.** `build/serve-i8-5` on the host holds unmerged fused MoE work, so nothing is measured on it from
  now on. R1's Gate A, R2 and R8 ran on it; the sitting's first two steps check their results on dev.
- **Correctness (C1).** R8 passed 13 Dec: 20 forced runs identical, no amdgpu errors [m]. No fix needed now.
- **Fixed limits.** The BAR stays at 256 MiB (kernel arguments in host memory), the base weights stay, the context
  stays at 262,144. A depth-0 step reads about 4.6 GB [e] in 15.3 ms, about 47 % of 640 GB/s; the floor is ~7.3 ms.
- **At the end (section 0h).** Dev keeps only the winning patches, gets one final check on llama, and goes into main
  through a pull request on the maintainer's yes; then Forgejo, a tag and a rebuilt served copy follow.
- **Keep rule (the maintainer, 13 Dec, 11:24).** No minimum gain: small wins stack. A patch is kept when its output is
  byte-identical to the reference, its own kernel bench drops by more than that bench's spread, and end-to-end ms a
  step is not slower than the reference beyond the reference's spread. This replaces the earlier 0.5 % bar.
- **Single switches (13 Dec ~17:05, section 0m) [m].** All 11 in. Only B1 is faster (+0.7 %, 0.13-0.15 ms a step). B6.next
  (-3.3 %) and B7.ahead (-1.6 %) cost the most; the rest lose 0.2-0.8 %, and B2-1 and B10 count as level. Next set: keep B1, B6 narrowed by
  type, the kernel bench, then B1's idea for the dense K=640 rows (B14).
- **Next set coded (13 Dec ~17:55, section 0m).** On g9-stack aed6407: B6 on iq4 types only (no rebuild), B14 dense rows
  two or three a wave (one rebuild, existing kernels unchanged), and the quantise cost test T5 (bench builds only). B15
  needs no patch. Llama's commands are in RUN.md section 2g.
- **Cache and datapath (13 Dec ~17:10, section 0n) [g].** Activations stay bf16 between the plugin's kernels, so there are
  no standalone convert kernels to remove. One repeat remains: the int8 expert kernels re-quantise the same token rows in
  every workgroup. Quantising once a layer could save 0-0.3 ms, byte-identical. Three no-code tests (kernel trace,
  cache counters, clocks) take about an hour on the host.
- **Cache test results (13 Dec ~17:44, section 0n) [m].** The card is idle only 1.0 ms of a 20.3 ms step, so launch gaps
  are small. Memory is about half busy while the GPU is fully busy, so the kernels are not bandwidth-bound (the 2h
  thread trace below narrows it to LDS waits in the expert kernel). The cache counters read zero on this card, but busy cycles show a second token row
  is free when it shares experts. hc's real share needs an own-time read of the trace (no GPU) before the maintainer decides.
- **2g and 2h, interim (13 Dec ~19:09, section 0n) [m].** B2-W is a second small win (+0.3 %), beside B1 (+0.7 %). The
  thread trace shows the iq2_s expert kernel waits on LDS for about half its time and on DRAM for 16-17 %, so the new
  lever is fewer LDS reads: holding activations in registers (B19). The 128 type-2 gemv calls are most likely Radiance's
  own q6_K rows, not iq2_s; a one-minute check on llama confirms it.
- **Own time a step (13 Dec ~19:30, section 0n) [m].** Dense rows 7.76 ms (38 %, part of it probably Radiance's), int8
  experts 5.20 ms (26 %), hc 3.47 ms (17 %, stays paused, the maintainer), the rest about 2.7 ms, idle 0.98 ms.
- **Final 2g/2h report (13 Dec ~20:20, section 0m) [m].** B1 + B2-W is +1.1 % (86.97), byte-identical: the release config
  for now. B14.r2 stays out until an all-off run on its build (not now, the maintainer). B16 is dropped. The 128 type-2 gemv calls are Radiance's q6_K
  rows. Next: B19, then B18; after that what is left is mostly Radiance's, and the next step is the maintainer's call.
- **Release merged (14 Dec ~06:41 Brisbane, coordinator's sync) [m, as reported].** The release default (B1 + B2-W) is in main as
  c64e10d, by way of release-prep. BetterBench 0.6.1 on it: 79.6 tok/s weighted decode, 125 ms time to first token (p50),
  prefill 2,883-3,126 tok/s, with 120 of 160 runs ending at the token limit. A different harness and mix, so not comparable
  with the 86.97 above; use it as the new baseline for BetterBench runs only. B19 is still plan only (item 12).
- **Last build round, hc included (14 Dec ~06:45, section 0o) [decision].** the maintainer: do every remaining item, hc too, as a
  plugin; PCIe ASPM is out (he can't change it). Order: B19, then the hc forms HC0 (verbatim copy behind a plugin row),
  HC1 (preloaded prologue) and HC2 (one grid), then B18, CU mode and the schedule barrier. Llama is running the B14.r2
  all-off run, the 4096 prompt batches and the B7 lock form. The hc copy needs 2.9.0's text from llama first (step hc-0).
- **B11 back in (14 Dec ~06:59, section 0o).** the maintainer asked for the smaller MTP drafter back in the plan. Llama converts
  the e3 drafter copy with `tools/g7/g7_convert.sh` (CPU, about 5 GB fetched), verifies the planes, then serves it against
  the current drafter; kept if byte-identical and faster beyond the spread.
- **More tricks after B19 (14 Dec ~12:45, section 0p) [g].** Llama's run: B19.h3 is +5.0 % (91.40 tok/s, byte-identical), kept;
  CU mode, SGB and B18 dropped. Next, ranked: a fresh trace on the B19 build; Radiance's q6_K and q5_K dense rows
  copied into the plugin and sped up (0.4-1.1 ms); the B19 hold for dense gemv and for the downs (0.1-0.3 ms each);
  wider codebook reads (up to 0.2 ms). Together about 3-10 %. B7 lock dropped (the maintainer). hc settled 14 Dec ~14:45: HC1 +1.5 %, and B19.h3 + HC1
  together +6.8 % (92.85 tok/s, 18.7 ms code, byte-identical); HC2 only +0.4 %. Both off by default, the maintainer's call.
- **Future optimisation goals (14 Dec ~14:55, section 0q) [g].** About 30 goals in five groups: decode kernels still
  Radiance's (dense rows, GDN update, router, small ops, long-context attention), drafter and acceptance, prefill,
  goals ruled out by the maintainer's deliberate limits (re-quantising, int8 prefill, BAR, Radiance patches), and Radiance features we'd use if they appeared. Largest fitting: drafter acceptance, the dense rows
  in the plugin, and prefill tile shapes. Drafter work is next.
- **Drafter check (15 Dec ~05:35, coordinator's relay of llama's results) [m, as reported].** Rescoring (`Q4G_DRAFT_RERANK`)
  took acceptance from 76 % to 86 %: +6.1 % tokens a step (1.856 against 1.749), 0 of 30 texts changed, same memory.
  Fewer draft experts (K6, K4) and the history lookup (S1) gave nothing; S4 was slower and changed text. Depth 2 and 3
  lose to depth 1 (87.6 and 89.8 against 90.7 with the 3-4 row path) and changed the text in 9 and 8 of 18 prompts,
  so they are out on the byte-identical rule too. At depth 1 the ceiling is 2.0 tokens a step, so after rescoring at
  most about 7.5 % is left from acceptance; what remains (a drafter tuned on code, the smaller MTP block) is
  large work for 0-4 % [g].
- **First yolo run (13 Dec ~13:40, section 0j) [m].** New reference: 89.9 / 81.1 / 87.3 / 77.1 tok/s, spread 0.13 %.
  Every switch on: output byte-identical, but about 4.4 % slower (0.7-0.96 ms a step). A run with every switch off on
  the new build is under way to tell whether the build or the switches cost the time.
- **Status (13 Dec ~11:00, section 0i).** Most groups are done on the branch `g9-stack`; the folds (B3-B5) and B8 are
  finishing; the first llama reference was retired and a new one is being recorded.
- **Measuring paused (the maintainer, 13 Dec).** The R1 trace retries and the R2 rerun are on hold, R5 and R6 are dropped,
  and R3 finishes because B7 needs it.

## 0b. What the 13 Dec depth-0 profile shows

Source: the host's `prof_delta.py` output for 60 depth-0 steps, b4fdbf7 int8 build (which build folder it served from was not recorded; the scripts then pointed at `build/serve-i8-5`), unforced and forced chaining
(build/prof/b4-i8-d0-20261213.log and -forced-). Profiled times include profiler cost, so they read high.

| Group | Profiled ms a step | Launches a step | What the rows show |
|---|---|---|---|
| n-gram embedding lookup (`embed_lookup_planes`) | 7.00 unforced, 0.23 forced | 1 | Noisy: 2.0 and 0.3 ms in earlier runs. Not a chaining effect |
| Dense linears, large (N ≥ 6144 or K = 6144) | 5.13 | 128 | 260-510 GB/s a call; q6_K best (370-480), q4_K/q5_K/iq4_xs 260-350 |
| hc read/write | 4.11 | 94 | 43.8 us a call for ~13.1 MB, ~300 GB/s; 41.3 us forced |
| Routed expert GEMMs | 3.49 | 93 | gate_up 230-285 GB/s (iq2_s 45.4 us for 10.5 MB); downs at K=640 ~320 GB/s (iq4_nl) |
| Small dense linears (9-13 us each) | 2.40 | 205 | ~150 are the shared expert (N=640 gate/up, N=2560 K=640 down); the rest small GDN projections |
| Routing and gather | 1.06 | 93 | `router_gemm_topk_scatter` 12.4 us, `moe_gather` 10.4 us |
| GDN conv/recurrent and regroup | 1.05 | 81 | 20.0 us and 7.5 us |
| Elementwise (`act_mul`, `silu_mul`, `sigmoid`, `mul`) | 0.92 | 116 | 7.5-10 us each: almost all launch and profiler cost |
| lm_head | 0.85 | 1 | ~590 GB/s, near peak |
| Attention and KV store | 0.42 | 35 | small |
| **Total** | **26.68** (19.68 without the lookup) | **~846** | 483 launches under 15 us, 4.9 ms profiled |

What it changes:
- **Launch count is the lever.** 846 launches a step, with kernel arguments in host memory. Profiled op time
  without the lookup (19.7 ms) is well above the plain chained step (15.3 ms), so the profiler adds about 5 us to
  every op on average and this table cannot show the real gaps. Elementwise ops at 7.5 us profiled set an upper bound of about
  7 us on that cost. Either way, hundreds of tiny launches cost more than their bytes.
- **The K=640 idea is weaker.** The K=640 downs run faster per byte than gate_up, so expert work starts with gate_up.
- **Chaining did not change kernel times** (within ~1 % per op); its ~11 % comes from between kernels.
- **The lookup needs a look.** If cold stalls of several ms also happen in plain serving, they cost more than any
  kernel item. Warm, 0.23 ms for one lookup is still large.

## 0c. The maintainer's decisions (13 Dec)

1. **Forced chaining: yes.** It is the serving setting and the base for every test.
2. **Accuracy: no loss.** the maintainer cannot measure it and the model is already highly compressed. So a change is
   kept only if its output is byte-identical to the dev build's (b4fdbf7, `build/ab-i8` on the host) (the int8 experts at 0.56-0.59 % relative
   RMS error, which stay as they are). Out: int8 activations on dense rows (item 4), expert kernels that change the
   order of sums (part of item 3), int8 matrix cores for prefill (P4), the int8 token cap for depth 2-3. The reference is the dev build's output at depth 1 (b4fdbf7; not `build/serve-i8-5`, which holds unmerged fused MoE work). On the long prompt, depth 1's output differs from depth 0's from character 279 (section 0d), so depth 0 is not the reference. The maintainer chose depth 1 as the reference (13 Dec): every change must match the dev build's depth-1 output byte for byte.
3. **libr4d copy: only the hc file.** the maintainer would rather not duplicate code, and chose the smallest copy that
   works: only the needed parts of `r4d_hc_bf16.hip` (item 2), not a wider copy of libr4d.
4. **Context: stays at 262,144.** The host pool A/B (R4) is dropped.
5. **Drafter: any encoding.** Judged by acceptance and tok/s. A new drafter changes which tokens are accepted, and so which rows are computed together; on long prompts that may flip a near-tie, as depth 1 does against depth 0 [e]. So a drafter change is also checked against the dev build's depth-1 output.

## 0d. Forced depth sweep and expert kernel times (13 Dec)

Median decode tok/s over 3 rounds, forced chaining, int8 experts unless marked, dev build `build/ab-i8` (b4fdbf7) [m]:

| Config | Code | Prose | Tool | Long prompt | ms a step (code) |
|---|---|---|---|---|---|
| Depth 0 | 64.9 | 64.8 | 64.5 | 62.7 | 15.3 |
| **Depth 1 (kept)** | 90.0 | 81.0 | 87.1 | 77.4 | 20.2 |
| Depth 1, int8 off | 79.4 | 69.9 | 79.1 | 64.2 | 22.9 |
| Depth 2 | 76.7 | 61.9 | 76.7 | 59.8 | 32.3 |
| Depth 2, int8 up to 4 rows | 90.5 | 73.4 | 87.7 | 71.4 | 27.3 |
| Depth 3 | 77.6 | 57.8 | 79.1 | 54.6 | 38.4 |
| Depth 3, int8 up to 4 rows | 91.4 | 69.2 | 85.5 | 68.0 | 32.4 |
| Auto | 77.6 | 57.8 | 79.1 | 54.5 | 38.4 |

- Geomean of the short prompts: depth 1 85.9, depth 2 with the int8 cap 83.5, depth 3 with it 81.5, depth 0 64.7. Depth 1 stays; the int8 cap is out anyway (0c item 2).
- Every config matched its own unforced output, so forced chaining held at every depth.
- Against depth 0, short outputs match only for depth 1 and the two capped configs. The long-prompt output differs from depth 0 in every other config, depth 1 included, from character 279. Likely cause [e]: verify sums two rows in a different order than a one-row step, so a near-tie between two tokens can flip. No change in this plan causes it, but depth 0 and depth 1 are not interchangeable as references.
- Turning int8 off costs depth 1 about 12 % on code (90.0 to 79.4).

Expert kernels, median us for 10 experts a row, exact to int8 [m]:

| Type | M=1 | M=2 | M=3 | M=4 |
|---|---|---|---|---|
| iq2_s | 57 to 39 | 108 to 74 | 241 to 104 | 316 to 135 |
| iq3_s | 65 to 41 | 120 to 76 | 199 to 109 | 260 to 141 |
| iq3_xxs | 54 to 40 | 99 to 75 | 172 to 106 | 228 to 137 |
| iq4_nl | 35 to 23 | 62 to 39 | 89 to 56 | 116 to 71 |
| q2_0 | 36 to 19 | 64 to 39 | 91 to 56 | 115 to 70 |

- int8 relative RMS error is 0.54-0.59 % on Gaussian inputs, stable over 3 rounds. This is the dev build's int8 path and stays (0c item 2).
- Time roughly doubles from M=1 to M=2, as expected when the two rows' experts are mostly different (up to 20 experts read), so no new item comes from it [e].

## 0e. Depth-1 profile (R2, 13 Dec) and the profiler's cost a launch

Source: the host's profile of 60 forced depth-1 steps on `build/serve-i8-5` (its fused MoE code is off unless `Q4G_MOE_FUSE` is set, by its README), read with `build/forced/prof_delta.py` (`tests/prof_delta.py` crashes on rows with N but no K). A 61 GB hash read overlapped the run, so host-side times may read high; it runs again on a quiet host. Profiled op time is 26.95 ms a step (28.63 ms at 07:39) against 20.2 ms plain [m].

| Group | ms a step | Largest rows (us a call x calls a step) |
|---|---|---|
| Dense linears | 7.42 | q6_K 2560x6144 45.7 x 38.7; q6_K 10240x2560 60.2 x 21.3; iq4_nl 2560x640 15.0 x 45.4; q5_K 10240x2560 66.5 x 9.7 |
| Routed experts | 5.79 | gate_up iq2_s 80.5 x 19.3, iq3_xxs 81.4 x 16.4, iq3_s 82.4 x 9.7; downs iq4_nl 45.8 x 37.7, q2_0 42.5 x 8.7 |
| Hyper-connection | 4.02 | hc_write_read 42.0 x 90.9; hc_read 33.8 x 5.8 |
| n-gram lookup | 1.94 | embed_lookup_planes 2,004 x 1 (3.51 ms at 07:39) |
| GDN and attention | 1.44 | recurrent update 25.0 x 34.8; regroup 8.1 x 46.4; attn_paged 15.3 x 12.6 |
| Vocabulary heads | 1.43 | logits q6_K 1,178 x 1; 2-bit draft head (w2a8) 294 x 1 |
| Routing and gather | 1.14 | router 12.7 x 47.4; moe_gather 11.3 x 47.4 |
| Small elementwise | 0.95 | silu_mul 8.0, act_mul 7.9, sigmoid 7.8, mul 10.2 |
| Rest (about 38 rows not relayed) | ~2.8 | |

- **The profiler costs about 6 us a launch [e].** The same expert kernels run 6.4-6.8 us slower profiled than in the host's isolated timings (iq2_s gate_up 80.5 against 74 us at two rows and 45.4 against 39 at one; iq4_nl downs 45.8 against 39); q2_0 downs show only 3.5.
- **So the depth-0 gaps between kernels come to about 0.7 ms [e]:** 846 launches x 6 us, less the 4.4 ms by which profiled time exceeds the plain step (0.7-1.4 ms for 6.0-6.8 us, less if q2_0's 3.5 is closer). This is R1c's estimate from data in hand; the trace still measures it. The tiny ops then run about 2 us each for real.
- **Effect on the ranking:** fused small launches drop to 0.4-1.0 ms. The maintainer's build order (0f) then replaced the ranking, with hc paused.
- **n-gram lookup:** 1.94 ms here and 3.51 ms at 07:39, against 0.23 ms in the forced depth-0 run. It was over 2 ms in four of six profiled runs. R3 says whether plain serving pays it.
- **Draft head:** the 2-bit head is the one that runs (w2a8, 294 us a step), which settles item 7's open question. 294 us fits about 160 MB at about 540 GB/s [e].
- **Experts at two rows:** 5.79 ms against 3.49 ms at depth 0, +2.3 ms, as the depth-1 budget expected.

## 0f. Build order (the maintainer, 13 Dec): every plugin-only item, then pause before hc

The maintainer's rules for this order: no patch to Radiance, no copied Radiance kernels, and each change must keep the dev build's depth-1 output byte for byte (0c; dev is b4fdbf7, `build/ab-i8` on the host). So only the plugin's own kernels and graph are touched: the GGUF expert and dense rows (`moe_gemm_ggml`, `gemm_nt_ggml` for q4_K, iq4_xs, iq2_s, iq3_s, q2_0, iq4_nl, iq3_xxs), the regroup, the layout hook and serve settings. Work stops before item 2 (hc), which needs Radiance's code.

**The same two checks for every build** (host-runs.md H0 and H):
- **Kernel check, 2 min:** `tests/moe_bench.sh` (with `i8`) on the old and new kernel for each changed type at M=1 and M=2. The `checksum` lines must match; the us figures give the gain.
- **End-to-end check, 10 min:** serve the new build at depth 1 with forced chaining, run the sweep's four prompts and `tests/mtp_bench.py` three times, `cmp` every output with the H0 reference, and report tok/s against the H0 medians (13 Dec: the new H0, not the sweep).

| Order | Change (plan item) | Why the bits stay the same | Expected at depth 1 | Host check |
|---|---|---|---|---|
| B2 | Expert gate_up at K=2560 (iq2_s, iq3_xxs, iq3_s): issue the first row's weight loads before the LDS table, live list and activation staging (about 9 us of prologue at 10 experts); then, as a second step behind a build switch, load row r+1 while row r decodes, kept only if `moe_bench` is faster, since the same idea on the exact kernel (Q4G_PIPE) was slower from register pressure (3b) | Only when loads issue changes, not the arithmetic | 0.3-0.8 ms [g] (gate_up 3.7 ms profiled) | One H for B2 and B1; also the kernel's VGPR count (93-107 today) |
| B1 | Expert downs at K=640 (iq4_nl, q2_0): three rows a wave in `gg_i8_kernel`, in the F slots that sit empty today (lanes 20-31 idle) (3a, 8b) | Each row keeps lane = unit, one F term and the same `r4d_wave_sum` | 0.2-0.5 ms [g] (downs 2.1 ms profiled) | One H with B2 (B2 goes first: gate_up is the larger share) |
| B3 | Routed `silu_mul` folded into the down kernel's activation staging (12b) | Staging computes `silu_mul`'s exact formula from the bf16 gate and up and rounds to bf16 as it does; needs that formula read from libr4d on the host (a few lines, not a kernel copy) | 0.1-0.2 ms [e] (46 launches) | H |
| B4 | Shared arm: `act_mul` folded into its down kernel's staging, the same way (5, 12c). Its gate and up are two launches in the code (the fold thread, 13 Dec), so one two-output launch is B13; the sigmoid gate and `mul` after the down could fold the same way, with the same formula check | As B3 | 0.1-0.2 ms [e] (46 launches) | H with B3 |
| B13 | Shared expert gate and up in one two-output launch of the plugin's own rows (5), added 13 Dec after the fold thread found two launches | Same sums in the same order, two outputs | 0.1-0.2 ms [g] | H; not written yet |
| B5 | Regroup folded into `ssm_out`'s input read: the plugin GEMM reads head k x (n_head_v / n_group) + r where it now reads a regrouped copy (12e) | A permutation of reads; same values in the same order | 0.1-0.15 ms [e] (46 launches) | H |
| B6 | Plugin dense rows (q4_K, iq4_xs, iq4_nl): B2's early and double-buffered loads in `gg_gemv_kernel` (4) | As B2 | 0.1-0.3 ms [g] (~1.5-2.2 ms of plugin dense rows) | H |
| B7 | n-gram lookup kept warm (13): placement or prefetch of the table, from R0's log lines and R3 | Same rows read, from another place | 0-2.0 ms [g] | After R3; H |
| B8 | Non-temporal loads on the plugin's weight reads (9) | Cache policy only | 0-0.3 ms [g] | Kernel check, then H |
| B9 | Host pool and VRAM placement (6) | Placement only | 0-0.5 ms [g] | From R0's log; H only if something warm sits in the pool |
| B10 | Weights reordered at load, iq2_s first (8a, 8c), only if B1 and B2 leave the experts under ~450 GB/s | Same bytes, new place; the kernel reads them in the same order | 0.2-0.6 ms [g] | Kernel check, then H |
| B11 | Drafter: the MTP block's own weights stored smaller (7) | Changes the draft, so the output may change; kept only if it still matches the reference | 0.1-0.3 ms [g] | H; back in 14 Dec (0o) |
| B12 | Adaptive MTP depth (10), only if the engine offers it without a patch | Depth choice changes which rows verify together, so the output must be checked | 0-0.8 ms [g] | H |
| Pause, lifted 14 Dec | hc bf16 fast forms (2) | Built as plugin kernels and a plugin row (0o) | 0.7-1.3 ms [e] | 0o, HC0-HC2 |

- **Out under these rules:** fusing the router, `moe_gather`, the GDN update or the attention kernels (all Radiance's own); the q6_K and q5_K dense rows and the vocabulary head (Radiance's kernels; back in scope as a plugin copy, 14 Dec, section 0p); fused MoE step B (tested 12 Dec and not kept, so R5 is dropped).
- **First build (13 Dec):** B2's first step, then B1, in one build thread with one H check; H0 is recorded first if no depth-1 reference was saved.
- **B1 to B6 together**: about 0.9-2.1 ms a depth-1 step [g], which would take code from 90 to roughly 94-99 tok/s.
- **Earlier prepared work, keep or drop (13 Dec):**
  - Lower-spill patches (coder-spill): drop as a build of its own. Patch 0002 (no spills in `gg_i8_kernel` on clang 20) joins B2 only if the SDK compiler shows spills there. Patch 0001 is for the exact routed path, which depth 0 and 1 hardly use.
  - Chain-enable patches: drop. All three are already in b4fdbf7 (the plugin answers 2, the regroup has its chained form, `r4d_chain.h` empties the scalar cache), and forced chaining is on.
  - Fused MoE step A: drop. It runs the shared expert in int8, which changes the output, and step B under it was tested and not kept.
  - 4096-token prompt batches (P5): hold. Prefill only, so it does not touch decode speed; one check after B12 if prefill matters.
  - DFlash2 tap patch: hold. It is a drafter change and DFlash2 ran well below MTP; at most one A/B after B6.
- **Measurement runs on hold** while building (the maintainer, 13 Dec: too many repeats): the R1 trace retries, the R2 rerun, R5 and R6. R3 finishes, since it is running and B7 needs it.

## 0g. Cloud build groups and one host sitting (13 Dec)

The maintainer asked for the cloud to prepare as much as it can before he tests. Every patch is a separate commit on one branch from dev at b4fdbf7 (never from the fused MoE work in the host's `build/serve-i8-5`), and each sits behind its own runtime switch that is off by default (read when the model builds, as `Q4G_I8` is). So the host builds once and turns patches on one at a time. Each thread also compiles its kernels for gfx1201 in the cloud and reports VGPR and spill counts; only the host can show the output is byte-identical.

| Group | Items, in commit order | Files touched | Starts |
|---|---|---|---|
| G1 Experts | B2 step 1 (early first-row loads), B2 step 2 (next-row loads, its own switch), B1 (three down rows a wave at K=640) | `gg_i8_kernel` and its dispatch in `q4g_kernels.hip` | Now |
| G2 Dense rows | B6 (early loads in `gg_gemv_kernel` for q4_K, iq4_xs, iq4_nl), plus a small dense-row bench with a checksum, as `moe_bench` has | `gg_gemv_kernel` | Now |
| G3 Folds | B5 (regroup read inside `ssm_out`), B4 (shared `act_mul` in its down's staging), B3 (routed `silu_mul` in the down's staging) | Both kernels' staging, the arch file's MoE and delta-net blocks | Stacks on G1 and G2. B3 and B4 also need libr4d's exact formula and rounding (a public fork, or a few lines read on the host) |
| G4 n-gram lookup | B7: two forms behind one switch (table placement, and a prefetch a step ahead) | `embed_lookup_ggml`, layout hook | Now; R3 picks the form |
| G5 Placement | B9 (host pool and VRAM placement), B10 (iq2_s experts first at load) | Layout hook, serve settings | Now; B10 tested only if G1 leaves experts under ~450 GB/s |
| G6 Load flags | B8 (non-temporal weight loads, one macro in the shared load helper) | Load helper used by G1 and G2 | Stacks on G1 and G2 |
| G7 Drafter | B11 (MTP block stored smaller): a converter step that writes a new drafter file | Converter tool only | Now; the host converts the file |
| G8 Adaptive depth | B12: check whether Radiance offers it without a patch (read only) | None | Now |
| G9 Host script | One script that runs the whole sitting below and writes one table | `tests/` | Now |

Parallel now: G1, G2, G4, G5, G7, G8, G9. Stacked: G3 and G6 start once G1 and G2 are committed. The hc work stays paused.

## 0h. When the work is done: bringing dev back into main (the maintainer, 13 Dec)

In plain words: dev is the working copy where the speedups are added, and main is the copy the served build should come from. Nothing below runs until the last patch has been tested, and nothing is merged or pushed without the maintainer's yes.

While the work goes on, every patch a cloud group writes goes onto dev as its own commit, so dev always holds the whole set.

1. **Keep only the winners.** Dev keeps only the patches that matched the reference byte for byte and passed the keep rule in the sitting (section 0: a proven time drop, however small, and not slower end to end). Patches that failed or showed no proven drop are taken out of dev.
2. **One final check on llama.** Build from dev, turn every kept switch on, and run the reference prompts at depth 1 with forced chaining. The output must still match the dev build's depth-1 reference (host-runs.md H0) byte for byte.
3. **Open a pull request from dev into main on GitHub.** It shows every change between the two in one place, with the sitting's test table attached.
4. **Merge only on the maintainer's yes.** Then push the same main to Forgejo so GitHub and Forgejo match, and give it a name (a tag such as `coder-fast-1`) so this exact version can always be got back.
5. **Rebuild the served copy from main.** This replaces `build/serve-i8-5` on llama, and the README and the serve scripts (`tests/serve_i8.sh`, `tests/serve_i8_five.sh`, `tests/build_variants.sh`) are pointed at it.

## 0i. Build status (13 Dec, ~11:00, from the coordinator)

- **Done and stacked** on the GitHub branch `g9-stack` (head f80d05e): B2, B1, B7 (lock and ahead forms), B10 (rebased onto B2), B6 dense rows, B11 smaller drafter (the sitting's drafter step, the maintainer's choice; expected gain about 0.2 %). The G9 script is on the branch under `tools/g9`.
- **No patch needed:** B9 is serve options only. B12 is optional.
- **In progress (G3 and G6):** B5, B4 and B3 are written, and 220 of 220 base kernels compile the same with them in. B8 is compiling. B13 (shared gate and up in one launch) is not written yet.
- **First depth-1 reference retired.** Llama recorded one from `build/ab-i8` at 10:10 on 13 Dec, 3 rounds, chained on: code 80.3 (70.1 / 90.2 / 80.3), prose 73.0 (62.4 / 73.0 / 77.2), tool 84.4 (66.6 / 84.4 / 88.8), long 77.2 (71.4 / 78.8 / 77.2) tok/s. Round 1 was slowest everywhere and each round used a different prompt nonce, so it is not used. Its best rounds (code 90.2, tool 88.8) sit close to the sweep's 90.0 and 87.1, so the sweep's medians may have come from warm runs [e]; the new H0 replaces both as the base for every gain.
- **Script fixed:** a warm-up round, a fixed nonce, a gate against the reference's own medians, absolute paths (a relative path broke the first try under podman), and ms a step, acceptance and spread in the report. Llama is recording the new reference now.
- **Rounds needed (changed 13 Dec, 11:24).** The 0.5 % bar is gone (the maintainer: no minimum gain, proven small wins stack). The end-to-end run now only has to show a build is not slower than the reference beyond the reference's spread, so 3 rounds may be enough (the new H0's spread is 0.13 %, so 3 rounds resolve about 0.29 %, 0j). Each gain is proven by its own kernel bench, repeated until that bench's spread is smaller than the drop it shows. A switch with no kernel bench (B7, B9, B10, B11) is proven by ms a step below the reference by more than its spread.
- **Yolo run first (the maintainer, 13 Dec).** Before the one-at-a-time steps, the sitting runs once with every within-budget switch on together, to see the whole gain early (host-runs.md S, step 4).

## 0j. First yolo run (13 Dec, ~13:40, llama's report via the coordinator)

- **New reference (H0).** Branch at 6d6a9b2, `build/ab-i8`, with a throwaway priming round: code 89.9 tok/s (20.2 ms a step, 82 % accepted), prose 81.1 (20.3 ms, 65 %), tool 87.3 (20.4 ms, 79 %), long 77.1 (21.4 ms, 66 %); geomean 86.03 [m]. Round spread 0.13 % (the first H0 had 4.74 %), so 3 rounds resolve about 0.29 %. This is now the base for every gain; it sits within 0.3 % of the 13 Dec sweep, so the sweep was not a warm-run artefact after all.
- **Yolo, every switch on** (B2-1, B1, B10, B6 both forms, B7 both forms, B5, B3, B13 with B4, B8 both forms; drafter skipped, not converted yet): output byte-identical to the reference in all 3 rounds, but about 4.4 % slower [m]. Code 85.8 (-4.6 %, 21.1 ms), prose 77.5 (-4.4 %, 21.2 ms), tool 83.6 (-4.3 %, 21.3 ms), long 74.6 (-3.3 %, 22.1 ms); geomean 82.23. Acceptance unchanged, so the whole loss is kernel time: 0.7-0.96 ms more a step.
- **Why the result does not yet name a cause.** The reference is the old `ab-i8` build, so the yolo run changed both the build and the switches. Llama is now running the same yolo with every switch off on the new build (`YOLO_IDS=none`), at the maintainer's instruction.
- **Reading the switches-off run [g]:**
  - *If it is also about 4 % slower,* the new build itself costs the time even with nothing on. The likely places are switches read inside the kernels (extra branches and registers, so fewer waves fit), or different compile flags from `ab-i8`; `q4g_kernels.so` grew from 9.5 MB to 50 MB, which points to many more kernel variants. Next: compare each kernel's VGPR and spill counts between the two builds, then time the switches-off kernels against `ab-i8` in the kernel bench.
  - *If it matches the reference,* one or more switches cost the time. The kernel bench (sitting step 3) then shows which kernel got slower, in µs, faster than 10-minute end-to-end runs. A loss of 0.7-0.96 ms is about the size of the whole B1-B6 expected gain, so the culprit should stand out. First suspects: B8 (non-temporal loads can throw away cache reuse at depth 1, where two rows read the same weights), B2-1 (early loads add registers, the way Q4G_PIPE did), and B10 (reordering changes which experts sit together).
- **Not tested in this run:**
  - B7's lock form. `Q4G_NGRAM=both` locked 0.25 of 23.84 GiB, then stopped with "mlock error: Cannot allocate memory". The container's memory-lock limit is too low for it. Raising it is a host setting and the maintainer's call; otherwise only B7's ahead form is tested. Dropped 14 Dec (the maintainer): +0.3 % once measured, but it pins about 24 GiB and needs a permanent memory-lock change.
  - The folds applied only on some layers, depending on weight type.
- **Script bug to fix on the branch before a full sitting.** `tests/moe_bench.sh` and `tests/gemv_bench.sh` strip underscores from the bench names (`moe_bench_DQ4GI8`), so the bench paths in `g9_sitting.sh` (`MOE_BIN` and the dense bench) are wrong.
- **Build cost.** The plugin build took 28 min and the kernel bench 30 min on llama, so the sitting's 3 h 10 min estimate is low by about an hour.

## 0k. Future work directions (the maintainer, 13 Dec; not in the current sitting)

Added at the maintainer's request as directions for later only: no patches and no host runs for them now. Each comes from a web search passed on by the coordinator, is unmeasured on this stack, and was not checked further.

- **PCIe ASPM set to performance. Out (the maintainer, 14 Dec): he can't change it on this host.** Source: an R9700 decode discussion on the llama.cpp GitHub, one setup, not bisected, reporting about +10.8 % on dense decode (RADV, not ROCm) from this host setting alone. It changes no output, so it would pass the byte-identical rule, but it is a host setting and the maintainer's call, and it would move the H0 reference, so H0 would be recorded again with it on.
- **`__builtin_amdgcn_sched_group_barrier`.** Source: the libr4d README on Codeberg, which says LLVM single-buffers LDS and drains it before each WMMA by default, and that coarser schedule groups let loads overlap, up to the outstanding-load limit. None of the plugin's kernels use it. It reorders instructions, not sums, so it should keep output byte-identical [g]. It mostly suits the WMMA prefill and verify kernels, less the decode GEMVs.
- **CU mode (`-mcumode`) in place of the default WGP mode.** Source: the same libr4d README, which applies it to one chunk-scan object only. Never tried here. It changes how waves share LDS and cache, so it could help or hurt kernel by kernel; it would be tried per kernel with the kernel bench, behind a build switch.

## 0l. Test order for the switches, on the build that already exists (13 Dec, ~14:10)

**What the two runs settle [m].** With every switch off, the `g9-stack` build matches the reference byte for byte and at the same speed (geomean 85.92 against 86.03; ms a step 20.2 / 20.3 / 20.4 / 21.4, the same as H0; round spread 0.01 %). So the larger library costs nothing, and the switches cost the whole 4.4 % (about 0.83 ms a step). Each served configuration takes about 11 minutes on llama.

**Method: one switch added to the all-off build, on the build already on llama.** The switches are runtime settings, so the script's yolo mode with one id in `YOLO_IDS` serves that switch alone against H0, with no rebuild and no branch fix. All-off matches H0 to 0.01 %, so each run shows that switch's own gain or loss directly. Interactions are checked once, at the stacking step.

**The command for every served step** (from the repo root on llama; swap the id):

```
BRANCH=6d6a9b29c0f7 MOE_BIN=build/moe_bench_DQ4GI8 YOLO_DRAFTER=none YOLO_IDS=B8.moe bash tools/g9/g9_sitting.sh yolo
```

- `BRANCH=6d6a9b29c0f7` pins the commit, so the script reuses `build/g9/home-6d6a9b29c0f7`. If the local branch moves on (say, after a fix is merged), the plain branch name would start a fresh 28-minute build.
- `MOE_BIN=build/moe_bench_DQ4GI8` is the bench's real name. With the script's default name, the reuse check fails and the script rebuilds.
- `YOLO_DRAFTER=none` keeps the drafter out, even once its converted file exists.
- The script stops on its own at any mismatch, hang or GPU error, and leaves nothing running. Don't merge a branch update while it runs.

**Step A: served runs, now, no change needed (about 2 h).** Likely culprits first:
1. `B8.moe`: non-temporal expert weight reads can throw away the cache reuse at depth 1, where both rows read the same expert weights. This is the first suspect.
2. `B8.dense`: the same, on the dense rows.
3. `B10`: iq2_s experts stored as two-block super-blocks at load. It takes the int8 kernel from 96 to 105 VGPR, so fewer waves may fit.
4. `B2-1`: early gate_up loads. Extra registers can cut waves, as Q4G_PIPE did.
5. `B1`: three down rows a wave.
6. `B6.early`, then 7. `B6.next`: dense rows, one form at a time.
8. `B5`, 9. `B3`, 10. `B13.b4`: the folds. They acted only on some layers, depending on weight type, so a served run is their only proof. `B13.b4` is the form the all-on run used.
11. `B7.ahead`: n-gram rows fetched a step ahead.

If the first few runs already add up to the 0.83 ms loss, the cause is found; the rest still run, for their gains. A switch that is slower here is dropped at once. A kernel switch that is faster here is kept provisionally, until Step B gives its bench proof.

**Optional, same command:** `B6.both` (only if both B6 forms were faster), and `B4` and `B13` alone (only if `B13.b4` was slower, to see which half did it). About 11 min each.

**Step B: kernel bench, after a small script change (about 30 min of GPU).** The keep rule's proof for B1, B2-1, B6, B8 and B10 is their kernel bench, and the script runs that only inside the full `run` mode. Two small changes, which a cloud thread can write: a `kernel` mode that reuses the build and runs only the kernel checks for a list of ids, and a build of the dense bench even when the build is reused (with the bench names fixed, so `MOE_BIN` and `DENSE_BENCH` no longer need overriding). Then one command checks every kernel switch from Step A that was faster.

**Step C: B7's lock form, dropped (the maintainer, 14 Dec: +0.3 % measured, but it pins about 24 GiB and needs a permanent memory-lock change).** `B7.lock` and `B7.both` filled only 0.25 of 23.84 GiB before the mlock error, so they test nothing now. Raising the container's limit is a host setting and the maintainer's call.

**Step D: stack and drafter, same command, no change.** `YOLO_IDS` set to every kept id (one form a family) serves the stack (11 min). Gate: identical to H0. If it gains less than the singles add up to, remove one at a time from it, the smallest gain first. Then the drafter: the same stack with `YOLO_DRAFTER` left at its default, once B11's file is converted (15 min).

**Host time.** Step A about 2 h, plus 11 min for each optional run. Step B about 30 min once the change lands. Step D about 25 min. B12 (the adaptive window) needs its own config, so it runs only in the full `run` mode and stays optional.

## 0m. Next set of optimisations, from the single-switch results (13 Dec, ~16:45; all 11 in at ~17:05)

**Results so far [m].** Each switch was served alone on build 6d6a9b2, and every one was byte-identical. Reference geomean 86.03.

| Switch | Geomean | Change | ms a step | Registers (from the group READMEs) |
|---|---|---|---|---|
| B1, three down rows a wave | 86.61 | +0.7 % | 0.13-0.15 faster | 105-107, no spills |
| B2-W, gate_up row loads issued together (2g, ~19:09) | 86.32 | +0.3 % | bench: 14.6 µs saved, 6 rows faster, none slower | |
| B6.early.iq4, dense early loads on iq4 types only (2g) | 85.97 | level | | |
| B14.r2, dense iq4_nl rows two a wave (2g, build aed6407) | 86.34 | +0.4 % | bench: only 0.57 of 16.2 µs saved | aed6407 never served all-off, so part may be the build |
| B1 + B14.r2 (aed6407) | 86.74 | +0.8 % | | |
| **B1 + B2-W (6d6a9b2)** | **86.97** | **+1.1 %** | about 0.22 ms faster; roughly B1 plus B2-W | |
| B2-1, early gate_up loads | 85.89 | -0.2 % | within its 0.29 % spread | unchanged (95 / 106 / 95) |
| B10, iq2_s two-block super-blocks | 85.88 | -0.2 % | | int8 kernel 96 to 105 (16 to 12 waves a SIMD) |
| B6.early, dense early loads | 85.78 | -0.3 % | 0.04-0.06 slower | q4_K 64 to 83 |
| B8.dense, non-temporal dense loads | 85.75 | -0.3 % | 0.05-0.07 slower | unchanged |
| B5, regroup fold | 85.75 | -0.3 % | 0.06-0.08 slower | up to +25 (iq2_s) |
| B8.moe, non-temporal expert loads | 85.66 | -0.4 % | | unchanged |
| B3, routed silu_mul fold | 85.38 | -0.8 % | 0.11-0.17 slower | int8 down +20 (75-86 to 96-106) |
| B13.b4, shared expert gate and up | 85.66 | -0.4 % | | |
| B7.ahead, n-gram look-ahead | 84.69 | -1.6 % | 0.29-0.34 slower (code, prose, tool), 0.05 slower (long) | |
| B6.next, dense next-group loads | 83.17 | -3.3 % | about 0.6-0.7 slower | q4_K chained 64 to 83-99 |

All 11 singles are in, all byte-identical (llama's report, ~17:05). Kernel-bench mode is ready on `g9-stack` at 3fbfbb5.

**RUN.md 2g, interim (llama's status ~19:09, build 6d6a9b2, all byte-identical) [m].** B1 served again at 86.61. B2-W (`Q4G_I8_WIDE`) is the second winner: +0.3 % served, 14.6 µs saved in the kernel bench. B2-2 (`Q4G_I8_PIPE`), B6.next.iq4 and B6.both.iq4 were slower in the bench, so their served runs were skipped; B6.early.iq4 served level. Still to come: B14's build, benches and served run, `quant_cost.sh` (T5), a served B1 + B2-W run that the maintainer approved, and the final hash, about 20:40 Brisbane. Under the keep rule B2-W stays if it holds up stacked with B1.

**RUN.md 2g and 2h, final (llama's report ~20:20; every served run byte-identical, final hash matched) [m].**
- **Served:** B1 + B2-W 86.97 (+1.1 %, about 0.22 ms a step), the best so far, and about the sum of B1 (+0.7 %) and B2-W (+0.3 %). B1 + B14.r2 86.74; B14.r2 alone 86.34.
- **B14.r2 decision (the maintainer, 14 Dec ~07:02 Brisbane):** drop it if the aed6407 all-off run comes in near 86.3, since the switch would then add nothing; keep it only if that run comes in near 86.0.
- **B14.r2 is not proven yet.** Its kernel bench saved only 0.57 of 16.2 µs, and its build (aed6407) has never been served with every switch off, so part of its +0.4 % may come from the build rather than the switch. B14.r3 was slower in the bench and was not served.
- **B16 is dropped.** `quant_cost.sh` (T5) found 0.3 µs saved over the three gate_up types, against a 0.6-1.9 µs run spread.
- **Two more served runs were offered and not taken for now (the maintainer, ~20:24):** aed6407 with every switch off, then B1 + B2-W + B14.r2, about 16 min. So B14.r2's served gain stays unsettled, and it stays out of the release config until that all-off run is done.

**For the release config now [m for the gain, the rest a suggestion].** B1 and B2-W on build 6d6a9b2: `Q4G_I8_TRI=1` and `Q4G_I8_WIDE=1` beside `Q4G_I8=1`, with forced chaining as today. That is +1.1 %, proven and byte-identical. B14.r2 (`Q4G_GV_ROWS=2`, build aed6407) stays out for now; it goes in only if an all-off run on aed6407 shows its gain is the switch's. That run can ride along with B19's served run later, since B19 needs a new build anyway. The serve-config change itself is the maintainer's (llama makes no serve-config edits), and it belongs in the merge-back plan (0h) with the switch defaults.

**What comes after.**
1. **B19 (item 12)**, the one plugin-side lever with a real size left: hold each lane's int8 activations, sums and scales in registers. The thread trace backs it: of the 8 largest LDS waits, 3 wait on a single float right before a multiply-add, which matches the scale read `sx[…] * part` in the row loop, and 5 cover an activation load and a codebook lookup together, so B19 removes part of each [g, from llama's reading without source lines]. Cloud writes the switch and a bench form; then one build on llama, the kernel bench, and one served run with B1 + B2-W. Expected 0.2-0.6 ms [g].
2. **B18 (item 11)**, smaller blocks for the N=640 dense rows: tiny (0-0.05 ms), but the dense family's plugin share is now known to include q4_K's 47 calls, so it is still on the list.
3. **After that the plugin-only list is nearly done.** What is left of the step is mostly Radiance's: hc (3.5 ms, paused), its q6_K dense rows, attention, the delta net and the router. Lifting the pause, or calling the plugin work finished and starting the merge-back (0h), is the maintainer's call at that point.

**Llama's notes on the singles [m].**
- The all-off build was already 0.1 % under the reference, so B10 and B2-1 count as level, not slower.
- The losses don't add up. On code the singles sum to 1.43 ms slower, but the all-on run was 0.96 ms slower, and that run had both B6 forms and both B7 forms on. So the switches overlap: some of them slow the same thing.
- Llama's suggestion: keep B1; leave B6.next, B7.ahead and B3 off; leave the rest off unless the kernel bench shows a gain. The B7 lock form was later measured at +0.3 % and dropped (the maintainer, 14 Dec: it pins about 24 GiB and needs a permanent memory-lock change).
- B7.ahead's cost lands mostly on the short-reply sets, which suggests the look-ahead work sits on the step's path rather than beside it [g].

**Why the losers lose [g].**
- **Folds save less than they cost.** With chaining forced on, a launch costs about 0.7-0.9 µs, so folding away one launch in each of the 48 layers saves only about 0.04 ms. B3 and B5 each add 20-25 registers to a kernel that runs far longer than the launch it removes, so fewer waves fit and the big kernel slows by more than the fold saves.
- **Prefetch competes for registers and bandwidth.** B6.next holds the next weight group in registers: q4_K's chained kernel goes from 64 to as many as 99, which can cut the waves a SIMD holds. A decode step is bandwidth-bound already, so extra loads in flight add nothing once the memory bus is full. This is the main cause of the all-on slowdown.
- **Non-temporal loads lose cache reuse.** At depth 1 two token rows read the same weights. Marking them non-temporal throws the second read out of L2 and the Infinity Cache. The Qwen4 work found the same and turned non-temporal loads off for the MoE and logits; it helped only on the GDN state, which is Radiance's kernel and out under the no-Radiance-patch rule.
- **B10's layout gain is smaller than its occupancy cost:** 16 to 12 waves a SIMD. It was only ever meant for the case where iq2_s gate_up stayed under 450 GB/s.
- **B2-1 is not proven either way.** Its change sits inside its own spread. Chaining may already hide the prologue it moves, since the next kernel's setup overlaps the previous kernel's tail. Its kernel bench decides.

**What worked, and why [g].** B1 fills lanes that sat idle: at K=640 a row is 20 units, so 12 of 32 lanes did nothing. Three rows a wave keeps more loads in flight without another launch, and without holding extra data across steps of the loop. The lesson is to fit the kernel to the shape rather than add prefetch or folds.

**How the Qwen4 lessons carry over.** The Qwen4 notes (12 Dec) hold no per-shape kernel table for Qwen4-35B-A3B, so there are no shape numbers to copy. What carries over is the method. Forks that tuned Qwen4 picked each kernel's form per shape by measuring it: a measured hc dispatch, a 64-row down tile for int8 prefill (+2.5-5 % prefill), and non-temporal loads on or off op by op. For the Coder, that means choosing each switch per weight type and shape from the kernel bench, rather than one switch for every layer. The plugin already has per-type masks for two groups (`Q4G_GV_TYPES` for B6, `Q4G_FOLD_TYPES` for the folds).

**Ranked next set.** Expected gains are guesses [g] unless marked.

1. **Keep B1 on.** It is the only single that won (+0.7 % [m]). Neither B13.b4 nor B7.ahead won, so there is nothing to stack with it yet; a B1-only served run on the stack build confirms it there (11 min).
2. **B6 narrowed by type, on the existing build:** `B6.next` and `B6.early` with `-e Q4G_GV_TYPES=iq4_xs,iq4_nl`, which leaves out q4_K, the type whose registers rise. For those two types the registers fall (iq4_xs 88 to 71). 2-4 runs of 11 min, no rebuild. Expected 0 to 0.1 ms.
3. **Kernel bench of the unclear ones:** B2-1, B10 and both B6 forms, by type and M, with the new kernel-bench mode (about 30 min). Expected 0 to 0.1 ms, from any type-and-shape pair that is faster on its own.
4. **B14, B1's idea for the dense rows at K=640.** The dense iq4_nl 2560 x 640 rows (probably the shared expert's down) run one row a wave. If their lanes map one unit each, as the expert kernel's do, a row is the same 20 units, so 12 lanes sit idle; the cloud checks that first. A three-rows-a-wave form, as B1 did for the experts, is one cloud patch, a 28-minute build, the kernel bench and one served run. Expected 0.03-0.08 ms, smaller than B1 because each launch holds one matrix, not ten experts.
5. **B15, the gate_up kernels' lane use (counted 13 Dec, section 0n).** At K=2560 a row is 80 units over three passes of 32 lanes, so 16 of 96 lane slots sit idle. Those 16 slots can't take another row's units without changing which lane sums which unit, which would change the f32 sums, so there is no byte-identical way to fill them as such. The byte-identical route is more rows in flight, as B1 did: the existing `Q4G_I8_PIPE` and `Q4G_I8_WIDE` forms, which cost registers (about 123-154 VGPRs on clang 20). Kernel-bench them (item 3's sitting); serve only a form that wins. Expected 0 to 0.2 ms [g].
6. **Per-type masks for the other kernel switches** (`Q4G_I8_EARLY`, `Q4G_I8_TRI`, `Q4G_NT_*`), so a switch can be on only where its bench row wins. A small plugin patch, needed only if item 3 finds such rows. Expected 0 to 0.1 ms.
7. **CU mode (`-mcumode`) for single kernels.** It changes how a workgroup's waves share LDS and cache, and the int8 expert kernel stages its table and activations in LDS, so it is the first to try. It needs the kernel compiled as its own object or build variant (a 28-minute build), then the kernel bench. It should keep output byte-identical, since only scheduling changes. Expected -0.1 to +0.2 ms, either way.
8. **`sched_group_barrier` in the matrix-core prompt and verify rows.** It matters where loads wait before each WMMA, which is prefill. Decode at depth 1 verifies on the int8 gemv rows, not WMMA, so decode gains little. It should keep output byte-identical (it reorders instructions, not sums). One cloud patch, then the kernel bench and a prefill time check. Decode about 0; prefill unknown [e]. It belongs with the prefill work, after decode.
9. **B16, quantise the token rows once a layer (section 0n, row 2). Dropped 13 Dec ~20:20: T5 found 0.3 µs saved, under the run spread.** The int8 expert kernels now quantise the same one or two token rows again in every workgroup. One plugin kernel a layer would quantise them once, with the same formula and order, and the expert kernels would read its int8 rows and scales. Sized first by T4 (a cloud count, no host) and T5 (a bench that skips the quantise, timing only), then built as T6 (bench checked bit for bit, then one served run). Expected 0 to 0.3 ms [g]. The maintainer asked on 13 Dec that it be in the future tests.
10. **B17, fewer unpack instructions in the int8 expert kernels (the maintainer's packed-maths question, 13 Dec; section 0n).** Only if T2 shows these kernels busy issuing instructions rather than waiting on memory. The packing itself is already done (see 0n), so what is left is trimming the work between the load and the int8 dot: the sign step and the two table reads for every 8 iq2_s, iq3_s and iq3_xxs values, and the two permutes and a select for every 4 iq4_nl values. Sized by T2's instruction counters and a cloud count of instructions for each 32 values, then the kernel bench. Integer sums are exact in any order, so a trimmed form stays byte-identical as long as the same int8 values meet the same activations. Expected 0 to 0.2 ms [g]. The dense rows (q4_K, iq4_xs, dense iq4_nl) are out: the reference computes them in f32 in a set order, so integer or packed maths there would change the output.
11. **B18, smaller blocks for the small dense rows (section 0n).** The dense rows with N=640 (q4_K and iq4_xs at K=2560) launch one 8-wave block for every 8 rows, so 80 blocks on 64 compute units: 16 units carry two blocks and 48 carry one. Four-wave blocks would make 160 smaller blocks and even out the load. Each row keeps its one wave and its lanes, so the output stays byte-identical. One small launch change, a kernel bench, then a served run. Check first in T1's trace, which lists each launch's grid and time. Expected 0 to 0.05 ms [g].
12. **B19, activations held in registers in the int8 gate_up kernels (from the 2h thread trace, 13 Dec ~19:09).** The trace shows the iq2_s gate_up kernel waits on LDS for about half its instruction time and on global memory for only 16-17 %. In the row loop each lane re-reads the same int8 activations (8 words a token row a unit), their sum and their scale from LDS for every weight row, though for a work item they never change. Loading them once an item into registers cuts about 20 of the 28 LDS reads a unit a row at two token rows; only the codebook reads stay. The same integers meet the same weights in the same order, so it stays byte-identical. The cost is registers: up to 3 units x 2 rows x 8 words, about 50 more than today's 95-107, which can halve the waves a SIMD. So bench a form that holds only the first unit (lanes 0-31, the F=0 slot) as well as the full one. The same applies to iq3_s and iq3_xxs. One plugin build, then the kernel bench. Expected 0.2 to 0.6 ms [g]. The per-instruction stall lines of the thread trace say whether the activation reads or the codebook reads carry the waits; if it is the codebook, the lever is bank conflicts in the grid lookup instead.
    - **Design, written 13 Dec ~20:31 (plan only; no code on any branch, the maintainer ~20:31: tidy loose ends and push first) [m from the source].** The gate_up dots (`I8U<IQ2_S|IQ2_S2|IQ3_S|IQ3_XXS>::dot`) never read the sums, so the compiler already drops the `sq[]` reads; only q2_0 uses them. So the single-float waits are the scale reads `sx[m * ng + V]`. One switch, `Q4G_I8_HOLD` read at load like the others, three forms as OPT bits 6-7 of `gg_i8_kernel`, used only in the row loop of the gate_up types (not the Tri path, not with EARLY or PIPE): 1 = the six scales held (about 6 VGPRs), 2 = also the F=0 unit's activations (2 rows x 8 words, about 16 more), 3 = all three units (about 48 more). Each is loaded once after the staging barrier, before the `rg` loop, from the same LDS addresses, and fed to the same dot in the same order, so it is byte-identical. Emitted with WIDE on and off: 6 more instantiations a type and chain mode.
    - **Checks when it is built:** VGPRs and scratch per instantiation (`tests/spill_count.py` on the `--save-temps` assembly, plus `.private_segment_fixed_size`; any scratch drops that form, since a pointer into a register array may not be promoted). Then a small bench script like `quant_cost.sh`: WIDE alone against WIDE plus HOLD=1, 2 and 3, on iq2_s, iq3_s and iq3_xxs at M = 1 (10 experts) and M = 2 (10 and 20), 3 interleaved rounds, checksums equal. Serve only the best form that beats the spread, with B1 + B2-W, and the aed6407 all-off run for B14.r2 can ride along.

**Next set coded (13 Dec ~17:55; g9-stack aed6407; llama's commands in coder-builds/g9-host/RUN.md section 2g).** the maintainer said yes on 13 Dec (~17:20) to items 1-5 and to T5.
- Item 1: B1 alone is the stack, since nothing else won. Its single run (86.61) already covers it; the next stack adds whatever wins below.
- Item 2: `B6.early.iq4`, `B6.next.iq4`, `B6.both.iq4` in switches.conf. `Q4G_GV_TYPES` is read at run time, so they run on 6d6a9b2 with no rebuild.
- Item 4: B14 written as `Q4G_GV_ROWS=2` or `3` (8dadd62), off by default: dense iq4_nl rows at K <= 1024 take two or three rows a wave at M=1 and 2. The count held: a 640-wide row is 20 units, so lanes 20-31 sat idle. The per-row sums don't depend on rows a wave, so it stays byte-identical. Compiled for gfx1201: all 792 existing kernels unchanged; the two new kernels use 219 VGPRs, no spills (two rows 157, one row 95), so the kernel bench decides whether the extra loads beat the lost waves. One rebuild (aed6407).
- Item 5: B15 needs no new code. Filling the 16 idle lane slots would change the sum order, so the byte-identical route is the two existing forms that keep more rows in flight, `Q4G_I8_PIPE` and `Q4G_I8_WIDE`, already in the 6d6a9b2 build. They are switch lines B2-2 and B2-W again, in the item 3 kernel bench (RUN.md 2g); serve one only if its rows win.
- Interim results (llama, 13 Dec ~19:09, build 6d6a9b2, all byte-identical) [m]: served B2-W 86.32 (+0.3 % against 86.03), B6.early.iq4 85.97 (level), B1 86.61. B2-2, B6.next.iq4 and B6.both.iq4 were slower in the kernel bench, so their served runs were skipped. T1-style trace: the iq2_s int8 kernel waits on LDS 50-53 % of the time and on global loads 16-17 %; all 40 iq2_s tensors are experts. Still to come (~20:40): B14, quant_cost.sh and a B1 + B2-W served run.
- Item 11 (B18): not coded this round. Four-wave blocks change the block size the shared gemv body is written for (its staging loops and row groups assume 256 threads), so it needs its own build; the plan checks T1's trace first.
- Item 9 (T5): `Q4G_I8_SKIPQ`, a bench-only staging copy (42bb719), and `tools/g9/quant_cost.sh`, which times gate_up as is against the copy. No plugin build; two bench builds of about 28 min that need no GPU, then about 10 min on the card.

**Drop:** B8 (both forms), B10, B3, B5, B13.b4, B7.ahead, and B6.next on q4_K; since 13 Dec ~20:20 also B16 (T5 under spread), B17 (the unpack instructions are not where the time goes), B2-2 (PIPE), B14.r3, and B6.next and B6.both on the iq4 types (all slower in the bench). B2-1 and B10 stay off unless their kernel bench wins. The B7 lock form is dropped (the maintainer, 14 Dec: +0.3 % measured, but it pins about 24 GiB and needs a permanent memory-lock change). Rework B3 only if a form can stage the activation through LDS without holding gate and up in registers; with chaining on, the most it could save is about 0.04 ms, so it is not worth it now.

## 0q. Future optimisation goals (planner, 14 Dec ~14:55 Brisbane)

The maintainer asked for a list of possible future goals, beyond 0p's near-term tricks, before the drafter work starts.
Plan only. **The maintainer's framing (14 Dec ~16:24):** this is an experimental project, not a production goal, and the limits are deliberate: no Radiance changes, no re-quantising, quality must not slip (the GGUF is already a low quant), and the BAR is fixed by the motherboard. So the goals that need a limit changed are out, not open choices. Gains are [g] against today's best pair (B19.h3 + HC1: 92.85 tok/s, 18.7 ms code a step), where 1 % is
about 0.19 ms. For scale, the depth-1 step reads about 5.9 GB, so its bandwidth floor is about 9.2 ms (section 1-2):
the step is at roughly half of what the card can stream. Effort: S = a switch or a check, M = one new kernel form,
L = new layout or many kernels. Goals are numbered Q.. so they do not clash with switch names. Limits column: **fits** = within today's rules (plugin only, byte-identical, base
weights unchanged, BAR 256 MiB, context 262,144); **out** = it would break one of those limits.

**A. Decode, the remaining kernels (all plugin copies, as for hc and 0p's q6_K)**

| # | Goal | Gain [g] | Effort | Needs or depends on | Limits |
|---|---|---|---|---|---|
| QA1 | The plugin owns every dense row: q6_K, q5_K and the logits head (0p item 1) | 0.4-1.1 ms | M | q6_bench against libr4d; the tensor list | fits |
| QA2 | GDN recurrent update and regroup as plugin copies, then tuned (34.8 x 25 us and 46.4 x 8 us a step in R2) | 0.2-0.5 ms | M-L | Radiance 2.9.0's GDN source from llama, as for hc; same sum order | fits |
| QA3 | Router, top-k and gather in one plugin launch (about 1.1 ms profiled, 0.55 ms real) | 0.1-0.4 ms | M | Trace first: Radiance may already run its fused router form | fits |
| QA4 | Small elementwise ops folded into the kernel before or after them (silu_mul, act_mul, sigmoid, mul: 0.95 ms profiled) | 0.2-0.5 ms | M | Same float operations in the same order; B5's regroup fold lost, so bench each fold alone | fits |
| QA5 | Paged attention for long context as a plugin copy (the long set runs 1.2 ms slower a step than code) | 0.2-0.8 ms at long context | M | Only an exact-order form; split-K changes the sum order and is out | fits (exact order only) |
| QA6 | Weights reordered at load, aligned per-field arrays (item 8) | 0.3-1.0 ms | L | Layout hook plus every loader; start with iq2_s and the downs | fits |
| QA7 | Non-temporal loads chosen per op (item 9) | 0.1-0.3 ms | S | Kernel bench per op; GDN helped elsewhere, MoE and logits lost | fits |
| QA8 | Switches chosen per type and shape, not one per family (the Qwen4 lesson, 0m) | 0.5-2 % | S-M | Kernel bench sweeps; per-type masks like `Q4G_GV_TYPES` | fits |
| QA9 | n-gram lookup: a small VRAM cache of recently used rows, in place of the dropped lock form | 0-1.5 ms on slow steps | M | VRAM to spare beside the 262K KV; R3's log of which rows repeat | fits |
| QA10 | Host pool placement: nothing warm in the 4 GiB pinned pool (item 6) | 0-0.5 ms | S | Serve-log placement lines and PCIe receive bytes; acting is a serve-config change (the maintainer) | fits |

**B. Drafter and acceptance (next, per the maintainer)**

| # | Goal | Gain [g] | Effort | Needs or depends on | Limits |
|---|---|---|---|---|---|
| QB1 | Higher acceptance (today 65-82 %): draft-head variants h2c, h2s, hx | Each +5 points is about +3-4 % tok/s | M | Drafter thread's round; acceptance by set | fits (drafter may change) |
| QB2 | Draft rescoring kernel (`Q4G_DRAFT_RERANK`) and the history lookup | 0-3 % | M | Same round | fits |
| QB3 | Smaller MTP block, B11 | 0.1-0.3 ms | S | 26 GiB free on llama for the convert | fits |
| QB4 | Adaptive depth: a second draft only when the first is confident (item 10) | 0-5 % | M-L | Radiance 2.9.0 picks a fixed depth; only if the plugin or serve options can steer it | fits only without a Radiance change |
| QB5 | A drafter trained or tuned on code and tool prompts | 2-8 % | L | Training data and compute; byte-identity still holds since the verify decides | fits |

**C. Prefill and time to first token**

| # | Goal | Gain [g] | Effort | Needs or depends on | Limits |
|---|---|---|---|---|---|
| QC1 | Measure prefill with B19.h3 + HC1 on (not done yet) | Check only | S | Llama, 10 min | fits |
| QC2 | Matrix-core tiles sized for about 80 rows an expert (P1; tiles now run 46-60 of 176 TFLOP/s) | +10-30 % prefill | L | Per-op prefill profile of one 8K prompt | fits |
| QC3 | The fixed ~127 ms a request with MTP on at 2K (P6) | TTFT -50-120 ms | M | Profile a 2K prompt at depth 0 and 1 | fits |
| QC4 | n-gram embedding during prefill (P2, twin gap +192 ms) | Up to 0.19 s a long prompt | M | Whether prefill waits on host reads | fits |
| QC5 | Prompt batches of 3072 (4096 ran out of memory) | -5 to +5 % prefill | S | A serve setting, the maintainer's call; no quality or weight change | fits |
| QC6 | int8 matrix cores for prefill (P4, 353-383 TOPS against 176 bf16) | +20-50 % prefill | L | Changes the numbers, so quality could slip | out |

**D. Out under the maintainer's limits (kept only as a record of what was ruled out)**

| # | Goal | Gain [g] | Effort | Limit it breaks |
|---|---|---|---|---|
| QD1 | Re-quantise the dense rows (q6_K to a type the plugin decodes faster) | 3-8 % decode | M | Base weights unchanged |
| QD2 | Kernel arguments in VRAM to cut the last launch gaps (about 0.7 ms) | 2-4 % | M | BAR fixed at 256 MiB |
| QD3 | A shorter context (for example 128K) to free about 1.5 GB of VRAM for the n-gram cache or host-pool contents | 0-1.5 ms on slow steps | S | Context 262,144 |
| QD4 | Split-K attention and other reorderings of sums | 0.2-1 ms at long context | M | Byte-identical output |
| QD5 | Patching Radiance directly instead of plugin copies | Same gains, less copying | M | Plugin only |

**E. Only if Radiance adds them on its own (nothing here depends on them)**

- Plugin-overridable rows for attention, the GDN update and the router, so QA2, QA3 and QA5 need no copies.
- The chain-record flush fix (C1 in section 3), the hc forms (HC1) and B19's register hold, offered back.
- A hook for adaptive MTP depth (QB4).
- `sched_group_barrier` placement in their WMMA kernels, where their README already points.

**Suggested order after the drafter.** QC1 and 0p's fresh trace first (both checks). Then QA1, QA8 and QA4 (largest
fitting decode gains for the effort), then QA2, QA3 and QA9. QC2 is the big prefill item. The QD goals and QC6 stay out.

## 0p. More tricks after B19 (planner, 14 Dec ~12:45 Brisbane)

Plan and design only; nothing here is built yet. Estimates are [g] unless marked, against the B19.h3 + HC1 step of
18.7 ms (code, updated 14 Dec ~14:45), where 1 % is about 0.19 ms.

**What llama's section 0 run settled (build 3278047, 3 rounds each, control B1 + B2-W at 87.03 tok/s geomean,
20.0 / 20.0 / 20.1 / 21.1 ms a step) [m].** Every served output was byte-identical.

| Item | Result | Decision |
|---|---|---|
| B19.h3 (`Q4G_I8_HOLD=3`) | 91.40 tok/s, +5.0 %; 19.0 / 19.0 / 19.2 / 20.2 ms | Keep |
| B19.h2 | 90.34, +3.8 % | Below h3 |
| CU mode (C1) | +2.6 % alone, nothing on top of B19 | Drop (B19 took the same LDS waits) |
| SGB.1 | -0.2 % served, prefill -0.2 to -0.8 % | Drop |
| B18, SGB.2, B19.h1 | Slower or flat in the kernel benches | Not served, drop |
| B14.r2 | +0.06 % | Off |
| B7 lock | +0.3 % | Dropped (the maintainer, 14 Dec): pins about 24 GiB, needs a permanent memory-lock change |
| 4096 prompt batches | Out of memory at boot | 3072 untried (serve setting, the maintainer's call) |

**hc settled (llama, sections 0 and 0b on g9-stack 6dd89f4, 14 Dec ~14:45) [m].** New control (release switches)
86.91 tok/s geomean, 20.0 ms code. Every served output byte-identical; `hc_bench` found libr4d, every byte matched,
no spills.

| Item | Result | Decision |
|---|---|---|
| HC0 (`Q4G_HC=1`, verbatim copy) | Flat | Proves the row; no gain |
| HC1 (`Q4G_HC=2`, preloaded prologue) | 88.21 tok/s, +1.5 %; 19.7 ms code | Keep |
| B19.h3 + HC1 | 92.85 tok/s, +6.8 %; 18.7 ms code | Best pair; the new base for 0p |
| HC2 (`Q4G_HC=3`, one grid) and its f8 form | +0.4 % | Not worth it: faster at 1-4 rows, slower at 7 (f8 slower at 8) |

Both B19.h3 and HC1 are still off by default; turning them on is the maintainer's call. Prefill has not been measured with
either yet, so that is the one check left before they go into the serve config.

**Re-reading the own-time split with B19 in.** B19 removed the activation and scale reads that made up most of the
iq2_s gate_up kernel's LDS waits, and it covers only the gate_up row loop. Three places still read from LDS in the
same way: the plugin's dense gemv (it stages activations in LDS `xs` and every row group reads them again through
`gg_row`), the down types' three-row path (`rg += 3`, which re-reads activations and scales per triple), and the
codebook lookups (`grid[2 gi]`, `grid[2 gi + 1]`). The largest block of time the plugin does not own yet is
Radiance's q6_K dense rows: 45.7 us x 38.7 (2560x6144) and 60.2 us x 21.3 (10240x2560) a step in the R2 profile,
about 3.1 ms profiled or 2.7 ms without the profiler's cost, running at about 325-400 GB/s on a card that moves
about 640 [e]. The logits head is q6_K too (1,178 us, against a 0.81 ms floor), and q5_K adds 66.5 us x 9.7.

**Ranked list.**

| # | Trick | Gain [g] | What it needs |
|---|---|---|---|
| 0 | Fresh trace on the new base, B19.h3 + HC1 on (T1 again; llama's suggestion) | None itself | About 20 min of llama time. Re-splits own time so 1-5 go in the right order |
| 1 | q6_K (and q5_K) rows in the plugin, `Q4G_Q6=1` then `=2` | 0.4-1.1 ms (2-6 %) | See Q6 below |
| 2 | B19 hold for the plugin's dense gemv, `Q4G_GV_HOLD=1` | 0.1-0.3 ms | Spill check, quant_cost bench, served run; stacks with 1 |
| 3 | B19 hold for the downs' three-row path, `Q4G_I8_HOLD` bit 8 | 0.1-0.3 ms | Same checks as B19; q2_0 and iq4_nl downs |
| 4 | Codebook reads: one 64-bit read, or a replicated table | 0.05-0.2 ms | First a look at the ISA: if the compiler already merges the two reads, only the table form is left |
| 5 | Router and gather: which form runs | 0-0.3 ms [?] | The trace (0) shows whether Radiance's fused router form already runs; only if not, a plugin row as for hc |
| 6 | ~~B7 lock form~~ | +0.3 % [m] | Dropped (the maintainer, 14 Dec): pins about 24 GiB and needs a permanent memory-lock change |

Items 1 to 4 together come to about 0.65-1.9 ms, or 3-10 % on top of 92.85 tok/s (B19.h3 + HC1). All four keep the
math in the same order, so they are byte-identical by design; each still gets the usual kernel bench and served check.

**Q6, the design.** Same route as hc (0o): a copy behind a plugin row, no Radiance patch.
- Q6.0 (`Q4G_Q6=1`): copy `Gg<GG_Q6_K>` and `Gg<GG_Q5_K>` with their gemv and tiled paths, unchanged, from the plugin's
  reference copy of Radiance's file (`r4d_ds41_ggml.hip`, lines 744 and 786; listed in THIRD_PARTY.md) into the
  compiled plugin, and register rows for q6_K and q5_K ahead of libr4d's. No gain expected; it proves the row is
  picked and the output matches.
- Q6.1 (`Q4G_Q6=2`): the plugin's own tricks on those rows: early loads (B2/B6 style), the activation hold (item 2)
  and rows a wave. The reduction order stays the same.
- Q6.2 (`Q4G_Q6=3`): the same for the logits head, if the trace shows it on the same kernel.
- Checks: one look at the tensor list on llama to confirm which tensors are q6_K and q5_K; a `q6_bench` against
  libr4d, built like `hc_bench`, at M 1-8 with matching checksums; then 3 served rounds against B19.h3.
- This changes 0f's "out" line for the q6_K and q5_K rows: under the hc decision (the maintainer, 14 Dec, "still needs to
  be done as a plugin") a plugin copy is in scope. Merge-back notes as for hc (0h).

**Already in hand, not repeated here.** hc is settled (above): HC1 is the form to keep. The drafter items (h2c, h2s, hx, the rescoring kernel, the history lookup, B11)
wait for today's last round.

**Dropped.** CU mode, SGB in both forms, B18, HC2, and the B7 lock form (the maintainer, 14 Dec).

## 0o. Last build round, hc included (the maintainer, 14 Dec ~06:45 Brisbane)

**The maintainer's decisions (14 Dec, via the coordinator).** "Do all including hc. PCI ASPM is unchangeable", then "Still needs to be done as a plugin".
- **The hc pause is lifted.** The hc fast forms are built as plugin kernels with a plugin row, in `plugins/q4g_kernels`. No patch to Radiance's source or binaries. Reading Radiance's hc code to match its math, and copying the parts the plugin needs under `LICENSE.radiance`, is allowed (0c item 3 still holds: only the hc file).
- **PCIe ASPM is out.** the maintainer can't change it on this host.
- **The rules stay:** byte-identical to the depth-1 reference, the BAR fixed, base weights unchanged, 256K context, forced chaining, merge-back by 0h. Every new form sits behind a switch that is off by default.

**Who does what now.**
- Llama, running now: the B14.r2 all-off run on aed6407, the 4096 prompt-batch test (P5) and the B7 lock form.
- The build thread "Build the last Coder speedups" codes on g9-stack from this section and item 12.

**Order of the build round** (each item its own commit and its own switch; one plugin build at the end of each pair, so llama benches two items a sitting):

| Order | Item | Switch | Expected | Ready to code? |
|---|---|---|---|---|
| 1 | B19, scales and activations held in registers (0m item 12, design there) | `Q4G_I8_HOLD=1, 2 or 3` | 0.2-0.6 ms [g] | Yes |
| 2 | HC0, the plugin's hc rows with a verbatim copy of today's bf16 path (below) | `Q4G_HC=1` | 0 (proves the row and the copy) | Needs the 2.9.0 text (step hc-0) |
| 3 | HC1, kernel A with the preloaded prologue, bf16 (below) | `Q4G_HC=2` | 0.3-0.5 ms [e] | After HC0 |
| 4 | HC2, kernels A and B in one grid at 1-7 rows, bf16 (below) | `Q4G_HC=3` | 0.2-0.4 ms [e], least certain | After HC1 |
| 5 | B18, four-wave blocks for the N=640 dense rows (0m item 11) | `Q4G_GV_W4=1` | 0-0.05 ms [g] | Yes |
| 6 | CU mode for the int8 expert kernel (0m item 7): `gg_i8_kernel` built a second time in its own object with `-mcumode`, picked at load | `Q4G_I8_CU=1` | -0.1 to +0.2 ms | Yes; costs a second object |
| 7 | `sched_group_barrier` in the WMMA prefill and verify rows (0m item 8) | `Q4G_WMMA_SGB=1` | decode ~0; prefill unknown [e] | Yes; judged on prefill time |
| Llama, any time | B11, smaller MTP drafter (below) | `DRAFTER_MODEL=` the converted copy | about 0.02 ms plus any placement gain [g] | Yes; converter on g9-stack, no build |

Switch names other than B19's and hc's are suggestions; the build thread may pick others and note them in the group README. B19 goes first because it is ready and is the largest plugin-only lever left. The hc items follow because hc is the largest share of the step that is left (own time 3.47 ms, 17 %, section 0n) and the only one that can still give about 1 ms. B18, CU mode and the schedule barrier are small or prefill-side, so they close the round.

**B11, the smaller MTP drafter, back in (the maintainer, 14 Dec ~06:59: "Add this back into the plan").** Llama's item, no build-thread code: the converter is already on g9-stack under `tools/g7/` (commit 93cbfb2; 45 cloud checks pass), and it has never run because the maintainer kept the current drafter on 13 Dec.
- **What it changes.** Only the MTP head's 512 routed experts inside a copy of the served `.rad` (`build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad`, same file name), re-encoded from the bf16 checkpoint as 3-bit trellis (variant e3: about 0.95 GB against 1.3 GB, 0.35 GB of VRAM freed). The trunk, its experts and every other byte stay as they are, and the original file is mounted read-only with its sha256 checked before and after. Drafter changes are allowed (0c item 5); the base weights are untouched.
- **Llama's steps** (CPU only until the served run; from the repo root on g9-stack; GGUF and MMPROJ set as in `tools/g7/README.md`):
  1. `bash tools/g7/g7_convert.sh check`: tools, disk (reflink or a full 56 GB copy), sha256. Changes nothing.
  2. `bash tools/g7/g7_convert.sh list`: the head's real sizes and rules.
  3. `bash tools/g7/g7_convert.sh fetch`: about 5 GB of bf16 experts from huggingface.co (`HF_TOKEN` if gated). It stops with the tensor list if the names differ.
  4. `bash tools/g7/g7_convert.sh skel`, then `bash tools/g7/g7_convert.sh convert e3`. The plan-only pass runs first, so a refused rule stops it before anything is written; if e3 is refused, `convert e3d4`.
  5. **Verify planes:** `convert` runs `verify_planes.py` (every other weight listed as in the original, kept planes sampled byte for byte); `FULL=1` compares all of them, about two reads of the file. The sha256 of the original must match before and after.
  6. **Served run against the current drafter**, on the same build and the same release switches (B1 + B2-W): warm the copy (`cat ... > /dev/null`), then `DRAFTER_MODEL=build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad BRANCH=g9-stack bash tools/g9/g9_sitting.sh run`, beside a run with the current drafter, three rounds each.
- **Keep rule.** The output must match the depth-1 reference byte for byte (the trunk verifies every drafted token, so it should). It is kept if its ms a step is below the current drafter's beyond the spread (the maintainer, 13 Dec: no minimum gain; the README's 0.5 % bar is gone). Read the drafted and accepted counts and the VRAM headroom line too: lower-bit head experts can lower acceptance, which would make it slower.
- **Expected [g]:** small, about 0.02 ms of head-expert reads a step, plus whatever the freed 0.35 GB does for placement (seen only on llama).
- **Undo:** delete `build/g7/`; nothing in `serve/`, `build/model/` or the repo's `tools/` changes.

### The hc fast forms as plugin kernels: design for the build thread

**Settled (14 Dec ~14:45, section 0p) [m].** HC1 (`Q4G_HC=2`) is kept: +1.5 % alone, +6.8 % with B19.h3. HC0 is flat
and HC2 adds only +0.4 %. The design below is the record of what was built.

**What runs today (T1's trace, build 6d6a9b2, depth 1) [m].** Two hc kernels a connection on bf16 mixes:
- kernel A, `hc_read_aw` (the write folded into the read, Radiance's bf16 `hc_write_read` row): 94 calls a step, own time in the `hc_read` family 1.97 ms, about 21 us a call;
- kernel B, `hc_up_mix`: 97 calls, own time 1.50 ms, about 15.5 us a call.
So 2.9.0 already folds the write into A for bf16 (README's source audit: "folds the write into kernel A at M <= 8, two dispatches"). What bf16 still lacks is what the E4M3 mixes get [m from R7, lines in 2.9.0's `libr4d/r4d_hc_bf16.hip`]: the preloaded prologue (`pre_per` 7299-7439, kernel bodies with `static_assert(F8, ...)` at 1702 and 1755) and A with B in one grid (`fuses` 7086). Both are gated on E4M3 only because the E4M3 dot reads N (the normalised hidden row) from LDS in natural order and the bf16 dot (`wave_dot_swz`) reads it transposed per 256-element chunk. The values and the order of the sums are the same, so bf16 forms that store N in the bf16 dot's order are byte-identical.

**Shape it serves [m from the 12 Dec hc plan, check against 2.9.0].** Mixing matrices bf16 (`input_mix_weight_{down,up}`), hc = 4 streams, n = 2560, low rank 320, M = 1-8 rows (depth 1 verifies 2 rows on about 97 trunk reads, plus about 3 one-row reads in the draft head). Everything else (prefill, more than 8 rows, E4M3 mixes) stays on Radiance's rows.

**Step hc-0: the 2.9.0 text the build thread needs (llama, no GPU, read only).** The cloud can't read Radiance's source (Codeberg is closed to it), so llama copies these from `~/source/radiance` (v2.9.0, acd90986) into the g9-stack worktree as `plugins/q4g_kernels/r4d_hc_src/` (a staging folder, not built, dropped before merge), and the coordinator passes them to the build thread by the route it already uses for llama's files:
1. `libr4d/r4d_hc_bf16.hip` whole (7,567 lines), so the build thread copies only what it needs and can see every helper.
2. `libr4d/r4d_rows.cpp` lines 4374-4396 (the bf16 `hc_read` and `hc_write_read` rows: their constraints, scratch hook and launch function names), and the E4M3 rows next to them.
3. The headers the copied parts include that are not already in the plugin (R7 listed `r4d_hc_fp8.h`, 3 lines, and possibly `r4d_q8.h`; `r4d_chain.h` is already there).
4. The exact template names of the two hc kernels as they ran (from llama's `own-time.txt` in build/g9/att-20261213-1844/), so HC0's copy is the same instantiation.
5. The row code that declares the write-read in `qwen4exp_gguf` is already in this repo (`declare_wread`, `kHcWreadRows`, `RADIANCE_HC_WRITE_READ`), so it is not needed.

**The plugin row (HC0, `Q4G_HC=1`).** New file `plugins/q4g_kernels/q4g_hc.hip` (with `LICENSE.radiance` and a THIRD_PARTY.md line), and rows in `q4g_plugin.cpp`:
- Two rows, op `hc_write_read` and op `hc_read`, each with Radiance's bf16 row constraints copied as they are, plus `RAD_CLE("M", 8)` and the bf16-mix condition (the same `RAD_CIN("dtype", "bf16")` style the plugin already uses, on whatever parameter names 2.9.0's rows use). Rows resolve per M band in `server.kernels` order and the engine log shows `q4g_kernels` ahead of `libr4d` (README), so the plugin takes M 1-8 and Radiance keeps the rest. Check on the first served run that the log shows the plugin's row names (as G3's folds did with their expect lines).
- The rows are added to the table only when `Q4G_HC` is 1 or more, so with it unset the table and the served path are exactly today's.
- The scratch hook is a copy of Radiance's for these rows (`r4d_rad_hc_read_scratch`'s logic), so the plugin owns its scratch; the plugin can't call libr4d's functions (it links with `--no-undefined` and no libr4d).
- The launch function is a copy of the bf16 decode branch of Radiance's launcher for these M (the `pre_per`/`fuses`/`pre_shape` region, bf16 side only, about 350 lines), and the two kernels it picks today, copied as they are. Expected copy: 1,500-2,500 lines [g], less if the bf16 path uses few helpers.
- Chained forms: the copy keeps Radiance's `r4dchain` template argument and the plugin's own `r4d_chain.h` (already carries the PR 1104 flush), since forced chaining is on.
- Gate: output byte-identical to H0 and ms a step within the spread of the release build. HC0 adds nothing by design; it proves the row takes the op, the copy is exact and the plugin's scratch works. If HC0 is slower beyond the spread, stop and find why before HC1.

**HC1, the preloaded prologue on bf16 (`Q4G_HC=2`).** In the plugin's copy of kernel A (the write-fused read), the bf16 instantiation gets the E4M3 form's prologue:
- Issue every thread's `h` loads (hc x its share of n) and its norm-weight loads at once, before the first wait, as the E4M3 branch does (12 Dec hc plan: 40 and 40 a thread at hc 4, n 2560; check in 2.9.0), instead of the current dependent chain of about 10 load waits before the first weight byte (Radiance's own note: 6.7 of 18.7 us of kernel A on 2.6).
- Keep the write part of the prologue (the previous layer's write folded in) exactly as the bf16 `hc_read_aw` does it: same adds, same order, same rounding to bf16.
- Compute the RMS norm exactly as today (same sum order, same reduction tree), then store N into `sN` in the order `wave_dot_swz` reads it (transposed within each 256-element chunk), not the E4M3 natural order. That store order is the only new code: a small index map, about 100-200 lines with its test [g].
- The dot itself, the B kernel and everything after are untouched.
- Registers: the E4M3 prologue holds 80 values a thread before the norm; bf16 values are 2 bytes, packed two to a register, so expect about 40 more VGPRs than today's bf16 A [g]. Check with `tests/spill_count.py`: no scratch allowed.
- Gate: a plugin test `tests/hc_bench.cpp` (like moe_bench: random h, bf16 mixes and norm weights at hc 4, n 2560, lr 320, M = 1, 2, 4, 8) that runs HC0's kernels and HC1's on the same inputs and compares every output byte (the new h rows and the mixed output), then times both. Then the served run: byte-identical to H0, ms a step against the release build.

**HC2, A and B in one grid on bf16 (`Q4G_HC=3`, 1-7 rows).** The plugin's copy of Radiance's `hc_read_fused_kernel` path, instantiated with HC1's bf16 A body and the bf16 B body (`hc_up_mix_body<RG, false, ...>`, rows a thread 1 for bf16 via `hc_up_rpt`, per the 12 Dec plan):
- B's blocks start in the same grid and wait on A's result through the per-stream counters, as the E4M3 form does, so W_up streams in while A runs and one dependent launch goes. The counters live in the plugin's own scratch (copy Radiance's sizing rule; this is where "where the per-stream counters exist" in r4d.h's note on `r4d_hc_read_pin_decode` applies).
- At 8 rows it uses HC1's two grids, as Radiance's rule does for E4M3 (one grid at 1-7 rows).
- The sums and their order are A's and B's own, so it stays byte-identical.
- Gate: as HC1 (hc_bench bytes equal against HC0 at M = 1, 2, 4, 7, 8; then served). Least certain of the three: an earlier fork measured its one-launch form level at 2 rows and slower at 4 (12 Dec hc plan), so keep it only if the served ms a step drops beyond the spread.

**What to measure on llama for the hc items.** One plugin build with HC0-HC2. Then, card free: `tests/hc_bench` (bytes equal, us a call for each form at M = 1, 2, 4, 7, 8), then served runs at `Q4G_HC=1`, `2`, `3` on top of the release switches (B1 + B2-W) and the best B19 form, each byte-identical to H0, three rounds. If T1's trace is repeated, `trace_excl.py`'s `hc_read` and `hc_up` own times show where each form's time went.

**Merge-back (0h).** `q4g_hc.hip`, its rows, `tests/hc_bench.cpp` and the THIRD_PARTY.md line merge with the switch off by default; the staging folder `r4d_hc_src/` is dropped before merge. Turning the switch on in the serve config is the maintainer's call, as for the other switches.

## 0n. GPU cache, kernels and the datapath: where data changes size, and tests to run (13 Dec, ~17:10)

The maintainer asked whether size conversions in the data path cost time here, as they did when he tuned llama.cpp. Short answer: the plugin's own path is already one width between kernels, so most of that llama.cpp cost is not here. One real conversion is left inside the int8 expert kernels, and it is worth sizing.

**The R9700's caches [m].** From AMD's ROCm GPU-specs page and Chips and Cheese's RDNA4 write-up from Hot Chips 2025:
- 64 compute units. Each has 128 KiB of LDS, a 32 KiB vector L0 cache and a 16 KiB scalar cache.
- No mid-level L1: RDNA4 dropped it, so an L0 miss goes straight to the 8 MiB L2.
- 64 MiB Infinity Cache behind the L2 (about 2.5 TB/s on paper, over 50 ns more than an L2 hit), then 640 GB/s GDDR6.

**How a decode step sits in them [e].**
- A step reads about 4.6 GB of weights, far more than the 8 MiB L2 or the 64 MiB Infinity Cache. Weights never stay cached from one step to the next, so decode is bound by memory bandwidth, as section 2 says.
- Inside one kernel, the two token rows at depth 1 read the same weights. That reuse happens in L0 and L2, which is why the non-temporal loads (B8) lost.
- Activations are small: a token row is 5 KB in bf16 at width 2560. They fit in L0 and LDS, so moving them costs launches and instructions, not bandwidth.
- The codebook tables (iq2_s, iq3_s, iq3_xxs grids) go into LDS once a workgroup, not once an item, so they are not a cost to chase.

**Every place the data changes type, width or layout.**

| # | Where | What changes | Cost a step | Can it go, byte-identical? |
|---|---|---|---|---|
| 1 | Inside every plugin kernel | bf16 in, widened to f32 (exact), f32 sums, one round to bf16 out | no extra traffic; a few instructions | No. The one rounding to bf16 between kernels is part of the reference's bits. Keeping f32 between kernels would change the output. |
| 2 | int8 expert kernels (gate_up and down); fix is B16 | Each workgroup re-quantises the bf16 activation rows to int8 in LDS (amax over 32 values, scale 127/amax, round, clamp), for every item it takes | unmeasured; 0.05-0.4 ms [g] | Likely yes [g]. At gate_up every expert at depth 1 reads the same one or two token rows, so the same rows are quantised again in every workgroup. A plugin kernel could quantise each layer's rows once, with the same formula in the same order, and the expert kernels read the int8 rows and scales. Cost: one launch a layer (about 0.7-0.9 µs chained). At down each expert has its own row, so only the repeats across workgroups that split one expert go away. |
| 3 | silu_mul, act_mul, sigmoid, mul | separate bf16-in, bf16-out launches | about 2 µs each in the profile | Folding them in lost on registers (B3, B5). Not now. |
| 4 | GDN regroup | layout change, 46 a step | 8.1 µs each in the profile, about 2 µs once the profiler's 6 µs is taken off, so about 0.1 ms | Radiance's kernel; B5 tried a fold and lost. |
| 5 | Router input, draft head, KV cache | fp8 router activations, int8 (w2a8) draft head, int8 KV | in Radiance's kernels | No: Radiance's, and no Radiance patch. |
| 6 | Logits | f32 out | small | No need. |
| 7 | n-gram embed lookup | rows read from the page cache over PCIe | 0.23-3.5 ms | B7 lock form (0l step C), not a type change; dropped 14 Dec. |
| 8 | hc write and read | 13.1 MB a call, 91 calls | 42 µs each | Paused (Radiance's). |

**Packing several low-bit values into one wider operation (the maintainer's question, 13 Dec) [m from the code, g for gains].** It is mostly done already.
- **In memory:** the weights sit packed at 2 to 4.5 bits a value and are read with 32-bit or 128-bit loads, so unpacking adds no extra loads or cache traffic. At depth 1 the two token rows share each weight load.
- **Routed experts (int8 kernels):** every multiply is already a packed 4-wide int8 dot (`v_dot4`, four products a lane an instruction). q2_0 is already the maintainer's idea exactly: its 2-bit codes are masked straight into bytes, four at a time, and the "minus 1" comes from the activation sum taken once. iq4_nl turns four 4-bit codes into four int8 values with two byte permutes and a select. iq2_s, iq3_s and iq3_xxs get eight int8 values from one codebook lookup in LDS, then apply signs four at a time.
- **int4 maths:** the card's int4 dot and int4 matrix forms need both sides in 4 bits. The activations are int8, so feeding them as int4 would change the output, which the byte-identical rule rules out.
- **Dense rows** (q4_K, iq4_xs, dense iq4_nl) are computed in f32 in the reference's order, so they can't move to integer or packed maths either.
- **What is left** is the instruction count between the load and the dot, which matters only if those kernels are bound by instructions rather than memory. T2 now also reads instruction counters to settle that; if it shows they are, B17 trims the unpack work.

**Do rows and columns line up with the hardware? (the maintainer's question, 13 Dec) [m from the code; shares of step time from the 0e profile, so they include its cost a launch].** No kernel does maths on padding or zeros: every decode shape is a whole number of 8-row groups and of 32-value units, there is no matrix-core (WMMA) tile at depth 1, and idle lanes skip their work rather than multiply zeros. What does happen is that some lanes or compute units sit idle, which leaves fewer loads in flight. That matters because these kernels reach only about 44 % of the card's bandwidth (iq2_s gate_up: 21 MB in 74 µs at two rows).

| Plugin kernel at depth 1 | Shape | Lane slots used | Time a step (profiled) | Byte-identical fix |
|---|---|---|---|---|
| Expert gate_up, int8 (iq2_s, iq3_s, iq3_xxs) | K=2560: 80 units on 3 x 32 lanes | 80 of 96 (83 %) | about 3.6 ms | Not by remapping. More rows in flight (PIPE, WIDE), item 5 (B15) |
| Expert downs, int8 (iq4_nl, q2_0) | K=640: 20 units on 32 lanes | 20 of 32 (62.5 %) | about 2.1 ms | B1, three rows a wave: +0.7 %, kept |
| Dense iq4_nl, 2560 x 640 | K=640 | 20 of 32 (62.5 %) | about 0.7 ms | B14, B1's form |
| Dense q4_K and iq4_xs, 640 x 2560 | K=2560, N=640 | 80 of 96 (83 %); 80 blocks on 64 compute units | in the shared expert's 0.8-1.2 ms | B18, smaller blocks |
| Dense rows at K=6144 or 10240 | | all lanes used | | none needed |

- **Grids:** the expert kernels cap at 256 blocks. At two token rows with 20 different experts there are 260 work items, so 4 blocks take a second item. The kernel bench shows no cost from it (74 µs at 20 experts against 2 x 39 µs at 10).
- **Token rows:** the dense kernel has room for 8 token rows and uses 2 at depth 1. The unused ones skip their maths; at most they hold a few registers, which the regs read-out shows.
- **Radiance's kernels** (q6_K and q5_K dense rows, logits, attention, the delta net, hc, router, gather) are not ours to change under the no-Radiance-patch rule. T1's trace shows their grids and times.
- **Why remapping isn't byte-identical:** each lane adds its units in a fixed order and the wave then adds its 32 lanes in a fixed tree. Moving a unit to another lane changes the order of f32 additions, so the result can differ in its last bit.
- **How to confirm:** lane use is fixed by the code and needs no test. The regs read-out (`g9_sitting.sh regs`) says whether an extra row fits in registers. T1's trace lists each launch's grid size and time, which checks the block counts. T2's wave and busy counters show how full each compute unit is. The kernel bench sizes each fix.

So the llama.cpp lesson mostly does not apply: there are no standalone f32-to-f16 convert kernels in this decode path, and activations stay bf16 from kernel to kernel. Row 2 is the one plugin-side conversion that repeats work.

**Tests on the existing build 6d6a9b2.** the maintainer said yes to T1-T3 on 13 Dec (~17:20); llama's exact commands are in coder-builds/g9-host/RUN.md section 2f. T4-T6 size and build B16. In order:

| # | Test | Question it settles | Host time | Code? |
|---|---|---|---|---|
| T1 | `rocprofv3 --kernel-trace` of a short served depth-1 run, all switches off | Exact time of each small kernel (rows 3, 4 and the router path), and the gaps between launches with chaining on. Read kernel durations, not wall time, since the profiler adds about 6 µs a launch (0e). | about 25 min | No. Check `rocprofv3` is in the image first. |
| T2 | `rocprofv3` counters on `moe_bench` and `gemv_bench` (no server): bytes fetched, bytes written, L2 hits and misses, Infinity Cache hits. Take the counter names from `rocprofv3 --list-avail` on the host, since RDNA4's names differ from older cards. | Whether bytes fetched match the weight bytes (pure bandwidth), whether the second token row hits L2, and how much the activation staging adds. | about 20 min | No. Needs the container to read performance counters; if it can't, that is a host setting and the maintainer's call. |
| T3 | `amd-smi` (or `rocm-smi`) metrics during one served run: memory clock, GPU clock, PCIe link speed and width | Whether the memory clock stays at its top rate through decode, and the PCIe generation the n-gram reads use. A low memory clock would cap everything else. | about 15 min | No. Reading only. |
| T4 | Static count, in the cloud: instructions and LDS traffic in the int8 kernels' quantise block against the per-row loop | A first size for row 2 without the host. | none | Cloud reading only. |
| T5 | `moe_bench` with a bench-only flag that skips the quantise and uses fixed int8 rows (wrong output, timing only) | The real cost of row 2 per layer. If it is under the bench's spread, drop the idea. | 10 min, after two bench builds on the host (about 28 min each, no GPU) | Written: `Q4G_I8_SKIPQ` and `tools/g9/quant_cost.sh` (g9-stack aed6407, RUN.md 2g). |
| T6 | Quantise-once prototype: one plugin kernel a layer plus the expert kernels reading its int8 rows and scales, checked bit for bit against the current kernel in the bench, then one served run | Whether row 2's saving is real end to end and byte-identical. | 10 min bench + 11 min served, after a 28-min build | Yes. Only if T5 shows a saving above spread. |

T1, T2 and T3 need no code and can share one sitting of about an hour. T4 is cloud work and can start now. T5 and T6 follow only if T4 or T2 points to a real cost. Expected gain from row 2: 0 to 0.3 ms a step [g], which is up to about 1.5 %.

### Results of T1-T3 (llama, 13 Dec ~17:44; files on llama in build/g9/cache-20261213-1744/)

All on 6d6a9b2, all switches off, depth 1, chained. The traced run lost about 1-2 % to the profiler; the untraced run in the SDK image (88.3 / 81.2 / 85.7 tok/s) is within 3 % of the H0 reference with matching text.

**Kernel bench first:** only B1 is faster (22.4 of 159.5 µs saved, checksums match). Every other switch is flat or slower, which matches the served singles in 0m.

**T1, where a step goes [m]:** a step spans 20.3 ms. Kernels run for 19.2 ms of it and the card sits idle for 1.0 ms. A step has 1,049 kernels, 334 of them under 15 µs.
- **Launch gaps are small.** With chaining on, the card is idle only 1.0 ms a step. Fusing small kernels can win back at most part of that, plus whatever their own run time is. Path 12 shrinks to that size.
- **The summed kernel times overstate.** They add up to 33.5 ms in a 20.3 ms step, because a chained kernel starts before the one ahead of it ends and its duration includes that wait. So the list by summed time (hc_up_mix 4.19 ms over 97 calls, gg_gemv iq2_s 3.78 ms over 128, hc_read_aw 2.98 ms over 94, gg_gemv q4_K 2.15 ms over 47, the router 1.99 ms over 48, gg_i8 iq2_s 1.86 ms over 20) ranks kernels but does not give their share.
- **Own time.** `tools/trace_excl.py` (in this folder; tested in the cloud on a made-up trace) gives each kernel only the time from the end of the kernel before it to its own end, so the own times of a step add up to its span. Run on the existing CSV it gives each kernel's real share with no GPU time. That is the number to decide hc on.
- **hc:** its two kernels sum to about 7.2 ms by duration (43 µs and 32 µs a call). Their own time lies somewhere between about 2 ms (13.1 MB a call at full bandwidth) and those 7.2 ms [g]. Until the own-time read, hc stays paused; it is Radiance's code, so lifting the pause is the maintainer's call. The own-time read (below) puts it at about 3.5 ms, 17 %, and the maintainer kept it paused.
- **gg_gemv with type 2, 128 calls a step:** first read as iq2_s rows in the dense gemv kernel. Revised at ~19:09, see the 2g/2h results below: most likely Radiance's own q6_K dense rows, whose kernel has the same name and numbers q6_K as type 2.

**T2, counters [m]:** the cache and byte counters (`FETCH_SIZE`, `GL2C_HIT`, `GL2C_MISS`, `GL2C_EA_WRREQ`, `GL2C_EA_WRREQ_64B`) read zero on all 21,320 readings with no permission error, so it is the profiler on this card, not a host setting (T2b is not needed). `WRITE_SIZE` is not offered. Llama saw the same in October. The instruction counters were added to CACHE.md (93f0bf4) after this run, so they are still unread.
- **Busy cycles** (`GRBM_GUI_ACTIVE`, median a call; µs at about 3.2 GHz [e]): iq2_s gate_up 135,266 at one token row and 135,198 at two (about 42 µs); iq4_nl down 84,555 (about 26 µs); dense q4_K 51,346 (about 16 µs); dense iq4_nl 45,719 (about 14 µs).
- **The second-row question is answered by the cycles, not the cache counters.** The bench's two rows share the same 10 experts, and two rows cost the same cycles as one. So the second token row is free when it shares experts; what depth 1 pays for is the extra distinct experts the second row brings.

**T3, clocks and link [m]:** memory clock 1258 MHz, fabric about 2016 MHz, shader 3.2-3.3 GHz through decode. GPU 95-100 % busy, memory 45-53 % busy. The VM reports PCIe 32 GT/s x16, which llama doesn't trust; the maintainer has said the slot is PCIe 3.0 x16, which is what the n-gram reads (B7) see.

**What this changes:**
- **The kernels are not bandwidth-bound.** Memory is about half busy while the GPU is fully busy, which matches the expert kernels' 44 % of bandwidth (above). The first reading was global-memory latency, with more loads in flight as the lever (B15, B14, B18). The 2h thread trace (below) narrows it for the iq2_s gate_up kernel: it waits mostly on LDS, so fewer LDS reads (B19) comes ahead of more global loads there. Fusing launches is worth at most about 1 ms.
- **B16** (quantise once): the counters can't size it. T5 (`quant_cost.sh`, RUN.md 2g part 3) is written and measures it directly.
- **B17** (fewer unpack instructions): the instruction counters, now in CACHE.md, and a thread trace (`rocprofv3 --att`) on the iq2_s gate_up bench would show whether those kernels stall on memory or on instructions. Llama has used `--att` before. One bench kernel, about 20-30 min.
- **Next, in order:** (1) own-time read of the existing trace and the iq2_s tensor list, no GPU (RUN.md 2h parts 1 and 4); (2) RUN.md 2g as queued (B6 on iq4 types, B15 benches, B14, T5); (3) the instruction counters and an `--att` trace on the iq2_s gate_up bench (2h parts 2 and 3); (4) the hc decision, with the own-time numbers in hand.

### Results of RUN.md 2g and 2h, interim (llama's status ~19:09, build 6d6a9b2) [m unless marked]

**Served and benched (2g).** All byte-identical. B1 86.61 again; B2-W 86.32 (+0.3 %, bench 14.6 µs saved, 6 rows faster, none slower); B6.early.iq4 85.97 (level). B2-2, B6.next.iq4 and B6.both.iq4 were slower in the bench, so their served runs were skipped. Details and what is still to come are in 0m.

**Thread trace of the iq2_s int8 gate_up kernel (2h part 3).** Of its instruction latency, 50-53 % is `s_wait_dscnt` (waiting on LDS), 16-17 % is waiting on global memory, and the `v_dot4` lines are under 1 %.
- **What sits in LDS** in that kernel [m from the code]: the iq2_s codebook (2 reads for every 8 values), the int8 activations of each token row (8 words a unit a row), their sums and their scales, all re-read for every weight row. At two token rows that is about 28 LDS reads a unit a row, against 3-4 global loads.
- **So the kernel is held up by LDS reads, not by DRAM.** That fits the memory clock at its top rate with memory only half busy. It also explains why B2-W helps a little (+0.3 %) and B2-2 (PIPE) does not: more global loads in flight only touch the smaller share.
- **New lever, B19 (0m item 12):** load each lane's activations, sums and scales once a work item into registers. The values never change across the item's rows, so it is byte-identical. It costs registers, so it needs a bench of a partial form too.
- **Stall lines (llama's reading, ~20:20):** of the 8 largest LDS waits, 5 cover an activation load and a codebook lookup together, which the trace can't separate, and 3 wait on a single float before a multiply-add, most likely the sums or scales. Both kinds include reads B19 removes, so B19 stays first; the codebook share is what B19 can't touch.
- **B16** (quantise once a layer): T5 measured it at 0.3 µs over three types, under the run spread, so it is dropped.
- **B17** (fewer unpack instructions) drops: the instruction lines it would trim are not where the time goes.

**Instruction counters (2h part 2).** `SQ_INSTS_*` read zero like the cache counters; only `SQ_WAVES` and the busy counters give values. The thread trace replaces them.

**iq2_s tensors (2h part 4).** The model's only iq2_s tensors are the 40 routed expert ones (`ffn_gate_exps`, `ffn_up_exps`), 20 of each. Every routed expert step at one or two token rows with K up to 3072 takes the int8 kernel [m from the launch code, q4g_kernels.hip ~1840], which matches the 20 `gg_i8_kernel<2>` calls a step. So the 128 `gg_gemv_kernel<2, …>` calls are not iq2_s experts.
- **Confirmed by part 5 (~20:20) [m]:** the 128 calls use a different kernel from the plugin's, and the model has no dense iq2_s, so they are Radiance's q6_K rows. The 47 type-0 calls are the plugin's q4_K.
- **The reading that part 5 checked:** Radiance's own GGUF kernels (`libr4d/r4d_ds41_ggml.hip`, of which the plugin's file is a cut-down copy) have the same kernel name and template, and there type 2 is q6_K and type 0 is q8_0. So the 128 calls are most likely Radiance's q6_K dense rows, and the 47 `gg_gemv_kernel<0>` calls may be its q8_0 rows rather than the plugin's q4_K.
- **What it changes:** those rows are Radiance's, so they sit with hc as Radiance's code under the no-patch rule, and the plugin's own share of the step is smaller than the summed times suggested.

**Own time a kernel (2h part 1; llama, build/g9/att-20261213-1844/own-time.txt) [m].** Steps cut at the lm_head GEMM. Each step: own time 19.17 ms plus 0.98 ms idle, 20.15 ms in all (a mean) against the 20.34 ms median span, so the own times account for the whole step.

| Kernel family | Own time a step | Share | Whose code |
|---|---|---|---|
| gg_gemv (dense rows) | 7.76 ms | 38.2 % | Mixed: the plugin's q4_K, iq4_xs and iq4_nl rows, and probably Radiance's own q6_K and q8_0 rows under the same name (2h part 5 splits them) |
| gg_i8 (int8 routed experts) | 5.20 ms | 25.6 % | The plugin's |
| hc_read | 1.97 ms | 9.7 % | Radiance's |
| hc_up | 1.50 ms | 7.4 % | Radiance's |
| Everything else (router, attention, delta net, lm_head, small kernels) | about 2.7 ms | about 13 % | Mostly Radiance's |
| Idle | 0.98 ms | about 5 % | |

- **hc is about 3.5 ms a step, 17 %.** That is about half of the 7.2 ms its durations summed to. The maintainer said on 13 Dec (~19:30) that hc stays paused.
- **The int8 experts, at 5.2 ms, are the largest share that is plainly the plugin's.** B1 and B2-W already work on them; B19 (fewer LDS reads), B16 (quantise once) and B15's remaining form aim there next. B19's guess of 0.2-0.6 ms is 4-12 % of that family [g].
- **The dense family, at 7.76 ms, is the largest overall,** but part of it may be Radiance's. Once part 5 splits it, the plugin's share sets how much B14, B18 and the B6 forms can be worth. The B6 forms have not won so far.
- **Part 5 (~20:20):** the 128 type-2 calls are Radiance's q6_K rows and the 47 type-0 calls are the plugin's q4_K, so part of the 7.76 ms dense family is Radiance's. The trace's own times by call (not reported) would give the exact split.

## 1. Step-time budget

### Depth 0 (MTP off): 16.5 ms a step unchained [m] (README 60.2 tok/s geomean; host report 58.4 tok/s = 17.1 ms); 15.3-15.4 ms with forced chaining [m] (12 Dec runs: 65.0 / 64.8 / 64.6 tok/s code / prose / tool; 13 Dec sweep: 64.9 / 64.8 / 64.5, 62.7 long)

| Part | ms a step | Basis | Bytes a step | Floor at 640 GB/s |
|---|---|---|---|---|
| Hyper-connection read/write (`hc_write_read`, 91 calls) | ~3.1 | [m] 43.8 us a call profiled, less ~10 us profiler cost | 1.19 GB [e] (13.1 MB a connection, bf16) | 1.86 ms |
| Routed experts (gate_up + down, ~96 launches) | 3.0-4.0 | [e] pre-int8 profile ~5 ms; int8 cut iq2_s 56 -> 37 us | ~0.96 GB [g] (types per layer not read) | 1.50 ms |
| Router, top-k, scatter, combine | 0.3-0.5 | [g] | ~0.1 GB | 0.15 ms |
| Shared expert (~4-5 launches a layer x 48) | 0.8-1.2 | [g]; twin gap +0.5 [m] | 0.13 GB [e] | 0.21 ms |
| GDN layers x 36 (linears, conv/recurrent, norm, regroup) | 3.0-4.0 | [g] | 1.17 GB linears + 0.23 GB state [e] | 2.2 ms |
| Attention layers x 12 (linears, attention, QSA) | 0.8-1.2 | [g] | 0.34 GB + KV [e] | 0.55 ms |
| lm_head (q6_K, vocab 248,320) + sampling | 1.0-1.3 | [g] | 0.52 GB [e] | 0.81 ms |
| Embedding, PLE, n-gram lookup | 0.3-0.5 | [g]; twin gap +0.3 [m] | small | ~0 |
| Launch gaps (no chaining, kernel arguments in host memory) | 1.5-3.0 | [g] ~600-930 launches x 2-3 us | 0 | 0 |
| **Total** | **16.5** [m] | | **~4.6 GB** [e] | **~7.3 ms** |
| *With forced chaining: launch gaps* | *~0.7 [e] (0e)* | *chaining took ~1.8 ms off the step* | | |
| ***Total, chained*** | ***15.3*** *[m]* | | | |

The parts sum to the measured step only at their midpoints; the profile in section 4 settles the split.
The 44 % figure agrees with the README's own statement. Chained, the same bytes in 15.3 ms are about 47 %.

### Depth 1 (MTP, 1 draft): ~21 ms a step unchained [e] (82.5 tok/s geomean; host report 81.7 tok/s at 72.9 % accepted); ~20.1 ms chained [m] (12 Dec runs: 90.1 / 81.2 / 88.4 tok/s at 79 / 66 / 75 % accepted); sweep, 13 Dec, the reference: 20.2 ms, 90.0 / 81.0 / 87.1 tok/s, 77.4 long [m]

The extra ~4.5 ms over depth 0 [e]:
- **Verify at 2 rows:** the routed experts read the union of both tokens' experts, close to 2x the expert bytes
  (iq2_s int8 went 37 -> 72 us from M=1 to M=2 [m]). About +1.5-2.5 ms [g]. Inherent: no kernel removes it.
- **Dense layers and hc at 2 rows:** same bytes, more ALU and LDS: +0.3-0.8 ms [g].
- **MTP head pass:** one hc block with its own MoE, plus a vocabulary head (full q6_K 521 MB or the 2-bit
  draft head, which R2 shows is the one that runs, 294 us): +1.0-1.6 ms [g].
- **Accept logic, sampling, extra launches:** +0.3-0.5 ms [g].

Bytes at depth 1: ~5.9 GB a step [e], floor ~9.2 ms, so also ~44 %.

### Prefill: ~612 ms a 2048-token chunk [m] (3,347 tok/s at 2K, 3,208 at 64K)

| Part | ms a chunk | Basis |
|---|---|---|
| Routed experts (matrix-core rows) | ~190 | [e] 9.7 TFLOP a chunk at the measured 46-60 TFLOP/s |
| GDN linears | ~170 | [g]; twin gap +73 ms [m] (unit of that gap not recorded) |
| Attention linears | ~50 | [g] |
| hc, shared expert | ~45 | [g] |
| GDN scan, attention kernel, norms, routing, n-gram embedding | ~150 | [g]; n-gram embedding twin gap +192 ms [m] (unit not recorded) |

Whole chunk: ~18 TFLOP [e], so about 17 % of the 176 TFLOP/s bf16 matrix rate. Prefill is compute- and
kernel-bound, not bandwidth-bound.

## 2. Bandwidth roofline (decode, depth 0)

Card: 640 GB/s GDDR6 (256-bit), 64 MB Infinity Cache, 64 CUs, PCIe 5.0 x16 (AMD spec page). Weights stream once a
step and are far larger than the 64 MB cache, so DRAM bandwidth is the floor.

| Part | Est. ms now | Floor | Share of floor reached | Headroom |
|---|---|---|---|---|
| hc read/write | 3.1 | 1.86 | ~60 % | ~1.2 ms |
| Routed experts | 3.0-4.0 | 1.50 | ~40-50 % | ~1.5-2.5 ms |
| GDN | 3.0-4.0 | 2.2 | ~55-70 % | ~1-1.8 ms |
| Shared expert | 0.8-1.2 | 0.21 | ~20 % | launch-bound, ~0.6-1.0 ms |
| Attention | 0.8-1.2 | 0.55 | ~50-70 % | ~0.3-0.6 ms |
| lm_head | 1.0-1.3 | 0.81 | ~65-80 % | ~0.2-0.4 ms |
| Launch gaps (chained) | ~0.7 [e] (0e) | 0 | | all of it, in principle |

Where I guessed: tensor types per layer (Hugging Face is blocked from here, so the GGUF tensor list was not read);
GDN shapes from the public Flash-Next config (q/k 16 x 128, v 48 x 128, so in-proj N ≈ 16,384, out-proj K 6,144);
non-expert linears at ~4.5 bits; the 13.1 MB hc figure from the hc plan. The floor also assumes 640 GB/s is what the
card actually delivers in this VM, which section 4 checks.

## 3. Candidate paths, in build order

The maintainer's build order (0f, 13 Dec) replaces the earlier score ranking. Gains are a depth-1 step. The # column keeps
the item numbers used in the sections below.

| Build | # | Path | Expected at depth 1 | Status |
|---|---|---|---|---|
| C1 | C1 | Chain-record flush missing in libr4d 2.9.0 under forced chaining | correctness | Done: R8 passed 13 Dec, no fix needed |
| B2 | 3b | Routed expert gate_up: early first-row loads, then next-row loads behind a switch | 0.3-0.8 ms [g] | Cloud group G1, first |
| B1 | 3a, 8b | Routed expert downs at K=640: three rows a wave | 0.2-0.5 ms [g] | G1, after B2 |
| B6 | 4 | Plugin dense rows: B2's loads in `gg_gemv_kernel` | 0.1-0.3 ms [g] | G2 |
| B5 | 12e | Regroup read inside `ssm_out` | 0.1-0.15 ms [e] | G3, stacks on G1 and G2 |
| B4 | 5, 12c | Shared expert `act_mul` folded into its down | 0.1-0.2 ms [e] | G3 |
| B3 | 12b | Routed `silu_mul` folded into the down | 0.1-0.2 ms [e] | G3 |
| B13 | 5 | Shared expert gate and up in one two-output launch | 0.1-0.2 ms [g] | Not written yet; would join G3 |
| B7 | 13 | n-gram lookup kept warm | 0-2.0 ms [g] | G4; both forms dropped (ahead slower; lock dropped by the maintainer, 14 Dec) |
| B8 | 9 | Non-temporal weight loads | 0-0.3 ms [g] | G6, stacks on G1 and G2 |
| B9 | 6 | Host pool and VRAM placement | 0-0.5 ms [g] | G5 |
| B10 | 8 | Weights reordered at load, iq2_s first | 0.2-0.6 ms [g] | G5; tested only if experts stay under ~450 GB/s |
| B11 | 7 | MTP block stored smaller (the 2-bit draft head already runs) | 0.1-0.3 ms [g] | G7; output checked against dev |
| B12 | 10 | Adaptive MTP depth, only without a patch | 0-0.8 ms [g] | G8, read only |
| Paused | 2 | hc bf16 fast forms, from a copy of the hc file | 0.7-1.3 ms [e] | Not started: needs Radiance's hc code |
| Out | 2b | hc mixes re-encoded E4M3 | ≥1.0 ms | Changes base weights |
| Out | 12 | Fusing the router, `moe_gather`, the GDN update or attention | | Radiance's own kernels |
| Out | 4, 11 | q6_K and q5_K dense rows, the vocabulary head; int8 activations on dense rows | | Radiance's kernels; int8 changes the output |
| Dropped | 5b | Fused MoE step B | | Tested 12 Dec, not kept |
| Dropped | 5 (step A) | Shared expert folded into the int8 routed launches | | Changes the output |
| Later | P1-P6 | Prefill paths | | P4 out (numerics), P5 on hold |
| Out | 1 | Resizable BAR | | BAR cannot change |
| Served | 1s | Forced chaining | safety | Sweep and R8 passed |

### C1. Chain-record flush in Radiance's own chained kernels (correctness)

- **Evidence.** R7b diff (13 Dec) [m]: the plugin's `r4d_chain.h` differs from Radiance 2.9.0's only by a header
  comment and the GFX12 `s_dcache_inv; s_wait_kmcnt 0` before `r4d_chain_wait_impl` reads the record. Both copies
  keep the flush after the wait (`r4d_chain_acquire`), which covers the data a kernel reads. What 2.9.0 lacks
  covers the record itself, which is read by scalar loads from an argument slot that is reused every lap.
- **When it matters.** chain-enable/README.md: answer 2 from every chainable row makes the engine drop the packet
  processor's acquire on chained packets, libr4d's included; one row answering 1 keeps it on for all. The plugin
  answers 2. If libr4d also answers 2, nothing empties the scalar cache before libr4d's chained kernels read their
  record, and a stale record can let a kernel start before the one in front has finished writing. If libr4d answers
  1, the acquire stays on and there is no risk (but also less gain). The serve log's `chained launches` line says
  which: "their packets take no acquire from the packet processor" or "keep the packet processor's acquire".
- **What the runs so far say.** Byte-identical output at depth 0 and 1 and on a 44K prompt [m]. That argues the race is rare or absent, not that it cannot happen. R8, 13 Dec: ten forced runs at each of depth 0 and depth 1 matched each other and the unforced reference byte for byte [m].
- **Fix, if R8 shows the acquire dropped.** A plugin environment switch (for example `Q4G_CHAIN_ACQUIRE=1`) that makes
  `rad_kernel_chain` answer 1, so the acquire is back on every chained packet. No change to Radiance or the
  weights; output identical by construction. Cost about 0.9 us a chained launch (chain-enable), at most ~0.5 ms a
  step [g], to be measured. The lasting fix is a Radiance release that includes PR 1104, when one does.
- **Result.** R8 passed on 13 Dec (on `build/serve-i8-5`; the sitting's H0 checks depth 1 again on dev): ten forced runs at depth 0 and ten at depth 1 matched their unforced reference and their own first run byte for byte, no amdgpu errors, model hash unchanged [m]. The race was not seen. Keep the switch in mind if a later change adds chained libr4d launches, and check again on any Radiance upgrade.

### 1. Resizable BAR: out, and what that leaves

- **Status.** The BAR cannot change on this host, so ReBAR is off the list. Kernel arguments stay in host memory
  ("kernel arguments are in host memory" in the log [m]); ROCm puts that cost at 2-3 us for some kernels.
- **What still helps with that cost.** Fewer launches. Every launch removed saves its argument fetch as well as its
  gap, which keeps fusion worth doing even with chaining on: the exact shared expert in two launches (item 5),
  step B (5b), and the hc fast forms (item 2), which also cut launches.
- **The forced flag (1s).** Chaining is forced on with `RADIANCE_AQL_HOST_CHAIN=1`: 11 % faster at depth 0, output
  identical at depth 0 and 1 and on a 44K-token prompt, no hangs or GPU errors [m]. The engine turns chaining off
  with this BAR on purpose, so forcing it is outside what it supports; the maintainer chose to serve with it (0c).
  The depth sweep is done (0d): depth 1 stays.

### 12. Fewer, fused small launches (from the 13 Dec profile)

- **Evidence.** 846 launches a step; 483 run under 15 us profiled (4.9 ms). The biggest groups: the shared expert
  (~150 small linears, plus its `silu_mul` and `sigmoid`), 116 elementwise ops, 93 routing and gather ops, 46
  regroups. Each pays a launch and a kernel-argument fetch over PCIe, which the fixed BAR keeps.
- **Ideas, cheapest first** (13 Dec: only the plugin's own parts are in the build order, as B3, B4 and B5; step B was tested 12 Dec and not kept; (d) and fusing into the GDN update are out, since those are Radiance's kernels). (a) Retest step B on the chained build (built, bit-identical). (b) Fold `act_mul`,
  `silu_mul`, `sigmoid` and `mul` into the epilogue of the GEMM before them, same arithmetic in the same order.
  (c) Exact shared expert in two launches (item 5). (d) `moe_gather` into the down GEMM's epilogue or the combine.
  (e) Regroup into the GDN update kernel.
- **Expected.** 0.4-1.0 ms [e], confidence 0.5 (lowered 13 Dec). The same expert kernels run ~6 us slower profiled
  than isolated (section 0e), so the tiny ops' real time is ~2 us and the gaps come to ~0.7 ms a step. Folding ~250
  launches saves their real time and their gap, about 2-3 us each. The trace (R1b) settles it.
- **Next measurement.** The sitting's single-switch runs for B3, B4 and B5 (the trace is on hold).

### 13. n-gram embedding lookup

- **Evidence.** `embed_lookup_planes`, one call a step: 7,244 us a call unforced, 235 us forced, 2,037 and 330 us in
  earlier runs [m]. The table is ~26.8 GB read through the page cache, so cold rows likely wait on host memory or
  disk. This is the same path as the +192 ms prefill gap (P2). Depth 1 (R2, 13 Dec): 2,004 us, and 3,512 us at 07:39 [m]; over 2 ms in four of six profiled runs.
- **Expected.** 0.2-2.0 ms if plain serving pays it [g]; R3 (cold against warm) decides.
- **Next measurement.** Step-time spread (median and slowest steps) in a plain run, and where the table lives
  (page cache, the pinned host pool, or on the card).

### 2. hc bf16 fast forms (and the E4M3 alternative)

- **Pause lifted (the maintainer, 14 Dec ~06:45): "Do all including hc", "Still needs to be done as a plugin".** The design is in section 0o (HC0-HC2): plugin kernels and a plugin row, no patch to Radiance. The 13 Dec pause line is kept here for the record: "No Radiance code is copied for now".

- **Evidence.** `hc_write_read` is the largest decode op: 91 calls at 43.8 us profiled, ~19 % of a step [m].
  The stock E4M3 twin was 1.0 ms a step faster [m]. Every fast form in `r4d_hc_bf16.hip` is gated on E4M3, but only
  because of where N sits in LDS, so bf16 versions can be byte-identical (hc plan).
- **Expected.** 0.7-1.3 ms [e]. Ceiling about 1.2 ms, since the bf16 bytes alone are 1.86 ms at peak.
  E4M3 would halve those bytes, but it changes the base weights, so bf16 is the route.
- **Why a copy was planned.** Radiance's faster hc kernels switch on only when the mixing weights are E4M3. The
  Coder's are bf16 and stay bf16. That check sits inside libr4d, so the plugin cannot turn the fast forms on from
  outside, and calling or linking the existing kernels reaches the same check. The repo's own estimate for a copy
  with the check lifted is about 3,000 lines (README, ROADMAP 4.1), plus rows for `hc_read` and `hc_write_read` at M 1-8.
- **Route (the maintainer, 13 Dec): copy only the hc file.** Copy the parts of 2.9.0's `libr4d/r4d_hc_bf16.hip` that
  hold the fast forms (the preloaded prologue `hc_read_a_kernel<true,...>` and `hc_read_fused_kernel`), with the
  E4M3-only checks lifted for bf16, under `LICENSE.radiance` with a THIRD_PARTY.md line. Five libr4d headers are
  already in the plugin (`r4d.h`, `r4d_args.h`, `r4d_common.h`, `r4d_emit.h`, `r4d_plugin.h`), so the copy may need
  little beyond the hc file itself. The plugin's rows take `hc_read` and `hc_write_read` for bf16 at M 1-8 only;
  stock libr4d keeps every other case. Upstream and skipping were set aside.
- **Size, from R7 and R7b (13 Dec, host read of Radiance v2.9.0) [m] for lines, [g] for the share needed.**
  - The whole file is **7,567 lines**, so a full copy would be about 2.5 times the earlier 3,000-line estimate.
  - The fast forms sit in two places: the kernel bodies with the two `static_assert(F8 ...)` checks (lines 1702 and
    1755) and the launch logic that picks them (`fuses` at 7086, `pre_shape` at 7126-7131, `pre_per` at 7299-7439,
    which chooses `hc_read_a_kernel<true, 4, 10|8, r4dchain>`). The launch region is about 350 lines.
  - Expected copy: those kernel bodies, their device helpers and that launch region, about **1,500-2,500 lines**
    [g]. The line ranges in r7b.txt pin the real number.
  - Headers: `r4d_chain.h` is already in the plugin (R7b diff: only the header comment and the PR 1104 flush
    differ), and `r4d_hc_fp8.h` is 3 lines. The file names `gdn_` 4 times, `fwht` 3, `q8` 16 and `wmma` 3 (R7b), so
    `r4d_gdn_args.h`, `r4d_gdn_wmma.h`, `r4d_fwht.h` and `r4d_q8.h` (374 lines) are used by a few lines at most;
    whether the hc fast forms are among them needs the line ranges in the host's r7b.txt.
  - **New code, not only a copy.** The checks say "only the E4M3 dot reads N in natural order", so lifting them
    needs a bf16 dot that reads N in natural order (or the bf16 LDS layout changed to match): perhaps 100-200 new
    lines [g]. Byte-identical output to the dev build's bf16 path is the gate, as in coder-hc-plan.
  - Rows: 2.9.0 already has `hc_read_bf16` and `hc_write_read_bf16` (r4d_rows.cpp 4374-4396), so the plugin's
    rows only need to win for bf16 at M 1-8, ahead of libr4d in `server.kernels`.
- **Next measurement.** Profile lines for the hc kernels at depth 0 and 1 (which forms run, us a call). Then fix 1
  alone with `--perfhc` before and after.
- **2b, E4M3 re-encode.** Out: it changes the base weights.

### 3. Routed expert kernels closer to the floor

- **Evidence.** iq2_s gate_up at M=1: 37 us [m] against a ~16 us floor for its 10.5 MB. The ablation showed loads
  alone at about the floor (9 -> 25 us), so the loss is prologue plus decode work not hidden under loads.
  Reading `gg_i8_kernel`: one wave a weight row, one lane a 32-value unit. At K=640 (every down projection) that is
  20 units, so **12 of 32 lanes are idle** and each wave reads only ~360 bytes.
- **Ideas, in order.** (a) Down projections at K=640: two or three rows a wave, so lanes stay busy and more bytes are
  in flight. (b) Prefetch the next row group's units while the current one decodes (int8 kernels are at 93-107
  VGPRs, so there is some room; Q4G_PIPE failed on the exact kernel from register pressure). (c) Keep the LDS grid
  table and live list across items (persistent blocks).
- **Expected.** 0.3-1.0 ms [g], only from forms that keep each row's sums in the same order, checked byte-identical
  (the maintainer, 13 Dec: no accuracy loss). Idea (a) qualifies only if each row keeps its lane layout.
- **Cost.** Medium: kernel variants plus `tests/moe_bench.sh` per type at M=1 and M=2.
- **Next measurement.** Per-type us a call for gate_up and down at depth 0 and 1 from the profile, set against each
  launch's bytes.

### 4. Dense GGUF decode rows

- **Evidence.** The non-expert linears (GDN in/out, attention, shared expert, MTP fc) are about 1.6 GB a step [e],
  the largest byte group after hc. They run the plugin's exact gemv rows, which have not had the int8 treatment
  that took the experts from 56 to 37 us. The twin gap for GDN was only +0.3 ms [m], so stock was not much better.
- **Expected.** 0.3-1.5 ms [g]. Wide, because the time in these rows is not known.
- **Cost.** Medium: exact-row tuning only (bit-identical). The int8 activation path is out (no accuracy loss).
- **Next measurement.** Profile us a call per (type, N, K) for the dense rows, against bytes.

### 5. Exact shared expert in two launches

- **Evidence.** The shared expert reads ~2.8 MB a layer, about 4 us at the floor, but runs as ~4-5 launches [g].
  Twin gap +0.5 ms [m]. Step A (folded into the int8 routed launches) failed the accuracy gate because it made the
  shared expert int8.
- **Idea.** Keep the exact kernel bodies: gate and up in one two-output gemv (B13; the fold thread found them as two
  launches in the code, 13 Dec), `act_mul` folded into the down's staging (B4), then the sigmoid gate and the add. Same sums in the same order, so it can be byte-identical.
- **Expected.** 0.2-0.4 ms [g] now that chaining is on (was 0.3-0.6 unchained).
- **Cost.** Medium.
- **Next measurement.** The shared expert's ops, calls and us a call in the profile.

### 6. Host pool contents and placement

- **Evidence.** 2.4 GiB lives in the 4 GiB pinned host pool [m]. If that includes the MTP head or warm experts, each
  read crosses PCIe (a 1.6 MB expert is ~50 us over PCIe against ~3 us from VRAM [e]).
  The 262,144-token context keeps ~3 GB of int8 KV for 12 attention layers [e]; it stays (the maintainer, 13 Dec), so the
  pool cannot be brought back onto the card that way.
- **Expected.** 0 to 0.5 ms [g], only if something warm lives in the pool and can swap places with cold experts.
- **Cost.** Low to check, a config change to act.
- **Next measurement.** PCIe receive bandwidth during decode versus idle, and the placement lines of the serve log.

### 7. Smaller drafter (2-bit draft head, re-encoded MTP block)

- **Evidence.** The 2-bit draft head already runs: R2 (13 Dec) shows `gemm_nt_q w2a8` 248320x2560 at 294 us a step
  [m], against 1,178 us for the q6_K logits. What is left is the MTP block's own weights (its hc block and MoE),
  which drafter changes allow storing smaller.
- **Expected.** ~0.1-0.3 ms a depth-1 step [g]. Each change is judged by tok/s and acceptance, and its output is
  checked against the dev build's depth-1 output (0c item 5).
- **Next measurement.** The MTP block's own ops in the full R2 table (its hc block and MoE rows).

### 8. Weights reordered at load (cache-line use and full waves)

- **Allowed.** The base weights stay as they are on disk; the plugin's layout hook rearranges them in VRAM once at
  load. Same bytes, same values, bit-identical output. Basalt reportedly gains from reordering; I could not read its
  code from here, so this rests on the plugin's own kernels.
- **Evidence.** GGUF blocks are 82, 98, 110 and 18 bytes, so rows do not start on 128-byte lines and each lane loads
  1-4 bytes at a time (several narrow loads a unit). At K=640 (every down projection) a wave uses 20 of 32 lanes and
  reads ~360 bytes. DRAM over-fetch is probably small, since a block's eight waves read adjacent rows, but load
  instruction count and address work are high.
- **Ideas.** (a) Store each row as separate aligned arrays (codes, signs, high bits, scales), so one wave load reads a
  full 128-byte line. (b) For K=640, interleave two or three rows so one wave's lanes read one contiguous run; this is
  the layout half of item 3a. (c) Lay out each layer's experts in the order the kernel walks them, so a launch reads
  one long run. (d) The same for the dense rows of item 4.
- **Expected.** 0.3-1.0 ms [g], confidence 0.35. The ablation suggests plain loads already reach the floor, so the
  gain is in fewer load and decode instructions, which is also where item 3 gains; count them together, not twice.
- **Cost.** High: layout code plus every loader that reads these tensors, decode and prefill. Start with one type
  (iq2_s, the largest expert share) and the down projections.
- **Next measurement.** From the profile, us a call for iq2_s gate_up and down at M=1 against bytes. Then a
  `moe_bench.sh` A/B of one reordered type before converting the rest.

### 9. Non-temporal loads

- Weights stream once a step. Marking them non-temporal keeps L2 and the Infinity Cache for activations and the hc
  stream. drwolfen measured -0.16 ms a step on GDN, and slower with it on MoE and logits. 0.1-0.3 ms [g]; low cost.

### 10. MTP depth and verify cost

- **Measured, unchained (12 Dec).** Depth 0 60.2, depth 1 82.5, depth 2 66.0, depth 3 65.2 tok/s; with the int8 cap at 4, depth 2 81.7 and
  depth 3 80.8. Verify output drifts from depth 0 at 6 or more rows. The forced sweep (0d) supersedes these figures. DFlash2 3 tokens 55.9, 7 tokens 33.1.
- **Why deeper loses.** Each extra verify row adds most of another token's expert bytes, while later draft positions
  are accepted less.
- **Idea.** An adaptive depth (a second draft only when the first is confident) would pay depth 2's cost only where it
  wins. Engine support in 2.9.0 is unknown; `auto` resolves to a fixed depth 3 here.
- **Next measurement.** Acceptance by draft position and ms a verify step at depth 2 (cap 4), after the kernel work.
  Re-sweep per coder-mtp-resweep once kernels settle.

### 11. lm_head

- Twin gap +0.2 ms [m]; its 0.52 GB floor is 0.81 ms. Small, only after the dense rows (item 4) are understood.

### Prefill paths

- **P1 matrix-core efficiency.** Expert rows run 46-60 of 176 TFLOP/s [m]; a chunk averages ~17 % of the matrix rate
  [e]. Each expert sees only ~80 rows a chunk, which leaves 128-wide tiles part empty. Next: per-op prefill profile
  of one 8K prompt; then tile shapes for M ≈ 80.
- **P2 n-gram embedding.** Twin gap +192 ms [m]; the table is read from disk (26.8 GB, page cache). Next: its
  prefill op time and whether the lookup waits on host reads.
- **P3 GDN linears.** Twin gap +73 ms [m]. Next: per-op prefill time against the stock fp8 rows.
- **P4 int8 matrix cores.** 353-383 TOPS against 176 bf16. Changes numerics, so out (no accuracy loss).
- **P5 4096-token batches.** Existing plan; Radiance's guide measured -5 % on this model family on two cards.
- **P6 2K prefill with MTP on.** 2,772 against 3,347 tok/s [m], equal from 16K up: a fixed ~127 ms a request [e].
  Next: profile a 2K prompt at depth 0 and depth 1.

### Already tried, and the result

| Tried | Result |
|---|---|
| int8 expert decode, five formats | Served; depth 1 71.6 -> 82.5 tok/s unchained (12 Dec); 79.4 -> 90.0 forced (0d) |
| int8 token cap 4 | Built, not served: depth 2/3 tie depth 1 |
| Expert kernel grid cap 256 -> 1024 / 4096 | No change / slower |
| Software-pipelined row loads (Q4G_PIPE) | Slower (register pressure) |
| Spill fix by volatile kernarg reload | 20 % slower, rejected |
| Spill fix by per-item record | Spills halved, no speed change |
| Occupancy hint Q4G_I8F_WAVES | Spilled to scratch in the cloud compile |
| Fused MoE step B (one quantise, SiLU in epilogue) | Bit-identical, ~1 % slower unchained; tested again 12 Dec, not kept (R5 dropped) |
| Fused MoE step A (shared expert folded, int8) | Failed the accuracy gate |
| LDS swizzle | Dropped: cannot raise resident rows at these shapes |
| Regroup fusion | Dropped as small (0.4-1.5 % of a step); back as B5, since the build order takes every plugin-only item |
| Chained matrix-core (prefill) kernels | Not built: never launched at chain heights |
| MTP depth 2 and 3 | Slower than depth 1 |
| DFlash2, 3 and 7 tokens | 55.9 and 33.1 tok/s, slower than MTP |
| 20 GiB host pool | Prompts 10-20 % slower; now 4 GiB |

## 4. The fresh profile to request from the host

**On hold since 13 Dec** (measuring paused; the builds are tested in the one sitting, host-runs.md S). This is the 12 Dec request, kept for reference. Use the chained build (forced flag on), as the host is doing. Card free, server restarted between runs.

**What the re-rank needs, at minimum.** The narrower profile now running (depth 0 and 1, profiled plus plain, top ops
with calls a step and us a call, step time) covers most of it, with two additions:
- **Essential: the totals line**, op count a step and total profiled op time (the header line of `prof_delta.py`),
  not only the top ops. Without it the launch gap (what fusion is still worth) and the dense rows (item 4) cannot
  be sized.
- **PCIe receive bandwidth:** not readable on this VM (no `pcie_bw`; rocm-smi reports it unsupported). The context
  stays at 262,144, so the A/B is dropped; the serve log's placement lines (R0) say what lives in the host pool.
- **Now essential: a kernel trace of plain steps** (`rocprofv3 --kernel-trace`; it is in the sdk image at
  `/opt/rocm/bin/rocprofv3`, so the server runs there for the trace; see host-runs.md R1). The 13 Dec
  profile showed profiled op time above the plain step, so the per-op profiler cannot size the gaps between kernels,
  and item 12's size depends on them. R1 stopped at Gate A on 13 Dec (the sdk image, serving `build/serve-i8-5`, decoded at 59.4 tok/s, 8.6 % below the 12 Dec 65.0, with chaining on). Next:
  R1a checks why (likely an empty tune folder from the copied script's paths), R1b mounts the sdk image's
  rocprofv3 into the runtime image, and R1c, true op times from rad-kbench, gives an upper bound on the gaps if
  both fail.
- **Can wait: the prefill profile.** It does not touch the decode ranking; it is needed when prefill work (P1-P6)
  starts. One chained prefill run is still worth doing soon to check the forced flag there (1s).

**Radiance's own tools seen in the plugin repo** (flags not checked against Radiance's docs):
- `RADIANCE_PROFILE_EVERY` with `profile-ops`: the per-op device time dumps behind `prof_delta.py`.
- `rad-kbench`: one op on the GPU with the real container's weights, against a reference (`tests/kbench_gpu.sh`).
- `rad-tune`: walks a row's declared variants and picks one per shape. The plugin's GGUF rows declare no variants
  today, so it cannot tune them until they do (rows a wave, split-K, as `RadVariant` configs).
- `--debug-graph`: names the variant each row picked.
- `r4d_selftest --perfhc / --perfmoe / --perfmr / --perfqsa / --perfmla`: libr4d kernel timings.
- `rad-info -v` (container contents, e.g. the draft head), `rad-tokcheck`, and `RADIANCE_DUMP_*` for KLD.

The full list, for when there is time (about 45 minutes of GPU):

1. **Machine state (5 min).**
   - `amd-smi metric -g 0` during a 700-token decode and at idle: memory and core clocks, power, PCIe link speed and
     width, PCIe receive bandwidth.
   - `rocm-bandwidth-test` (or `rocm_bandwidth_test`) device-to-device, if the image has it, for achieved bandwidth.
   - `podman logs q4g-serve 2>&1 | grep -iE "host.?pool|placement|tier|pinned|mtp|draft|rerank|chain|kernel arg"`.
2. **Plain timed decode (10 min).** `tests/mtp_bench.py` at depth 0 (`serve/coder-d0.yaml`) and depth 1
   (`serve/coder-mtp.yaml`), three runs each. Record tok/s, acceptance and ms a step.
3. **Profiled decode (15 min).** `build/prof/run.sh` with `build/prof/coder-prof.yaml` (profile-ops on,
   `RADIANCE_PROFILE_EVERY=1`) at depth 0, and a copy with `num-speculative-tokens: 1` for depth 1. 60 decode steps
   after warm-up, then `python3 -I tests/prof_delta.py build/serve.log 60` with no filter. Keep the raw logs.
4. **Kernel trace, if available (10 min).** If `rocprofv3` is in the runtime image: `rocprofv3 --kernel-trace`
   over the same 60 steps at depth 0 and depth 1. Its timestamps give the gaps between kernels directly.
5. **Prefill profile (5 min).** One fresh 8K-token prompt at depth 0 and one 2K prompt at depth 0 and depth 1, with
   profile-ops on; per-op time per 2048-token chunk.
6. **Long context, plain (optional, 5 min).** Decode tok/s after a 32K prompt at depth 0.

What to send back:
- Per op: name, type, N and K, calls a step, us a call, ms a step, for depth 0 and depth 1 (the full
  `prof_delta.py` output) and for the prefill chunks.
- Totals: op count a step; profiled op time; plain step time; the gap = plain step - (profiled time - ~10 us x calls),
  or the trace's measured gaps.
- The machine-state readings, log lines and long-context speed above.

With those, the plan gets real ms per row of section 1, real floors per op (bytes from N, K and type), and a
re-ranked section 3.

## Sources

- Earlier work in this folder: radisa audit, fused MoE plan and patches, hc plan, spill patches, chain-enable,
  MTP re-sweep plan, DFlash2 mapping, and the working notes (host pool, 4096 batches, swizzle/regroup, chained wmma,
  Qwen4-35B tuning).
- Plugin repo at b4fdbf7: README (results, profile, known issues), ROADMAP, `plugins/q4g_kernels/q4g_kernels.hip`
  (`gg_i8_kernel`, block sizes), `plugins/qwen4exp_gguf` (shapes, MTP draft head), `tests/prof_delta.py`.
- AMD Radeon AI PRO R9700 spec page (640 GB/s, 64 MB Infinity Cache, 64 CUs, PCIe 5.0 x16).
- ROCm HIP environment variables (`HIP_FORCE_DEV_KERNARG`, 2-3 us).
- ROCm, QEMU issue 703 and Alex Williamson's Linux 6.1 note were read for the ReBAR route, now out.
