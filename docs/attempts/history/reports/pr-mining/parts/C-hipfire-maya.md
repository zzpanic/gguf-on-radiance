# C: hipfire and project-maya pull requests

Read 24 Dec 2026, through git only (no GitHub API or web pages; WebSearch not used). Every figure below is theirs, on their model and machine:
a reason to test here, not a result. "Ours" was checked against `docs/attempts/`, `docs/NEW-KERNELS.md`, `mined.toml` and `plugins/`.

## hipfire (warpfront/hipfire)

**What was scanned.** `master` is still at `c1061ff` (25 Nov), the commit `mined.toml` says we read, but development has moved to the
`beta` branch (`8c33317`, 24 Dec, 2,186 commits ahead of `master`). All 1,133 PR heads fetched; the repository starts in April 2026, so all
of them fall in the last 12 months. 650 are merged (head in `master` or `beta`, or a `(#N)` squash subject), 541 are not (a few still open:
#1107, #1108, #1327). All titles scanned. The 9,574 commits that exist only in PR heads were filtered for gfx1201/R9700/RDNA4 plus a
measured figure (443 hits); about 60 commit messages read in full. Docs read in full: `competitor-doc-mining-2026-07-09.md` and
`autoresearch/levers/gfx1201.md` (PR #489), `perf-checkpoints/2026-07-26-gfx1201-retained-pm4-reference.md` (PR #546), four
DeepSeek-V4 gfx1201 investigations on `beta`, and the 28 gfx1201 `changelog.d` entries on `beta`. Few diffs read; mostly messages.

hipfire uses its own formats (MQ4/HFQ/Q8G), not GGUF I-quants. What carries over is shapes, launch structure and gfx1201 behaviour,
not decode code.

### Ideas

**H1. One launch for two matrices that share an input.**
- **Source:** `beta` `docs/investigations/2026-08-07-gfx1201-ds4-e8-decode-screen.md` (merged, Aug).
- **What it does:** one wave computes both matrices, keeping each one's own accumulation order and reduction.
- **Their figures (three R9700s, DeepSeek V4):** 1.26x on the shared gate and up pair (13.7 to 10.9 us), 1.15x on a query pair; 38,400 outputs raw-bit equal.
  They parked it as "about 1 % of the step, a bundle ingredient".
- **Output:** exact.
- **Ours:** this is the 24 Dec lead (boosts #607). Our 13 Dec gate and up in one launch lost 0.4 %, but only when tested together with a second fold.
- **Fit: high.** About 165 of our dense launches are small matrices. Expect about 1 %, not more.

**H2. Choose draft depth from a cost table measured on this card.**
- **Source:** https://github.com/warpfront/hipfire/pull/1327 (`6130c4faf`, open, 11 Dec).
- **What it does:** the R9700 drafter had been pricing its windows from the Strix Halo table (1.7-1.87 tokens' cost for one or two drafts). On the R9700
  the measured cost is 1.33 and 1.32 (K=1..6: 1.0, 1.33, 1.32, 1.66, 1.82, 1.95). With the wrong table, low-agreement windows took a slow route for 13-32 % of decode.
- **Their figures (R9700, Qwen4-35B-A3B):** geomean +7.1 % (149.8 to 160.4 tok/s), every prompt up; greedy text equal to plain decoding on 5 of 5 prompts, against 1 of 5 before.
- **Output:** exact; it decides the depth only.
- **Ours:** new as a model of cost. Radiance's adaptive depth multiplies the drafts' confidences and knows nothing of what a row costs. STATUS Later 1-2 needs exactly this table: what 2, 3 and 4 rows cost.
- **Fit: high.** Measure our table first. Their 3 rows cost no more than 2, so tile edges matter.

**H3. Make every few-row kernel give the one-row kernel's bits.**
- **Sources:** hipfire `changelog.d/qwen4-q8g-verify-tiles-gfx1201.md` and `qwen4-35b-mq6-head-pk-gfx1201.md` (on `beta`), each tile and row count checked word for word against the one-row launch;
  maya https://github.com/mw00/project-maya/pull/1344 (open, below).
- **What it does:** the speculative step's verify rows then decide exactly what plain decoding would.
- **Output:** exact.
- **Ours:** not recorded. NEW-KERNELS section 3 says the exact expert kernels above 4 rows give "slightly different output". Nothing says our 2-row dense, `hc` or expert rows give the 1-row bits.
- **Fit: high.** It is a check, and it explains text that changes between draft depths.

**H4. Look for row counts that cost more than the next one up: they point to a bad kernel choice.**
- **Sources:** https://github.com/warpfront/hipfire/pull/1327 (`2bd7ef531`, open); https://github.com/warpfront/hipfire/pull/1347 (`68dab533a`, not merged, 13 Dec).
- **What it does:** at 1-4 verify rows the A8 expert GEMM picked its two-tile form, which has no pair to share there and ran a partial path at 176 VGPR.
  A 4-row verify (13.65 ms) was slower than a 5-row one (13.05). Choosing the one-tile form up to 512 grouped rows fixed it, with the same bits.
  The second PR: 2-row verify had no packed-epilogue kernel and fell back to one wave a row; adding R=2 took one projection from 38.1 to 15.6 us.
- **Their figures:** the step times above; +1.3-1.6 % prose decode for the second, bit-exact greedy.
- **Output:** exact.
- **Ours:** our row kernels exist; nobody has checked that step time rises with the row count.
- **Fit: high.** It costs one sweep over rows 1-8 on the trace.

**H5. Split K where the grid leaves the card nearly empty.**
- **Source:** https://github.com/warpfront/hipfire/pull/1349 (`578e5d4b6`, not merged, 13 Dec).
- **What it does:** draft GEMMs (M 256-6144, K 2048-10240, at most 16 rows) launched only 16-128 waves on 64 CUs. Four or eight waves a row with an LDS reduction fill it.
- **Their figures:** 1.44x on the draft GEMMs, +1.5-2.4 % end to end, bit-exact greedy (kernel-level max error not stated).
- **Output:** near-exact; the reduction order changes unless it is kept.
- **Ours:** NEW-KERNELS section 7 says "Don't split K for narrow int8 decode" (ktq, ds41). That holds where the grid fills the card. It may not hold for our 512- and 640-row dense matrices at one block a row.
- **Fit: medium.** Count waves per CU for each dense shape first.

**H6. Wider loads in flight per lane for bf16 and f16 matrix-vector rows.**
- **Sources:** `7c3485ad4` in https://github.com/warpfront/hipfire/pull/527 (Aug); https://github.com/warpfront/hipfire/pull/1108 (open, 8 x dwordx4 in flight a lane, same add order);
  `beta` `changelog.d/gfx12-f16-gemv-n16.md` (merged).
- **What it does:** 16-byte loads with 4 accumulators. The f16 WMMA form also drops its 7 dead tiles and fetches operands 16 steps ahead.
- **Their figures:** +10.8 % decode on a bf16 OCR model, byte-identical. The f16 router went from 97 to 9.4 us, bit-identical. Flash-Next on two cards: 38.6 to 39.9 tok/s.
- **Output:** exact.
- **Ours:** `hc` is stock Radiance's (2.83 ms against a 2.0 floor, 71 %, 22 Dec headroom table).
- **Fit: medium.** Only if `hc` reopens, or as a measured upstream note.

**H7. Drop the LDS copy of the activations where every wave would copy the same vector.**
- **Source:** `beta` `changelog.d/qwen4-35b-ar-gate-up-nolds-gfx1201.md` (merged).
- **What it does:** in the one-row gate and up, each of 4,096 waves had copied the whole 8 KiB activation through LDS: 33 MB from L2 against 8.9 MB of weights.
- **Their figures:** 22.7 to 21.6 us cold, bit-identical.
- **Same direction elsewhere:** their LDS-staged gate and up lost 3.5 % (`507c968ad`, PR #527), and ZINC's lost 13.8 % (PR #489 doc).
- **Output:** exact.
- **Ours:** our lean int8 kernel already keeps the activations in registers at 1 row (`g4r_i8_lean.inc`). At 2 rows it reads them from LDS.
- **Fit: medium**, for the untuned `iq2_xs`, `iq2_xxs` and `iq1_m` decode. Count L2-to-LDS bytes against weight bytes there.

**H8. Fold expert down and the weighted combine into one kernel.**
- **Sources:** `507c968ad` and `f9ff6d034` (PR #527 and #489, Jul); `beta` `2026-08-07-gfx1201-ds4-mq2-decode-screen.md`.
- **Their figures:** +0.8 % bit-exact, and +3.5 % with two rows a block (VGPR 88 to 64). But on DeepSeek on gfx1201, local down plus combine was only 1.014x:
  "the combine launch is not the bottleneck".
- **Output:** exact.
- **Ours:** combine is Radiance's.
- **Fit: low-medium.** It saves one launch a layer at most.

**H9. Fold small glue launches: launches are the cost on gfx1201.**
- **Sources:** `1634db03d`, `481c8b16f`, `f9736f26c` (PR #527, Jul); `beta` `2026-08-07-gfx1201-ds4-hc-fusions.md`.
- **Their figures (Qwen 35B on the R9700):** router fused, 40 fewer launches, +0.9-1.3 %. DeltaNet conv fused with the QK norm, +1.9 % (not bit-exact: max error 5.7e-4).
  QK repeat removed, 30 launches, +0.4 %, exact. DeepSeek's three `hc` finalize launches made one: 1.96x for that step, +1.8 % served, raw-bit equal.
- **Output:** exact or near.
- **Ours:** "Everything else" is 1.9 ms and idle time between kernels another 1.9 ms (22 Dec table).
- **Fit: medium.** List our launches under 10 us first.

**H10. Launch overhead: hipfire skips HIP graphs and writes its own command buffer for the whole step ("retained PM4").**
- **Sources:** `ed040966d`, `a97e48b0f`, `8112c0222`, `b85604518`, `558ad7691` (PR #527, Jul); reference doc in https://github.com/warpfront/hipfire/pull/546 (merged); `beta` `changelog.d/qwen4-gfx1201-engine-scope.md`.
- **Their figures (gfx1201):** 1.15-1.19x over HIP graphs. On the 35B, the plain HIP route ran at 119.0 tok/s against 151.9.
  The parts: waits derived from which buffers each kernel touches, +2.3 %; 201 redundant cache acquires removed, +1.2 %; trimmed cache flush and invalidate actions, +2.1-2.6 %; invariant register state kept, +0.6 %.
  Their `two-queue` test (`3d88ea279`) lost at every width: about 0.4 tok/s per cross-queue barrier, already net negative at one parallel phase.
- **Output:** exact.
- **Ours:** Radiance owns submission, so not ours to build. STATUS Later 4 cites only hipfire's kernel-argument figure.
- **Fit: medium**, as an upstream question: which cache acquire and release does each chained AQL packet carry? Don't split a step over two queues.

**H11. One buffer descriptor a matrix, extended to the residual and output-layer GEMVs.**
- **Source:** `a7b4491bc`, `abebe9d7d` (PR #527).
- **Their figures:** +0.6-1.0 %. Not used on the 96-VGPR gate and up, where the conversion spilled.
- **Output:** exact.
- **Ours:** already a candidate (mined.toml `took`).
- **Fit: medium.** The refinement: leave a kernel alone when it sits at the VGPR edge.

### Measured nulls on gfx1201 (don't start here)

| What | Their result | PR |
|---|---|---|
| `s_prefetch_data` on expert decode | dead (-0.26 to +0.46 %): VGPR 72 to 96, occupancy 71.6 to 51.0 %; weights 61-76 % L2-resident; an earlier +3.78 % "did not replicate" (cross-build phantom) | #505 |
| 128-byte-aligned layout, scales apart | DRAM misses identical (17,505 vs 17,505); +4.7 % at 8.5 MB is noise in the model, -12.5 % on gfx1100 | #503 |
| Fewer VGPR for occupancy | at 96 VGPR the kernel is already at 16 waves a SIMD, the most; 152.4 vs 152.8 tok/s | #502 |
| dp4a (int8) gate and up on 4-bit weights | -1.52 %; needs a quantize launch, and the kernel is memory-leaning | #488 |
| Two rows a block in gate and up | -2.9 %: activations already L1-hot, 8 accumulators cost occupancy | #489 |
| DPP reductions in the DeltaNet update | kernel -9 %, served 0 % (4 % of the step) | #500 |
| RoPE spread over 32 waves (DeepSeek) | 4.4x on the device, +0.045 % served | beta investigation, occupancy bundle |
| Block scale applied after an 8-value dot | fewer instructions, slower, and only 44k of 182k outputs equal | beta investigation, e8 decode screen |
| `hc` mix computing four streams a thread | 0.998x: 16 blocks instead of 64 | beta investigation, hc vec4 |
| FP8 dot4 and FP8 WMMA | 0.93-0.97x served despite bench wins | #153 (`7fca62df7`) |
| CPU computing missing experts (4-bit, 16 threads) | int8 arithmetic neutral; bound by reading host-mapped weights at about 26 GB/s; batching raised it 31.4 to 49.2 tok/s, still below the PCIe route at 64.3 | #858 |

### Card and system facts they measured

- **`perf_level=high` pins the R9700 at 2,350 MHz,** where auto reaches 2,838-3,260: 14-17 % slower decode (`3f882195f`, PR #489; PR #546 doc). Check which level our serve runs at.
- **ECC:** ZINC claims +9 % with `amdgpu.ras_enable=0` (Vulkan, via PR #489). hipfire's faster reference board runs UMC ECC on (PR #546). Our 639 GB/s is the 640 GB/s spec, so no tax shows. Not worth a reboot.
- **Unverified, via ZINC (PR #489):** kernel 6.17's SMU interface mismatch caps the clock at 2,200 MHz; check `dmesg | grep -i smu`. PCIe ASPM `performance`: +10.8 % dense decode, 0 % on MoE.
- **HIP 7.17's SLP vectorizer spilled the few-row bf16 GEMVs** (228-1,932 bytes of scratch). They build that file with SLP vectorization off (`beta` `changelog.d/qualify-hip717-gfx1201.md`). Re-check spills after any compiler move.
- **Occupancy against bandwidth on gfx1201:** 587, 507 and 277 GB/s at 32, 16 and 8 waves per CU, on a simple 1-wave-a-row GEMV (`autoresearch/levers/gfx1201.md`, PR #489). L2 hit rate 64-78 % on decode kernels; the MALL is 64 MB, so a bench working set of 2-16 MB measures cache (`7c3485ad4`).
- Achieved copy peak 611.8 GB/s and warm DRAM latency 205.9 ns on their R9700 (`792d5a3fa`, `db5e1efd0`).

## project-maya (mw00/project-maya)

**What was scanned.** Default branch to `3e56899` (24 Dec), 106 commits past our read (`53cb580`, 20 Dec); its AMD docs (`AMD_EXPERT_KERNELS.md`, `AMD_RDNA4.md`) have not
changed since. Every commit is from the last 12 months (the repository starts 7 Oct). All 1,317 PR heads fetched: 607 merged (by ancestry or a `#N` in a
subject, so a loose count), 311 open, 399 closed. All titles scanned (189 name AMD, HIP, WMMA or a card); messages of about 20 AMD and drafting PRs read,
five diffs skimmed. Maya is mostly CUDA, with HIP ports; its `qwen4moe` engine is this model family (hc, GDN, MTP), but its AMD tuning is gfx1100 and gfx1151.

### Ideas

**M1. On gfx12, load only the lane's own half of each WMMA operand row.**
- **Sources:** `2589293` (merged, 19 Dec, nemochonk); https://github.com/mw00/project-maya/pull/1758 (`c30687b9`, open): fixed-index `v_cndmask_b32` in place of a variable index.
- **What it does:** a gfx12 wave32 WMMA takes 8 of each 16-value row per lane. Picking those 8 with a lane-dependent index compiled into 2,880 selects around 32 WMMAs, and twice the LDS reads.
- **Their figures (R9700):** 32K prefill 690 to 1,318 tok/s (f16), 476 to 677 (q8); same operand bits.
- **Output:** exact.
- **Ours:** already done. `g4r_wmma.hip` decodes straight into each lane half's 8 values.
- **Fit:** none to do. Useful when reviewing any new WMMA code: count `v_cndmask` in its ISA.

**M2. A verify kernel whose sums differ from the one-token kernel changes the text.**
- **Source:** https://github.com/mw00/project-maya/pull/1344 (open, 29 Nov).
- **What it does:** the multi-row IQ4_XS kernel's sums depend on the kernel's shape. In 5-7 windows of about 100-150 a row differed by a few hundredths of a logit (0.43 at most), and the prose prompt's 57th token changed.
  Running the one-token kernel for each row restored plain decoding's tokens, at the same speed (101-104 tok/s, RTX 5080).
- **Output:** exact once fixed.
- **Ours:** see H3.
- **Fit: high.** Our `iq4_xs` and `iq4_nl` dense rows (`IQ4DOT`) and the output layer are the first to check.

**M3. One persistent launch for the one-token dense GEMVs that share an input.**
- **Source:** https://github.com/mw00/project-maya/pull/1413 (open, 30 Nov, CUDA sm_80).
- **What it does:** each row is bit for bit the separate kernel's.
- **Their figures:** decode 39.8 to 43.9 tok/s; KL 0 over 32K-token texts.
- **Output:** exact.
- **Ours:** H1.
- **Fit: medium-high.** It needs room in LDS for the staging ring (theirs used up to 160 KB, which we lack: 64 KB).

**M4. Measure the cost of each window size online and size drafts to maximise tokens against cost.**
- **Source:** `3ac98ae` (merged, 21 Dec, `src/spec/draft_policy.cpp`).
- **What it does:** a decayed least-squares fit of round time `c0 + c1 (rows - 1)` for each context band, with cold-read spikes clamped. Each window size is weighed by
  committed tokens less λ times its time, λ being the running tokens per ms (Dinkelbach), in place of tokens over time.
- **Their figures:** none stated.
- **Output:** exact (depth only).
- **Ours:** new. H2 is the static form of the same idea.
- **Fit: medium-high.** Radiance's depth rule is upstream code; we can measure a table and set the switches by it.

**M5. Wave32 IQ expert GEMV built for RDNA.**
- **Source:** https://github.com/mw00/project-maya/pull/1465 (`bfe09645`, closed, 2 Dec).
- **What it does:** activations read from L1 with no LDS copy, and only a 1-4 KiB grid table in LDS "to keep L1 for the weights". 8 or 16 lanes a row, chosen as exact divisors of the sub-block count so no lane idles.
  The down projection keeps its input in fp16 and uses `v_dot2_f32_f16` (every IQ1-3 grid value is exact in fp16).
- **Their figures:** 2.2-3.1x over their generic kernel on an RX 7900 XT.
- **Output:** exact for the weights; the activations rounded to fp16, so near-exact.
- **Ours:** our int8 experts round activations to int8 anyway. "No idle lanes" is the same lane problem as NEW-KERNELS section 7 (K 768 keeps 75 % of lanes busy).
- **Fit: medium**, for the untuned `iq1_m`, `iq2_xxs` and `iq2_xs` decode.

**M6. Warp sums on DPP and `permlanex16` in place of `ds_bpermute`, in the same xor order.**
- **Source:** https://github.com/mw00/project-maya/pull/1164 (closed, 22 Nov).
- **Their figures:** +1.6 % served (three RX 7900 XTX); same bits.
- **Ours:** already have it (`r4d_common.h`). Nothing to do.

**M7. Keep a rejected draft when the next drafts match the target's picks ("FLy", arXiv 2511.22972).**
- **Source:** https://github.com/mw00/project-maya/pull/1645 (closed, 8 Dec).
- **What it does:** keeps the first rejected draft if the next w drafts match and the draft is within the target's top 8 and at least 0.02 of the top probability.
- **Their figures:** none stated.
- **Output:** lossy; it changes the answers.
- **Fit: low.** It is outside an error budget near zero.

**M8. A verify window split into two halves on two streams,** one computing while the other waits for the CPU's experts.
- **Source:** https://github.com/mw00/project-maya/pull/1630 (closed).
- **Their figures:** none stated.
- **Fit: low.** hipfire measured cross-queue overlap losing on gfx1201 (H10).

## Lessons this contradicts or updates

- **NEW-KERNELS section 7, "Don't split K for narrow int8 decode":** true where the grid fills the card. hipfire #1349 won 1.44x by splitting K where the grid gave under 2 waves per CU. Narrow the rule to that case.
- **LESSONS, "A form that needs more registers usually loses":** confirmed on gfx1201 (#505: `s_prefetch_data` added 24 VGPR and lost occupancy; #489: NUM_ROWS=8 cut occupancy, -9.5 %). Refinement from #502: at 96 VGPR a wave32 kernel already has the 16 waves a SIMD the hardware allows, so cutting below 96 VGPR buys no occupancy.
- **NEW-KERNELS section 7, staged activations "part of a 14-30 % gain on sparse expert decode" (saber, ktq):** gfx1201 evidence points the other way when many waves stage the same vector: hipfire's no-LDS gate and up won bit-exact, while its D3 x-staged form lost 3.5 % and ZINC's lost 13.8 %. It depends on how many waves copy the same activations.
- **mined.toml, hipfire `read = "c1061ff"`:** that is `master`; the work is on `beta` (`8c33317`, 24 Dec). The next read should start from `beta`, and `next` should add `changelog.d/*gfx1201*` and `docs/investigations/*gfx1201*`.
- **STATUS Later 4 (kernel arguments in VRAM, hipfire 3.0-3.3 %):** hipfire's bigger launch lever on gfx1201 is replaying a whole step from its own command buffer (1.15-1.19x over HIP graphs). The kernel-argument figure is one part of that.
- **24 Dec lead from Strata, "the CPU computes most of the missing experts":** on a 16-thread gfx1201 host, hipfire's CPU route (49.2 tok/s) stayed below the PCIe route (64.3), bound by reading host memory at about 26 GB/s, not by arithmetic (#858). On our 4 cores, expect worse. Time one expert first, as planned.
- **Our 13 Dec "gate and up in one launch lost 0.4 %":** consistent with hipfire's projection that the shared pair is worth about 1 % (H1). A small expected gain, so it needs a careful served test.
- **LESSONS, "GPU counters read 0 at manual":** consistent. hipfire: `profile_standard` turns on the counters, auto and high give zeros (`b383bd8a5`). Add that `high` also under-clocks the R9700 (S1 above).
- **Rule 5 (only the server accepts):** more cases. DeepSeek's RoPE was 4.4x faster on the device and +0.045 % served. hipfire's "+3.78 %" `qkvza` prefetch was a cross-build phantom (#505).

## Not read

- hipfire: most diffs; `.agent-memory` notes that live only on PR branches; the 2,186 `beta` commits except by subject, gfx1201 changelog and the investigations named; PR review discussion and descriptions (no API, and WebSearch not tried); its NPU, CDNA, Windows and DFlash2-quantiser work.
- maya: CUDA-, Intel- and Metal-only PRs; all but five diffs; `docs/qwen4moe/*` beyond a search for RDNA4 (nothing gfx1201-specific); the 2.2-3.1x claim in M5 is from a code comment, not a measured PR body.
- Clones are at `~/prm/warpfront__hipfire` and `~/prm/mw00__project-maya`, both under 3 GB.
