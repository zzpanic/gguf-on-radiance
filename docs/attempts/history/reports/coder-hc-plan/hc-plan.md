# Coder hyper-connection (hc_read) speed-up: plan for the workers (12 Dec 2026)

Research only. Nothing was run on the maintainer's machines. Radiance 2.9.0 source could not be read from
the cloud session (Codeberg's source pages are closed to it), so the code pointers below are from
upstream **2.6.0** as carried in drwolfen/qwen3.8-flash-next-r9700-radiance (v3.0.0), plus
mainlobelabs/mainlobe-rdna (fork of 1.10.0, `mainlobe/HCREAD.md`). **Step 0 checks them against
`~/source/radiance` (acd90986, v2.9.0) before anything is built.**

## Why the Coder's hc is slow

The Coder's connection mixing matrices (`input_mix_weight_{down,up}`) are **bf16**: they are float
tensors in the GGUF, passed through by tools/skeleton.py, and the E4M3 re-encode the stock recipes
use (`hc8m`) was skipped on purpose to keep the GGUF's weights unchanged. In 2.6's
`libr4d/r4d_hc_bf16.hip` every fast decode form of `hc_read` is gated on E4M3 (`f8`):

| Form | 2.6 condition | What bf16 gets instead |
|---|---|---|
| preloaded norm prologue (`hc_read_a_kernel<true,4,10>`, `HCP/PER`) | `pre_per = f8 && hc == 4 ...`; body `static_assert(F8, "only the E4M3 dot reads N in natural order")` | `hc_read_a_kernel<false>`: ~10 dependent load waits before the first weight byte (upstream's note: 6.7 of 18.7 us of kernel A) |
| A+B in one grid (`hc_read_fused_kernel`, <= 8 rows) | `fuses = f8 && hc == 4 && ...`, body hard-codes `<true>` | two dependent launches, W_up only requested after A ends |
| decode forms G/S (1-16 rows) | inside `fuses` | not available |
| write folded into the read (`hc_read_aw_kernel`, RADIANCE_HC_WRITE_READ) | `pre_shape = f8 && ...`; `static_assert(F8, "the write-fused prologue is the E4M3 form's natural-order N")` | separate `hc_write_kernel` launch in front ("unfused pair"), even though the plugin turns write-read on |

So a Coder read is about 3 dependent launches with a latency-bound prologue and twice the bytes
(13.1 MB a connection instead of 6.9 MB). The speed twin (stock E4M3 mixes) measured hc +1.0 ms a
step lower (kernel session, 11 Dec).

The E4M3 restriction is only about **where N sits in LDS**: the bf16 dot (`wave_dot_swz`) reads N
transposed per 256-element chunk, the E4M3 dot in natural order. The values and the summation order
are the same, so a bf16 version of each form can be **byte-identical** to today's bf16 path if it
stores N swizzled. No KL gate is needed for items 1-3; T=0 text must not change.

Shapes at the maintainer's serving point (max-num-seqs 1): MTP depth 1 = verify of 2 rows on ~97 trunk
reads + ~3 one-row reads in the draft head, ~100 reads a step; depth 0 = ~97 one-row reads.

## Worth porting (ranked)

1. **bf16 preloaded prologue.** Instantiate `hc_read_a_body<false, 4, 10>`: issue all 40 `h` and
   40 norm-weight loads a thread at once (as the E4M3 branch does), then store N into `sN` in the
   swizzled order `wave_dot_swz` expects instead of natural order. Same sums, same order.
   Estimate **-3 to -5 us a read, -0.3 to -0.5 ms a step**.
2. **bf16 write-fused read** (`hc_read_aw_kernel` with F8=false): the same preload plus the write
   prologue, N stored swizzled. Removes `hc_write_kernel` and its launch on 96 connections.
   Estimate **-2 to -4 us a connection, -0.2 to -0.4 ms a step**.
3. **bf16 A+B one grid** (`hc_read_fused_kernel` with `hc_read_a_body<false,...>` and
   `hc_up_mix_body<RG,false,...>`; RPT is 1 for bf16 via `hc_up_rpt`). Removes one dependent
   launch and lets W_up stream under A. Estimate **-2 to -4 us a read, -0.2 to -0.4 ms a step**,
   least certain: mainlobe measured its one-launch form level at 2 rows and slower at 4 on 1.10.

Together, estimated **-0.7 to -1.3 ms a step**: roughly 57 -> 60-62 tok/s without MTP and
70 -> 73-75 with MTP depth 1. Not measured. mainlobe's windows showed micro-benchmark gains do not
carry 1:1 into the engine (its "fast form" model was 3x off and lost 22 % in the engine).

## Not worth porting now

- mainlobe `RADIANCE_HC_AUTO`: a row-count table over 1.10's split / one-launch forms; upstream's
  fused grid and forms G/S (2.6+) supersede it, and all of it is E4M3-only.
- mainlobe `RADIANCE_HC_LATE_NORM`: measured -5 to -7 us a read at 1-6 rows and -1.4 to -1.9 % a
  step at 1 user on 1.10, but not byte-identical (needs the KL gate) and most of its gain is the
  same latency item 1 removes bit-exactly. Revisit after item 1 is measured.
- mainlobe fast per-row form (`launch=2`): measured slower at every row count, +22 % ms/step.
- drwolfen dead `.plain.q8/.plain.s8` buffers: VRAM only, no speed. Worth a look later only for the
  prompt-batch-4096 item (96 MiB headroom), if the GGUF arch never reads the plain int8 codes.
- drwolfen `fmaf` accumulators: rounding change, no measured speed.

## Alternative the maintainer set aside

Re-encode the mixing matrices E4M3 (stock `hc8m`): every fast form for free and half the bytes,
likely at least the twin's 1.0 ms. Changes stored weights; skipped before for that reason.

## Route: inside the plugins (the maintainer's choice, 12 Dec)

Stock Radiance stays untouched. No block copy should be needed: `hc_read` and `hc_write_read` are
named ops resolved through kernel rows (2.6 `libr4d/r4d_rows.cpp`: `hc_read_bf16`, `hc_read_e4m3`,
`hc_write_read_e4m3`, all `R4D_PRIO_ONLY`), and docs/PLUGIN.md says between plugins "the first plugin
in `server.kernels` order with any matching kernel supplies it". So:

- Add rows to `plugins/q4g_kernels` for op `hc_read` (and, for item 2, `hc_write_read`, which has no
  bf16 row in stock 2.6) with constraints narrowing them to bf16 mixing matrices, hc 4, n 2560,
  lowrank 320, and the decode rows they serve (1-8). Keep `q4g_kernels` ahead of libr4d in
  `server.kernels` (check serve/coder*.yaml).
- Copy the needed parts of 2.9.0's `r4d_hc_bf16.hip` into the plugin, as was done for the ds41 /
  ggml kernels, with `LICENSE.radiance` and a THIRD_PARTY.md line. For rows the new forms don't
  serve (prefill, more than 8 rows), either let the stock row take them (if constraints by M split
  the op across plugins: check how M constraints are resolved) or call the copied stock launcher.
- Check how `qwen4exp_gguf` declares the write-read today for bf16 (`declare_wread`, on by default;
  `RADIANCE_HC_WRITE_READ=0` turns it off) and whether it silently falls back to hc_write + hc_read.

## Steps for the workers (GPU exclusive; production need not be restored)

0. In `~/source/radiance/libr4d/r4d_hc_bf16.hip` (v2.9.0) check the four conditions in the
   table (`pre_per`, `fuses`, `pre_shape`/`aw`, the two `static_assert(F8 ...)`). If 2.9.0 already
   serves bf16 in any of them, drop that item. Also `--profile-ops` 60 steps at depth 0 and 1 to
   confirm which hc kernels run (expect `hc_write_kernel`, `hc_read_a_kernel<false>`, an up-mix).
1. Item 1 first. Gate: `r4d_selftest --case hc_read_*` byte-identical to `hc_read_a_kernel<false>`
   at 1-8 rows, hc 4, n 2560, lr 320, bf16 mixes; `--perfhc` us a read before/after at 1, 2, 4 rows.
2. Engine A/B on the Coder: greedy T=0 text identical to the build before, ms/step at depth 0 and 1
   (tests/mtp_bench.py), three runs each.
3. Item 2, then item 3, each with the same two gates. Keep each as its own commit.
