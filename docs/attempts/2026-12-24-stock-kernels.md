# 24 December 2026: our own kernels for the Coder's stock parts

The maintainer's ask: plugin kernels for the three parts of a Coder decode step that still run on Radiance's own kernels, hyper-connections, linear attention with
its regroup, and the small bf16 matrices, with the same bits as stock first, ready for the card's queue. Branch `claude/project-thread-1cf2oc` of the private
repository, on `card-20261224` (the PC's merge of the kernel, injection and drafting pushes).

**Nothing here has run on a card.** New this round: the cloud can read Radiance's own source. Codeberg is closed to it, but Pearcenator/RadianceTP4-Lab on GitHub
merged upstream 2.13.0 as `eab4949`, whose second parent is `fdf733d9`, "Radiance 2.13.0". `tools/manifest.py check --radiance` against that commit passes for all
47 copies, so it is the same source our copies came from. Device code was compiled for gfx1201 with clang 18 and a stand-in `hip_runtime.h` (no package installed;
clang 18 lacks two of clang 20's builtin names, so the fence is a full one there and register counts are a first look). Both host sides parse against the real
2.13.0 headers.

## Where stock's time goes, read in its source (24 Dec, calculated)

Outcome: Hyper-connections are already at their byte floor, so only launches are left to win with the same bits; the regroup is 36 launches; the small bf16 rows are launch cost with no exact fold

The Coder, one request, two token rows (the v0.1.5 trace of 23 Dec, `SHORTCUTS.md`).

| Part | Traced, ms | What stock runs a step | Floor | Same-bits room |
|---|---|---|---|---|
| Hyper-connections | 1.46 | form G: `hc_write_kernel`, then A' (the norm and down product, 80 blocks), then B3 (up product and mix), about 100 connections | 1.27 GB of bf16 mixing weights, 2.0 ms at 639 GB/s | the trace is under the byte floor because both matrices load before each kernel's wait, behind the one in front. Bytes can't shrink with the same bits, so the room is launches: `hc_write` is one in three, about 100 a step |
| Linear attention | 0.75 | `gdn_conv_recurrent_update` (one launch a layer, 32 workgroups), then our `g4r_ssm_regroup` | about 0.35 (state read and written) | the regroup's 36 launches; the update itself uses half the card's compute units (one workgroup a head) |
| Small bf16 | 0.39 | `gemm_bf16_nt_m64`, chained, about 50 launches (`ssm_ab` 36, `qsa_qk`, `ple`) | 0.20 | none exact: its sums follow a tuned split, so a fold elsewhere sums in another order |

The 0.9 ms the inventory gave hyper-connections assumed a floor below the bytes; with the bytes counted, what is left there is about 0.3 ms of launches. Halving the bytes
needs 8-bit weights (`RADIANCE_HC_QUANT_E4M3=1`, lossy, already in the queue).

## Two folds, same bits (`G4R_HC=4`, `G4R_GDN_RG=1`) (24 Dec, written)

Outcome: Written and compiled for gfx1201, not run: about 100 and 36 launches fewer a step, 0.3-0.6 ms expected together (2-4 %)

| Switch | What | Why the bits are stock's | Registers (clang 18) | Expected, one request |
|---|---|---|---|---|
| `G4R_HC=4` | 2.13.0's form G copied (`g4r_hc.hip`), with `hc_write` folded into A' and B3. A' makes h' = bf16(h + inj_prev x y) in registers before the norm; B3 makes it for its own channels, mixes with it and writes it into h | the same multiply, add and rounding as `hc_write_kernel`, on the same values; every load of a wave comes before its stores (one 16-row tile); falls back to the three launches where the old and new gains share a buffer | A' 122 at 2 rows (unchanged), 157 at 4 (121), 244 at 8 (153); B3 137 (129); no spills. Five waves a SIMD is all the grid needs | 0.2-0.4 ms |
| `G4R_HC=5` | the copy without the fold, for the byte check | it is stock's text | as stock | 0 |
| `G4R_GDN_RG=1` | 2.13.0's fold of the convolution and the update copied as op `g4r_gdn_conv_recurrent_update` (`g4r_gdn_ru.hip`), storing value head hv at the head the regroup moves it to; `qwen4exp_gguf` issues it on pure decode steps and skips the regroup | only the store address changes; `tests/stock_folds_check.py` proves the map is the regroup's for every head count to 128 | the same as stock's own file under the same compiler, instantiation for instantiation | 0.05-0.2 ms |

Not on by default; with both unset the plugin's rows and the step are what they were (the new op is declared but nothing issues it).

## The small bf16 matrices (24 Dec, calculated)

Outcome: No same-bits kernel: the gap is about 50 chained launches, and the only fold that removes one sums in another order

`gemm_bf16_nt_m64` reduces its split-K slices in a fixed order, but the split itself comes from Radiance's tuning, so another kernel can only match it by running the same WMMA
sequence at the same split, which would mean 16 times the weight reads in a fused place. The lead, lossy in the "order" sense: compute `ssm_ab` (two dot products of 2560
a head and token) inside the update's prologue, which already has a workgroup a head; it removes 36 launches, about 0.1-0.15 ms, and needs KL beside a harmless change.
Not written.

## The PC run plan (24 Dec, planned)

Outcome: Planned, not run: six steps, the expected result of each written before it runs

One job on the card at a time (`tools/card.sh`), in a worktree, a new build directory. Stop on any byte that differs from stock's: that is a bug, not a result.

| Step | Run | Expected | Stop or change course if |
|---|---|---|---|
| 0, no card | `tools/check.sh` | all pass, "stock-kernel folds keep the bits" among them | |
| 1, build | the full release build of this branch; `tests/chain_check.sh`, `tests/so_tests.sh`, `tests/claims_check.sh`; `tools/profile/kernel_static.py` | with every new switch off, every checksum the `card-20261224` build's; claims as `claims.expected` (29 rows, `g4r_inject`'s added too); the copied update kernels at stock's registers (207, no spill, by Radiance's note) | a checksum moves; the copy spills where stock doesn't |
| 2, hc bytes | `tests/hc_bench.sh 2560 4 320 200` | HCG0 and HCG every byte libr4d's at 1, 2, 4, 7 and 8 rows, every q form, both ops; rows check "same". Time: HCG0 within 3 % of libr4d, HCG lower by about one launch (2-5 us at 1-2 rows) | any byte differs (HCG0: a copy error; HCG only: the fold) |
| 3, served bytes | greedy, the standard texts, same build: `G4R_HC=4` against unset, then `G4R_GDN_RG=1` against unset, each with `RAD_R4D_TRACE=1`; `tests/kld_decode.py collect` for each arm, then `direct`  | replies token for token the same and KL exactly 0; the log names `g4r_hcg_write_read` and `g4r_gdn_conv_recurrent_update`, and no row refuses. A decode step's trace: 96 or more fewer `hc_write` launches, 36 fewer regroups | any token or logit differs; a refusal |
| 4, served speed | `tools/ab/ab.sh`, one switch an arm against unset, one and two requests | `G4R_HC=4` 0.2-0.4 ms a step faster; `G4R_GDN_RG=1` 0.05-0.2. Both together about the sum | a gain over 0.6 (hc) or 0.25 (regroup): a bug; no gain: the launches were hidden, so record it and take the switch out |
| 5, stacked | the winners with the queue's other exact winners | the same bits as those winners alone, times adding | not the same bits |

`G4R_HC=4` serves bf16 mixing matrices only: with `RADIANCE_HC_QUANT_E4M3=1` stock's own E4M3 forms serve, so the two arms don't mix. `G4R_GDN_RG=1` works with `G4R_GDN_F16=1`
(the copy keeps the f16 state forms).

Next if they win: A' and B3 in one grid (aiter #9307's design; stock has it for E4M3 only), and two workgroups a head in the update.
