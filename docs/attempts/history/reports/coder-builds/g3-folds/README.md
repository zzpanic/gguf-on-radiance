# G3 + G6: fold and load-flag patches for Coder decode (plan items B5, B4, B3, B8, B13)

Six commits in the plugin only (no Radiance file, no serve config, no weights), each behind its own switch,
off by default and read once when the model builds. Nothing here has run on a GPU. Not pushed.

| # | commit | item | switch | what it does |
|---|---|---|---|---|
| 1 | `e0ad4fb` | B5 | `Q4G_FOLD_REGROUP=1` | ssm_out reads the delta net's output in its own head order, so `q4g_ssm_regroup` is not launched |
| 2 | `c075252` | B4 | `Q4G_FOLD_SHACT=1` | the shared expert's `act_mul` is computed in its down GEMM's staging (one launch, not two) |
| 3 | `186902c` | B3 | `Q4G_FOLD_SILU=1` | the routed experts' `silu_mul` is computed in the expert down kernel's staging (one launch, not two) |
| 4 | `188497f` | B8 | `Q4G_NT_MOE=1`, `Q4G_NT_DENSE=1` | expert and dense decode weight reads hinted non-temporal (`th:TH_LOAD_NT`) |
| 5 | `d4aab4d` | B13 | `Q4G_FOLD_SHGU=1` | the shared expert's gate and up GEMMs in one launch (works with B4: the shared arm goes from four launches to two) |
| 6 | `b761290` | none | `Q4G_FOLD_TYPES=...` | narrows the weight types B3, B4, B5 and B13 take (default all six; see "iq4_nl" below) |

## Two versions

- `patches/` and `g3-folds.bundle`: on the expert-i8 bundle (B2, B1) plus g2-dense (B6), as the brief asked.
  The bundle holds branch `g3-folds` from `b4fdbf7` (with copies of those five commits, so it needs only b4fdbf7):
  `git fetch /path/g3-folds.bundle g3-folds:g3-folds`.
- `patches-g9/` and `g3-folds-g9.bundle`: the same six commits rebased onto **g9-stack `f80d05e`**, branch
  `g3-folds-g9` (needs f80d05e; commits 9ac45bc, f941ab8, ea2546d, ca4aa4f, 8059f4c, e891b9b in the table's
  order). Use these for the stack. Two commits conflicted with B10 (the iq2_s super-blocks,
  `16bedf9`) and are resolved: B3 and B8 launch B10's kernel type (`lt`) where B10 does, `Gg<GG_IQ2_S2>::load` takes
  the same non-temporal switch as the other types, and the fold launcher takes B10's type for the silu and plain
  forms. B10's iq2_s experts are gate_up weights here; the routed downs (iq4_nl, q2_0, K=640) never take B10's layout.

## Why the output is the same bits

- **B5.** Each staged x piece is read from the address `q4g_ssm_regroup` would have copied it from, as the same bf16
  value, then staged, decoded and summed exactly as before. Only ssm_out layers of a plugin type change (q4_K, iq4_xs,
  iq2_s, iq3_s, q2_0, iq4_nl); q6_K and q5_K layers keep the regroup.
- **B4.** The staging computes `act_mul`'s bf16 value, libr4d's formula: `a = bf16(g / (1 + expf(-g)))`,
  `y = bf16(float(a) * u)`, then the GEMM runs on it unchanged.
- **B3.** The staging computes `silu_mul`'s bf16 value, libr4d's formula: `y = bf16((g / (1 + expf(-g))) * u)` with the
  gate in the first half of each `[gate | up]` row, then the down GEMM (gemv or the int8 kernel, with and without
  `Q4G_I8_TRI`) runs on it unchanged.
- **B13.** Work items `[0, ipe)` are the gate's row groups and `[ipe, 2 ipe)` the up's; each is staged, summed and
  written exactly as its own `gemm_nt_ggml` decode launch at the same M (the same kernel body, the same row
  grouping, the same prefetch form). Taken only to 16 rows, inside the decode kernel's band (48).
- **B8.** The same loads from the same addresses with a cache hint; nothing else changes.
- The order of sums never changes. Everything is built with `-O3 -ffp-contract=off`, as libr4d is.

Both formulas are from the public fork (elestril/radiance, not 2.9.0). **Host check before trusting B3 and B4**: in
2.9.0, `libr4d/r4d_model_bf16.hip` (`silu_mul_body`) and `libr4d/r4d_encoder_bf16.hip` (`act_of`, `act_mul_kernel`)
must still read as above, and the GateQuant bf16 path must still issue `silu_mul` over `[gate | up]` rows. If 2.9.0
uses `__expf`, another rounding, or a fused act, B3 and B4 will differ from H0 and the sitting drops them.

## Risks the sitting settles

- **iq4_nl.** The plugin's iq4_nl rows are prompt-side (priority 31); the stock decode rows (58) may serve plain
  iq4_nl decode GEMMs in the dev build. A fold on an iq4_nl layer moves that layer to the plugin's kernel, which may
  sum differently. If B3, B4, B5 or B13 fails the H0 match, rerun it with
  `-e Q4G_FOLD_TYPES=q4_K,iq4_xs,iq2_s,iq3_s,q2_0`. The same holds for any type the stock rows serve in the dev build.
- **The arch was not compiled here** (no 2.9.0 SDK in the cloud). It assumes `RAD_OP_OPT(b, op, params, weights, n)`,
  `rad_op_declared`, `rad_op_resolved`, `weight_enc`, `ggml_type_of`, and `LinearQ`'s fields `w`, `plain_bf16_view`,
  `viewed`, `iqr`, `op_q`, `i8_rot` (B13 uses the same ones `rad_block_attn_gated_q.h` uses). A build error here is
  a name to fix, not a design problem. The plugin side (`q4g_plugin.cpp`, schemas, shapes) was checked against the
  fork's ABI headers with a stub: 29 kernel rows, 5 schemas.
- **B8 with `Q4G_I8_PIPE` or `Q4G_I8_WIDE`.** Those trials keep normal loads; NT applies to the default and EARLY/TRI forms.

## Compile check (gfx1201, ROCm 10.1 image, device only, `-O3 -ffp-contract=off -std=c++20 -DQ4G_I8`)

- g3-folds head: all **220 of 220** existing kernels compile to the same instructions as before the series (with
  every switch off, the server launches only those). 510 new kernels.
- g3-folds-g9 head against g9-stack f80d05e: all **254 of 254** existing kernels (B10's included) compile to the
  same instructions; 538 new kernels (the 510 above plus B10's iq2_s super-block type in the silu and NT forms),
  no VGPR spills, no scratch. Table: `kernel-counts-g9.txt`.
- **No VGPR spills and no scratch in any new kernel.** SGPR spills (to VGPR lanes, not memory) are 0 to 28 in the
  B13 forms, up to about 10 more than the plain kernel (the fold kernels take a larger argument block).
- Full per-kernel table: `kernel-counts.txt` (vgpr/sgpr, base twin, spills, scratch).

VGPRs against the kernel each form derives from:

| form | kernels | VGPR | change from base |
|---|---|---|---|
| B13 pair (q4_K, iq4_xs, iq4_nl, iq2_s, iq3_s, q2_0) | 42 | 60 to 216 | -1 to +2 |
| B4 act (dense gemv) | 48 | 62 to 216 | 0 to +1 |
| B3 silu, gemv (expert down at M >= 3 or without Q4G_I8) | 48 | 61 to 216 | 0 to +1 |
| B3 silu, int8 expert down (iq4_nl 96/100 chained, q2_0 93/97) | 4 | 93 to 100 | +20 to +21 |
| B3 silu with TRI (iq4_nl 100/104, q2_0 102/106) | 4 | 100 to 106 | +20 to +21 |
| B5 regroup | 66 | 61 to 216 | -1 to +25 (iq2_s at rpw 2) |
| B8 NT, gemv and int8 | 66 + 20 | as base | 0 |
| any form with B8's NT added | | as without NT | 0 |

The +20 on B3's int8 forms is the gate and up staging; 96 to 106 VGPRs is over the base 75 to 86 and may lower how
many waves fit a SIMD, so the sitting's speed numbers decide B3. B13's q4_K form at M = 1, 2 is 62 VGPR (base 61).

## Lines for the sitting

`switches-g3.conf` holds the lines for `coder-builds/g9-host/switches.conf`, replacing the B5, B4, B3 and B8 TODO
lines and adding B13. The fold switches have no kernel bench (the plain ops' benches don't reach the folded ops), so
the serve check against H0 is their check; each has an `expect` line from the arch's own log, so a build that didn't
take the fold is not counted as one. B8's lines run moe_bench and gemv_bench, which reach the NT forms through the
server's own entry points (`Q4G_NT_*` is read when the plugin loads).

Log lines to expect at build, one per layer:

- `radiance: layer N: Q4G_FOLD_REGROUP: ssm_out TYPE reads the delta net's order (one launch)` (or `keeps the regroup`)
- `radiance: layer N: Q4G_FOLD_SHACT: shared down TYPE computes act_mul in its staging (one launch)` (or `keeps act_mul`)
- `radiance: layer N: Q4G_FOLD_SILU: routed down TYPE computes silu_mul in its staging (one launch)` (or `keeps silu_mul`)
- `radiance: layer N: Q4G_FOLD_SHGU: shared gate TYPE, up TYPE run as one launch` (or `keep two launches`)
- `q4g: Q4G_NT_MOE=1: expert decode weight reads hinted non-temporal` (once, and the same for `Q4G_NT_DENSE`)

## Why the gemv body moved to `q4g_gemv_body.inc`

The folds need the gemv body in a second kernel (`gg_gemv_x_kernel`). Moving it into a shared inline function
changed register allocation in 108 of the 220 existing kernels, so the body is instead `#include`d into both
kernels: the existing kernel's text is the same, and it compiles to the same instructions.
