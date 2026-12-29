# G2: dense rows for Coder decode (plan item B6)

Three commits on b4fdbf7 (local branch `g2-dense`, not pushed), in `patches/`:

1. `0001` B6 step 1, switch `Q4G_GV_EARLY=1`: a dense decode block's first loads issue together.
2. `0002` B6 step 2, switch `Q4G_GV_NEXT=1`: each weight load group after the first is loaded before the group in front of it decodes (double-buffered, the B2 idea for dense rows).
3. `0003` `tests/gemv_bench.cpp` and `tests/gemv_bench.sh` (copies in `tests/`).

The same three commits are in `g2-dense.bundle` (branch `g2-dense`, head ce2b8ff, needs b4fdbf7): `git fetch /path/g2-dense.bundle g2-dense:g2-dense` in a clone that has b4fdbf7. Or apply with `git am patches/*.patch` on b4fdbf7. Only `plugins/q4g_kernels/q4g_kernels.hip` changes in the plugin; no Radiance file, no serve config, no weights.

## What changes

Only `gg_gemv_kernel` for q4_K, iq4_xs and iq4_nl, dense (not experts), bf16 output, one row a wave (`rpw == 1`, so M = 1 and 2: decode and a depth-1 verify). M >= 3, experts, logits and every other type run the base kernel. Both switches are off by default and read once at load, as `Q4G_I8` is.

- **Step 1 (EARLY).** Today the block loads the type's LDS table, waits at a barrier, loads and stages the activations, waits at a second barrier, and only then loads its first weight group. With EARLY the table, the first pass's activations (whole, or the first K chunk) and the first weight group are all loaded right after `r4d_chain_wait` (so the chained form still reads fresh kernel arguments), then stored, then one LDS-only barrier. All of these loads are issued with no branch around them (a piece past the end reads an in-bounds address and is thrown away), and the activation alignment test is made once for all four pieces. So in the ISA the four activation loads and the six weight loads go out back to back, and the LDS stores wait with `s_wait_loadcnt 9 ... 6`, only for the activations, not for the weights.
- **Step 2 (NEXT).** In the row loop, the next load group is issued before the current group is decoded, then swapped in. EARLY and NEXT combine (PF 1, 2, 3).
- `Q4G_GV_TYPES=q4_K,iq4_xs,iq4_nl` (default all three) picks the types, so one type can be tried alone.
- `q4g_gv_pf` is exported so `gemv_bench` switches the setting at run time in one process.

## Why the output is the same bits

Every value that is used is loaded from the same address as before, from memory nothing writes during the launch (weights) or that the launch only reads (activations, tables). It is decoded by the same `gg_unit`, widened by the same bf16 code, and summed in the same unit order and reduction order, with `-ffp-contract=off` as before. The only new loads are in-bounds reads whose results are never used. The base (PF 0) kernels compile to the same instructions as before the patch.

## Compile check (gfx1201, no GPU here)

Compiler: AMD clang 24.0.0git from ROCm 10.1 (the `rocm/dev-ubuntu-24.04:10.1.0-full` image, HIP 7.16.26385), device-only, `-O3 -ffp-contract=off -std=c++20`. The Radiance ABI headers are from the public elestril/radiance fork (ABI 43), not the 2.9.0 SDK image, which Docker Hub would not serve.

- Every existing kernel has the same code after the patch: 90 of 90 `gg_gemv_kernel` builds with `-DQ4G_I8` (78 of 78 without), and every other device function too. The patch adds 18 kernels (3 types x 2 chain forms x 3 PF).
- Step 1 alone builds the same PF 1 kernels as the full series.
- The whole bench (kernels, wmma and `gemv_bench.cpp`) compiles and links for gfx1201.
- `patches/0001-0003` apply cleanly on b4fdbf7, and G5's `0001-q4g-iq2_s-experts...patch` applies on top of them.

Registers with `-DQ4G_I8`, bf16 dense, one row a wave (full table in `kernel-counts-q4g_i8.txt`). No VGPR spills and no scratch anywhere. SGPRs are 100 to 107 in every kernel. LDS is dynamic in all of them (0 static), sized as before.

| type, form | VGPR base | PF 1 | PF 2 | PF 3 | SGPR spills base / 1 / 2 / 3 |
|---|---|---|---|---|---|
| q4_K unchained | 61 | 81 | 80 | 96 | 0 / 1 / 0 / 3 |
| q4_K chained | 64 | 83 | 83 | 99 | 3 / 4 / 6 / 8 |
| iq4_xs unchained | 86 | 69 | 66 | 79 | 0 / 1 / 0 / 2 |
| iq4_xs chained | 88 | 71 | 69 | 81 | 0 / 4 / 3 / 5 |
| iq4_nl unchained | 62 | 60 | 63 | 68 | 8 / 1 / 0 / 2 |
| iq4_nl chained | 64 | 62 | 66 | 71 | 9 / 4 / 3 / 5 |

SGPR spills go to VGPR lanes, not memory. On wave32 RDNA4, q4_K chained PF 3 at 99 VGPRs is the one setting that may lower how many waves fit a SIMD compared with the base 64, so the bench should decide whether q4_K takes NEXT (`Q4G_GV_TYPES`).

## Switch values

All read once at load, off by default.

| Variable | Values | Default |
|---|---|---|
| `Q4G_GV_EARLY` | `1`: step 1 on. Unset or `0`: today's kernel | off |
| `Q4G_GV_NEXT` | `1`: step 2 on. Works alone or with `Q4G_GV_EARLY=1` | off |
| `Q4G_GV_TYPES` | comma list of `q4_K`, `iq4_xs`, `iq4_nl`: which types take the switches above | all three |

## Lines for the sitting (coder-builds/g9-host)

The host check runs in the one sitting, not separately. For `g9_sitting.sh`:

```
DENSE_BUILD="tests/gemv_bench.sh"
DENSE_BENCH="/p/build/gemv_bench_DQ4G_I8 {type} {n} {k} {m} env"
```

`tests/gemv_bench.sh` with no arguments only builds, with `-DQ4G_I8`, into `build/gemv_bench_DQ4G_I8`, as `MOE_BUILD` does for moe_bench. With `env` the bench runs the one setting the `Q4G_GV_*` variables give and prints `checksum HASH`, then a `median ... us` line, so the off and on runs compare as the moe ones do.

For `switches.conf`, in place of the B6 line (dot forms of one switch, so only the fastest passing one is stacked):

```
B6.early     | -e Q4G_GV_EARLY=1                    | dense:q4_K:640:2560,iq4_xs:640:2560,iq4_nl:2560:640 | G2 | | early first loads in gg_gemv_kernel (dense q4_K, iq4_xs, iq4_nl, M = 1, 2)
B6.next      | -e Q4G_GV_NEXT=1                     | dense:q4_K:640:2560,iq4_xs:640:2560,iq4_nl:2560:640 | G2 | | next weight group loaded before the current one decodes
B6.both      | -e Q4G_GV_EARLY=1 -e Q4G_GV_NEXT=1   | dense:q4_K:640:2560,iq4_xs:640:2560,iq4_nl:2560:640 | G2 | | both
```

Any shape is allowed (K a multiple of 256 for q4_K and iq4_xs, of 32 for iq4_nl, M 1 to 48), so the dense: list can name the model's own shapes too. `Q4G_GV_TYPES` applies to both switches, so a type left out runs the base kernel. To see every PF for one type side by side, run the bench's own mode: `tests/gemv_bench.sh q4_K 6144 2560 1` prints PF 0 to 3 side by side (exit 3 if any checksum differs).

## Overlap with other groups

G1 edits the same file (`gg_i8_kernel` and its dispatch). Their hunks are elsewhere in the file, but `git am -3` may be needed when both series are stacked.
