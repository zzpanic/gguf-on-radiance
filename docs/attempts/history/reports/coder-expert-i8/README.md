# Int8 expert kernel speedups for Coder decode (B2 and B1), prepared 12 Dec 2026

Two patches against `b4fdbf7` (dev), for `gg_i8_kernel` in `plugins/q4g_kernels/q4g_kernels.hip`. Each change sits behind
its own run-time switch, off by default and read when the plugin loads (as `Q4G_I8` is), so one build serves every test
(plan 0g). With every switch off the compiled kernels are the same instructions as b4fdbf7's.

Nothing here has run on a GPU. Compile checks used clang 20.1.2 for gfx1201 in the cloud, not the SDK's ROCm compiler,
so the host's register counts can differ a little; step 1 of the run sheet records them.

## Result on llama (13 Dec, from plan.md section 0m)

Served one switch at a time on the stacked build 6d6a9b2 against the H0 reference (`build/ab-i8`, geomean 86.03 tok/s,
round spread about 0.13 %). Both byte-identical. **B1 (`Q4G_I8_TRI=1`): 86.61, +0.7 %, 0.13-0.15 ms a step faster: kept**,
and it goes on as the base of the next speedup set. **B2-1 (`Q4G_I8_EARLY=1`): 85.89, -0.2 %, level** (within spread).
Kernel-bench figures for both were still running when this was written.

## Files

| file | what it is |
|---|---|
| `0001-q4g_i8-gate_up-load-forms-behind-runtime-switches-B2.patch` | B2: early first-row loads for iq2_s, iq3_xxs, iq3_s (plus two trial forms) |
| `0002-q4g_i8-down-types-take-three-rows-a-wave-behind-Q4G_.patch` | B1: three rows a wave for iq4_nl and q2_0 at K=640 |
| `expert_ab.sh`, `expert_ab_report.py` | moe_bench gate: switches off vs on, same build, every type at M=1 and M=2 |
| `run_d1.sh`, `cmp_d1.py` | depth-1 serve run (sweep + mtp_bench, three rounds) and the byte compare against H0 |
| `cloud-counts-clang20.txt` | VGPR / SGPR / spills / LDS for all 56 gg_i8_kernel forms from the cloud compile |
| `tools/i8stats.py` | VGPR / SGPR / spill / LDS per gg_i8_kernel from a `.s` file |
| `tools/inflight.py`, `tools/fnbody.py`, `tools/sim_i8.py` | static loads in flight; normalised kernel body for ISA diffs; control-flow model |

0002 needs 0001 (it uses the switch scaffolding 0001 adds). Apply both in order: `git am -3 0001-*.patch 0002-*.patch`.

## Switches

| env (`=1`) | OPT bit | types | what changes | in register budget (93–107)? |
|---|---|---|---|---|
| `Q4G_I8_EARLY` | 1 | iq2_s, iq3_xxs, iq3_s | **B2-1.** Each wave finds its own item from the routing and issues its first row's weight loads before the grid table, live list and activation go into LDS; those loads are then used for the first row. | yes, unchanged (95 / 106 / 95) |
| `Q4G_I8_PIPE` | 2 | same | **B2-2 trial.** Also loads row r+1 while row r decodes (double buffer). | no: 123–127 VGPR |
| `Q4G_I8_WIDE` | 4 | same | Trial. Row loop loads with clamped addresses instead of per-unit branches, so they issue together. | iq2_s, iq3_xxs yes (96 / 105); iq3_s no (125) |
| `Q4G_I8_TRI` | 8 | iq4_nl, q2_0 | **B1.** At K=640 a wave takes three rows at once (20 units each, so 12 lanes were idle): three rows' loads issue together, each row's dot is the old code. | yes (105 / 106 and 106 / 107) |

PIPE and WIDE together, or either with EARLY, go to 124–174 VGPR: test them only if curious. The planner's note
(Q4G_PIPE was slower on the same kernel) is why PIPE is off by default.

## Why the output is byte-identical

- Every form loads the same bytes into the same registers the old code decodes. Decode, the dot product, the order of
  every add (`0 + Σ sx·part`, then `r4d_wave_sum`) and the stores are the old code, unchanged; `-ffp-contract=off` stays.
- EARLY: the routing walk gives the same item and row as wave 0's walk; the held row is the first row the loop decodes.
  In the chained forms the early loads come after `r4d_chain_wait` (the routing is written by the previous kernel;
  weights are static). Clamped addresses only feed lanes whose results are thrown away.
- TRI: row groups rg, rg+1, rg+2 go to one wave, each with its own accumulators; a missing row reuses row 0's address and
  writes nothing. Same rows, same values, same output slots.
- Checks: with all switches off, all 10 gg_i8_kernel forms in the full compile are instruction-for-instruction the same as b4fdbf7 (0
  differing lines after label normalising). `chain-enable/check_chain_order.py` on the full compile: 80 chained kernels (28 of them gg_i8_kernel forms), 0 failing. `tools/sim_i8.py`
  (1,200 random routings, N values, tri and pipe forms): 0 mismatches against the old walk.

## Register and memory figures (clang 20, gfx1201, -DQ4G_I8; unchained / chained)

From a full device compile of the patched file; every form is in `cloud-counts-clang20.txt` (OPT column = switch bits).

| type | b4fdbf7 VGPR | EARLY | TRI | VGPR spills | SGPR spills (chained) | LDS static | loads in flight (old → new) |
|---|---|---|---|---|---|---|---|
| iq2_s | 95 / 96 | 95 / 96 | – | 0 | 1 → 2 | 16 B | 5 → 15 |
| iq3_s | 106 / 107 | 106 / 107 | – | 0 | 1 → 2 | 16 B | 5 → 15 |
| iq3_xxs | 95 / 96 | 95 / 96 | – | 0 | 1 → 2 | 16 B | 3 → 10 |
| q2_0 | 93 / 94 | – | 105 / 106 | 0 | 1 → 2 | 16 B | 2 → 6 |
| iq4_nl | 96 / 105 | – | 106 / 107 | 0 | 3 → 4 | 16 B | 2 → 7 |

SGPR 102–107, scratch 0 throughout. The SGPR spills go to VGPR lanes outside the row loop (0 lane ops inside it), so the
lower-spill patch from `coder-spill/` was not needed and is not included.

## Conflicts with other work

- `coder-spill/0002` rewrites the same prologue and item loop (and drops `nrg`), so it won't apply on top of these; if both
  are wanted, one has to be redone on the other.
- No other file is touched. The host side adds four env reads next to `q4g_force_decode` inside `#ifdef Q4G_I8`.

## For the one-sitting script (coder-builds/g9-host)

- Branch: `expert-i8`, two commits on dev `b4fdbf7` (B2 then B1). Get it with
  `git fetch $X/expert-i8.bundle expert-i8:expert-i8` (the bundle needs b4fdbf7 already in the clone), or `git am -3`
  the two patches in order.
- Build with `-DQ4G_I8` as the served i8 build. Every switch is read once when the plugin loads, needs `Q4G_I8=1` set,
  and is on when set to `1`; unset or `0` is off.

| run | podman env for the server (on top of `-e Q4G_I8=1 -e RADIANCE_AQL_HOST_CHAIN=1`) | moe_bench `AFTER=` |
|---|---|---|
| B2-1, early first-row loads | `-e Q4G_I8_EARLY=1` | `Q4G_I8_EARLY=1` |
| B2-2, double buffer (next row loads during decode; over the register budget, run only if wanted) | `-e Q4G_I8_PIPE=1` | `Q4G_I8_PIPE=1` |
| B1, three down rows a wave | `-e Q4G_I8_TRI=1` | `Q4G_I8_TRI=1` |
| clamped row loads (trial, not a plan item) | `-e Q4G_I8_WIDE=1` | `Q4G_I8_WIDE=1` |

EARLY, PIPE and WIDE act only on iq2_s, iq3_xxs and iq3_s; TRI only on iq4_nl and q2_0, so B1 stacks with any of
the others. EARLY with PIPE is a valid stack too (both hold the first row), but over budget.

## Host run sheet (the card free, from the repo root)

`X` below is this folder (`X=/mnt/project-files/coder-expert-i8` or wherever it sits on the host). Stop at the first hang, GPU error or output mismatch. Forced chaining (`RADIANCE_AQL_HOST_CHAIN=1`) is on in every serve run.

1. **Build once.** `git switch -c expert-i8 b4fdbf7 && git am -3 $X/000{1,2}-*.patch`.
   Build the plugins into a directory of their own, because `tests/build_variants.sh i8` deletes and refills
   `build/serve-i8-5` (the unmerged fused MoE work). The same build by hand, into `build/cmake-expert-i8`:
   ```
   podman run --rm --network none -v "$PWD:/p" -e CCACHE_DIR=/p/build/ccache localhost/radiance-sdk:2.9.0 sh -c "
     cmake -G Ninja -S /p -B /p/build/cmake-expert-i8 -Dradiance_DIR=/opt/radiance/lib/cmake/radiance \
       -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache '-DCMAKE_CXX_FLAGS=-DQ4G_I8' '-DCMAKE_HIP_FLAGS=-DQ4G_I8' &&
     cmake --build /p/build/cmake-expert-i8 -j2"
   ```
   The new home below is `build/cmake-expert-i8/radiance_home`. Record the SDK compiler's counts (one `.s` holds every switch form):
   ```
   mkdir -p build/expert-i8-s; git show b4fdbf7:plugins/q4g_kernels/q4g_kernels.hip > build/expert-i8-s/before.hip
   cp plugins/q4g_kernels/q4g_kernels.hip build/expert-i8-s/after.hip
   podman run --rm --network none -v "$PWD:/p" localhost/radiance-sdk:2.9.0 sh -ec '
     cd /p; for rev in before after; do
       clang++ -x hip --offload-arch=gfx1201 --cuda-device-only --no-gpu-bundle-output -O3 -ffp-contract=off -std=c++20 -DQ4G_I8 \
         -I/opt/rocm/include -Iplugins/q4g_kernels -Ivendor/libquant -I/opt/radiance/include/radiance \
         -S build/expert-i8-s/$rev.hip -o build/expert-i8-s/$rev.s
     done'
   for f in build/expert-i8-s/*.s; do echo "== $f"; python3 -I $X/tools/i8stats.py $f; done
   ```
   (If `clang++` is not on the container's PATH, use `/opt/rocm/llvm/bin/clang++`.)
   Gate: VGPR 93–107 and no VGPR spills for every form with switches off, EARLY and TRI.
2. **Kernel gate (no server).** `tests/moe_bench.sh -DQ4G_I8`, then for each switch:
   `mkdir -p build/expert-ab; AFTER="Q4G_I8_EARLY=1" sh $X/expert_ab.sh > build/expert-ab/early.txt` and
   `python3 -I $X/expert_ab_report.py build/expert-ab/early.txt` (exit 2 = checksum mismatch: stop). Same for
   `Q4G_I8_TRI=1` (tri.txt); PIPE and WIDE only if wanted. Record the µs; a switch that isn't faster is dropped here.
   Expected from EARLY: 0.3–0.8 ms off each depth-1 step across all layers.
3. **H0 reference, if `build/ref/` lacks it.** `bash $X/run_d1.sh $DEV_HOME build/ref/d1-dev` (DEV_HOME = `build/ab-i8`'s
   radiance_home, b4fdbf7 clean), then `python3 -I $X/cmp_d1.py --self build/ref/d1-dev` (the three bench runs must agree).
   `cmp_d1.py` wants this folder layout (`sweep-rN.json`, `bench-rN.json`); a reference saved another way needs copying in.
4. **Switches off.** `bash $X/run_d1.sh <new home> build/expert-i8/off` then `python3 -I $X/cmp_d1.py build/ref/d1-dev build/expert-i8/off`.
   Gate: all identical, `gpu errors: 0` in `run.log`, tok/s within noise of the reference.
5. **One switch at a time**, each that passed step 2, in order EARLY, TRI (then PIPE / WIDE if kept):
   `bash $X/run_d1.sh <new home> build/expert-i8/early Q4G_I8_EARLY=1` and the same `cmp_d1.py`. Keep it if identical and
   faster than the reference's tok/s (code / prose / tool, against 90.0 / 81.0 / 87.1 from the depth sweep).
6. **Both together:** `bash $X/run_d1.sh <new home> build/expert-i8/both Q4G_I8_EARLY=1 Q4G_I8_TRI=1`, same gate.

`run_d1.sh` restarts the server each round with `serve/coder-mtp.yaml` (depth 1, unchanged), warns if the serve log
lacks `chained launches: on`, counts amdgpu errors in the kernel log (it warns if it can't read it) and stops after a
round with errors. It changes no config.
