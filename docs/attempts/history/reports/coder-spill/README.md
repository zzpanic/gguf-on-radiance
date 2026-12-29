# Fewer SGPR spills in the routed expert kernels (prepared 12 Dec 2026)

Nothing here has been built or run on the R9700 machine, and nothing in the repo or on the machine
was changed. Patches are against GitHub main b4fdbf7. Apply with `git am -3`.

## What the patches do

- `0001-q4g_gemv-...patch` (the main one): each routed work item in `gg_gemv_kernel<..., MOE=true>`
  resolves once, at item start, into a small record (`gg_item`: expert, its rows `[rs, re)`, weight
  base, row-group range). The per-pass staging and live mask read the sorted order and activation
  pointer again from the kernel's argument segment (`gg_kargs`: the kernarg segment pointer passed
  through an empty `asm volatile("" : "+s"(p))`, so the scalar loads stay where they are used and are
  not hoisted to the kernel's start). So `off`, `sorted`, `wtab`, `w`, `w_es`, `n_expert`, `M`,
  `top_k`, `a_sorted`, `AR`, `ipe`, `rgpi`, `x`, `x_ld` and `x_al` are no longer live across the
  row-group and weight loops. Same values read, same arithmetic, so outputs should be bit-identical.
  MOE=false kernels compile to byte-identical code (checked).
- `0002-q4g_i8-...patch` (optional): the same record and per-pass reads in `gg_i8_kernel`. Keep it
  only if the SDK compiler shows `gg_i8_kernel` spilling (step 1); with clang 20 it spills 0-3 SGPRs
  before and 0 after, so it may change nothing.

Not done: the volatile kernarg reload (your 20% slower attempt). Here the loads are ordinary scalar
loads, once an item and once a pass, never in the row-group or weight loops. A true `__noinline__`
helper was not used: the kernel would still have to keep its inputs live to pass them at every item,
and the call adds a stack frame and register saves; the opaque-pointer reload gets the same effect
without a call.

## Counts from the cloud compile (indicative only)

Device-only compile for gfx1201, `-O3 -ffp-contract=off`, Ubuntu clang 20.1.2, Ubuntu's HIP 5.7
headers, Radiance ABI headers from the public elestril fork, `-nogpulib`. **Not the SDK's ROCm 10.1
compiler**: with clang 20 even the MOE=false kernels spill about 50 SGPRs (the audit saw 0-17 on its
compiler), so absolute numbers differ; the before/after direction is what to check.

| Build | Kernels | Mean SGPR spills | Mean lane ops | Lane ops in row-group loop or deeper |
|---|---:|---:|---:|---:|
| gemv MOE, no `-DQ4G_I8`, before | 26 | 69.3 | 228.7 | 131.3 |
| gemv MOE, no `-DQ4G_I8`, after 0001 | 26 | 31.7 | 71.3 | 24.4 |
| gemv MOE, `-DQ4G_I8`, before | 30 | 69.7 | 237.0 | 139.2 |
| gemv MOE, `-DQ4G_I8`, after 0001 | 30 | 32.0 | 71.5 | 24.3 |
| `gg_i8_kernel`, before | 10 | 0.7 | 1.4 | 0 |
| `gg_i8_kernel`, after 0001+0002 | 10 | 0.0 | 0.0 | 0 |

In the innermost weight loop (`gg_row`) the lane ops per gemv MOE kernel went from 49-209 to 0-6.
`check_chain_order.py` passes all chained kernels before and after (46 without `-DQ4G_I8`, 57 with).

## What this means for the served build (read before benching)

The served build (`-DQ4G_I8`, `Q4G_I8=1`) sends routed steps of 1-2 tokens with K up to 3072 to
`gg_i8_kernel` for all five expert types, so at depth 0 and depth 1 decode the patched gemv kernel
mostly does not run. It runs for steps of 3-16 tokens (MTP depth 2-3 verify), with `Q4G_I8=0`, and
for any routed type or K the int8 path does not take. So with the cloud compiler's numbers, expect
little or no change at depth 0/1 unless the SDK compiler shows `gg_i8_kernel` spilling inside its
row-group loop. The audit that found the spills most likely compiled without `-DQ4G_I8`, so it never
saw `gg_i8_kernel`.

## What to run locally

### 1. Spill counts with the SDK compiler (no GPU)
```bash
git switch -c spill-item b4fdbf7 && git am -3 /path/to/coder-spill/000*.patch
mkdir -p build/spill
git show b4fdbf7:plugins/q4g_kernels/q4g_kernels.hip > build/spill/before.hip
cp plugins/q4g_kernels/q4g_kernels.hip build/spill/after.hip
podman run --rm --network none -v "$PWD:/p" localhost/radiance-sdk:2.9.0 sh -ec '
  cd /p; for rev in before after; do for d in "" "-DQ4G_I8"; do
    clang++ -x hip --offload-arch=gfx1201 --cuda-device-only --no-gpu-bundle-output -O3 -ffp-contract=off -std=c++20 $d \
      -I/opt/rocm/include -Iplugins/q4g_kernels -Ivendor/libquant -I/opt/radiance/include/radiance \
      -S build/spill/$rev.hip -o build/spill/$rev$d.s
  done; done'
for f in build/spill/*.s; do echo "== $f"; python3 -I tests/spill_count.py $f | tail -2; python3 -I /path/to/coder-spill/spill_depth.py $f | grep MEAN; done
```
(If `clang++` is not on the container's PATH, use `/opt/rocm/llvm/bin/clang++`. The two copies sit
outside the plugin folder, which is why `-Iplugins/q4g_kernels` is there.)
Check: MOE spills and lane ops in the row-group loop go down; `plain:` line unchanged. If
`gg_i8_kernel` shows no spills before, drop 0002 (`git reset --hard HEAD~1`).

### 2. moe_bench before/after, all five types, M=1 and M=2 (card free)
```bash
git switch --detach b4fdbf7 && tests/moe_bench.sh -DQ4G_I8 && cp build/moe_bench_DQ4G_I8 build/moe_bench_before
git switch spill-item     && tests/moe_bench.sh -DQ4G_I8 && cp build/moe_bench_DQ4G_I8 build/moe_bench_after
mkdir -p build/spill-ab
Q4G_I8=0 sh /path/to/coder-spill/spill_ab.sh > build/spill-ab/exact.txt   # gemv kernels (what 0001 changes)
Q4G_I8=1 sh /path/to/coder-spill/spill_ab.sh > build/spill-ab/i8.txt      # int8 kernels, as served (0002)
python3 -I /path/to/coder-spill/spill_ab_report.py build/spill-ab/exact.txt
python3 -I /path/to/coder-spill/spill_ab_report.py build/spill-ab/i8.txt
```
`spill_ab.sh` is `tests/moe_bench_ab.sh` with `Q4G_I8` passed into the container and an M=4 row added.
The report prints, per type and M, whether the output checksums match and the after/before time,
then the geomean; it exits 2 if any checksum differs. A differing checksum means stop.

### 3. Depth 0 / depth 1 speed A/B (only if step 2 shows a gain and identical checksums)
Build the served variant from main and from the patched branch (`tests/build_variants.sh i8`, which
refreshes `build/serve-i8-5`), and for each serve with `tests/serve_i8_five.sh serve/coder-d0.yaml`
and `tests/serve_i8_five.sh serve/coder-mtp.yaml`, then `python3 -I tests/mtp_bench.py OUT.json`.
Compare decode tok/s, and `cmp` the before/after JSONs at each depth (greedy outputs must be
identical).

## Keep rule

Keep the patch only if decode tok/s improves and every output checksum (and greedy output) matches.
Keep 0002 only if the SDK compiler shows `gg_i8_kernel` spills that it removes and step 2's `i8.txt`
does not get slower. Otherwise leave the code as it is; the per-item record is still a reasonable
base for the fused MoE plan's A and B (see `coder-moe-fuse/plan.md`, step S).
