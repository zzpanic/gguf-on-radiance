# Chained launches for the q4g plugin (prepared 12 Dec 2026)

Nothing here has been built or run on the R9700 machine, and nothing in the repo or on the machine
was changed. Patches are against GitHub main 7d115df ("Initial import"); local unpushed commits
(the int8 expert decode work) are not on GitHub, so step 1 below checks them.

## What turns chaining on, and why the plugin is left out

Three switches, all read when the engine starts (source: Radiance's `abi/rad_abi.h`,
`core/engine_bringup.cpp`, `core/plugin/loader.cpp`, `core/plugin/select.cpp`, `core/device/aql.cpp`,
read in a public fork of Radiance; PR 490's page confirms the value-2 rule):

1. The model plugin says chaining pays. `qwen4exp_gguf.cpp` already sets
   `out->chain_pays = RAD_CHAIN_ALWAYS`, so chained launches are **on** in the engine today
   (the serve log says `chained launches: on -- ...`).
2. Each kernel library says which of its rows can chain, through an optional export
   `int rad_kernel_chain(int i)`. Without it, the engine "never asks": it never sets `chain = 1`
   on that library's rows. **q4g_plugin.cpp has no such export**, so all 45 chained gemv/embed
   kernels are compiled but never launched. Every q4g launch at decode (dense and routed GEMMs,
   the embedding, the regroup) runs plain, and a plain kernel between chained ones takes the
   barrier bit on both sides, so libr4d's chained kernels around it lose most of their gain too.
3. The backend gives a chain record only to kernels whose symbol contains `r4dchain`, and only
   at steps of up to 32 rows (`r4d_chain_rows_ok`); the routed GEMM chains up to 4 tokens.

Answer 1 or 2? 2 means "my chained forms empty the scalar cache themselves", and the engine then
drops the packet processor's acquire on chained packets (about 0.9 us a launch). One chainable row
answering 1 anywhere puts the acquire back on **every** chained packet, libr4d's included. So the
plugin answers 2, and that is only safe with the flush-before-record fix (patch 0001).

## Why no chained wmma (prefill) kernels

The audit's issue 4.1 suggests chained `gg_wm_kernel` variants "for prefill". In this plugin they
would never run: the wmma kernels are used only above 48 rows for the dense GEMM
(`kGgDecodeRows = 48`) and above 16 tokens for the routed GEMM, while chaining is used only up to
32 rows (and 4 tokens for the routed GEMM). Below those heights the same rows already run the gemv
kernel, which has its chained form. Prefill chunks (2048) are plain by design. So the patches skip
wmma; prefill speed should not change, and the test checks that.

## The patches (apply in order with `git am -3`)

- `0001-...chain-record-read.patch`: the audit's fix, unchanged from `audits/`: `s_dcache_inv`
  before the record and argument loads in every chained form (gfx12).
- `0002-q4g_ssm_regroup-...patch`: a chained form of `q4g_ssm_regroup`, which runs once a layer
  (the delta net's heads and the gated attention's q gate) and would otherwise stay a chain break
  in every layer. Body unchanged; blocks past M skip the copy instead of returning, so every block
  adds to the counter.
- `0003-q4g_kernels-export-rad_kernel_chain...patch`: `rad_kernel_chain` returning 2 for every
  row. `Q4G_NO_CHAIN=1` in the server's environment makes it return 0 (exactly today's behaviour),
  for A/B runs on one build. `exports.map` already exports `rad_*`.

Checked from the cloud: all three apply cleanly to main; q4g_plugin.cpp passes a host syntax check
against Radiance ABI headers; a stand-in of the chained regroup compiled for gfx1201 (clang 18)
puts `s_dcache_inv` first and its symbol carries `r4dchain`, and `check_chain_order.py` passes it.
Full device compile (12 Dec, cloud, clang 20 with Ubuntu's HIP 5.7 headers, Radiance ABI headers from a
public fork, `-nogpulib`; not the SDK's ROCm 10.1 compiler): patched `q4g_kernels.hip` builds 134
kernels, 46 chained, `check_chain_order.py` 46 OK / 0 failing; unpatched main gives 45 chained,
45 failing. Largest kernel argument segment among the chained kernels is 400 bytes, well under the
992-byte record offset.

## Step 0: check the SDK's ABI says what this relies on

In the radiance-sdk:2.9.0 container:
```bash
grep -n "rad_kernel_chain\|2 instead of 1" /opt/radiance/include/radiance/rad_abi.h
```
Expected: the `RadKernelChainFn` comment, including the "2 instead of 1" paragraph. If that
paragraph is missing, 2.9.0 predates PR 490: change `: 2;` to `: 1;` in patch 0003 and report.

## Step 1: local commits (int8 expert decode)

```bash
git switch -c chain-enable
git am -3 /path/to/chain-enable/000*.patch
grep -n "R4D_EMIT(" plugins/q4g_kernels/*.hip
```
Every kernel launched from `gg_gemm`, `gg_moe`, the embed and the regroup at up to 32 rows needs a
chained form, or it stays a chain break (correct, just slower). The int8 path is the one to check:
if `gg_i8_kernel` (or a separate activation-quantise kernel) is launched at decode without a
`class CH` parameter, give it one the same way as `gg_gemv_kernel` (`if (CH::on) r4d_chain_wait();`
first, `if (CH::on) r4d_chain_done();` last, no block returning before it) and pick
`r4dchain` / `R4dUnchained` from the same `chain` flag. Any chained form must wait through
`r4d_chain_wait` (never a hand-rolled wait), or the answer 2 is wrong.

## Step 2: instruction order (no GPU needed)

```bash
clang++ -x hip --offload-arch=gfx1201 --cuda-device-only --no-gpu-bundle-output -O3 -ffp-contract=off -std=c++17 \
  -I/opt/rocm/include -Iplugins/q4g_kernels -Ivendor/libquant -I/opt/radiance/include/radiance \
  -S plugins/q4g_kernels/q4g_kernels.hip -o /tmp/q4g_kernels.s
python3 -I /path/to/chain-enable/check_chain_order.py /tmp/q4g_kernels.s
```
Expected on main plus the patches: 46 chained kernels (39 gemv, 6 embed, 1 regroup), 0 failing.
More if step 1 added int8 forms; still 0 failing.

## Step 3: build, then the A/B test

Build the plugin the normal way, then from the repo root:
```bash
CHAIN_DIR=/path/to/chain-enable bash /path/to/chain-enable/chain_ab.sh MODEL.rad serve/coder-mtp.yaml
CHAIN_DIR=/path/to/chain-enable bash /path/to/chain-enable/chain_ab.sh MODEL.rad serve/coder.yaml
```
It serves the same build twice (`Q4G_NO_CHAIN=1`, then default), runs `tests/mtp_bench.py`
(greedy, code / prose / tool call, 700 tokens each) and `chain_prefill.py` (about 6K-token prompt,
three runs), and writes `build/chain-ab/`. Pass conditions:
- The `chained launches` log line of the chained run ends "their packets take no acquire from the
  packet processor". "keep the packet processor's acquire" means some row answers 1: stop.
- Greedy outputs byte-identical (the script compares the JSONs and exits 2 if not). The chained
  forms run the same bodies, so any difference is a race: stop and report.
- Decode tok/s higher in the chained run; prefill tok/s unchanged within noise.
- Optional, for a lasting build: the usual KLD run against the control; expect no change.

## Expected gain (unmeasured)

Radiance's own numbers for Flash-Next with every kernel chained, two R9700 at tp 2: a step went
9.98 -> 9.17 ms without the draft head and 13.9 -> 12.5 ms under it (8-10%), from about 930 dependent
launches a pass. Here the q4g launches are roughly a third of those and today break the chains on
both sides, so most of that gain is on the table, less any kernels that still run plain (stock rows
for types without a chained form, such as the iq3_xxs gate_up layers, and any int8 kernel step 1
leaves unchained). Best guess 0.5-0.9 ms a step: depth 0 about 57 -> 59-60 tok/s, MTP depth 1 about
70 -> 72-74. Prefill: no change.

## Overlap with coder-moe-fuse/plan.md

- Do this first. Chaining removes most of the gap between dependent launches, which is part of what
  merging launches would save, so re-run that plan's step 0 profile and its launch-cost estimate on
  the chained build before choosing A, B or C.
- Every fused kernel in that plan (A, B, C) needs a `class CH` chained form like `gg_gemv_kernel`, or
  it becomes a new chain break; it must wait through `r4d_chain_wait` (patch 0001's flush). The plan
  already says this; patch 0003's answer of 2 makes it a requirement, not a nicety.
- The plan's step S (SGPR spills) is independent; the chained and plain forms spill the same.
