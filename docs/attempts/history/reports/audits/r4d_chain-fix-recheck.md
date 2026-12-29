# r4d_chain.h: flush the scalar cache before the chain record read (re-check steps)

Prepared 12 Dec 2026 from the radisa audit (audits/radisa-gfx1201-audit.md, Issue #1).
Nothing here has been run on the R9700 machine. Do steps in order; stop and report if a step fails.

Files in this folder:
- `r4d_chain-flush-before-record.patch` — the audit's change, unchanged, as a git-style patch
  against `plugins/q4g_kernels/r4d_chain.h` (checked: applies cleanly to the copy on GitHub main).
- `check_chain_order.py` — reads gfx12 assembly and fails any chained kernel whose first
  `s_dcache_inv` does not come before the record load (offset 0x3e0) and every other `s_load`.

## What was checked from the cloud

- The bug pattern is real in the file: `r4d_chain_wait_impl()` calls `r4d_chain_rec()` (scalar loads
  at kernarg+0x3e0) before `r4d_chain_acquire()` runs `s_dcache_inv`. A stand-in kernel compiled
  for gfx1201 (clang 18) shows the record load as the first instruction and the only invalidate
  about 100 instructions later, after the wait. The kernel's own argument loads (pointers, sizes)
  also come before that invalidate and are not reloaded after it.
- With the patch, `s_dcache_inv; s_wait_kmcnt 0x0` is the first instruction, and the record and all
  argument loads follow it.
- Why it matters on 2.9: Radiance PR 490 (merged 17 Nov) drops the packet processor's acquire on
  chained launches when every chainable row promises `rad_kernel_chain` = 2. That acquire used to
  empty the scalar cache at launch; without it, a reused argument slot can serve last lap's bytes.
- Upstream PR 1104 (Noblistic, opened 11 Dec, still OPEN, not merged) makes the same move: flush
  before the record read, gfx12 only. Its diff could not be read (Codeberg blocks the files page),
  so "matches PR 1104" is only confirmed at the level of its commit messages. 1104 also trims a
  flush in `done()`; this copy has none, so nothing to trim.
- The existing invalidate inside `r4d_chain_acquire` is NOT redundant: it covers the predecessor's
  output that the body reads through scalar loads after the wait. Keep both.
- The `R4D_CHAIN_SURVEY_NO_SCALAR` guard is reasonable: audit builds then stay free of any
  invalidate, so a scalar-load survey is not masked. Upstream solved the same problem by changing
  its audit script instead.
- Exposure today: the public `q4g_plugin.cpp` on GitHub main exports no `rad_kernel_chain`, so the
  engine never passes `chain=1` to these rows and the 45 chained forms do not run. The fix is still
  worth taking before chaining is turned on. Local unpushed commits may differ: step 0 settles it.

## Step 0 — does the plugin chain at all?

```bash
cd ~/gguf-on-radiance   # wherever the repo lives
grep -rn "rad_kernel_chain" plugins/ || echo "no chain promise: chained forms never run"
```
If it is exported, note the value it returns (1 keeps the packet acquire, 2 drops it).

## Step 1 — apply

```bash
git switch -c fix/chain-flush-before-record
git apply --check /path/to/r4d_chain-flush-before-record.patch && git apply /path/to/r4d_chain-flush-before-record.patch
git diff --stat
```

## Step 2 — check instruction order (no radisa needed)

Same flags as the audit, plus assembly output:
```bash
clang++ -x hip --offload-arch=gfx1201 --cuda-device-only --no-gpu-bundle-output -O3 -ffp-contract=off -std=c++17 \
  -I/opt/rocm/include -Iplugins/q4g_kernels -Ivendor/libquant -I$RADIANCE_DIR/abi -I$RADIANCE_DIR/libr4d \
  -S plugins/q4g_kernels/q4g_kernels.hip -o /tmp/q4g_kernels.s
python3 -I /path/to/check_chain_order.py /tmp/q4g_kernels.s
```
Expected: 45 chained kernels, 0 failing (39 gg_gemv_kernel + 6 gg_embed_kernel). Running it on the
unpatched file first should show all 45 as BAD, which proves the checker sees them.

If radisa is already installed there, also run the audit's own check
(`python3 -m radisa check q4g_kernels.o ...`); expected 133 kernels, 0 errors. Don't install it for this.

## Step 3 — build and correctness

1. Build the plugin the normal way (CMake) and the serving build.
2. Greedy output must be identical to before the patch (same prompt set as the MTP runs).
3. If chaining is on (step 0), run the usual KLD check against the control; expect no change.

## Step 4 — speed

One short decode run at MTP depth 1. The patch adds one scalar-cache flush per wave at the start of
each chained kernel; expect no visible change. If chaining is off, no change at all.

## Commit message (suggested)

```
r4d_chain: empty the scalar cache before the chain record read

With the packet acquire dropped on chained launches (Radiance PR 490), a reused kernarg slot
can serve last lap's record and arguments from the scalar cache. Flush at the top of the wait,
gfx12 only, skipped in survey builds. Same move as upstream PR 1104 (open).
```
