# The next Coder speedup set (plan 0m), on g9-stack at aed6407

Patches here are copies of the g9-stack commits (b5b61ca to a2ef08a, this set only; the merge brought in the
other thread's CACHE.md and docs/attempts). llama's commands are in coder-builds/g9-host/RUN.md section 2g.

| Step | What | Commit | Rebuild? |
|---|---|---|---|
| 1 | Stacked run: B1 is the only single that won, so the stack is B1 alone (already measured, 86.61) | none | no |
| 2 | B6 on iq4_xs and iq4_nl only: switches.conf lines B6.early.iq4, B6.next.iq4, B6.both.iq4 (`Q4G_GV_TYPES=iq4_xs,iq4_nl`) | e334477 | no, runs on 6d6a9b2 |
| 3 | B14: dense iq4_nl rows at K <= 1024 two or three a wave (`Q4G_GV_ROWS=2` or `3`, off by default) | 8dadd62, lines in e334477 | yes, one build at aed6407 |
| 4 | B15: gate_up int8 at K=2560 is 80 units over three 32-lane slots, 80 of 96 used. Filling the idle 16 would move units across lanes and change the sum order, so no byte-identical form; more rows a wave costs registers as PIPE and WIDE did. No patch. | none | |
| 5 | Convert-once size test (0n T5): bench-only `Q4G_I8_SKIPQ` staging copy and tools/g9/quant_cost.sh | 42bb719, a2ef08a | bench builds only |

**Why B14.** iq4_nl has 32 weights a block and one block a unit, so a 640-wide row is 20 units; at M=1 and 2 the
kernel ran one row a wave, leaving lanes 20-31 idle. The kernel's per-row sums don't depend on rows a wave (two rows
a wave is already used at M >= 3), so more rows a wave keeps the output byte-identical.

**Cloud checks.** gfx1201 device compile with -ffp-contract=off, -DQ4G_I8: 792 of 792 existing kernels have the
same code as b5b61ca; two new kernels, gg_gemv_kernel<iq4_nl, 3 rows, chained and unchained>, 219 VGPRs, no spills
(two rows 157, one row 95). Host and device syntax checks with -DQ4G_I8_SKIPQ clean. tools/g9/dryrun.sh passes,
with a new check for KBENCH_IDS.
