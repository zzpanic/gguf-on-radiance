# Shortcut kernels: build and test list for the PC

Branch `claude/project-thread-qvkuxs` of the private repository, four commits on `radiance-2.13-20261223` (`ff5b9b3`, `e5d2c9f`, `6a76998`, `014b1ca`).
This session may push only to that branch, so it isn't named `shortcuts-20261224`; rename or merge it as you like. Every switch is off by default.

**Nothing here was compiled.** The cloud has no Radiance headers. Expect a first compile error or two; `tests/quick.sh iq4_nl` finds the kernel's in about 80 s.

## What to read first: the bracket

IQ3_S has the Coder's kernels, layer for layer. Its step is about 24.2 ms against the Coder's 15.6, and the extra 8.5 ms is experts copied from system RAM (about 40 a two-row step
at 0.18 ms each). All kernel gaps together are 5.8 ms on the Coder. So **no kernel shortcut can make IQ3_S as fast as IQ3_XXS (5.5 ms away); only fewer experts fetched can.**
Every candidate, kernel by kernel, with its floor: `docs/SHORTCUTS.md` (copy: `inventory.md` beside this file).
**Any measured gain larger than its part's gap is a bug.** The gaps: experts copied 8.5 ms (IQ3_S), dense 2.0, experts on the card 1.7 (0.2 of it arithmetic), n-gram wait 0.8 (2.5 new text).

## 0. No card (minutes)

| Run | Pass |
|---|---|
| `clang++ -O2 -std=c++20 -ffp-contract=off tests/shortcut_check.cpp -o /tmp/sc && /tmp/sc` | "all passed" |
| `tests/shortcut_count.sh /opt/rocm/llvm/bin/clang++` in the SDK image (or any clang 18+) | part 1 PASS; part 2 shows cvp with no `v_mul_lo_u32` |
| `tools/route_study.py --self-test` | passed |
| `tools/check.sh` | all passed |

## 1. Each switch alone

| # | Switch | Class | Build | Op oracle | Served test | Predicted gain | Predicted error | Stop if |
|---|---|---|---|---|---|---|---|---|
| 1 | `G4R_I8_NLP=1` | exact | `tests/quick.sh iq4_nl` | `SO=build/quick/iq4_nl.so SHAPE="2560 640" tests/form_bench.sh G4R_I8_NLP iq4_nl` must say **same bits** at 1, 2, 4 rows; `tools/profile/kernel_static.py` shows no `v_mul_lo_u32` in the iq4_nl lean kernel | only if the bench gains 3 % at 2 rows | 0 to 3 % on the bench; about 0 served (the down rows already read at memory speed) | none: same bits | bits differ (a bug), or under 3 % on the bench: record, then take it out (rule 8) |
| 2 | `G4R_ROUTE_LOG=FILE` | measuring | full build (model plugin) | `tools/route_study.py FILE --resident F` | **untimed:** serve IQ3_S with it, one request, the 132 standard texts or two long replies at 1K and 32K. Then the Coder the same way (its shared-expert count is the largest unknown in its step floor) | none (it slows the run) | none | the log's chosen weights differ from the softmax of its scores by more than 1e-3 (the study's assumption broke) |
| 3 | `G4R_TOPK=N` | lossy | the same full build | the route study's "weight dropped" for N, read before the run | `tools/ab/ab.sh` on IQ3_S: arms off, 9, 8, 6; one and two requests; 1K and 32K; log acceptance | IQ3_S one request: 85-90 tok/s at 8, 94-105 at 6 (from 76.6); Coder 0.7 ms a step at 8 | unknown until step 2; likely well above the harmless floor | no arm saves 0.3 ms a step served (skill `accuracy-budget`, step 1) |
| 3b | `G4R_TOPK=N`, its KL | lossy | | | `tests/kld_decode.py direct` against the exact build, 132 texts, beside three harmless changes and one version made bad on purpose; then one forced long text (`tests/enough.py cipher`, 8,000 tokens) | | report as a measurement; no pass limit has a basis yet | a harmless control picks the same kernels as the exact build (check the bytes) |

Read with step 2:
- Calibrate `--resident F` so the study's served hit rate matches IQ3_S's real one (about 94.75 % by another project's figure; the serve log or a trace gives ours). Then the "from RAM" column is a
  lower limit of the copies each form saves, and "ms saved, at most" is bounded by the copies' own time (printed as the ceiling).
- The rows "drop under τ", "drop RAM experts under τ" and "cache-prior λ" are forms not written yet. If cache-prior saves most of the copies for little weight, it is the next kernel to write
  (arXiv 2412.00099: half the misses for 0.1-3 % perplexity on four models). It needs Radiance's residency map in the router: an upstream issue, or our own router op.

## 2. Combinations, after the singles

| # | Set | What it checks | Expected |
|---|---|---|---|
| C1 | `G4R_I8_BITS=1` + `G4R_I8_NLP=1` against both off, one build | exact ones together still give the same bits, and their times add | same bits; time the sum of each alone or less |
| C2 | the winning `G4R_TOPK` + `G4R_GV_I8=4`, on IQ3_S, with the served int8 experts | speed: do the savings add (they touch different parts)? KL: all on against the sum of the singles, added directly and as squares | speed adds; KL near the larger of the two, not the sum, if experts blend errors as on the Coder |
| C3 | C2 + every exact switch that won | the whole, against the pack run exactly | the one number the release would quote |

With four or more lossy switches, run a half fraction of the 2^k design rather than every subset; the pairs that interact show as the difference between an arm and the sum of its parts.

## 3. How each kernel type's error is estimated and checked

The parts on branch `noise-test` (`G4R_NOISE`, `G4R_XQ`) are on the PC only; pushing that branch would let other sessions read them.

| Step | What | Tool | Gives |
|---|---|---|---|
| 1 | The shortcut's error inside the kernel, on the model's own activations, against a double-precision sum: its size, its lean (the mean signed error over the RMS), its worst | `gemv_bench BENCH_REF=1` for dense rows; for experts a dump of real inputs (to do); random data can't clear a rounding (lesson) | error now and its floor, per type |
| 2 | How much the text minds in that part: a known error turned up, three strengths a factor of ten apart | `G4R_NOISE` | the sensitivity, part by part |
| 3 | The real rounding faked in today's exact kernel, scored | `G4R_XQ`, `kld_decode.py direct` | the rounding's own KL, before any kernel is written |
| 4 | Long replies: the same at the length in use, both arms forced to one text | `enough.py cipher` | whether an error builds up in the linear attention's state |
| 5 | The kernel, a served A/B, then KL again on it | `tools/ab/ab.sh`, `kld_decode.py` | the cost that counts |
| 6 | Everything on, against the pack run exactly | as 5 | the whole |

- Every comparison sits beside three or more harmless changes (other last bits only), each checked to change the output's bytes, and one version made bad on purpose: a test that passes it is no test.
- 132 texts show a difference of 0.002 in the mean KL; 0.001 takes 500 or more. The typical step's ratio to a harmless change is far steadier and ranks shortcuts.
- For a routing shortcut (`G4R_TOPK`), step 1 is the route study's dropped weight, and steps 2-3 don't apply: the shortcut itself is the injection.
