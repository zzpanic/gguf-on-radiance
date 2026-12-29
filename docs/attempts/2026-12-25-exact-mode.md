# 25 December 2026: kernels that add no error (G4R_CR)

Worked out in a cloud session, on the CPU and with the cloud compiler for gfx1201. Nothing here has run on the card. The maintainer
asked for an agent on a version of the plugin that aims for zero error against the new measure, the distance from the original
Flash-Next's BF16 recording ([KL.md](../KL.md)). The page that says what holds today is [EXACT.md](../EXACT.md).

## Correctly rounded decode rows: `G4R_CR` (25 Dec)

Outcome: Written; on the CPU every output equals the exact sum in every order tried; compiled for gfx1201; not built with the SDK or run on the card

**The target.** "Zero added error" can't mean zero distance from the original: the pack alone is KL 0.534 from it on the new
scale. It means that our kernels add nothing to what the pack and Radiance already do. The strictest form that can be checked is
correct rounding: every output is the true sum of its products (the engine's bf16 token values times llama.cpp's decoded weights),
rounded once to bf16, or to f32 for the output layer. Then the answer doesn't depend on the order of the sum, so it is the same bits
at any token-row count, any K chunking and any kernel form, and no kernel change of ours can move the text again.

**How.** `plugins/g4r_kernels/g4r_cr.h`: Dot2 in each lane (an FMA splits each product exactly, TwoSum keeps the running sum
exact, the lost parts are summed alongside), a symmetric merge for the wave's xor butterfly so every lane ends with the same bits,
and a bound on what the f32 sum of lost parts can be off by. An output is written when both ends of its bound round the same way;
otherwise the wave sums it again in f64 and rounds through round-to-odd. The output layer keeps one more level of exact sums
(`Acc3`), because f32's rounding step is 65,536 times finer than bf16's and the plain bound left 18 % of its outputs undecided.
`g4r_cr_kernel.inc`: `gg_gemv_cr_kernel`, the exact kernel's loads, decoders and staging with this sum, one weight row a wave, for
dense rows, experts and the output layer. `G4R_CR=1` sends every decode pass there (up to 48 rows dense, 16 tokens of experts) ahead
of the int8 and pair forms; `G4R_CR=2` sends prompts there too. Off unless set, and compiled only with `-DG4R_CR`.

**On the CPU** (`tests/cr_check.sh`, g++ and clang++): random rows of 256 to 8192 products, summed seven ways (the kernel's lanes and
units, K in chunks, two groups a unit, 64 lanes, 16 lanes shuffled, 7 lanes merged in a line, one lane), each held against an exact
integer sum (`tests/exact_sum.h`). 12,000 rows of each kind:

| Rows | Sums | Wrong | Second pass, bf16 | Second pass, f32 |
|---|---|---|---|---|
| ordinary | 84,000 | 0 | 1 (0.001 %) | 0 |
| cancelling almost to nothing | 84,000 | 0 | 2.7 % | 4.4 % |
| a sum exactly on a bf16 rounding boundary | 84,000 | 0 | 97.9 % | 0 |
| a sum 2^-40 to 2^-60 beside a boundary | 84,000 | 0 | 93.7 % | 0 |
| large outliers among the token values | 84,000 | 0 | 0 | 0 |

Every lane of the butterfly ended with the same bits. The plain exact kernel's f32 sum, in the kernel's order, rounded to another
bf16 than the exact sum for 5 of 24,000 ordinary rows (0.02 %): that is all the difference `G4R_CR` removes from the exact build,
on random data. Real activations may differ.

**Compiled** with the cloud compiler (clang 18, `tools/devcc.sh`'s stand-in headers), the whole of `g4r_kernels.hip` with `-DG4R_I8
-DG4R_CR`: 96 correctly rounded kernels over every type, none spilling, 88-208 registers. For `q6_K` and `iq2_s` that is 153-187
against 85-157 for the exact kernel at one or two weight rows a wave, so fewer waves fit at once; the cost is unmeasured.

**Not yet known:** the speed; whether the f64 pass is as rare on real activations; whether the SDK's compiler keeps every operation
(`-ffp-contract=off` is the build's default, and the header turns contraction off itself).

**What it doesn't touch:** Radiance's own parts (every result between steps in bf16, attention, linear attention, hyper-connections,
norms, the router) and the KV format. [EXACT.md](../EXACT.md#where-the-calculation-can-differ-from-exact-arithmetic) lists them.

## `accuracy.sh`'s exact arm kept the int8 dense rows on (25 Dec)

Outcome: Since 91f8e21 (24 Dec) its "exact" arm ran with `G4R_GV_I8=4`; fixed, and a guard stops a new served switch from staying on unclassed

`tools/ab/accuracy.sh` builds its arms from `serve/coder-default.env` and turns off a fixed list of switches. `G4R_GV_I8=4` went into
that file on 24 December (the maintainer's decision) and not into the list, so every arm called "exact" since then had int8 dense rows,
and every "added KL" measured against it left their KL out. Found reading the script for this work, not from a result. The list now
has it, and the script stops when the served file has a switch that the exact arm leaves on and nobody has marked as keeping the bits.

The PC's scoring against the original (25 Dec) wrote its own arms for `tools/ab/ab.sh`, which turn the int8 dense rows off by name, and
its server logs show them off, so those scores stand (the PC session, relayed). It added a guard to `ab.sh` too. A run made with this
script since 24 December shows a line starting `g4r: G4R_GV_I8=4` in its exact arm's server log.

## `G4R_CR` did nothing in the built plugin: two startup lambdas with one name (25 Dec)

Outcome: Found on the PC; cause confirmed in the cloud: clang names lambdas afresh in each reopened anonymous namespace; G4R_CR now read by a named function, with two checks

On the PC's first build, `G4R_CR=1` changed nothing and `G4R_GV_W16=1` switched the exact mode on, and the string `G4R_CR` was missing from the
plugin (the PC session found it, and wrote `tests/settings_check.py`). Through that wrong switch the exact mode passed `cr_gpu_check` for every
`q6_K` output.

The cause, reproduced with the cloud's clang 18 on the host side of `g4r_kernels.hip`: the file opens its anonymous namespace twice. clang numbers
the lambdas of variable initializers in each block from zero, but mangles both blocks as the same namespace, so `g4r_cr_mode`'s lambda and
`g4r_gv_w16`'s were both `_ZNK12_GLOBAL__N_1UlvE_clEv`, and the module kept the first body for both. The other startup lambdas of the plugin
(`g4r_hc.hip`, `g4r_wmma.hip`, `g4r_plugin.cpp`, those in functions) have no such twin; no other pair in the IR. Fix (the PC's, taken here):
`G4R_CR` read by a named function. Guards: `tests/settings_check.py PLUGIN.so` on a build, and `tests/lambda_scope_check.py` in `tools/check.sh`,
which fails on the file as it was.

## The run plan for the PC

Outcome: Written; not run

On a build of this branch, `tests/build_variants.sh cr` (about as long as a full build; nothing else on the card meanwhile).
Expected results are written before the runs.

1. `python3 tests/settings_check.py build/cmake-cr/radiance_home/kernels/g4r_kernels.so` (every setting in the build), `tests/chain_check.sh` on the
   same plugin, then `tests/claims_check.sh` on it. Expect both as on
   the build before: with `G4R_CR` unset nothing changes.
2. `G4R_CR=1 SO=build/cmake-cr/radiance_home/kernels/g4r_kernels.so tests/so_tests.sh cr_gpu_check q6_K q4_K q5_K iq4_xs iq4_nl iq2_s iq3_s iq3_xxs iq2_xxs iq2_xs iq1_m q2_0`.
   Expect every line `0 not the exact sum's` and `all passed`. A failure is a bug in the kernel, not a tolerance to widen. Then with
   `G4R_CR=2` (adds prompt shapes). Then once with `G4R_CR` unset: expect a few FAIL lines, about 0.02 % of outputs, the exact kernels'
   own rounding.
3. `SO=... G4R_CR=1 tests/rows_checks.sh OUT`: expect every row identical at every token count.
4. Speed, one request then two: the build with `G4R_CR=1` against itself unset, decode tok/s, 3 interleaved runs each. Expect a loss;
   record it, with power.
5. Scoring against the exact build, short texts: `tools/ab/accuracy.sh cr build/cmake-cr/radiance_home cr`. Expect `cr` and
   `cr-again` identical to each other (byte for byte), and `cr` against `exact` at or under `harmless`.
6. Scoring against the original's recording, with the PC's harness: arms `exact` (with `G4R_GV_I8=0`), `harmless`, `harmless2`, `cr`,
   `cr2`, `served`. Expect `cr` and `cr2` within the harmless arms' range of `exact`; their difference from `exact` is the exact
   kernels' own share, likely too small to see on 29,045 steps.
7. Only for a run made with `accuracy.sh` since 24 December: its exact arm again (section above).

Stop at the first failure of 2 or 3.
