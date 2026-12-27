# 24 December 2026: pricing each kernel's error by injection

The method is [INJECTION.md](../INJECTION.md). These are its records: what was recalculated from earlier runs, and the runs planned, each
arm's expected result written down before it runs.

## The four sets measured together, added again as excesses (24 Dec, recalculated)

Outcome: Adding each part's excess over the floor fits all four sets within 1.7 standard errors, the five int8 expert types too: "they don't add up" came from adding ratios that each carry the floor

From 24 December's own figures, no new run (`tools/inject/budget.py combine`). r is the typical step, times the harmless change, less 1.
Each part taken as +-0.04 in r (its 95 % ranges were +-0.08); the measured set's range as 95 %.

| Set | Parts alone, r | Together, measured | Parts added | z | Sizes added (errors that lean together) | z |
|---|---|---|---|---|---|---|
| experts and dense, 1.5 % | 0.49, 0.94 | 1.27 (1.08-1.47) | 1.43 | +1.4 | 2.79 | +13 |
| experts and dense, 5 % | 3.47, 6.96 | 10.3 (9.1-11.8) | 10.4 | +0.2 | 20.3 | +14 |
| everything served | 0.21, 0.07, 2.77 | 2.91 (2.43-3.45) | 3.05 | +0.5 | 5.7 | +10 |
| five int8 expert types | 0.08, 0.05, -0.29, 0.12, 0.08 | 0.21 (0.12-0.30) | 0.04 | -1.7 | 1.29 | +11 |

- The record of "One kernel's shortcut at a time" added the five types' ratios as squares and got 2.3. Each ratio includes the floor's 1; the
  excesses add to 0.04 +- 0.18, and 0.21 was measured. So nothing in these four sets calls for a trigger or for a rule other than variances adding.
- The set with the output layer at 1.5 % isn't in the table: its parts weren't all run alone at that size in r.
- The typical step isn't additive itself, and r is so only to within about 5 % (made-up runs with a known answer). Mean KL adds exactly, but is four
  times as coarse: sums are checked in both.

## The injection runs, planned with their expected results (24 Dec, planned)

Outcome: Planned, not run: eight stages, about 90 arms of 4 minutes; every arm's expected r is below, from tools/inject/model.toml as it stood

Each stage is `tools/inject/run.sh STAGE PLUGINS` with the build of the injection branch (`plan.py write` makes its arms and writes the expected
results into its plan first). Every stage but the first measures its own floor in the same run: three single last-bit changes in the dense
layers' outputs (other seeds) and `G4R_HC=2`. The reference: the served setup with the int8 expert kernels off and the i8 KV cache, the reference of
24 December's added-error study. Text: one ordinary text forced on every arm (WikiText-2's test split, eight places, `forced`), except stage 2a,
which runs on the 132 standard texts as well so its figures compare with 24 December's.

**Before the first stage:** build (`tools/build.sh`, a new directory), then `tests/inject_gpu_check.sh` on the card. It must end "all 28 passed";
anything else stops the plan, since the kernel would then not add the error the analysis assumes.

**Stage 0, identity.** No floors: nothing may differ. Expected: `unset`, `sham-kernels` and `sham-inputs` have the reference's bits exactly
(`analyse.py identical`). `sham-model` probably too; if not, it becomes the reference of every stage with model places, and the record says
which change of path moved the bits. `census` lists every (op, type, N, K) that runs: fill `KV_N`, `Q_N` and `ATTN_K` in `plan.py` from it.

**Stage 1, where the floor comes from.** One last bit in 1 of 1,000 values:

| Arms | Expected r | If not |
|---|---|---|
| before the first router (`stream`, layer 0), three seeds | 0 (the floor), spread about +-0.1 between seeds | the floor depends on where a change starts: one sample of it is not enough anywhere |
| in the output layer's input (`logits.in`), three seeds | about -1: far below the floor, nearly the reference's text | the floor isn't the routers' ties: something after them shakes too |
| in the router's scores, two seeds | 0 | ties aren't the cause |
| five places at once | 0: the floor is paid once | floors add: every shortcut's price includes one more floor |

**Stage 2a, the bridge.** Noise at the three places measured on 24 December, by this tool:

| Arm | sigma % | r expected | Arm | sigma % | r expected | Arm | sigma % | r expected |
|---|---|---|---|---|---|---|---|---|
| `expert-out-1.5` | 1.5 | 0.48 | `dense-out-1` | 1 | 0.48 | `logits-out-0.5` | 0.5 | 0.69 |
| `expert-out-3` | 3 | 1.50 | `dense-out-2` | 2 | 1.52 | `logits-out-1` | 1 | 3.7 |
| `expert-out-6` | 6 | 4.6 | `dense-out-4` | 4 | 4.8 | `logits-out-2` | 2 | 20 |

A factor of more than 1.4 from these settles `noise_units` in `model.toml` (whether 24 December's 1 % is this tool's 1 %). beta within +-0.3 of
1.6 and 1.7 confirms the law; a beta near 1 at the experts would say the experts' router swaps dominate there too.

**Stage 2b, the real rounding against its kernel.** Int8 rounding emulated on the experts' and the dense layers' inputs at 8, 7, 6 and 5 bits,
and the kernels that make it:

| Arm | sigma % | r expected | Arm | sigma % | r expected |
|---|---|---|---|---|---|
| `expert-in-q1` (int8) | 0.53 | 0.09 | `dense-in-q1` (int8) | 0.53 | 0.17 |
| `expert-in-q2` | 1.07 | 0.28 | `dense-in-q2` | 1.07 | 0.54 |
| `expert-in-q4` | 2.14 | 0.86 | `dense-in-q4` | 2.14 | 1.69 |
| `expert-in-q8` | 4.27 | 2.7 | `dense-in-q8` | 4.27 | 5.3 |
| `expert-int8-kernel` (`G4R_I8=1`) | the same as `-q1` | 0.09, measured before 0.21 | `dense-int8-kernel` (`G4R_GV_I8=4`) | the same as `-q1` | 0.17, measured before 0.16-0.19 |

The test that injection stands for a kernel: each kernel arm equals its `-q1` arm within their errors. The sigmas are for Gaussian values; the
model's own are heavier-tailed, so the kernels' r above their prediction, as 0.21 against 0.09, is expected and says by how much. If the kernel and
its emulation differ, the kernel does something its emulation doesn't, as the dropped `iq4_xs` int8 experts did.

**Stage 2c, the places nobody has measured.** Expected from guesses, so these settle the widest ranges in `model.toml`:

| Arm | sigma % | r expected | Arm | sigma % | r expected |
|---|---|---|---|---|---|
| `stream-bits6` | 0.33 | 0.14 | `router-rel-0.3` | 0.3 | 0.15 |
| `stream-bits5` | 0.67 | 0.48 | `router-rel-1` | 1 | 0.50 |
| `stream-bits4` | 1.34 | 1.7 | `router-rel-3` | 3 | 1.5 |
| `read-rel-0.5`, `-2` | 0.5, 2 | 0.15, 1.5 | `router-bits6` | 0.33 | 0.17 |
| `block-rel-0.5`, `-2` | 0.5, 2 | 0.08, 0.77 | | | |

The stream at 6, 5 and 4 bits, extended to 7 and beyond by its own beta, says what bf16 between the steps costs against f32: the one figure no switch
shows. The router's beta near 1 against near 2 says whether its choice behaves as a switch.

**Stage 2d, errors that are kept** (bf16 KV as reference, so the i8 cache itself is an arm): the KV cache's rounding emulated on the keys and values
as the projections write them, at 8, 7 and 6 bits (expected r 1.6, 5.5 and 19); the same on a query that isn't kept (0.27 and 2.7 at 8 and 6 bits);
the i8 cache itself (expected as `kv-q1`, measured before 2.8). Kept against not kept at the same size says how much more an error read again costs.

**Stage 2e, leans.** Radiance's attention cuts toward zero by about 0.04 %. Arms with that lean at 10, 30 and 100 times its size and none of its
spread, beside noise of the same size: expected r 0.24, 1.5 and 11 for the leans, 0.65 and 4.8 for noise of 1.2 and 4 %. The lean's own r at 0.04 %,
by its beta, says whether Radiance's cut-offs are worth an issue upstream.

**Stage 3, sets.** Each set's expected r is the sum of its parts as stage 2 measured them, written down from those runs before stage 3 starts:
experts and dense noise together; the stream at 5 bits with the router at 1 % (a chain and a choice); two leans of the same sign; both int8 kernels
on; and a large set (experts 6 %, dense 4 %, stream 4 bits) to see whether large errors add less than their sum, as the literature finds.

**After each stage:** put the measured A, beta and lean into `model.toml` with the stage as source, and run `budget.py sensitivity`. The plan stops
when every verdict is settled (nine draws in ten agree) at the budgets asked for, or the next stage is the one the sweep names.

**What this doesn't cover:** Radiance's own kernels from inside (only their nearest buffers of ours); the block index (only past 2,051 tokens);
types our library doesn't serve; input rules on prompt steps; long context beyond the forced text's length.

## The injection runs, measured (26-27 Dec)

Outcome: Laws for dense layers, experts, the router and the stream. Hand predictions were 2 to 5 times too high for int8 inputs and leaning errors, 3 times too low for the router. An `i8` KV cache costs nothing seen on this text

Reference: exact kernels, `bf16` KV for the KV group and `i8` elsewhere; one WikiText-2 text of 32,000 forced steps; three harmless changes as the floor. r is how much further a typical step moves than with a harmless change,
less 1: r = A x (error in %)^beta. KL is the mean beyond the floor, +- about 0.0002 to 0.0004.
**Corrected 27 Dec:** that error left out the floors' own spread. It is about 0.0013 ([below](#the-error-bars-were-too-narrow-27-dec)).

| Place | A | beta | KL at a dose |
|---|---|---|---|
| Router scores | 1.58 | 1.05 | 0.0028 at 0.3 %, 0.0097 at 1 %, 0.034 at 3 % |
| Main data path (stream) | 0.98 | 1.09 | 0.0017 at 6 bits, 0.0034 at 5, 0.0081 at 4 |
| Hyper-connection read | | | 0.0009 at 0.5 %, 0.0043 at 2 % |
| Dense layers' outputs | 0.38 | 1.55 | 0.0023 at 1 %, 0.0061 at 2 %, 0.019 at 4 % |
| Experts' outputs | 0.16 | 1.55 | 0.0019 at 1.5 %, 0.0056 at 3 %, 0.017 at 6 % |

- **The served int8 inputs aren't told apart from a harmless change alone** (each at most about 0.0013): experts -0.0002, dense layers 0.0001. Made twice as coarse, the dense ones show (0.0024); the experts' only at four times (0.0011).
- **Errors that lean one way** (attention and output projections, where Radiance cuts off at 0.04 %): nothing at 0.4 and 1.2 %, 0.0027 at 4 %. Random errors at the same places did more: 0.0015 at 1.2 %, 0.014 at 4 %.
  The model charged leaning errors 20 times too much.
- **Errors that are kept:** the real `i8` KV cache 0.00001, the same rounding injected on keys and values nothing at one and two times its size, 0.0009 at four. On the query, which isn't kept, four times gave 0.0039.
- **This contradicts 24 December,** when `i8` KV moved a typical step 3.8 times as far as a harmless change on 132 short texts. Both arms ran what they said (checked in the logs). Not explained; the short texts are to be run again on this build.
- The output layer can't be read this way: under a forced text an error there reaches nothing, so its arms moved less than the harmless ones.

## The error bars were too narrow (27 Dec)

Outcome: Harmless changes range from KL 0.0067 to 0.0079 on the forced text, and the tool left that out of its error. Costs under about 0.0013 are not told apart; the laws hold, with wider errors

No new runs: the stored ones scored again with `tools/inject/analyse.py`, which now counts the floors' spread, times sqrt(1 + 1/n), in the error of r and of the mean KL.

| Harmless change | KL |
|---|---|
| Hyper-connections in another order (`G4R_HC=2`), in two references' runs | 0.0067, 0.0067 |
| Dense rows in another order (`G4R_GV_FACT=1`), and both | 0.0067, 0.0067 |
| One last bit in 1 of 10,000 dense outputs, three seeds | 0.0077, 0.0078, 0.0079 |

- **How it showed:** by the old error, `G4R_HC=2` differed from the other floors by five times its error, though no floor means anything.
- **Int8 dense rows** read 0.0001 here and 0.0008 on 24 Dec. Both are inside the spread: they don't contradict each other, and neither is a measured cost. At most about 0.0013.
- **Still clear:** the router at 0.3 % (0.0028) and up, the stream at every size tried, dense outputs from 1 %, expert outputs from 1.5 %, 8-bit hyper-connections (0.0106 against 0.0067 to 0.0079).
  The fitted laws barely move (router 1.58 and 1.05 as before); their exponents are about two to three times less certain.
- **Not explained:** why the kinds differ. "The prompt's kernels changed too" fits these seven, but the served int8 experts of 24 Dec changed the prompt and read 0.0071. Don't correct figures by it.
- **For the lossy and exact run sheet:** two of the three arms of `m3-yardstick` would repeat stored runs bit for bit, and the spread hides the answer, so it can't settle the yardstick. The 16-layer split can be seen (0.004 expected between its bands); the router at one unit
  (0.0018) and the token lookup at 2 % (0.0013) are at the edge.

## Theory, measurement and time, side by side (27 Dec)

Outcome: Nothing cheap is left to turn into 8 bits on the Coder. The theory has the structure right and the sizes wrong by 0.03 to 2 times, so each group is corrected by its measurement

`tools/tolerance.py chart --budget 0.006` on the 26 December trace of B fastest (one request, two token rows, 60 steps); a second boot gave the same to 0.1 ms. Nothing new was run. Price: the KL of a 0.6 % error, about what int8 inputs make, at every layer of the place.

| Place | Served as | Price | Time, ms | Floor | Left |
|---|---|---|---|---|---|
| Experts: gate and up | int8 | 0.0003 | 2.23 | 1.55 | 0.68 |
| Experts: down | int8 | 0.0002 | 1.72 | 1.03 | 0.70 |
| Linear attention: qkv | int8 | 0.0003 | 1.30 | 1.11 | 0.19 |
| Linear attention: output | int8 | 0.0002 | 1.21 | 0.69 | 0.52 |
| Linear attention: state update | bf16, f16 state | 0.025, theory only | 0.57 | 0.24 | 0.33 |
| Router | bf16 | 0.0058 | 0.29 | 0.11 | 0.19 |
| Activations and the experts' sum | bf16 | 0.006, theory only | 0.43 | 0.32 | 0.12 |
| Hyper-connections, reading and writing | 8-bit weights, bf16 | 0.0011 and 0.0032 | 1.01 | 1.20 | 0.03 |
| Output layer | bf16 | 0.00004 | 0.84 | 0.82 | 0.02 |

- **Of 3.7 ms over the floors, 2.4 are at places already in 8 bits:** exact work on the kernels. The largest single one is the wide output projection, 2560 x 6144, known since 22 December (0.72 ms then).
- **The floor counts bytes only.** Reaching it is not promised: a launch, the arithmetic and the wait for the last wave come on top.
- **Limits of the prices:** a group's KL is known to about 0.0013; the split inside a group is the theory's; places are added as if independent.
