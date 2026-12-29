# 27 December 2026: which steps of the Coder take only exact speedups, which can take a lossy one, and the runs that prove it

The maintainer's asks: which kernels need lossless work and which can take a lossy faster path, which lossy steps haven't been tried, what each would
cost and save, and a run sheet for the PC that checks all of it. Worked out in the cloud on branch `final-20261226` (67c2e66), with no card.
**Every figure here is a prediction unless it says *measured*.** The measurements quoted are the PC's: the B fastest trace and the fast set
([fast-set record](2026-12-27-fast-set.md)) and the injection runs of 26-27 December ([injection record](2026-12-24-injection.md)). The
accuracy model is the step-by-step theory ([by-step.md](../accuracy-budget/by-step.md)) as corrected by the cloud's breakdown of 27 December, which
refitted it to those injection runs; its scripts are in the project's shared folder, not in the repository, so every number this record needs
from it is written out here.

**The units.** Accuracy is mean KL above the floor of harmless changes, on one WikiText-2 text of 32,000 forced steps (the 26-27 Dec runs' text),
unless it says "long sessions". A *unit* is one `bf16` rounding, 0.2 %. Time is ms a step with one request, two token rows, B fastest's settings
(13.6 ms a step). **KL per ms** is accuracy spent for each ms a step saved: the lower, the better the trade.

## The method in five steps (27 Dec)

Outcome: Accuracy first, then speed: a step gets a lossy path only if it has time left, tolerance, and a lever whose KL per ms beats the int8 dense rows

The two tracks of [OPTIMISING.md](../OPTIMISING.md#two-tracks-accuracy-first-then-speed), done for the Coder, step by step:

1. **How much error each step can stand** (track A): the same small error at one step at a time, 1, 2 and 4 units, its KL measured; the shares
   of a notional 0.05 say where one `bf16` rounding everywhere would do its damage (skill `map-accuracy`).
2. **How much time each step has left** (track B, part 1): its time in the trace against its floor (bytes over 639 GB/s, or its arithmetic).
3. **Sort every step into one of three:**
   - *lossy allowed:* time left and tolerant;
   - *exact only:* time left but sensitive, or the time left is waiting or launches that no rounding can remove;
   - *neither:* no time left, whatever its tolerance.
4. **For each lossy-allowed step, price its levers:** predicted KL, ms saved with one and two requests, KL per ms. A step can be tolerant and still
   have no lever left: its rounding may already be spent, or rounding more may save no time because the kernel waits on memory, not arithmetic.
5. **Hold each price against the dearest shortcut already served,** the int8 dense rows (`G4R_GV_I8=4`): 0.0008 for 0.47 ms, **0.0017 KL per ms**
   (0.0007 with two requests). A new lossy step has to cost less per ms than that, or it isn't worth taking. Then card runs check the parts of
   the prediction that the verdict rests on (the run sheet below), and the served A/B accepts or rejects the speed.

**The yardstick is itself in question.** The fast set's sets differ by 0.0008 where the int8 dense rows are added (0.0004 to 0.0012, *measured*),
but the int8 dense kernel alone, against the exact one, read 0.0001 in the injection runs (*measured*). If 0.0001 is right, the yardstick is 0.0002
KL per ms and every new lossy candidate below is ten times dearer still against it. Run `m3-yardstick` settles it first.

## Each step's accuracy against its time and floor (27 Dec, theory)

Outcome: The time left is in the experts (1.1-1.6 ms), the n-gram wait (0.7), the output projections (0.68), the linear attention's update (0.2-0.4) and the shared expert (0.26); the damage at one unit is in the state update, the router, the stream and the hyper-connections

Time from the PC's B fastest trace of 26 December (*measured*), floors from the cloud's bytes counts. Share: the step's part of a notional 0.05 if every
step made one unit of error, all of the step's places at once (the breakdown's hand route; *measured* where it says so, read off the nearest measured
step where it doesn't). Early: the share of that step's effect in layers 0-15, central (range over every set of the model's inputs that fits the
measurements within a factor of 1.5).

| Step (trace row) | ms now | Floor | ms left | Share of 0.05 at one unit | Early | Spent now (served or trial) | Class |
|---|---|---|---|---|---|---|---|
| Experts: gate and up, silu, down, gather | 2.12 + 0.11 + 1.77 + 0.18 | 2.5-3.0 | 1.1-1.6 | gate and up 0.0008, down 0.0006, shared input 0.0010, weights 0.0006, sum 0.0007 (*measured* family) | 78 % (34-87) | int8 inputs, served, nothing seen | **lossy allowed**, lever mostly spent |
| N-gram rows: kernels, then the wait | 0.18 + 0.6 | 0.10 | 0.7 | 0.0006 | all in layer 1 | scales in RAM, trial, exact | **exact only**: the time is waiting on the drive |
| Output projections, both kinds | 1.61 | 0.93 | 0.68 | 0.0008 + 0.0003 (*measured* family) | 81 % (32-89) | int8 inputs, served | **lossy allowed past layer 16**, lever spent |
| Linear attention: update and regroup | 0.41 + 0.08 | 0.35 (0.18 in f16) | 0.2-0.4 | **0.0137**, the largest (not measured) | 78 % (31-89) | f16 state, trial | **exact only** |
| Shared expert | 0.47 | 0.23 | 0.26 | 0.0009 + its gate 0.0002 | 78 % (34-87) | none if its type is `iq4_xs` (check) | **exact only**: no int8 form for its type |
| Host between steps | 0.2 | 0 | 0.2 | 0 | - | - | **exact only** |
| Linear attention: qkv | 1.30 | 1.11 | 0.19 | 0.0013 (*measured* family) | 81 % (32-89) | int8 inputs, served | **exact in layers 0-15**, int8 past them |
| Router | 0.29 | 0.10 | 0.19 (about 0.1 after launches) | **0.0114** (*measured*) | 67 % (18-81) | `bf16` scores, Radiance's | **exact only**, and f32 scores |
| Draft head | 0.57 | 0.40 | 0.17 | 0: a wrong draft is only rejected | - | 2-bit head rescored, served | lossy allowed, **finished** |
| Attention: block index (QSA) | 0.17 | 0.06 | 0.11 | 0 below 2,051 tokens | - | - | **exact only**: launches; past 2,051 tokens it is a choice |
| Linear attention: gate | 0.70 | 0.60 | 0.10 | 0.0003 | 81 % | int8 inputs, served | lossy allowed, **too little time** |
| Hyper-connections: read and mix, write | 0.75 + 0.24 | 1.0 in 8 bits (1.99 in `bf16`) | none | read 0.0022, write 0.0017 (*measured* through the read), the stream behind them **0.0060** (*measured*) | 79 % (33-88) | 8-bit weights, trial | **neither**: at its floor only by rounding; win accuracy back here |
| Attention: q, gate, k, v | 0.34 + 0.05 | 0.45 | none | q 0.0012, k and v 0.0002 | 76 % | int8 inputs, served | **neither** |
| Attention core and regroup | 0.24 + 0.03 | not worked out | ? | 0.0004 | 75 % | Radiance's f16 cut-offs | tolerant, time unknown |
| Output layer | 0.84 | 0.82 | 0.02 | 0.0015 by hand, 0.0115 by gradient: nothing after it softens an error | - | f32 logits | **neither** |
| Token lookup | 0.01 | 0 | 0.01 | 0.0011 | all | `iq4_xs` table | **neither** |

**What this says:**

- Four steps carry most of the damage a uniform `bf16` rounding would do: the linear attention's state update (27 %, **not measured**), the router
  (23 %, *measured*), the residual stream (12 %, *measured*) and the hyper-connections' read and write (8 %). None of them has time left that rounding
  can buy.
- The time left is mostly in the experts, the n-gram wait and the output projections. The first and third are tolerant, but their lossy lever,
  int8 inputs, is already served. What is left there is latency and launch shape: exact work.
- **The "78 % in the first 16 layers" claim is not settled.** The model's central inputs give 67-81 % by step; inputs that fit the measurements as
  well give 18 % to 89 %. Every "past layer 16" verdict here rests on it. Run `m1-split` settles it.

## Steps that take only exact speedups (27 Dec, theory)

Outcome: State update, router, expert sum, shared expert, qkv in layers 0-15, the n-gram wait, the hand-over and QSA's index: about 2 ms left between them, none of it for rounding

| Step | ms left | Why exact only | The exact levers, with their status |
|---|---|---|---|
| Linear attention: state update | 0.2-0.4 | the most sensitive step (27 % of the one-unit total), its error kept and built on every token | two workgroups a head (open); `ssm_ab` in the update's prologue (open, 0.1-0.15); the f16 state (trial) is lossy: priced below |
| Router | about 0.1 after launches | 23 %, *measured* four times the earlier theory; an error before a choice swaps experts | router, top-k and plan in one launch (open, upstream); **f32 scores, for accuracy and no speed** (upstream issue) |
| Expert sum (gather) | 0.18-0.21 | sensitive (0.0007 at one unit, in a chain) and no arithmetic worth rounding | fold into a neighbour (every fold so far added registers and lost) |
| Shared expert | 0.26 | its type (`iq4_xs`, assumed: check with `tools/skeleton.py`) has no int8 path; int8 iq4 dense rows were rejected, 0.05 ms | inside the routed launch at its own type (open, ExLlamaV3 #627) |
| Linear attention: qkv in layers 0-15 | about 0.06 of its 0.19 | early layers count most if the split holds | `G4R_GV_HOLD`, `G4R_GV_W16=2` (written); int8 past layer 16 only: a per-depth variant, priced below |
| N-gram wait | 0.6-0.7 | the card waits on the drive or RAM: nothing to round | scales in RAM (won, trial); a cache of whole rows (measure first) |
| Host between steps | 0.2 | no arithmetic | kernel arguments in VRAM (needs resizable BAR, off by the maintainer's choice) |
| QSA block index | 0.11 | below 2,051 tokens the selection is already skipped (`qsa_use`): only the block keys run, and they are needed once the context passes 2,051, where the choice is sensitive | fewer launches, Radiance's code: an upstream question, below rule 10's 0.1 ms |

**Three accuracy costs that buy no speed,** to win back rather than spend (all *predicted*; the runs in the sheet check the first two):

| Rounding | Whose | Predicted KL | Speed it buys | Fix |
|---|---|---|---|---|
| `bf16` router scores | Radiance's | 0.0018 (from the router's *measured* law, a short step from 0.3 % to 0.2 %) | none: f32 scores cost nothing measurable | upstream issue, with `router-rel-0.2` and an f32 arm |
| `bf16` residual stream | Radiance's | 0.0010 (the stream's *measured* law) | 0.01-0.02 ms (8 MB a step more in f32) | upstream issue |
| int8 dense rows in layers 0-15 | ours | 81 % of the int8 rows' 0.0008, so about 0.00065, if the split holds | about 0.16 ms (a third of 0.47) | a per-depth choice of kernel: needs code |

## Steps that can take a lossy path, and every lossy candidate priced (27 Dec, theory)

Outcome: Of nine lossy candidates only one comes near the int8 dense rows' price: 8-bit hyper-connections past layer 16 (0.0010 KL per ms, 0.0004-0.0038). Fewer experts is 6 to 25 times dearer, a lighter expert type 30 times and barred by the weights rule; narrower inputs and QSA buy no time

The tolerant steps with time left are the experts, the output projections past layer 16, the draft head and the linear attention's gate. For each
lever: was it tried, what it would cost, what it would save. ms with two requests is for the step that serves both.

| # | Candidate | Tried? | Code it needs | KL predicted | ms saved, one request (two) | KL per ms, one (two) | Against 0.0017 (0.0007) |
|---|---|---|---|---|---|---|---|
| 1 | **8-bit hyper-connections past layer 16 only** (`bf16` in layers 0-15) | no; all layers *measured*: 0.0027, long sessions 0.0068, 0.9 ms | per-layer 8-bit weights: Radiance's switch is all layers and `G4R_HC=4` can't take 8-bit: our `G4R_HC` path with 8-bit weights, or upstream | 0.0006 (0.0003-0.0018); long sessions 0.0014 (0.0008-0.0046) | 0.6 (0.6) | **0.0010 (0.0010)**; 0.0004-0.0038 | **at or below it**, if the split holds |
| 2 | Int8 dense rows past layer 16 only (exact in 0-15): a give-back | no | per-depth kernel choice | gives back about 0.00065 of 0.0008 | loses 0.16 (0.4) | the early part costs 0.004 (0.0016-0.0045) | take it back, if `m3` confirms 0.0008 and `m1` the split; keep int8 everywhere if the int8 rows cost 0.0001 |
| 3 | Fewer routed experts, 9 of 10, past layer 16 | no; `G4R_TOPK` (all layers) written, built into 7ebe95d, never run | per-layer top-k (a host change in `qwen4exp_gguf.cpp`, a build) | 0.0026 (0.0006-0.014) | 0.23 (0.45) | 0.011 (0.006); 0.002-0.08 | **6-9 times dearer** |
| 4 | Fewer routed experts, 8 of 10, past layer 16 | no, as 3 | as 3 | 0.009 (0.002-0.05) | 0.47 (0.9) | 0.019 (0.010); 0.004-0.14 | 11-14 times dearer |
| 5 | `G4R_TOPK=9`, every layer | no, as 3 | **switch only**: runs on today's build | 0.009 (0.004-0.017) | 0.35 (0.7) | 0.026 (0.013) | 15-19 times dearer |
| 6 | `G4R_TOPK=8`, every layer | no, as 3 | switch only | 0.027 (0.012-0.06) | 0.7 (1.4) | 0.039 (0.019) | 23-27 times dearer |
| 7 | A lighter expert type past layer 16 (down `iq4_nl` to `q2_0`, or gate and up `iq3_s`/`iq3_xxs` to `iq2_s`) | no; "a lower-bit copy of cold experts" was rejected ([SHORTCUTS.md](../SHORTCUTS.md)) | a repack: changes the weights, so it needs the maintainer's lossy entry in `rewrites.toml` and a requantiser from the full-precision Coder | down: 0.014 (0.008-0.04) over about 26 layers | 0.28 (0.5) | **0.05 (0.03)**; 0.03-0.14 | **about 30 times dearer, and barred** |
| 8 | Expert inputs below int8 past layer 16 | yes: int4 inputs rejected (the grids reach 43 and 62, past a 4-bit dot) | a new kernel | small | **about 0**: at one token row the expert kernels have half or less of their memory time in arithmetic, and a row's inputs are 2.5 KB of about 20 MB read | no saving to price | no |
| 9 | Output-projection inputs below int8 past layer 16 | no | a new kernel | small | **about 0**: these rows wait on memory; the inputs are 6 KB of 13 MB a launch, and `q5_K`/`q6_K` values don't fit a 4-bit dot | no saving | no; the 0.68 ms left is exact work (`G4R_GV_HOLD`, `W16`) |
| 10 | QSA's block choice at short context | no | Radiance's code | 0 below 2,051 tokens, a choice channel past them | under 0.1, mostly its 12-73 launches | - | no: nothing lossy to take, and below rule 10 |
| 11 | Int8 matrix cores for prompt dense rows | the experts' form tried (`G4R_WM_I8`: -9 to +57 %, no pattern, not merged) | a new kernel | not scored by a forced text (prompt steps only reach later tokens through the cache and the state): price with `dense.in` `qgrp`, `phase=prompt`, on long sessions | prompts only: dense rows 11.7 of 42 s at 135K, floor 4.5; perhaps 3-5 s | in seconds a prompt, not ms a step | separate account: prompt speed |

**How the figures were made** (calculated):

- *Experts' share past layer 16:* 0.28 of the experts' effect at a given error (0.15-0.80 over the fits); past layer 24, 0.17; past 32, 0.09.
- *Fewer experts:* the error is the routing weight dropped and renormalised away, taken as 2.5-6 % of the block's output for 9 of 10 (4 central) and
  5-12 % for 8 of 10 (8), as `tools/inject/model.toml` guesses, then read off the experts' *measured* law (0.0019 at 1.5 %, 0.0056 at 3 %, 0.017 at
  6 %; above 6 % it is extrapolated). My own estimate for evenly spread experts is larger (15-25 % for 8 of 10), so the central figures may be low.
  The route log (run sheet, step 3) replaces the guess with the real dropped weight. ms: the dropped ranks' share of the expert kernels' 3.89 ms
  (bytes; the kernels run at 86-100 % of memory speed); two requests rarely share an expert, so about twice. The draft head routes with the same N,
  which can lower acceptance and cost speed back.
- *Lighter expert type:* the simulated weight errors of [by-step.md](../accuracy-budget/by-step.md) (iq4_nl 8.7 %, q2_0 39.5 %, iq3_s 12.3 %,
  iq3_xxs 18.4 %, iq2_s 26.1 %) on the weights' own model, which reads low by about two against the IQ3_S pack's *measured* 0.17; a late layer counts
  0.42 of an average one. Bytes: an expert is 640 x 2560 a matrix, so one layer's ten experts read 9.2 MB of `iq4_nl` down against 5.1 MB of `q2_0`.
  Which layers carry which type is not in the records: about 26 of the 39 `iq4_nl` down layers are taken to be past layer 16.
- *8-bit hyper-connections past 16:* the read's early share (79 %, 33-88) of the *measured* cost; two thirds of the *measured* 0.9 ms, since
  every layer reads the same bytes. With 8 bits in layers 0-15 only, the reverse, it would cost 0.0021 for 0.3 ms, 0.007 per ms: **if the 8-bit
  hyper-connections ship, the early layers are where they cost most for least.**
- *Pairs:* the theory adds errors that work through expert swaps at 0.73-0.89 of their sum. One pair is already checked from *measured* figures: set B
  (set A plus 8-bit hyper-connections) read 0.0039, and set A 0.0012 plus the 8-bit weights alone 0.0027 make 0.0039. The pairs to suspect of adding
  more than their sum are one rounded input read by several matrices, a fixed weight error kept in the state or the cache, and runs of neighbouring
  layers: any "exact early, cheap late" plan changes 16 or 32 neighbours at once, so its whole set is scored together.

**Ranking, best first:** (1) 8-bit hyper-connections past layer 16, waiting on the maintainer's decision on 8-bit hyper-connections at all, and code;
(2) the give-back of the int8 dense rows in layers 0-15, if they really cost 0.0008; (3) fewer experts past layer 16, only if the route log shows
ranks 9 and 10 carry under about 3 % of the weight; (4) `G4R_TOPK=9` on today's build, expected dear; (5) prompt int8 dense, a separate account.
Not worth a run: a lighter expert type, narrower inputs, QSA's choice.

## The run sheet for the PC (27 Dec, planned)

Outcome: Planned, not run: five runs on today's build settle the yardstick, the 16-layer split, the router's one-unit cost and fewer experts (about 6 hours); the rest needs one build (about 12 hours more)

**Starts only on the maintainer's go,** after the hold points in [STATUS.md](../STATUS.md) (LiveCodeBench, the 8-bit hyper-connections); it changes
nothing that is served. The stages `m1` to `m4` are in `tools/inject/plan.py` on this branch (`plan.py list`); each runs with
`tools/inject/run.sh STAGE PLUGINS`, which writes the plan before the run, waits its turn on the card and reports. Each forced arm is about 8.5
minutes; each stage adds its reference, four floor arms and, with the model's places, a sham arm. Expected figures are mean KL above the floor
unless they say otherwise; "if not" says what a miss means.

### Pins: write these at the top of every stage's record

```bash
git fetch origin claude/project-thread-fcky5r && git worktree add ../acc FETCH_HEAD && cd ../acc  # docs and tools only: the plugins are 7ebe95d's
REL=RELEASE_DIR                              # the release directory of the 7ebe95d build, served as the trial on 27 Dec
head -1 "$REL/COMMIT"                       # 7ebe95d..., and no "dirty" line
[ "$(cat "$REL/SOURCES")" = "$(tools/source_id.sh)" ] || echo "STOP: the build is not from these plugin sources"
P=$REL/radiance_home
export MODEL=build/model/qwen3.8-flash-next-coder-iq1_m.rad
sha256sum "$MODEL"; cat build/pack/pack.sha256    # the same hash, and the same as the 26-27 Dec injection runs' pack; otherwise stop
export KLD_FORCE=WIKITEXT2/wiki.test.raw KLD_PARTS=8; sha256sum "$KLD_FORCE"   # the 26-27 Dec text
podman image inspect --format '{{.Digest}}' docker.io/stilldeadcode/radiance:2.13.0
tools/card.sh status; tests/vram_bw.sh            # nothing else on the card; memory at full speed (about 639 GB/s), power level as 26-27 Dec
tools/check.sh; tools/card.sh -n inj-check tests/inject_gpu_check.sh   # must end "all 28 passed"
```

**The reference** (every stage, as `plan.py` writes it): `serve/coder-default.env` and `.yaml`, our exact kernels (`G4R_I8=0 G4R_GV_I8=0`), the
`i8` KV cache, one request, drafts as served, the 2.13.0 image with `--user=0:0`. It is the 26-27 Dec reference, so the new arms compare with the laws
in `tools/inject/model.toml`; the `bf16` KV reference of the skill is used only where a stage is about the KV cache. B fastest's own switches
(`RADIANCE_HC_QUANT_E4M3`, `G4R_GDN_F16`, `G4R_NGRAM_SCALES`) are off in the reference and on only where an arm names them.

### Phase 1: today's build, no new code (about 6 hours)

| Step | Run | Card time | What it decides |
|---|---|---|---|
| 1 | `tools/inject/run.sh m3-yardstick $P` | 1.1 h | the price every lossy candidate is held against |
| 2 | `tools/inject/run.sh m1-split $P` | 1.7 h | the 16-layer split, which every "past layer 16" verdict rests on |
| 3 | the route log (below), untimed | 0.5 h | how much weight ranks 9 and 10 carry: whether fewer experts is worth a run |
| 4 | `tools/inject/run.sh m4-topk $P`, only if step 3 passes | 1.0 h | what fewer experts costs, measured |
| 5 | `tools/inject/run.sh m2-ends $P` | 2.0 h | the router at one unit, the token lookup, the output layer |

**Step 1, `m3-yardstick`** (the int8 rows alone and together):

| Arm | Expected | If not |
|---|---|---|
| `gv-i8-alone` (`G4R_GV_I8=4`) | 0.0001 (26 Dec injection) **or** 0.0008 (the fast set's difference): the question | between them: take the measured value as the yardstick |
| `i8-alone` (`G4R_I8=1`) | 0.0000 (*measured* -0.0002) | above 0.0005: the int8 experts aren't free; recheck the fast set's v0.1.5 row |
| `served-calc` (both) | the two alone added, within the run's spread | more than their sum: the shared rounded inputs add up; score every plan as a whole |

Then: yardstick = `gv-i8-alone` / 0.47 ms (one request) and / 1.2 ms (two). **If it is 0.0002 or less, stop the lossy track except candidate 1,**
and record that int8 dense rows are nearly free.

**Step 2, `m1-split`.** Early share s = early band / (early band + late band). The claim to test: s about 0.78.

| Arms | Expected | Range of the fits |
|---|---|---|
| `router-1-L0-15`, `router-1-L16-47` (1 %) | 0.0074 and 0.0034, s 0.68; the two together about 1.0-1.2 times the *measured* all-layer 0.0097 | s 0.20-0.82 |
| `block-4-L0-15`, `block-4-L16-47` (expert sum, 4 %) | 0.0059 and 0.0023, s 0.72 (the model, not scaled: no all-layer `moe.block` law yet) | s 0.27-0.85 |
| `router-3-L0-7`, `router-3-L40-47` (3 %): the sharp test | about 0.019 and 0.002, ratio about 10 | ratio 0.3-30, median 4 |

- **s at least 0.75 in both pairs:** the split holds; candidates 1-4 are priced as above.
- **s 0.6-0.75:** partly; recompute candidates 1-4 with the measured s (each late cost scales with 1 - s).
- **s below 0.6:** depth matters less than the theory says: drop every per-depth variant (candidates 1-4) and price them at the all-layer rate.
- The two pairs disagree by more than 0.15 in s: the split differs by step; use each step's own s, and add the out-projection band test of phase 2.

**Step 3, the route log** (untimed: the stream waits after each layer):

```bash
printf 'route %s docker.io/stilldeadcode/radiance:2.13.0 opt:--user=0:0 G4R_I8=0 G4R_GV_I8=0 G4R_ROUTE_LOG=/cache/route.log\n' "$P" > /tmp/route-arms.txt
DRY=1 KLD_PROMPTS=/dev/null tools/ab/accuracy.sh m-route-base "$P" short >/dev/null
CYCLES=0 KLD_SRC=cipher BASEYAML=build/ab/m-route-base-in/base.yaml tools/ab/ab.sh m-route /tmp/route-arms.txt
L=build/ab/m-route/cache-route/route.log
python3 -I tools/route_study.py "$L"                                  # every layer
awk '$1 != "S" || $4 >= 16' "$L" > /tmp/route-late.log && python3 -I tools/route_study.py /tmp/route-late.log   # layers 16-47
```

The log must not be empty (the routers that `moe_route_log` skips write nothing; then say so and stop the fewer-experts line). Read "G4R_TOPK=9" and "=8": the weight dropped, w9 and w8, all layers and past layer 16. The error on the block's output is about 1.0-1.6 times
the weight dropped (calculated). **Run step 4 only if w9 is under about 3 % past layer 16** (then candidate 3 would cost about 0.0010 for 0.23 ms,
near the yardstick). Otherwise record fewer experts as priced out, with the log's figures, and skip step 4. Also record how many experts two rows
share: the step's floor rests on it.

**Step 4, `m4-topk`** (only if step 3 passed):

| Arm | Expected | If not |
|---|---|---|
| `topk-9` | 0.009 (0.004-0.017) | from the route log's w9: KL = the experts' law at 1.0-1.6 times w9; outside that, the dropped weight is no guide and fewer experts needs its own law |
| `topk-8` | 0.027 (0.012-0.06) | as above with w8 |

Only if `topk-9` costs under twice the yardstick per 0.35 ms does a timing A/B follow (phase 4).

**Step 5, `m2-ends`:**

| Arm | Expected | If not |
|---|---|---|
| `router-rel-0.2` (one unit, directly) | **0.0018** (0.0009-0.0036): what `bf16` router scores cost | under 0.0009: the router's law bends at small errors, and the f32-router issue loses its main figure |
| `router-bits5` (four times the `bf16` rounding) | about 0.006 | far from the noise arm at 0.67 %: a real rounding differs from noise of its size here |
| `embed-rel-2`, `-4`, `-8` | 0.0013, 0.0024, 0.0044, read back to about 0.00017 at one unit | the lookup is not where the theory puts it (1 % of the total) |
| `logits-rms-0.4`, `-0.8`, `-1.6`: **read each arm's KL against the reference itself**, not above the floor | 0.0009, 0.0033, about 0.012 | far below: the logits are less sensitive than both routes say; first re-read stage 2a's logits arms of 26 Dec the same way, which needs no card |

**Then, still no card:** each result into `tools/inject/model.toml` (with this stage as its source) and `tools/inject/budget.py sensitivity`, which
must no longer name the router or the split as unsettled.

**The f32 router itself.** Before writing code, read Radiance 2.13.0's fused and unfused router ops for the type of their scores. If any path keeps
f32 scores (with a router rule set, the fused router is left out), an arm on that path against the reference measures the `bf16` cost directly:
expected 0.0018. If none does, `router-rel-0.2` stands for it in the upstream issue.

### Phase 2: one build, new injection points and the per-depth forms (about 6 hours with the build)

All edits in one round, then one build in a new directory (40 minutes or more; nothing timed beside it). Each needs its own check before its run.

1. **`layer=` for our own launches** (`dense.*`, `moe.*`; today only the model's places take it): the model plugin names the layer before each
   block's launches. Then the out-projection band test the breakdown proposed: `dense.out` at K 6144, layers 0-7 against 40-47, at 1 % and 4 %.
   Expected ratio 34 at 1 %, 19 at 4 % (fits 1-107, median 17). Under 5: depth matters little for the dense rows.
2. **The int8 dense rows by band:** `dense.in` `qgrp` at the served int8 size, layers 0-15 only, then 16-47 only. Expected the early band about 81 %
   of `gv-i8-alone`. This prices candidate 2 without a new kernel.
3. **A place in the linear attention's state** (the largest unmeasured row, 27 % of the total): noise on the state after each update, 1, 2 and 4 %,
   read back to units. Expected 0.0022 at one unit, and at most about 0.003, since the f16 state (about an eighth of a unit) showed nothing. If the
   state can't be reached from the plugin, write so and leave the row "not measured".
4. **The 27 Dec plan's stage 3 points:** the n-gram layer, the linear attention's output, attention's output ([plan](2026-12-27-accuracy-by-step.md)).
5. **Per-layer top-k** (`G4R_TOPK` with a first layer), only if step 4 of phase 1 ran and came within twice the yardstick.
6. **8-bit hyper-connections in layers 16-47 only,** only if the maintainer has said yes to 8-bit hyper-connections at all; it is a lossy rounding of
   weights at load, so it also needs his entry in `rewrites.toml`. Expected 0.0006 (0.0003-0.0018) on WikiText-2, 0.0014 on long sessions, for 0.6 ms.

Then the 27 Dec plan's stages 1 and 2 (each step at 1, 2 and 4 units, about 54 runs, 7.6 hours), which fill every row of the map; they can run
before or after the items above, and its stage 1 needs the census's shapes as that record says.

### Phase 3: the chosen set and its pairs (about 2 hours)

The set is B fastest with whatever phases 1 and 2 kept (for example: int8 dense rows exact in layers 0-15, 8-bit hyper-connections past 16 only).
One stage with the set as one arm, each changed part alone, and the pairs of neighbouring changes. Expected: the set at 0.73-0.89 of its parts' sum
(the theory) or their sum (as B measured). **More than 1.2 times the sum:** the parts don't add; take back the last part chosen and score again.
Also on long sessions (`tools/ab/accuracy.sh`), where B fastest read 0.0128: the set must not read higher than B fastest there.

### Phase 4: the served speed (about 1.5 hours each)

Only for what passed its KL gate. `tools/ab/ab.sh` with `FRESH=1 CYCLES=4 TWO=1`, the frozen texts in `G4R_CORPUS`, the control first:

```text
bfast    REL/radiance_home docker.io/stilldeadcode/radiance:2.13.0 opt:--user=0:0 G4R_NGRAM_SCALES=1 RADIANCE_HC_QUANT_E4M3=1 G4R_GDN_F16=1
topk9    REL/radiance_home docker.io/stilldeadcode/radiance:2.13.0 opt:--user=0:0 G4R_NGRAM_SCALES=1 RADIANCE_HC_QUANT_E4M3=1 G4R_GDN_F16=1 G4R_TOPK=9
```

Expected for `topk9`: 0.35 ms a step less with one request (about +2.5 % tok/s if drafts are accepted as often), 0.7 with two. Read the tokens a step
too: the draft head routes with the same N. **Accept** only a gain beyond the paired 95 % range whose KL per ms (phase 1 or 3) is under the yardstick,
at one request and at two. The per-depth forms of phase 2 are timed the same way against the same control.

### Write-back

Each result in its section here (the measured column beside the expected one), `tools/attempts.py index`, the laws into `tools/inject/model.toml`,
the map's rows into [by-step.md](../accuracy-budget/by-step.md) as measured, every losing switch out of the source (rule 8), and the served config
changed only on the maintainer's yes. Upstream issues for the `bf16` router scores and the `bf16` stream, each with its run.

| Phase | Card time | Needs |
|---|---|---|
| Pins and checks | 0.3 h | nothing |
| 1: yardstick, split, route log, fewer experts, ends | about 6 h | today's build |
| 2: new points, per-depth forms, the 27 Dec plan's stages 1-3 | about 6 h, plus 7.6 h for stages 1-2 | one build |
| 3: the chosen set and its pairs | about 2 h | phase 2 |
| 4: served A/Bs | about 1.5 h each | each part's KL gate |
