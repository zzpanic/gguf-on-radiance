# 24 December 2026: drafting two and three tokens a step

Worked out in a cloud session on the CPU, from the source, earlier traces and records. **Measured** means read from a trace or an earlier run,
**calculated** means arithmetic on measured figures, **inferred** means the likeliest reading. Nothing here was built with hipcc or run on the
card; the kernels were run on the CPU (`tests/emu_check.sh`), the rest was only parsed.

## Where a deeper draft's extra rows go, and what can make them cheaper (24 Dec)

Outcome: An extra verify row costs about 4.0 ms; exact fixes can take back about 0.6-1.3 ms of it, so depth 2 would gain 3-6 % over depth 1, not 30 %

A step at depth 1 is two token rows, 15.5 ms; depth 2 is three rows and depth 3 four. Each row past two costs about 4.0 ms (23.65 against 15.61
ms a step with two requests, 23 December), and each draft past the first another serial pass of the MTP head, 0.46 ms (18-19 Dec traces).
[What an extra token row costs](2026-12-23-rows-and-ngram.md#where-an-extra-token-rows-time-goes-23-dec-from-traces) splits the row; here
each part against its floor and what could take it back:

| Part of one more row | ms a row | Floor | Exact fix | Most it can save | Status |
|---|---|---|---|---|---|
| Experts' own bytes | 1.2 | 1.2-1.5 (0.96 GB more at most) | none: the bytes are new | 0 | |
| Dense layers: arithmetic, no new bytes | 1.3 | 0.3-0.5 (each weight times one more row, at the dot rate) | kernels built for three and four rows; two weight rows a wave; 16-wave blocks from three rows | 0.2-0.6 a row (calculated) | written: `G4R_GV_TIGHT=2`, `G4R_GV_TIGHT_RPW=1`, `G4R_GV_W16=2` |
| N-gram rows read from the drive (the unexplained 0.9) | 0.9 | 0 | the table's scales in RAM: one read a cold row, not two | about half: 0.45 a row | written: `G4R_NGRAM_SCALES=1` (23 Dec) |
| Linear attention | 0.3 | | Radiance's own kernel | 0 here | |
| Output layer and hyper-connections | 0.1 | | the output layer is in the tight forms above | under 0.05 | |
| Small parts and gaps | 0.2 | | the launches are the same 1,048 at two rows and four: no launch is added | 0 | |
| One more draft pass (MTP head, serial) | 0.46 | 0.40 | | under 0.1 | |

**Dense rows at three and four token rows run the general kernel.** `G4R_GV_TIGHT=1` covers one and two rows only, so a depth-2 or depth-3 step
falls back to `gg_gemv_kernel`, which is built for up to eight rows and tests each at run time: the overhead `G4R_GV_TIGHT` removed at two rows
(0-19 % a shape, 22 Dec) is back at three and four. That is the first fix below.

Calculated, one request, today's acceptance at depth 1 (1.85 tokens a step, so a1 = 0.85), a2 the chance the second draft is accepted when the
first was (`tools/profile/depth_table.py --rows ... --draft 0.46 --accept ...`):

| | depth 1 | depth 2, a2 = 0.61 | depth 2, a2 = 0.70 | depth 3, a2 0.70, a3 0.60 |
|---|---|---|---|---|
| Step today, ms | 15.5 | 20.0 | 20.0 | 24.5 |
| tok/s today | 119 | 118 | 122 | 115 |
| Step with all fixes at their expected gain, ms | 14.8 | 18.4 | 18.4 | 22.1 |
| tok/s with them | 125 | 129 | 133 | 127 |

- The fixes' expected gain: the scales in RAM 0.7 ms at two rows (23 Dec's 0.6-0.8, on text whose rows aren't in RAM) and 0.45 for each row past
  two; the dense forms 0.4 for each row past two. So about 0.85 ms a row, inferred.
- a2 = 0.61 comes from 18 December's coupled depth 2 (62-63 % of drafts accepted, a1 0.775 then); 0.70 is a guess for today's rerank. **Depth 2
  pays at today's costs only if a2 is above 0.63, and above 0.53 with the fixes on both depths.** Depth 3 needs a3 above about 0.6 on top.
- So depth 2 would gain **3-6 %** over depth 1 with the same fixes, and the fixes 5 % on their own. 150-170 tok/s would need rows nearly free
  (about 1 ms each) and DFlash2's acceptance near its model card's; neither is in sight on this card.
- Two requests at depth 1 already make steps of four rows: every fix here helps them too (0.67 ms expected for `G4R_GV_W16=2` alone, 23 Dec).

## Depth 2 and 3 have never written depth 1's text (24 Dec, from records)

Outcome: Greedy text at depth 2-3 differs from depth 1 in Radiance's attention, not in our kernels: a lossy change, priced by KL

Greedy verify keeps a draft's text the same only as far as each row's logits are the same bits whatever the rows beside it. Measured before:

- 13-14 Dec: depth 2 and 3 changed 9 and 8 of 18 outputs against depth 1; depth 1 matched depth 0 on the short prompts and differed on the long one
  from character 279 ([write-offs](earlier-write-offs.md); shared folder `coder-builds/g8-adaptive`).
- 16 Dec: the int8 expert rows keep their bits at any row count (`tests/quad_check.sh`, `tests/rows_checks.sh`); attention is launched at
  `max_q_len`, so Radiance picks another attention kernel for three or four query rows ([deeper drafts](2026-12-16-concurrency.md#deeper-drafts-for-one-request)).
- 17 Dec: one-row attention queries (`Q4G_ATTN_ROWS=1`) didn't bring depth 2 back to depth 1's text, and changed depth 1's.
- 24 Dec, CPU: the dense rows give each token row the bits it gets alone at two, three and four rows, in the served form and the new ones
  (`tests/emu_check.sh`, "dense row").

So what moves the text with depth is inside Radiance (attention, and possibly its linear attention at more query rows), and the differences are of
the size a harmless change makes. The maintainer's rule (24 Dec): lossy changes are acceptable, and only a bit-identical change counts as zero
loss. So depth 2 and 3 are lossy, though no kernel of ours rounds anything more: they are priced by their KL against the budget, beside a harmless
change ([KL.md](../KL.md)), in run 6. Every fix below is bit-identical (zero loss): each row's bits are the same as without it, at any depth.
Finding which Radiance kernel changes with the query rows is an issue upstream, with the forced texts as the reproduction; if it were fixed,
depth 2 and 3 would be zero loss too.

## Dense rows built for three and four token rows: `G4R_GV_TIGHT=2`, `G4R_GV_TIGHT_RPW=1` (24 Dec)

Outcome: Written, the same bits on the CPU for every dense type, catches a planted error; not built, not timed

- **`G4R_GV_TIGHT=2`:** `G4R_GV_TIGHT=1`, and `gg_gemv_exact_kernel` built for exactly three and four token rows, for the dense and output layers'
  pair forms. No test or branch on the rows, every load unconditional, three units a lane in flight, as at two rows. 16-wave blocks where
  the staged rows pass 16 KB, as at two rows (all of the Coder's large rows at three and four).
- **`G4R_GV_TIGHT_RPW=1`:** with it, two weight rows a wave in 8-wave blocks at three and four rows on wide weights (N / 16 >= 128, as the general
  kernel's own rule). A unit's token values are read from LDS once for both rows, so half the LDS reads a weight row: the "activations held across
  weight rows" line of the shortcut inventory, in a form that keeps the bits. Needed as a pair with the first: the general kernel already takes two
  rows a wave at three rows and more, and one row a wave was 3-35 % slower there (18 Dec), so `G4R_GV_TIGHT=2` alone may lose to it.
- Both are read at load and logged; both off. Without them nothing changes: the I8 forms (`G4R_GV_I8=4`) keep their own kernels.
- `tests/emu_check.sh` (CPU, 15 s) runs the real kernel source: every dense type at 3 and 4 rows, 8 and 16 waves, one and two rows a wave, against the
  general kernel at one and two rows a wave; each row of a 2-4 row step against the same row alone; and `gg_launch_exact` with the grid `gg_gemm`
  gives it (rows a wave, short last block, a 2,053-row matrix). All pass. With a 0.1 % error planted in the 3- and 4-row sums only, the
  3-4 and row lines fail, as they should. Not covered: the f32 output layer's form (the same template with another output type), and
  `gg_gemm`'s own choice of form, which only the build and `tests/row_sweep.sh` exercise.
- Cost: 6 new kernels a type and chained form (3 and 4 rows, 8 and 16 waves, two rows a wave), about 120 in all. A form that loses comes out (rule 8).
- Expected, calculated: dense rows at three rows would cost what tight rows cost at two plus 1.3 ms, against the general kernel's 1.3 ms plus its
  0-19 % overhead: **0.2-0.6 ms a depth-2 step**, twice that at depth 3. A bench can only reject it (rule 5).

## DFlash2 with the drafter's own tap: `RADIANCE_DF2_TAP=mean` (24 Dec)

Outcome: The tap fix is in the plugin and the converter is back; nothing built. DFlash2 pays only from about 2.75 tokens a step

- The patch from the shared folder (`dflash2-mapping`, also `patches/dflash2-tap-mean.patch`) applies to today's `qwen4exp_gguf.cpp` unchanged:
  `RADIANCE_DF2_TAP=mean` taps the mean of the four streams of `b_h` after layer i (`pool_rows` at k = 4) in place of layer i + 1's normed input,
  which is what incoai's drafter was trained on. The log says which tap is on ("DFlash2 taps: ..."). Off, nothing changes.
- The converter that appends the drafter to a pack (`tools/dflash_gguf.py`, `tools/lm_head_shard.py`, `tools/dflash_gguf_common.py`,
  `tools/dflash_df2.rules`, `tests/dflash_convert.sh`) was taken out on 22 December and is back from git, on 2.13.0's image; parsed, not run.
  It converts the drafter's own GGUF weights to Radiance's int8 and 2-bit forms (the drafter only proposes, so the text doesn't depend on it).
  The target's weights are untouched. It writes into the pack in place, so it works on a copy.
- Still unchecked, from the mapping: that `pool_rows` at k = 4 averages four consecutive groups of 2,560 (the reference's `unflatten`), that the
  fused write-read leaves layer i's write in `b_h` by the time the tap reads it (one run with `RADIANCE_HC_WRITE_READ=0` must give the same
  acceptance), and what Radiance's DFlash2 block does with a q6_K output layer (grep the log for "rerank").
- **What it must reach, calculated:** a 4-row step without the MTP head's passes and with one drafter pass (about 0.9 GB of drafter and draft head
  read once, 1.5-2 ms) is about 23 ms, or about 21.5 with the row fixes. Against depth 1's 119 tok/s that needs **2.75 tokens a step, or 2.55 with the
  fixes**. The drafter's card claims 2.8-3.3 on the unpruned model; on 12 December, with the wrong tap, 3 drafts made 55.9 tok/s against MTP's 82.5.
  Measure its tokens a step first (run 5); below 2.5 it stops there.

## Wave sums pinned against a compiler that sinks them: aiter #9613 (24 Dec)

Outcome: Written, zero loss (the same bits and instructions); a disassembly check for the pattern; not built

aiter found that ROCm 7.1's compiler for gfx1201 moved the last DPP step and the `v_permlanex16` of a wave reduction into the caller's
`if (lane == 0)`, where only one lane runs, so a block sum came out three quarters of the truth. Every kernel of ours sums a row with
`r4d_wave_sum` (or `red16`) and then stores it from `if (lane == 0)`: our checksums pass on today's compiler, but a compiler update could break
every dense and expert row at once. Both now end with an empty `asm` on the result, which emits nothing and can't be moved into the branch,
aiter's own fix. `tools/profile/sunk_sums.py` lists any exchange issued while exec is narrowed, in a build's disassembly
(`tools/profile/kernel_resources.sh`); it is a heuristic over straight-line text, so a hit is a place to read. Checked on a made-up disassembly
(`tests/profile_test.py`); not run on a real build. On the card: the checksums of `tests/so_tests.sh` and `tests/rows_checks.sh` must not change.

## Which depth pays: `tools/profile/depth_table.py` (24 Dec)

Outcome: A tool that turns served depths, or a row-cost table and acceptance, into tokens a ms a depth and the step time each depth must reach

- From a served A/B whose arms set `yaml:num-speculative-tokens=D`: medians of ms and tokens a step for each depth, the acceptance of each draft
  given the ones before it (worked out from depth to depth), tok/s, the best depth, and the step time at which each depth would tie the best
  shallower one. It also says which depth's text differs from depth 0's.
- As a forecast, from a verify step's time at each row count (`--rows`), one draft pass (`--draft`, serial MTP; `--draft-once` for a drafter that
  writes its drafts in one pass) and the acceptances (`--accept`). The tables above are its output.
- `tests/profile_test.py` checks it on a made-up A/B (three cases, in `tools/check.sh`).
- Radiance's `draft-window: adaptive` chooses a depth per sequence from measured step times and acceptance already; this tool is for choosing the
  fixed depth and seeing why, and its rule is the one hipfire measured +7.1 % with on an R9700 (#1327).

## Ideas for the extra rows not written (24 Dec)

Outcome: SWMMAC, launch counting, a shared prologue, several wave sums at once and passes of four were left out, each for a reason

| Idea | Source | Why not |
|---|---|---|
| SWMMAC: up to 8 token rows in one sparse matrix-core tile | vLLM #45559, #67341 | Not written here: the kernel push thread writes it for dense and expert rows at 1 to 8 rows (shared folder `kernel-push/`), and the verify rows should take that kernel, not a second one. For a deeper draft it must run at every row count, one included: a matrix-core output depends only on its own row, so its bits then don't move with depth, but they differ from the dot path's, so it is lossy against today's bits unless its sums keep the dot path's order (in int8 against `G4R_GV_I8`, where one scale must cover each 64 values: q4_K and q5_K have one a 32, q6_K one a 16). Used at three and four rows only, beside the dot path at one and two, it would also move the text with depth. Its KL goes against the budget like any lossy form |
| Count launches a step at 1, 2 and 4 rows | boosts #63, #64 | Counted already: 1,048 at two rows and at four. An extra row adds none |
| A shared prologue over column groups | ExLlamaV3 #797 | It is for the hyper-connection finalize, Radiance's own kernel now. An issue upstream if a trace shows `hc` growing with rows (0.6 us a row today) |
| Several wave sums at once (`TSUM`) | Strata | The tail is 8 sums of 5 steps a wave against a K loop of 80-320 units: under 1 % of a launch, below rule 10 |
| Int8 expert passes of four rows | 14 Dec, `Q4G_I8_QUAD` | Lost: an expert shared by three or four rows is rare, and the passes cost a fifth to a third of the waves |
| Fused multiply-add in the dense rows | 18 Dec, `-DQ4G_FMA` | About 10 % at three rows, but other bits at every row count; not exact |
| Draft depth from the head's raw confidence (`draft-depth: adaptive`) | Radiance | At temperature 0 it is a fixed depth (13 Dec), and it lost sampled at depth 2-3 (18 Dec). A calibrated cut (ExLlamaV3 #641) needs the depth to pay first |

## The runs, in order (24 Dec)

Outcome: Seven steps for the PC, each with its expected figure and the result that stops it, written before any run

On this branch (`claude/project-thread-566cw8`, from `radiance-2.13-20261223`). Set once: `MODEL` (the Coder's pack), `G4R_CORPUS` (the frozen
texts). Every script waits its turn on the card. Expected figures are calculated, above; each step says what stops the push.

1. **CPU checks, no card.** `tools/check.sh`, then `tests/emu_check.sh` (it must end `all passed`).
2. **Quick build of the dense types, minutes:** `tests/quick.sh q4_K,q5_K,q6_K,iq4_xs,iq4_nl`, then the row sweep:
   ```bash
   SO=build/quick/q4_K,q5_K,q6_K,iq4_xs,iq4_nl.so tests/row_sweep.sh build/rows/sweep-quick
   ```
   (`tests/quick.sh` prints the .so's path; use it.) Expected: `tight3` or `tight3rpw` 5-15 % under `served` at three and four rows on the
   10240x2560 shapes, and the same checksum in every form. **Stop the dense part** if neither is 3 % faster at three rows on the large shapes,
   or any line says FAILED. Also read the last column: a row count dearer than the next is a missing form, as hipfire found.
3. **Full build,** 40 minutes or more, nothing timed beside it: `tests/build_variants.sh i8next`, then
   ```bash
   P=build/cmake-i8next/radiance_home/kernels/g4r_kernels.so
   tests/chain_check.sh $P; tests/claims_check.sh $P; tests/so_tests.sh; tests/ngram_check.sh
   SO=$P tests/rows_checks.sh build/rows/check
   tools/profile/kernel_resources.sh build/res cmake-i8next && python3 -I tools/profile/sunk_sums.py build/res/cmake-i8next/*.dis
   ```
   The claims unchanged, every check passed, every checksum the same as the 2.13.0 build's before (the pin and the new forms change no bits),
   and no sunk sum (or each hit read and explained).
4. **Does depth 2 pay yet, and which fixes count?** A served A/B, about 1.5 hours. `arms.txt`, each line with the build's full path for `HOME`:
   ```text
   d1        HOME docker.io/stilldeadcode/radiance:2.13.0
   d2        HOME docker.io/stilldeadcode/radiance:2.13.0 yaml:num-speculative-tokens=2
   d2-fix    HOME docker.io/stilldeadcode/radiance:2.13.0 yaml:num-speculative-tokens=2 G4R_GV_TIGHT=2 G4R_GV_TIGHT_RPW=1 G4R_NGRAM_SCALES=1
   d3-fix    HOME docker.io/stilldeadcode/radiance:2.13.0 yaml:num-speculative-tokens=3 G4R_GV_TIGHT=2 G4R_GV_TIGHT_RPW=1 G4R_NGRAM_SCALES=1
   d1-fix    HOME docker.io/stilldeadcode/radiance:2.13.0 G4R_GV_TIGHT=2 G4R_GV_TIGHT_RPW=1 G4R_NGRAM_SCALES=1
   ```
   ```bash
   DEPTHS="500 1000 1049" tools/ab/ab.sh drafting-1 arms.txt
   python3 -I tools/profile/depth_table.py build/ab/drafting-1 --ctx 1049 --arms d1,d2
   python3 -I tools/profile/depth_table.py build/ab/drafting-1 --ctx 1049 --arms d1-fix,d2-fix,d3-fix
   ```
   500 only lets the scales' copy finish; 1049 is text no run has read, 1000 text whose rows are in RAM by then. Expected, one request at 1049:
   d1 about 119 tok/s (15.5 ms); d1-fix about 125 (14.8 ms; 0.67 ms faster with two requests, the two-request line); d2 118-122 (20.0 ms);
   d2-fix 129-133 (18.4 ms); d3-fix about 127 (22.1 ms). d1-fix's text must equal d1's. **Stop the MTP push** if d2-fix is not at least 3 % above
   d1-fix on tok/s beyond both arms' spreads. Look at a2 in the table: below 0.53, no row fix can make depth 2 pay, and deeper drafting is a
   question for the draft head, not the kernels.
5. **DFlash2's tokens a step with the right tap.** On a copy of the pack (it grows by about 0.9 GB; the drafter replaces the MTP head in it):
   ```bash
   cp "$MODEL" build/model/coder-df2.rad
   PACK_PLAN=1 tools/pack.sh MODELDIR DONOR.rad     # writes build/pack/skel, converts nothing
   tests/dflash_convert.sh build/pack SHARD1.gguf DRAFTER.gguf build/model/coder-df2.rad
   ```
   then an A/B with `MODEL=build/model/coder-df2.rad`, `yaml:draft-coupling=off` on every arm (the coupled path needs the MTP rerank), and arms
   `read` (num-speculative-tokens 3), `mean` (the same with `RADIANCE_DF2_TAP=mean`) and `mean-nowr` (`mean` with `RADIANCE_HC_WRITE_READ=0`).
   Grep each boot's log for "DFlash2 taps" and "rerank". Expected: `mean` above `read` in tokens a step, `mean-nowr` the same as `mean`;
   2.3-2.6 tokens a step on the pruned Coder (inferred). **Stop DFlash2** below 2.5 tokens a step, or if `mean` isn't above `read`.
   Only above 2.55: the same arms with the fixes from run 4, and `depth_table.py` on them.
6. **What the deeper draft does to the text** (only if run 4 or 5 kept something; times don't matter, a build may run beside it):
   ```bash
   printf 'depth2 %s docker.io/stilldeadcode/radiance:2.13.0 yaml:num-speculative-tokens=2 G4R_GV_TIGHT=2 G4R_GV_TIGHT_RPW=1\n' "$PWD/build/cmake-i8next/radiance_home" > more.txt
   ARMS=more.txt tools/ab/accuracy.sh drafting-kl build/cmake-i8next/radiance_home short
   ```
   Expected: depth 2's KL against the exact arm within the spread of `harmless` (about 0.003). That is its price against the budget: lossy, since its
   text differs from depth 1's, so it goes on only with the maintainer's yes, like `G4R_GV_I8`.
7. **Write back:** each result in its section here, `tools/attempts.py index`, the winners into SERVE.md's served table and
   `serve/coder-default.*` only with the maintainer's yes, and every form that lost out of the source (rule 8).
