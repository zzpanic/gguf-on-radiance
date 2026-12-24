# Shortcuts: every kernel of a Flash-Next step, its floor, and every candidate

The search space for making Flash-Next fast on one R9700, laid out so that it can be shown to be covered. Every kernel on the decode and prompt
paths, what it costs now against what it could cost at best, and each known way to make it cheaper, sorted by what it costs in accuracy:

- **Exact:** the same bits. Fits a budget of zero.
- **Near-exact:** only the order of a sum changes, so the last bits move as they do in a harmless change (KL about 0.003 on the Coder's short texts, [KL.md](KL.md)).
- **Lossy:** rounds, or changes the calculation itself (fewer experts). Needs its speed shown served first, then its KL ([KL.md](KL.md#how-much-may-a-faster-kernel-cost)).

Status: **served** (in the shipped config), **won** (won served, not yet on), **written** (a switch exists, not yet timed served), **lost** (tried, with the reason),
**rejected** (not tried, with the reason), **open** (not written). Every lost one is in [attempts/](attempts/README.md) with its figures.

## First, where the answer must lie

Before any shortcut, the floor: what a step would cost if every byte were read once at the card's measured 639 GB/s and nothing else took time. A shortcut can close at most
the gap between a part's time and its floor. **A predicted gain larger than its part's gap is an error to recheck,** not a discovery.

**The Coder, one request, two token rows a step** (v0.1.5 trace of 23 Dec; floors from the pack's tensor list):

| Part | Now, ms | Floor, ms | Gap, ms | Owner |
|---|---|---|---|---|
| Dense, large (`qkv`, gate, `qg`, output projections) | 4.70 | 3.05 | 1.7 | ours |
| Experts, on the card | 4.23 | 2.5 (1.6-3.1) | 1.7 (1.1-2.7) | ours |
| Hyper-connections | 1.46 | partly hidden | 0.9 alone | stock |
| The card waits (mostly the n-gram rows from the drive) | 0.81 | 0 | 0.8; **2.5 on new text** | ours (`ngram`) |
| Output layer | 0.84 | 0.82 | 0.02 | ours |
| Router and expert glue | 0.78 | 0.10 | 0.7, nearly all launch cost | stock and ours |
| Linear attention with its regroup | 0.75 | 0.35 | 0.4 | stock |
| Draft pass | 0.55 | 0.40 | 0.15 | stock and ours |
| Dense, small (shared expert, k, v) | 0.54 | 0.27 | 0.3 | ours |
| Small bf16 (`ssm_ab`, `qsa_qk`, `ple`) | 0.39 | 0.20 | 0.2 | stock |
| Attention at 1K | 0.27 | - | - | stock |
| The rest | 0.20 | - | - | |
| **Step** | **15.53** | **about 9.7** | **about 5.8** | |

**Flash-Next IQ3_S has the same kernels:** the same weight type in every layer as the Coder, and the same bytes for one token row of experts (979 MiB). Only its expert count
differs (512 against 256), so 47 GiB of experts meet about 18 GiB of room on the card. At 76.6 tok/s against 118.4, and about 1.85 tokens a step, its step is about
**24.2 ms against 15.6: the extra 8.5 ms is experts copied from system RAM**, 0.18 ms each over PCIe 3.0. As a check: 94.75 % of routed experts on the card (another
project's measurement of this pack on this card) and about 768 different experts a two-row step make about 40 copies, 7.3 ms. The two estimates agree within 15 %.

So for IQ3_S:

- **Every kernel shortcut together can give back at most 5.8 ms, and realistically 1-2,** the same as on the Coder.
- **The copies are the largest part: up to 8.5 ms.** Only fewer experts fetched can take it back: a different choice of experts (lossy) or better placement and prefetch (exact,
  Radiance's own code). To keep IQ3_S from being dropped for speed it has to reach IQ3_XXS's 98.9 tok/s, about 18.7 ms a step: **5.5 ms, more than all kernels can give.**
- Prompts: 798 tok/s at 32K against the Coder's 3,262. The difference is the copies there too, not the kernels.

### The arithmetic floor of each expert type

One wave runs one 32-weight unit a lane, so one instruction serves 32 units. Against that, the card's memory delivers 639 GB/s to 128 SIMDs: at the 3.2 GHz measured
while decoding, 1.56 bytes a clock to each. Clocks for 32 weights (one unit, one token row): instructions counted in the compiled dot ([number tricks](attempts/2026-12-24-kernel-experiment.md#expert-weights-signed-by-a-byte-permute-g4r_i8_bits-24-dec)),
the 32-bit multiply counted as four.

| Type | Bytes / 32 weights | Memory, clocks a unit | Arithmetic now, clocks a unit | With `G4R_I8_BITS` | Bench at 4 tokens, share of memory speed (`BITS` on) |
|---|---|---|---|---|---|
| `iq3_s` | 13.75 | 8.8 | 4.3 | 3.1 | 93 % |
| `iq3_xxs` | 12.25 | 7.9 | 4.1 | 2.5 | 95 % |
| `iq2_s` | 10.25 | 6.6 | 3.7 | 2.4 | 91 % |
| `iq2_xs` | 9.25 | 5.9 | 4.0 | 2.4 | 87 % |
| `iq2_xxs` | 8.25 | 5.3 | 3.8 | 2.2 | 86 % |
| `iq1_m` | 7 | 4.5 | 2.9 | 2.6 | 73 % |
| `q2_0` | 10 | 6.4 | 1.3 | 0.8 | 106 % (the floor counts shared experts twice) |
| `iq4_nl` | 18 | 11.5 | 3.4 | 2.7 with `G4R_I8_NLP` | 100 % |

- **At one token row every expert type has less arithmetic than memory time**, half or less. The bench still follows the instruction count (correlation 0.94-0.98),
  so these kernels lose time to latency between a load and its use, and to how many waves fit, not to issue. That is why `BITS` gave 2-21 % on the bench where its
  instruction count promised 28-42 %, and nothing served with one request.
- **The ceiling for any exact expert shortcut is the last column's distance to 100 %:** 5-9 % for the IQ3_S types, 27 % for `iq1_m`, nothing for `q2_0` and `iq4_nl`.
  On IQ3_S's gate and up layers (`iq2_s` 20, `iq3_xxs` 17, `iq3_s` 10) that is at most about 0.2 ms a step. A prediction above it is wrong.
- Each further token row on the same expert adds 8 dots and an add: about 0.3 clocks a unit. Two rows rarely share an expert, so this matters only on prompts.

## Decode: the experts copied from system RAM (IQ3_S, IQ3_XXS; up to 8.5 ms)

| Candidate | Class | Status | Most it can give | Notes |
|---|---|---|---|---|
| Fewer experts a token for every token: `G4R_TOPK=N` | lossy | **written** | the copies and expert bytes of the dropped ranks: about 2.4-3.7 ms at N = 8, 4.5-6.5 at N = 6 (calculated, below) | The baseline every dynamic method must beat (arXiv 2610.28369 found none beat it consistently on Qwen3-30B-A3B). Drafts route with N too |
| Experts dropped when their weight is small (a threshold) | lossy | open | measured first by `tools/route_study.py` | Needs the weights in the routing step: a plugin op between the router and the sort, or our own router. The experts it drops are fetched only if routed, so it has to run before the sort |
| **A router that prefers experts on the card** (Cache-Prior, arXiv 2412.00099): the experts in VRAM get a bonus of λ times the scores' usual range before the top 10 are taken; the router's own weights are kept | lossy | open | most of the 8.5: the paper halves misses for 0.1-3 % perplexity on four models | The strongest lead for IQ3_S. Needs to know which experts are on the card when the router runs: Radiance's placement owns that. Simulated by `route_study.py` |
| Drop only experts in RAM, below a weight | lossy | open | as above | Needs the same residency map |
| The draft head routes to fewer experts | text-exact | lost on the Coder (14 Dec: no gain, and a head narrower than the routing buffers broke `moe_gather`) | IQ3_S: the head's copies, about 0.05 ms at 1K, 0.75 at 128K | Reopen only for IQ3_S at long context, with the routing rows made the head's own width |
| Missing experts computed by the CPU | lossy (other bits) | open | Strata: IQ3_S 86 to 95 tok/s at 8K on many cores | Our host has four cores. Time one expert there before anything |
| More copies ahead: the second DMA engine's slots (`kXpSlots = 2`, set for PCIe 4.0) | exact | open | the share of copies that aren't predicted now | Radiance's own code: an upstream issue, not a plugin |
| `expert-profile` placement | exact | **served** | | won at every depth on 2.11.0 |
| Hottest experts pinned on the card | exact | lost (RDNA boosts, IQ3_S on this card: hit rate 94.75 to 92.89 %) | | |
| Prompt chunks leave the heat out (`G4R_HEAT_DECODE=2`) | exact | **served** | | 81 to 95 tok/s at 128K |
| Experts read in place over the link instead of copied | exact | open (prompts: Radiance PR #1680, not in 2.13.0) | prompts only | In-place reads were 8-64 times slower in another project's GEMMs; decode already copies. Can lose badly |
| A lower-bit copy of cold experts | lossy | rejected | | Changes the weights: needs the maintainer's `rewrites.toml` entry for each type |

**What `G4R_TOPK` should give on IQ3_S, one request** (calculated, to be measured): the expert kernels shrink with the expert count (4.2 ms at 10, so about 0.7 ms less at 8),
and the copies by at least the same share (1.7 ms at 8) and by more if the last ranks are the colder experts (up to about 3). So 24.2 ms becomes 20.5-21.8 (85-90 tok/s) at N = 8,
and 17.7-19.7 (94-105) at N = 6, if drafts are accepted as often. **The ceiling is 8.5 + 4.2 ms: no N can save more.** The accuracy cost is the weight of the dropped ranks,
renormalised away: unknown for this router until `G4R_ROUTE_LOG` has run, then scored by KL.

## Decode: the kernels of the step

Sorted by gap. "Most" is the part's gap or the share a candidate can reach, whichever is less.

### Dense rows, large and small (ours; gap 2.0 ms)

| Candidate | Class | Status | Most | Notes |
|---|---|---|---|---|
| Group scales applied once, on bf16 pairs (`G4R_GV_FACT=2`, `IQ4DOT`, `DOTX`, `LOGITS`, `TIGHT`) | near-exact | **served** | | about 1 ms a step |
| Int8 activations (`G4R_GV_I8`, `q4_K`-`q6_K`) | lossy | **won** (0.47 ms, 1.2 with two requests); off until its limit is settled | | KL 1.16 times a harmless change |
| Int8 activations for `iq4_xs`, `iq4_nl` dense rows | lossy | open | 203 MiB of 1,814 on IQ3_S: about 0.05 ms | below rule 10's noise |
| **Activations held in registers across weight rows** (each wave holds its share of the inputs for every token row, LDS carries partial sums) | near-exact | open | 0.3-0.6 ms, 1 with two requests | the largest kernel-side gap: more than half of an extra row's 0.97 ms is the same activations re-read from LDS. `HOLD=3` did this for experts (+5 %) |
| 16-wave blocks from two or three token rows (`G4R_GV_W16`) | exact | written (`=2` not built) | 0.67 ms with two requests | |
| One launch for matrices that share an input | exact | open (13 Dec's pair lost, but tested with a fold, on 8 of 48 layers) | 0.45 at most, 0.1 likely | the same-type pairs (16 shared experts, 12 `qkv`) can be joined with no new kernel |
| f16 scales by the conversion instruction in the dense decoders | exact | open | about 0 | these rows wait on memory |
| Non-temporal weight reads | exact | lost (B8, 13 Dec) | | |

### Experts on the card (ours; gap 1.7 ms, of which 0.2 for the table types' arithmetic)

| Candidate | Class | Status | Most | Notes |
|---|---|---|---|---|
| Int8 activations, one scale a 32 (`G4R_I8`, `LEAN`, `HOLD=3`, `UNI`) | lossy | **served** | | 1.2 times a harmless change |
| Signs by a byte permute, f16 scale by its instruction (`G4R_I8_BITS`) | exact | written: bench 2-21 %, served 0 with one request | 0.16 ms at 2 tokens on IQ3_S | one more served test, on IQ2_XS |
| **`iq4_nl` values looked up with no multiply (`G4R_I8_NLP`)** | exact | **written** | about 0: `iq4_nl` down rows already run at memory speed | closes the space; 33 % fewer issue clocks in the lookup |
| A 2-byte grid entry for `iq2_s`, `iq2_xs`, `iq2_xxs`, `iq1_m` (a quarter of the table's LDS bytes; value and sign from one permute) | exact | open; proven for every entry and sign | `iq2_s` 9 % of its time; `iq1_m` 27 % (more waves fit) | for IQ3_S only `iq2_s` matters: about 0.05 ms |
| The same for `iq3_s`, `iq3_xxs` | exact | rejected | | same number of reads, more steps to spread 3-bit codes |
| Staging the int8 activations with one add (`+12582912`: the float's low byte is the code) | exact | open; proven | under 1 % of a launch | once a pass |
| No barrier inside the loop: all activations staged first, weights fetched four steps ahead (KTQ) | exact | open | `iq2_xs`, `iq2_xxs`, `iq1_m`, the untuned ones | |
| `iq4_xs` experts on int8 | lossy | lost (KL 0.055 for one layer) | | |
| Signs on the activation, dot(g, ±x); two dots; the dot's negate bits; folded constants | exact | rejected | | each costs as much or more from two rows on (number tricks) |
| int4 activations (`v_dot8`) | lossy | rejected | | grid magnitudes reach 43 and 62, past int4 |

### The other decode kernels

| Kernel | Candidate | Class | Status | Most |
|---|---|---|---|---|
| N-gram rows (the card waits) | the table's scales kept in RAM (`G4R_NGRAM_SCALES=1`) | exact | written, not built | 0.6-0.8 ms on new text |
| Hyper-connections (stock) | ours in place of stock's | exact | lost (stock faster, `G4R_HC=0` served) | |
| | the residual kept in f32 instead of bf16 (96 roundings a token) | more exact | open | costs time; an accuracy lever, not a speed one |
| Router and glue (launches) | folds into neighbours (B3-B5, B13) | exact | lost: every fold added registers | |
| | kernel arguments in VRAM (needs resizable BAR) | exact | open, off by the maintainer's choice | hipfire: 3.0-3.3 % |
| | router scores kept in f32 before the choice (10th and 11th tie in bf16 8-14 % of the time) | more exact | open | accuracy only |
| | float compares as integers in the top-k | exact | rejected: the same cost here | |
| Linear attention (stock) | the state in f16 | lossy | open; needs a build (a constant in our plugin) | 0.1-0.2 ms a request |
| | the regroup folded into `ssm_out` (B5) | exact | lost | |
| Output layer (ours) | anything that rounds | lossy | rejected: nothing after it softens an error (185 times a harmless change at 5 %) | 0.02 ms gap: finished |
| Draft head | its 2-bit head rescored (`G4R_DRAFT_RERANK`) | text-exact | **served** | finished |
| Attention (stock) | 2^x by adding to the exponent bits | lossy | rejected: the card's e^x is one instruction; 6 % error without a correction | |
| RMS norm (stock) | Quake's 0x5F3759DF and one Newton step | lossy | rejected: the card has a reciprocal square root, exact to about the last place, in one instruction | |
| Silu and sigmoid gates | reciprocal instruction in place of a division | near-exact | rejected: a few steps in one lane after a whole row's sum, not measurable | |
| bf16 rounding | cut off instead of rounded | lossy | rejected: always toward zero, and one-sided errors hurt agent tasks | |

## Prompts (seconds at 135K tokens on the Coder, about 42 in all)

| Kernel | Now, s | Floor, s | Candidate | Class | Status |
|---|---|---|---|---|---|
| Experts (ours, bf16 matrix cores) | 13.2 | 3.6 | no early weight reads (`G4R_WM_PREFETCH=0`) | exact | written: bench 2-4 % |
| | | | signs by arithmetic in place of the sign table | exact | lost (+7 % on `iq2_s`) |
| | | | int8 matrix cores (twice the rate; the card sits at its 300 W limit, so less work may also raise the clock) | lossy | open: Strata measured +16-20 % on an R9700 with the IQ3 packs; the next accuracy-budget step after dense int8 |
| | | | tiles left part-full by skewed routing | exact | open: up to about 2.6 s |
| | | | f16 scales by the conversion instruction | exact | open: a few per cent of the plain instructions, and power |
| Dense (stock `q5_K`, `q6_K`; ours `q4_K`, `iq4`) | 11.7 | 4.5 | int8 matrix cores | lossy | open |
| Attention with the sparse index (stock) | 4.7 | - | | | not worked out |
| Hyper-connections (stock) | 3.8 | 1.0 | | | open |
| **IQ3_S: expert copies** | most of the difference to the Coder | | `G4R_TOPK` hardly helps: a 2,048-token chunk touches nearly every expert anyway | lossy | written |

## Software tricks, by where they stand

The tricks of the Quake kind (a magic constant or a bit pattern doing a calculation's work), all of them in one place:

| Trick | Where | Verdict |
|---|---|---|
| A negative of four bytes in one subtraction, then a permute picks each byte | expert signs | **written** (`BITS`), exact |
| Seven signs and a parity spread by one cheap multiply, the eighth from a bit count shifted to bit 30 | `iq2_xxs`, `iq2_xs`, `iq3_xxs` signs | **written** (`BITS`), exact |
| A permute's selector of 13 or more reads as FF, so two permutes and an AND look up 16 values | `iq4_nl` | **written** (`NLP`), exact |
| The f16 scale's 13 bit operations replaced by one conversion instruction: the reverse of the Quake story, where the hardware had none | every block type | written for the int8 experts (`BITS`); open elsewhere |
| 8b + 0x79 with the top bit flipped: eight times a grid value plus or minus one, a byte at a time with no carry | `iq1_m` | **served**, exact |
| The codes minus 32 folded into the sum, or `(x + 0x60606060) ^ 0x80808080` | `q6_K` | **served** (folded) |
| Add 12,582,912 (1.5 x 2^23): a float's low byte is then its rounded integer | int8 staging | proven, open: under 1 % |
| Start an integer sum at 0x4B400000 so that it is already a float | decode dots | proven, not worth it: 0-2 instructions of 80 |
| A nibble ORed under 0x6400 reads as 1024 + n in f16 | float decoders | not ours: our decoders use integer dots |
| A 2-byte grid entry with plus and minus values in the permute's table | 2-bit grids, `iq1_m` | proven, open |
| `iq3_s`'s odd values 2c + 1 as 2c' + 1, c' = c or its complement | `iq3_s` | proven, rejected: no fewer steps |
| 0x5F3759DF reciprocal square root, exponent-add 2^x | norms, softmax | rejected: one instruction on this card |
| Positive floats sorted as integers | top-k | rejected: the same cost |

## How each kind of shortcut is checked

The steps for a test are in the skills `accuracy-budget` and `score-accuracy`; this is what each class needs.

- **Exact:** the CPU proof over every input where that is possible (`tests/shortcut_check.cpp`, `number_tricks_proof` on branch `notes-20261224`), then the checksums of both forms
  equal on the card (`tests/form_bench.sh` says "same bits"), then a served timing. No KL: same bits are same text.
- **Near-exact:** the same, but the checksums differ; KL against the exact build beside several harmless changes, expected at their floor.
- **Lossy, rounding:** the error against a double-precision sum on the model's own activations, its size and its lean (a rounding that leans hurts more than a larger one that cancels);
  the rounding faked in today's kernel (`G4R_XQ`) and scored; known noise in the same part (`G4R_NOISE`) for how much the text minds there; then the kernel.
- **Lossy, routing (fewer experts):** the weight that goes, from a logged run (`G4R_ROUTE_LOG`, `tools/route_study.py`), which is the error's size before renormalising; then KL on the
  standard texts and on a forced long text, and the drafts' acceptance, since a smaller expert set can change it.
- **Together:** everything on at once against the sum of the parts, added directly and as squares. With experts they don't add up near the noise floor; only the run with everything on says
  what the whole costs.
