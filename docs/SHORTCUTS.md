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
| Hyper-connections | 1.46 | 2.0 by bytes (1.27 GB; the weights load before each wait, behind the kernel in front) | launches only, about 0.3 | stock |
| The card waits (mostly the n-gram rows from the drive) | 0.81 | 0 | 0.8; **2.5 on new text** | ours (`ngram`) |
| Output layer | 0.84 | 0.82 | 0.02 | ours |
| Router and expert glue | 0.78 | 0.10 | 0.7, nearly all launch cost | stock and ours |
| Linear attention with its regroup | 0.75 | 0.35 | 0.4 (0.1-0.2 of it the 36 regroup launches) | stock, regroup ours |
| Draft pass | 0.55 | 0.40 | 0.15 | stock and ours |
| Dense, small (shared expert, k, v) | 0.54 | 0.27 | 0.3 | ours |
| Small bf16 (`ssm_ab`, `qsa_qk`, `ple`) | 0.39 | 0.20 | 0.2, nearly all launch cost | stock |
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
| Fewer experts a token for every token: `G4R_TOPK=N` | lossy | **set aside** by the maintainer (27 Dec); written, never scored. Not to be proposed again without new evidence on real tasks | the copies and expert bytes of the dropped ranks: about 2.4-3.7 ms at N = 8, 4.5-6.5 at N = 6 (calculated, below) | The baseline every dynamic method must beat (arXiv 2610.28369 found none beat it consistently on Qwen3-30B-A3B). Drafts route with N too |
| Experts dropped when their weight is small (a threshold) | lossy | open | measured first by `tools/route_study.py` | Needs the weights in the routing step: a plugin op between the router and the sort, or our own router. The experts it drops are fetched only if routed, so it has to run before the sort. A better rank than the weight alone: weight times the size of that expert's usual output (CASE, arXiv 2612.18209; Maya `c5cbaff2`, its own figure is about 19 % faster with experts in RAM on an RX 9070 XT, with no accuracy score) |
| **A router that prefers experts on the card** (Cache-Prior, arXiv 2412.00099): the experts in VRAM get a bonus of λ times the scores' usual range before the top 10 are taken; the router's own weights are kept | lossy | set aside with it: it also changes which experts run | most of the 8.5: the paper halves misses for 0.1-3 % perplexity on four models | The strongest lead for IQ3_S. Needs to know which experts are on the card when the router runs: Radiance's placement owns that. Simulated by `route_study.py` |
| Drop only experts in RAM, below a weight | lossy | open | as above | Needs the same residency map |
| The draft head routes to fewer experts | text-exact | lost on the Coder (14 Dec: no gain, and a head narrower than the routing buffers broke `moe_gather`) | IQ3_S: the head's copies, about 0.05 ms at 1K, 0.75 at 128K | Reopen only for IQ3_S at long context, with the routing rows made the head's own width |
| The draft head's own experts always kept on the card | exact | open: settings or an upstream request | **measured on the Coder: about 0.5 ms a step after a 34,000-token prompt** ([record](attempts/2026-12-28-prompts-and-copies.md)), nothing after a short one | TP4-Lab keeps all 512 (`7c0367a`, `83821ac`); its gain is not stated apart. Costs their size in VRAM, which other experts then lose |
| Missing experts computed by the CPU | lossy (other bits) | open | Strata: IQ3_S 86 to 95 tok/s at 8K on many cores | Our host has four cores. Time one expert there before anything |
| Eviction by predicted reuse, missed experts in scratch frames (SeqMoE, Ferry) | exact | open: replay a logged route through an ideal cache first, for the most it can give | up to about 3 ms if hits reach 97 % | Radiance's placement: an upstream issue |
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
| Activations held in registers across weight rows (`G4R_GV_HOLD=2`, `4`: a wave reads its lanes' token values once and runs 2 or 4 rows, no LDS, no barrier) | exact | no gain served ([25 Dec](attempts/2026-12-24-kernel-push.md#the-run-25-dec)); up to 15 % on `iq4_xs` and `iq4_nl` on the bench | | `HOLD=3` did this for experts (+5 %) |
| 16-wave blocks from two or three token rows (`G4R_GV_W16`) | exact | no gain served ([25 Dec](attempts/2026-12-24-kernel-push.md#the-run-25-dec)) | | |
| Kernels built for exactly three and four token rows, two weight rows a wave (`G4R_GV_TIGHT=2`, `TIGHT_RPW=1`) | exact | **won on the bench** where the 8-bit form is off ([record](attempts/2026-12-27-skill-trial.md)) | two requests with a draft each | TP4-Lab reached the same form for its wide decode rows (`a86c210`) |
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
| N-gram rows (the card waits) | the table's scales kept in RAM (`G4R_NGRAM_SCALES=1`) | exact | **won** ([record](attempts/2026-12-27-fast-set.md)), on for every pack (v0.1.6) | 2.5 % warm, 4.6 % on new text |
| Hyper-connections (stock) | ours in place of stock's | exact | lost (stock faster, `G4R_HC=0` served) | |
| | 2.13.0's form G copied with `hc_write` folded into it (`G4R_HC=4`): two launches a connection where stock has three | exact | **won** ([record](attempts/2026-12-27-fast-set.md)); can't be combined with the 8-bit weights below | 1.1 % |
| | stock's 8-bit weights, rounded at load (`RADIANCE_HC_QUANT_E4M3=1`) | lossy | **won**, on for every pack (v0.1.6): KL 0.0039 on WikiText-2 for the whole set on the Coder | the larger part of B's 11-16 % |
| | the residual kept in f32 instead of bf16 (96 roundings a token) | more exact | open | costs time; an accuracy lever, not a speed one |
| Router and glue (launches) | folds into neighbours (B3-B5, B13) | exact | lost: every fold added registers | |
| | kernel arguments in VRAM (needs resizable BAR) | exact | open, off by the maintainer's choice | hipfire: 3.0-3.3 % |
| | router scores kept in f32 before the choice (10th and 11th tie in bf16 8-14 % of the time) | more exact | open | accuracy only |
| | float compares as integers in the top-k | exact | rejected: the same cost here | |
| Linear attention (stock) | the state in f16 (`G4R_GDN_F16=1`) | lossy | **won** ([record](attempts/2026-12-27-fast-set.md)), on with the 8-bit hyper-connections (v0.1.6); drafts accepted as before | 2.5-3.8 % with one request |
| | the update stores its heads in the GGUF's order, so no regroup launch (`G4R_GDN_RG=1`) | exact | no gain served | |
| | two workgroups a head (Radiance's VS form, today only for rotated int8 codes) | exact if its row-norm partials keep their order | open; likely 0: RadianceQwen4 measured it on an R9700 and keeps one workgroup at 32 sequence-heads or more, our size ([outside code](attempts/2026-12-28-outside-code.md)) | about 0 with one request |
| | the state's address after one dependent load, not three, when the six slot columns match; the next accepted token's k values fetched ahead in the replay | exact | open (our copy, `g4r_gdn_ru.hip`) | 0.05-0.13 ms (est.) |
| Small bf16 (stock) | `ssm_ab` computed inside the update's prologue (no launch) | order: not stock's tuned split | open | 0.1-0.15 ms |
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
| | | | one launch a chunk instead of eight (`G4R_ATTN_WIDE`, [record](attempts/2026-12-28-prompts-and-copies.md)) | near-exact | won, 1.4 % of a prompt; goes in with the folded prompt kernels |
| Hyper-connections (stock) | 3.8 | 1.0 | | | open |
| **IQ3_S: expert copies** | most of the difference to the Coder | | `G4R_TOPK` hardly helps: a 2,048-token chunk touches nearly every expert anyway | lossy | written |
| | | | bigger chunks, so fewer copies ([record](attempts/2026-12-28-prompts-and-copies.md)) | near-exact | **won**, into v0.1.6: IQ3_XXS and IQ2_XS at 4,096, +73 and +38 %; IQ3_S at 3,072, +31 % (at 4,096 it has no RAM for the staging ring) |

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

## From others' pull requests

From the pull-request pass over the mined sources and the main engines (full list, sources and their figures in
`pr-mining/ideas.md`), and the pass over their code ([outside code](attempts/2026-12-28-outside-code.md)). Only ideas not already in the tables above and not tried here. Every figure is the other project's, on its own machine.
"Cheap" = a trace, an ISA listing or a sysfs read, no build.

| Candidate | Part | Class | Status | Their figure | Source |
|---|---|---|---|---|---|
| SWMMAC: up to 8 token rows fill one 16-row sparse matrix-core tile, no padding | dense rows at 2-8 rows | bf16: lossy (another order, priced as the pair forms); int8: exact against an int8 form of the same order | **lost** at 1-4 rows, wins only at 8 ([25 Dec](attempts/2026-12-24-kernel-push.md#the-run-25-dec)) | 19-20 us flat for 1-8 rows against 37-78 for a plain GEMV, gfx1201 | vLLM #45559, #67341 |
| Matrix cores for dense rows from 3 token rows, dot paths for 1-2 | dense rows | lossy (int8) or near-exact (bf16 WMMA with exact codes) | unlikely below 8 rows: SWMMAC lost there, Strata moved its limit from 4 rows up to 8 because the plain form was faster (`9f4a45e89`), and boosts starts at 9 | boosts: 8-token verify 47.9 to 43.5 ms, R9700 | Hy4Flash K-31; Code000 Radiance #52; llama.cpp #32224; boosts #317 |
| Count launches a step at 1, 2 and 4 token rows | extra rows (2.4 ms unexplained) | exact | **no cause here** (Hy4.1-flash, saved traces: 1,183 launches at one row, 1,216 at three with the draft pass); not counted on Flash-Next | 2,171 against 1,485 kernels a pass; card idle 13.8 % | boosts #63, #64, #100 |
| Sweep step time over 1-8 rows for a row count dearer than the next | extra rows | exact | open, cheap | a missing 2-row form: 15.6 against 38.1 us | hipfire #1327, #1347 |
| Pin the wave sum's result (empty `asm`) so the compiler can't sink it into `if (lane == 0)` | every kernel using `r4d_wave_sum` | exact (a correctness guard) | **written**, no switch (`g4r_wave.h`; `tests/wave_sum_sink.sh`). Today's compiler sinks only the last plain add | wrong sums on gfx1201 with ROCm 7.1 | aiter #9613 |
| Unconditional clamped loads and a `readfirstlane` wave index, so no loop waits for all loads | expert, dense, WMMA loops | exact | counted (`tools/profile/isa_rules.py`): the exact and lean kernels already do both; `gg_gemv_kernel` doesn't, **written** as `G4R_GV_UNI` (q6_K at two rows a wave: 1,131 instructions and 25 regions to 270 and none) | MoE decode 116 to 108 us at 1 row, gfx1201 | vLLM #67341 |
| `v_mul_lo_u32` (quarter rate) replaced by `__mul24` or f32 where operands are small | `iq2_xxs`, `iq2_xs`, `iq3_xxs` expert decode | exact | counted: 24 a loop with `G4R_I8_BITS` off, 0 with it on. A 24-bit form lost on paper to `BITS` (more instructions and registers): **rejected**, `BITS` is the form | 64 of 574 instructions in one Q4_K loop, R9700 | boosts #57; ik_llama.cpp #2876; Strata 7353 |
| Check for a second hardware compute queue and a spinning profiler thread while serving (`ROCPROFILER_REGISTER_ENABLED=0`) | whole step, host | exact | open, cheap | 37.8 to 56-60 it/s, 3 x R9700, Flash-Next | ExLlamaV3 #626, `95de0ad` |
| A bounded RAM cache of whole hot n-gram rows; sorted, deduplicated parallel reads at queue depth | the card waits (n-gram) | exact | measuring first: `G4R_NGRAM_LOG=2` and `tools/profile/ngram_cache_sim.py` **written** | cold prompts 2.0-3.1x, GB10 | llama.cpp #28136, #33976; ExLlamaV3 #660 |
| Draft depth chosen from a measured cost table for 2, 3, 4 rows, one table for each number of requests, with each request's own acceptance by draft position; copied drafts included | draft | exact (depth only) | open | +7.1 %, R9700 | hipfire #1327; Strata 2529; maya `3ac98ae`; redline `spec.c` (working form, [record](attempts/2026-12-28-reference-mining.md#third-run-29-december-meefikredline)) |
| Draft cut on calibrated acceptance (score mapped to observed acceptance) | draft | exact | open | none stated | ExLlamaV3 #641 |
| Shared expert folded into a launch that runs beside it: the routed experts' (ExLlamaV3) or the router's (boosts) | router and glue, dense small | exact in the router's launch, near-exact in the experts' | open; the router is stock's kernel, so the fold would replace it | +6 % one request, 3 x R9700, Flash-Next; the router's form +1.0 % on **IQ3_S itself**, 2 x R9700, the same bits, `iq4_nl` down and `bf16` router as here | ExLlamaV3 #627; boosts #608, #651 (r646) |
| `MADV_NOHUGEPAGE` after locking the pinned pool; `vm.compact_unevictable_allowed=0` (host setting, the maintainer's call) | rare long steps | exact | open, cheap (look for 0.1 s outliers first) | "0.1 s+ all-card stalls" | upstream Radiance #1673, #1681 |
| hc site in one launch with the up loads issued before the wait and an epoch counter; tile-0 fold 68 to 64 workgroups | hyper-connections (stock) | exact, `dot2` near-exact | 2.13.0 already loads both matrices before its waits and folds the inject tile; its write is now folded too (`G4R_HC=4`); one grid for A' and B3 is what is left | 17.1/17.4/20.5 us at 1/2/4 rows against 22.6/26.7/30.7, R9700 | aiter #9307; RadianceQwen4 `pr/2` |
| Few-row kernels give the one-row kernel's bits | `IQ4DOT`, output layer, expert rows | exact (a check) | open | text restored, same speed | maya #1344; hipfire changelog |
| Decode attention reads quantised K once per KV head | attention at 128K+ (stock) | near-exact | open; trace, then upstream | R9700: 32.1 to 71.7 tok/s at 64K | llama.cpp #30801, #32813 |
| Block order: waves running together stream along rows; no 2^k row pitches | bf16 and f32 buffers | exact | open, cheap (pitch list) | 138 against 584-597 GB/s, gfx1201 | aiter #8924; SGLang #46327 |
| In-block K split with an LDS reduce where a grid gives under 2 waves a CU | narrow dense shapes | near-exact | open | 1.44x, R9700; N=96 22.4 to 12.9 us | hipfire #1349; vLLM #67341 |
| Several wave sums at once in the butterfly's order (`TSUM`) for 2-4 row tails | dense and expert tails | exact | **rejected**: our sums are DPP already; it saves about 4 instructions of a row's 300 or more, below rule 10 | +1.9 % decode, R9700, Flash-Next IQ3_S | Strata `s26_tsum.cuh` |
| One float multiply per sub-block's integer dots in `G4R_GV_I8` | dense rows at 2+ rows | near-exact | open | none stated | llama.cpp #30517 |
| Per-block prologue shared over 2-4 column groups (L2 bytes against weight bytes) | extra rows | exact | open, cheap (counters) | MTP verify -2.8 %, R9700 | ExLlamaV3 #797 |
| Bandwidth over 256 MiB, 1 GiB and 4 GiB spans (L2 TLB reach near 600 MiB) | experts on the card | measurement | open, cheap | 539 against 625 GB/s, R9700 | ExLlamaV3 #813 |
| One fence and one atomic a block, not a tile, in epilogues with a counter | `g4r_hc.hip`, stock kernels | exact | ours already do it (`r4d_chain_done`); what is left is Radiance's own kernels, so upstream's | +2.0-3.1 % decode, 3 x R9700, Flash-Next | ExLlamaV3 #755 |
| Router matvec, top-k and residency plan in one launch | router and glue | exact | open; stock already joins the first two. What is left is the launch that sorts tokens to experts (48 a step) | -0.19 ms a verify window | Strata 10818 |
| Expert cache replayed offline from a logged routing trace; frequency-aware eviction | experts copied from RAM | exact | open (no build; upstream for a policy) | none stated | llama.cpp `moe-cache-tune.py`, #31233 |
| Missing experts split between CPU and link per layer by a fitted cost (the form to test the CPU lead in) | experts copied from RAM | lossy (CPU bits) | open | lost on an R9700 with a fast link (51.4 to 35.6 tok/s) | Strata `PCIE_BALANCE`; hipfire #858 |
| Context-dependent cumulative-probability draft cut (0 below 16K, 0.22-0.3 by 48K) | draft | exact | open | +1.5 % sampled | Strata 4856 |
| Exact int8 WMMA prompt experts, activations quantised once a token | prompt experts | exact against llama.cpp's MMQ | open (template for int8 prompt experts) | IQ3_S prompt +24.7 % at 512-token batches, 2 x R9700 | boosts #499 |
| Routed down: two column tiles a block, reusing the staged activations | prompt experts | exact | open | down -4.5 % on a 70K prompt | Hy4Flash K-54 |
| Server's power level: `high` pins the R9700 at 2,350 MHz | whole step | exact | open, cheap (read the level) | 14-17 % slower decode | hipfire `3f882195f` |
| Host-device batch copies running as blit kernels on the CUs (HIP 7.16+) | expert copies | exact | open, cheap (trace) | none stated | vLLM #65559 |
| Prompt kernels compiled for fewer waves, so more registers each (`amdgpu_waves_per_eu`) | dense and expert prompt kernels; dense rows at 9-16 | exact | no room: the main prompt kernels already use 208 to 256 of the 256 registers a wave can have, so fewer waves give no more. The `iq3_s` spill needs a form with fewer live values | +15 % at 9, 12 and 16 rows with 9 or 6 waves, gfx1201; 2-8 % slower for plain kernels at 1-8 rows | boosts #636 (r633) |
| Drafts copied from earlier text, on text that repeats: file edits, tool calls (`draft-suffix`) | draft | exact | **won** ([record](attempts/2026-12-28-prompts-and-copies.md)): match 12, score 0.8, up to 3 drafts, into v0.1.6. Up to 7 loses with two requests | agent turns +4 %, one request or two; whole-file rewrites +37 and +12 %, chats nothing; elsewhere +19 % on a recall prompt | boosts #626 (r624); Maya `efe03544` |
| Hyper-connection weights as 6-bit integers and a scale per 16, only where every value gives back its bf16 bits | hyper-connections (stock) | exact | **rejected**: no group of the Coder's fits (the PC, 28 Dec) | Qwen4's up weights fit whole tensors | Strata #11970 |
| N-gram cold pages read at queue depth (`io_uring` or threads), not one after another | the card waits (n-gram) | exact | open: the drive at depth 1, 32, 64 first | Hy4.1 new text 16 to 40 tok/s with `io_uring` (ours) | dsv41 SSD Engram reader; hyperflare #561 |
| Hot n-gram rows preloaded at start-up in a compact buffer | the card waits (n-gram), cold prompts | exact | open: simulate a preloaded top-N on logged rows first | top 100,000 2-grams cover about 55 % of lookups | arXiv 2601.16531 |
| Experts on the card computed before the copied ones, each waited for on its own | experts copied from RAM, draft checks | exact | open: split the copy waits out of a trace first; needs per-expert signals from Radiance | 55-61 % of copy time hidden | Specter, arXiv 2511.14102 |
| A draft token cut at the first router when it brings in too many new experts | extra rows, expert copies | exact | open, priced from a route log first | 1.06x, Qwen3.6-35B-A3B | HybridSpec, arXiv 2611.04055 |
| Experts reused across a verify window, core experts kept (CoPrune) | expert copies (IQ3_S) | lossy | open, simulated on a route log first | +19-20 %, 512 experts, one GPU | LuckySpec, arXiv 2612.19204 |
| Dense one-token rows sharing an input in one persistent launch, activations and scales decoded once | dense rows | exact | open (with "one launch for matrices that share an input") | decode +11 %, KL 0 (CUDA) | project-maya #1413; Strata #11941 |
| Output-layer screen bounded from the stored `q6_K` high bits, no extra copy | output layer, greedy only | exact | open | none stated | Strata #11966 |
| Expert combine over more blocks | expert sum | exact | open, cheap (block count) | three times the blocks; SGLang's verify combine 1.2-3.3x | Strata #11923; SGLang #62131 |
| Experts' weighted sum done inside the down launch (last block by a counter, or one block per token walking every slot) or inside the hyper-connection write (stock does that only at 2-6 cards) | expert sum | exact if each slot keeps its rounding and the order | open; hipfire's form was level for them | none stated (ours, est.: 0.1-0.25 ms, all packs) | boosts `mmvq-moe.cu`; ExLlamaV3 `exl3_moe_coop`; vLLM `moe_w4a8_down_kernel`; RadianceQwen4 `ar_gather_hc_write_1rank` |
| Four 16-row tiles a prompt expert block where runs average 48 rows or more (ours: three) | prompt experts | exact | open (ours, est.: up to about 6 % of the prompt expert kernels, 0.8 s of 13.2 at 135K) | stock: a block of four costs about a quarter more than three; used for `iq2_xxs` | stock `gg_wm_mt` |
| Dense rows from two token rows as one wave a block, one weight row a wave, no LDS, no barrier | dense rows | exact | open (a lighter form of `G4R_GV_HOLD`; ours, est.: 0.1-0.4 ms) | tuned for gfx1201, no figure | llama.cpp `mmvq-config-rdna4.cuh` |
| An empty block where a launch has 256 blocks (65,536 work-items), off gfx1201's dispatch stall | expert launches at two rows (both at 256 blocks) | exact | open; probably 0 here: `G4R_GV_PAD` gained nothing on dense launches at the same sizes | 14.0 against 3.1 us a launch in a HIP graph, R9700 | boosts `rdna4-grid-stall-pad`; ROCm/TheRock#8634 |
| The three-word iq types' weights read in 4-block chunks with 8-byte loads, spread through LDS | `iq2_xxs`, `iq1_m` experts | exact | open (ours, est.: 0.1 ms or less, IQ2_XS) | none stated | stock `md_step_stg` |
| `--expert-early-promote`, `--expert-fast-adapt` | IQ3_S's copies | exact (settings) | open; stock or TP4-Lab's, unchecked | none stated | TP4-Lab `core/config.cpp` |
| A token's lowest-weight experts run a layer late, off the critical path; for IQ3_S, those not on the card | IQ3_S's copies | lossy | open, parked area | 1-4 deferred advised, 5-7 "noticeable accuracy loss" | KTransformers `select_deferred_experts` |
| The whole n-gram table read into the page cache at start, in a background thread, only where it fits with 12 GiB to spare | the card waits (n-gram), cold prompts | exact | open: no use on the 39 GiB test host; a setting for machines with about 64 GB | 21 GB at about 2 GB/s, then random access | redline `ple.c` |
| The draft model's weights in 8 bits (Hy4.1's bf16 drafter) | draft pass | exact for the text, but a weight rewrite | **rejected** (the maintainer, 29 Dec: published weights are not rewritten) | its codebooks in 8 bits gave the same drafts | redline `.red` format |
| Copied drafts only where the draft model's first guess agrees with the copy | draft | exact | open, low odds: our rule is strict already and the copy skips the draft pass | 309 against 283 tok/s on a 20K-token rework | redline `ngram_draft.h` |
| Stock's newer GGUF rows re-timed against ours: decode at 17-48 rows, and prompt experts that walk only the live ones | prompt experts; many rows | exact | open: neither was in 2.13.0, look in 2.14.0's rows first | +4.4 % on their DeepSeek | upstream Radiance #1652, #1672, [24 Dec mining](attempts/history/reports/pr-mining/ideas.md) |
| RMS norm joined to the hyper-connection sum before it, values kept in registers | norms (stock) | near-exact | open, low odds: folds mostly lost here; about 96 launches a step | none stated | ik_llama.cpp #3087, [24 Dec mining](attempts/history/reports/pr-mining/ideas.md) |
| Draft depth steered by past rounds only | draft | exact (depth only) | open; belongs with the cost-table row above | none stated | llama.cpp #27210, [24 Dec mining](attempts/history/reports/pr-mining/ideas.md) |
| Copied-draft count by recent acceptance and by the number of requests: more only after a step with most accepted, fewer after two poor ones, the larger count with one request only | draft | exact (count only) | open; belongs with the cost-table row above. Here 7 copied drafts gain 8 % on rewrites with one request and lose 37 % with two ([record](attempts/2027-01-01-night-on-the-card.md)). Radiance can't limit by requests (31 Dec reading): an upstream request | with its attention fix, a drafted step from 2.35-4.8 times a plain one to a flat 1.5-1.8, on a dense 30B | ROQ `7bbf416` |
| Check attention in one kernel for 1 to 16 rows: the query heads of a cache head in one tile, the context split over the card, the same split at every row count | attention (stock) | exact where the split is the same at every row count | open: upstream, and only if a trace of 16-row steps shows attention large. At 2-4 rows it is 0.19-0.52 ms a step up to 34K | a 16K check from 48.7 to 2.8 ms at 8 rows, on a dense 30B | ROQ `7bbf416` |
| Spill counts compared at every compiler move: a matrix chain's zero start hoisted, few-row bf16 rows vectorised | prompt and bf16 kernels | exact (a check) | open: with each new SDK, `tests/scratch_check.sh` | none stated | vLLM #67226, #72230, hipfire, [24 Dec mining](attempts/history/reports/pr-mining/ideas.md) |
| Two identical requests at 200K give the same text (an unordered top-k feeding sparse attention) | attention's choice of blocks (stock) | exact (a check) | open, cheap | correctness | llama.cpp #33007, [24 Dec mining](attempts/history/reports/pr-mining/ideas.md) |
| A lossless 11-bit form of a bf16 lookup table, 16-row blocks, one small read a row | the card waits (Hy4.1's table, if bf16) | exact values, but a re-encoding | open, probably ruled out: published weights are not rewritten (the maintainer, 29 Dec); ask first | 132 against 192 bytes a row at width 96 | KTQuant `ktq_eblock`, TP4-Lab `7b84ae3` |
| The sampler for verify rows over several blocks, slices of 8,192 scores | sampling, sampled steps | exact | open, cheap: the sampler's time in a trace first | stock about 83-90 us at 1-8 rows | KTQuant #549, TP4-Lab `ecc1fb0` |
| Hy4.1's sparse-attention score kernel chained | Hy4.1 attention (stock) | exact | open: is it in 2.14.0? | none stated | KTQuant #550, TP4-Lab `0c18244` |
