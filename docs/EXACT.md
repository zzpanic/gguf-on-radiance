# Exact mode: kernels that add no error

`G4R_CR=1` (a build with `-DG4R_CR`) makes every output of our matrix kernels the closest number to the true answer that the
output format can hold. Nothing else changes: the same weights, the same Radiance. It costs speed, so it is a way to measure, and a
target for the fast forms, before it is anything to serve. What it measures against the original is in [KL.md](KL.md).

## What "no error" means here

A kernel takes the engine's token values (bf16) and the pack's weights, exactly as llama.cpp's reference decodes them, and adds up
their products. The true answer is that sum done without any rounding. The kernel then has to hand back one bf16 (f32 for the output
layer), so one rounding is unavoidable: half a step of the format, about 0.2 % for bf16. **Exact mode allows that one rounding and
nothing more.** Every output is the true sum rounded once, to nearest.

Two things follow:

- **No noise between kernels.** The answer doesn't depend on the order of the sum, so it is the same bits for one token row or
  eight, a decode step or a draft check, K whole or in pieces, and any number of waves. A "harmless" change inside our kernels moves
  nothing at all.
- **Our part of the distance from the original is zero.** What is left comes from the pack (the weights), the KV format, and
  Radiance's own parts below.

How: each lane keeps the lost low part of every product and every addition (Dot2, Ogita, Rump and Oishi, 2005), carries a bound on
what that leaves, and rounds once at the end. When the bound can't decide between two neighbours, the wave sums that output again in
double precision. On random rows that happened for 0 bf16 outputs in 10,500 ordinary ones (2.5 % of rows built to cancel almost
completely). Details and proof are in `plugins/g4r_kernels/g4r_cr.h`.

## Where the calculation can differ from exact arithmetic

On the Coder's served setup (2.13.0 branch). "Exact mode" says what `G4R_CR` does to it.

| Where | What happens | Size | Whose | Exact mode |
|---|---|---|---|---|
| Expert rows, int8 inputs (`G4R_I8`) | token values rounded to 255 levels a 32 | 0.5-0.75 % worst in a step | ours | replaced |
| Dense rows, int8 inputs (`G4R_GV_I8=4`) | the same for `q4_K`, `q5_K`, `q6_K` | KL +0.0008 on WikiText-2, not told apart from a harmless change | ours | replaced |
| Dense and output rows on bf16 pairs (`G4R_GV_FACT`, `IQ4DOT`, `DOTX`, `LOGITS`, and `TIGHT`, `HOLD`, `UNI`, `W16` on them) | another order of the sum | about noise | ours | replaced |
| The exact kernels themselves (all switches off) | each product and each addition rounded to f32, in the lanes' order | about 0.02 % of outputs a different bf16 (5 of 24,000 random rows) | ours | **removed** |
| Prompt rows: matrix cores and the tiled kernel | another order of the sum, inside the hardware | none seen in KL | ours | replaced with `G4R_CR=2` only (slow) |
| The one rounding of each output | bf16 or f32 | half a step | unavoidable | kept |
| Draft rescoring (`G4R_DRAFT_RERANK`) | changes which draft is offered, never the text | none | ours | unchanged |
| Linear attention's state in f16 (`G4R_GDN_F16`, not served) | fewer bits | KL +0.0003, not told apart from a harmless change | ours | leave off |
| Every result between steps in bf16 | rounded at each step | about 0.17 % each, 1.15 % over all layers, calculated | Radiance | unchanged |
| Hyper-connections, linear attention, attention, norms, router | Radiance's kernels, their own order and formats | not scored | Radiance | unchanged |
| Attention at other row counts | other bits at draft depth 2 and 3 than at 1 | moves text | Radiance | unchanged |
| Linear attention on prompts | blocks of 64, inverse in bf16 | 0.3-0.6 % a step | Radiance | unchanged |
| KV cache `i8` | data, fixed by the maintainer | the largest move seen | setting | unchanged |

So exact mode takes **our** share to zero. Radiance's share can only shrink if we take its operations over, one at a time, the way
the hyper-connections were (`G4R_HC`); the table is the list, largest first once each is scored.

## What it costs

Not measured yet. On paper: about ten instructions a value where the exact kernel takes about nine for its decode and one for the
sum, so the dense rows, which wait for memory, should lose little, and the table-type expert rows, which wait for arithmetic, the
most. `G4R_CR=2` runs prompts through the decode kernel and is for scoring only.

## Using it

- Build: `tests/build_variants.sh cr` (`build/cmake-cr`, the served flags plus `-DG4R_CR`).
- Check it on the card: `G4R_CR=1 SO=build/cmake-cr/radiance_home/kernels/g4r_kernels.so tests/so_tests.sh cr_gpu_check TYPE...`.
  Every output must equal the true sum, bit for bit; no tolerance. Without `G4R_CR` the same test shows what the exact kernels miss.
- Score it: `tools/ab/accuracy.sh STEP build/cmake-cr/radiance_home cr` (the arms `exact`, `harmless`, `cr`, `cr-again`, `cr2`,
  `served`), and the same arms against the original's recording ([KL.md](KL.md)).
- On the CPU: `tests/cr_check.sh` holds the arithmetic against an exact integer sum in seven orders of summing.
