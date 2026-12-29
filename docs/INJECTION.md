# Pricing each kernel's error: the error model and the injection tests

How much may each kind of kernel cost in accuracy, down to nothing at all? This page gives the answer's method: a rough bracket worked
by hand, a model of how each kernel type's error reaches the text, tests that add a known error at one place to check the model, and a
sweep that shows which conclusions depend on which uncertain input. [KL.md](KL.md#how-much-may-a-faster-kernel-cost) says what the
budget is for; this page says how each part of it is measured. The runs and their expected results are in
[attempts](attempts/2026-12-24-injection.md).

The unit throughout is **r**: how much further a typical step moves than with a harmless change, less one. A harmless change (other last
bits, nothing else) has r = 0 by definition; r = 1 is twice as far. A harmless change is itself the floor every change reaches, about
0.003 in mean KL on short texts (KL.md, The accuracy floor).

## The rough bracket first

Before any model or run, the order of magnitude by hand. A detailed prediction or a measurement outside these brackets is a warning to
look into, never a result. `tools/inject/budget.py brackets` prints them from the current numbers.

| Rounding | Error, by hand | How it grows | r to expect |
|---|---|---|---|
| bf16, any stored result | 2^-8 a step, 0.17 % rms | once a step; root n over n stores in a row | 0.01-0.04 a place |
| f16 precision (attention's cut-offs) | 2^-11, 0.02 % rms | toward zero: n, not root n | a lean of 0.04 %: about 0.005 |
| f32 sum of 2,560 products | 2^-24 times root 2,560: 0.0003 % | root K if fair, K if it leans | 0: far below bf16 |
| int8, one scale a 32 (the experts) | largest / 127 / root 12: 0.5 % | a matrix passes it on unchanged | 0.06-0.12 |
| int8, one scale a 256 (the KV cache) | 0.7 %, more with large values | kept: read again by every later token | no measured place: see below |
| the bf16 residual, 96 writes | 0.17 % times root 48: 1.2 % | the bf16 model itself | no switch |

The anchors for the whole: the Coder against llama.cpp reads 0.011 in mean KL; low-bit packs of Flash-Next read 0.1 to 0.3 against BF16
(others' figures). Everything served moves a typical step 3.9 times as far as a harmless change. So the calculation's whole share is a few
per cent of what the weights cost, and one kernel at r above about 1 needs a reason.

**The bracket has already flagged one thing.** By the dense layers' sensitivity, the i8 KV cache's 0.7 % should give r 0.1 to 0.5. It gives
2.8 (KL.md). An error that is kept and read again by every later token is a different kind of place, and stage 2d measures it.

## The kernel types and their rounding steps

In running order for one decode step of the Coder (the full list with file and line is the notes branch's `accuracy.md`). "Kind" says how
an error there travels: *beside* others and blended (the ten experts), *in a chain* (layer after layer), *before a choice* (the router:
a tiny change can swap an expert), *kept* (read again by later tokens), *last* (nothing after it softens it). "Inject at" is the place
and mode of `G4R_INJ` that stands for it; "real" marks a mode that is the rounding itself, not noise of its size.

| # | Type | Whose | What rounds | Size | Lean | Kind | Inject at |
|---|---|---|---|---|---|---|---|
| 1 | token embedding | ours | the row to bf16 | 0.17 % | none | once | `embed.out` rel |
| 2 | n-gram layer (layer 1) | Radiance, our conv | bf16 after each part | about 0.2 % | none | once | `stream` at layer 0 |
| 3 | hyper-connection write | Radiance | the residual to bf16, 96 times | 0.17 % a write, 1.2 % in all | tiny additions lost | chain | `stream` mant (real: fewer bits) |
| 4 | hyper-connection read | Radiance (ours with `G4R_HC`) | five values to bf16 | about 0.2 % | none | chain | `read` rel |
| 5 | dense in-projections | ours | f32 sums, bf16 out; int8 inputs with `G4R_GV_I8` | 0.17 %; int8 0.5-0.8 % | none | chain | `dense.out` rel; `dense.in` qgrp (real) |
| 6 | convolution, silu | Radiance | bf16 | 0.17 % | none | chain | through `dense.out` of the in-projection |
| 7 | linear attention, decode | Radiance | state in f32, output bf16 | 0.17 % | none | kept | `dense.in` of its out-projection |
| 8 | linear attention, prompt solve | Radiance | 64 tokens solved at once, inverse in bf16 | 0.6-0.9 % worst element | unknown | kept into decode | `dense.out` of its out-projection, `phase=prompt` |
| 9 | dense out-projections | ours | as 5 | as 5 | none | chain | `dense.out` rel |
| 10 | sparse attention's block index | Radiance | scores, the best 512 blocks | ties to the older block | toward old text | choice, past 2,051 tokens only | none (expected 0 below 2K tokens) |
| 11 | KV store, i8 | Radiance | one scale a 256, scale in f16 | 0.7 % | none | kept | `dense.out` of k and v, qgrp group 256 bits 16 (real, before norm and rotation) |
| 12 | attention | Radiance | three cuts to f16 toward zero | 0.04 % | -0.04 % | chain | `dense.in` of its out-projection, rel with a bias |
| 13 | router scores | Radiance | to bf16 before the choice; ties go to the lower expert | 8 % of 10th/11th tied (calculated) | toward low numbers at a tie | choice | `router` rel, ulp, mant |
| 14 | expert gate and up | ours | input to int8 per 32 | 0.5-0.9 % | none | beside | `moe.in` qgrp (real); `moe.out` rel |
| 15 | silu(gate) times up | Radiance | bf16 | 0.17 % | none | beside | `moe.in` of the down projection |
| 16 | expert down | ours | as 14 | as 14 | none | beside | `moe.in`, `moe.out` |
| 17 | weighted sum of ten, shared expert added | Radiance | bf16 | 0.17 % | none | beside, then chain | `moe.block` rel |
| 18 | shared expert | ours | as 5 | as 5 | none | beside | `dense.*` with its shapes |
| 19 | output layer | ours or stock | f32 scores | about 0 | none | last | `logits.out` rms; `logits.in` |
| 20 | drafter | ours | anything | - | - | none: greedy text is the trunk's | any place, `G4R_INJ` on the head's layers: speed only |

What no place reaches: the inside of Radiance's attention (its cut-offs and how it reads the cache), its linear attention's state, and the
block index. Each is reached at the nearest buffer of ours, as the table says, which is a stand-in and is marked as one. A type our
library doesn't serve (the census in stage 0 lists what it does) is reached only through its neighbours.

## The error model

For each place, a measured law: **r = A sigma^beta**, sigma the error's relative rms in %. A is how much the text minds an error there,
beta how fast that grows. Measured on 24 December (`G4R_NOISE`) at the experts' outputs A 0.25, beta 1.6; the dense layers' A 0.48, beta
1.7; the output layer A 3.7, beta 2.4. Everywhere else the first guess is the nearest measured place with a wide range, until stage 2 measures it.
Squared error would give beta 2. Less than 2 is what a model with switches in it gives: some steps change their expert, and those
changes grow more slowly than the error does.

- **A lean counts more than its size:** an error of mean m acts as sigma^2 + lean x m^2, with lean 2.7 (dense) to 4.1 (experts) from the
  0.5 % leaning runs. Rounding toward zero, as Radiance's attention cut-offs do, is the case it covers.
- **A real rounding isn't noise.** A rounded input moves every output of a matrix together; noise moves each alone. So each place's law is
  measured twice, with noise and with the rounding itself at several sizes (int8, 7, 6 and 5 bits), and the two must agree (stage 2b).
- **How parts combine: their r adds.** KL is quadratic in a small error, so independent errors add as variances, and r with them. Checked on
  the four sets measured together on 24 December (`budget.py combine`): the sums fall within about 1.7 standard errors of what was measured,
  every time. That includes the five int8 expert types the record says "don't add up": it added their ratios (1.08 + 1.05 + ...), each of
  which carries the floor's 1. Their excesses add to 0.04 +- 0.18 against 0.21 measured. Adding sizes instead (errors that all lean one way)
  misses every set by ten standard errors or more.
- **Use r or mean KL for sums, never the typical step itself.** The typical step is a ratio, and ratios add only after the 1 is taken off.
  Even r adds only to within about 5 % (made-up runs with a known answer). Mean KL adds exactly, but is four times as coarse.
- **Before a choice, beta may fall to about 1.** A small change swaps nearly tied experts, and the share of swaps grows with the error, not
  its square. The router gets its own law (stage 2c), not the dense layers'.
- **The floor is paid once.** Any change at all, one last bit anywhere before a router, moves the text by the floor. Two harmless changes
  together still read as one. A shortcut's price is its r above that, and the budget adds those, not floors.
- **Where the floor comes from (to test):** the Coder's tenth and eleventh experts are tied in bf16 scores at 8 to 14 % of steps (calculated on made-up scores). Any
  change that reaches a router resolves about half of those ties the other way: some swaps every token. If that is the floor, a last-bit change
  after the last router (in the output layer's input) gives far less than the floor, and the same change before the first router gives the
  full floor (stage 1).

## A budget as low as zero

Three classes, from free to priced. Each shortcut is put in the first one it can be shown to belong to.

1. **Zero: the same bits.** The kernel's output bytes equal the exact form's on the bench (`tests/form_bench.sh`), and served, every token and
   every listed log-probability equals the reference's (`tools/inject/analyse.py identical`). Only this class is free at a budget of 0, and it
   needs no model. A rewrite of the same sums in another schedule (no barrier, one launch for several matrices) belongs here if it keeps the order of
   every addition.
2. **Below what a run can see.** Not the same bits, and no r measurable. Say how small: the smallest r the run could see four times in five,
   2.8 standard errors. Three levels of run, cheapest first:

   | Run | Smallest r it sees | In mean KL, short texts |
   |---|---|---|
   | 132 standard texts, 48 tokens | 0.08-0.15 | 0.002-0.003 |
   | one ordinary text of 8,000 tokens forced on every arm | 0.05-0.10 | about 0.001 |
   | the same at four times the error, scaled back by 4^beta | 0.005-0.01 | about 0.0001 |

   The last row is amplification: run the rounding at four times its size, where it shows, and divide by 4^beta. It is only as good as beta at
   that place, so it is used only where stage 2 measured beta there, and the bound is quoted with the beta it rests on.
3. **Priced.** r measured, with its range. At a budget above 0 it is spent where it buys the most time; at 0 it is a no.

**The rule at a budget of 0 (maintainer):** only class 1 passes. A shortcut in class 2 counts as a cost: the floor-level change it makes is
invisible, not absent. Its record gives the bound it was measured to, so it can be priced again at a budget above 0. `budget.py` follows the same
rule: at `--budget 0` a form not shown to keep the bits is a no-go, and one predicted at r 0 reads "bytes?" until its bytes are compared.

## Settling the answer: sensitivity checks

Every input to the model is a range, not a number: the size of each rounding (activations are not Gaussian), each place's A, beta and
lean, whether 24 December's "1 %" was this tool's 1 %, the text the score is read on, the run's size, the combining rule.
`tools/inject/model.toml` holds them as low, best and high. `budget.py sensitivity` then:

1. moves each input to the ends of its range, one at a time, and says how far the served total moves and which verdicts change;
2. draws all of them at once, 4,000 times, and gives each verdict's share of draws;
3. calls a verdict settled when nine draws in ten agree, and for each unsettled one names the input that moves it most: that is the next
   thing to measure.

As it stands (before any injection run), the served calculation's r is 0.09-0.34 in nine draws of ten. It hangs most on how much the text minds
an int8 rounding of the experts' input (a guess from the outputs), then on whether 24 December's noise was sized as ours, then on the int8
error's own size. No verdict at a budget of 0 changes over any range, since none of them is a same-bits form yet. At a budget of 0.1,
the int8 experts come out within it in one draw of eight: the experts' input law is the measurement that settles it. Each stage of the run plan
tightens one of these ranges, and the sweep is run again after each.

## G4R_INJ

A test switch; off when unset, and then no launch, bit or path changes. Its value is rules separated by `;`, each `key=value` pairs separated by
`,`. A malformed rule stops the engine with the reason.

    G4R_INJ="site=dense.out,type=q6_K,N=2560,mode=rel,dose=0.01;site=router,layer=10-20,mode=ulp,dose=0.001,seed=3"

| Key | Values |
|---|---|
| `site` | in our launches: `dense.in`, `dense.out`, `logits.in`, `logits.out`, `moe.in`, `moe.out`, `embed.out`; in the model: `router`, `moe.block`, `stream`, `read` |
| `type`, `N`, `K` | our launches only: the block type and shape (any when left out). `G4R_INJ_CENSUS=1` lists every shape that runs |
| `layer` | the model's places only: `L` or `L1-L2`. For `stream` and `read`, 2L is the attention half of layer L, 2L+1 the experts' |
| `phase` | `decode` (16 token rows or fewer), `prompt`, `any` (default) |
| `mode` | `sham`, `rel`, `grp`, `rms`, `qgrp`, `mant`, `trunc`, `sr`, `ulp` (g4r_inject.h says what each does) |
| `dose`, `bias`, `group`, `bits`, `shape`, `seed` | the mode's size; a lean x(1 + bias); values a scale (32); mantissa bits (7 is bf16; 16 puts qgrp's scale in f16); `g` near-Gaussian or `u` flat; another draw |

- Input rules (`.in`) change only that launch's copy of its input, in scratch, on decode steps of contiguous rows; any other launch is named
  once in the log and left alone. Output rules change the output in place.
- The noise follows the values of the row it lands in, never a counter, so a replayed step draws anew, and the same arm gives the same bits twice.
- The log names every rule once it acts (`g4r inject: rule N (...) reached`) and every rule it couldn't apply. `analyse.py logs` checks that each
  rule of an arm was reached: a rule that never ran looks like a perfectly harmless error.
- **What a rule changes besides the error:** while any rule is set no launch chains; with a rule on a model place, the stream's writes stop riding
  on the next read, prompt chunks run one stream at a time, and with a router rule the fused router is left out; with an input rule our launches
  ask for scratch and run in order. None of these should change a bit (chaining and ordering never did); stage 0 checks it with `sham` rules, and a
  sham that differs becomes the reference.

## Files

| File | What |
|---|---|
| `plugins/g4r_kernels/g4r_inject.h` | the modes and the rules, for the card and the CPU |
| `plugins/g4r_kernels/g4r_inject.hip` | the kernel, the wrappers around our launches, the model's op, the census |
| `plugins/qwen4exp_gguf/g4r_inj_site.h` | the model's places |
| `tests/inject_check.sh` | the modes against their definitions and the roundings they stand for (CPU, in `tools/check.sh`) |
| `tests/inject_emu.sh` | the card code on the CPU through a stand-in for HIP: the kernel against its CPU reference, the dense wrapper |
| `tests/inject_gpu_check.sh` | the same on the card, against the SDK's real headers: run it first after a build |
| `tools/inject/model.toml` | the error model's inputs, each with its range and source |
| `tools/inject/budget.py` | brackets, predictions, the sensitivity sweep, the combining rules |
| `tools/inject/plan.py`, `run.sh` | each stage's arms with their expected r, written before the run; the run and its report |
| `tools/inject/analyse.py` | same bits or not, r and mean KL against several floors, the smallest effect a run sees, dose fits, sets |
| `tests/inject_tools_test.py` | the analysis on made-up runs with a known answer (in `tools/check.sh`) |
