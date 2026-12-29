# Measuring KL yourself

KL divergence says how far a quant's next-token predictions are from the original BF16 model's: 0 is identical, lower is
better. Two scores compare only if they come from the same text and the same reference, so this page follows the method
behind the figures on StillDeadcode's Radiance packs. Then a pack made from a GGUF can stand beside them in
[RESULTS.md](RESULTS.md).

It works the same way for every model Radiance runs. Only the reference changes: each model has its own, recorded once from
its BF16 weights, and every quant of that model is scored against it. You don't need the BF16 model yourself, only the
recording.

## What you need

1. **A pack** ([PACK.md](PACK.md)) that `tools/serve_default.sh` can serve.
2. **The BF16 reference for that exact model**, in one folder. Radiance writes the first four files with `kld-record`:

   | file | holds |
   |---|---|
   | `kld.json` | the list of documents and the model it was recorded from |
   | `tokens.i32` | the text, as tokens; your pack is scored on these, never on text tokenized again |
   | `top.bin` | the most likely tokens at each position, with their log-probabilities |
   | `rows.f32` | the BF16 model's own loss at each position |
   | `logp.f16` | only in a full-vocabulary recording: every token's log-probability |
   | `gen.u8` | the mask: 1 where the model wrote the token, 0 where a user, a tool or the template did |

   A fine-tune needs its own reference. Flash-Next Coder is scored against the unpruned Flash-Next.

## Getting the reference

Look on the model's Radiance packs first: a card with a KL table was measured against a recording, and its author has it.
The ones we know of:

| model | reference | public |
|---|---|---|
| Qwen3.8-27B | [StillDeadcode's challenge dataset](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge), `golden/public`: 1,694,025 positions, 1,167,650 written by the model, `kld-top: 512` | yes |
| Qwen3.8-Flash-Next (and the Coder) | StillDeadcode's, behind the table on [qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4): 83,053 positions, 66,187 written by the model, full vocabulary | not that we know of |
| Qwen3.8-Flash-Next (and the Coder) | [jyohukuchan's BF16 logits](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits), recorded with exllamav3: 32,359 positions of prose, code and WikiText-2, no mask. `tools/kld_import.py` turns them into this format (32 GB read, 0.13 GB kept). Another text and engine, so its scores don't compare with the row above. Used for the [Coder and IQ3_S](attempts/2026-12-24-kernel-experiment.md#the-coder-against-the-original-flash-next-24-dec) | yes |
| Qwen4-35B-A3B | [eidonix's bundle](https://huggingface.co/datasets/eidonix/Qwen4-35B-A3B-KLD-Reference): another format and another text, so `kld-ref` can't read it and its scores don't compare with the Radiance packs' | yes |

If there is none to download, ask the author of the packs you want to compare with. What to ask for:

- the `kld-record` folder behind the KL table on their card: `kld.json`, `tokens.i32`, `top.bin`, `rows.f32`, and `logp.f16` if it
  is full-vocabulary;
- the mask, `gen.u8`;
- the Radiance version and the settings it was recorded with;
- the `kld-out` report of one of their packs against it, to check your setup with.

These details decide whether two scores compare:

- **The form.** A full-vocabulary recording takes about 0.5 MB a position (41 GB for Flash-Next's). With `kld-top: 512` it takes 4
  KB (0.34 GB): the 512 most likely tokens and the rest as one sum, which reads slightly lower. Don't mix the two in one
  table. If the published figures are full-vocabulary and you have the short form, the author's report on that short form
  shows how they line up.
- **The mask.** Without `gen.u8` only the all-positions score can be worked out, and prompts and tool output dominate it: for
  the same Flash-Next pack it is 0.0680, against 0.0224 for the model's own text.
- **The settings.** A BF16 KV cache, and `tp-wire: exact` if it ran on more than one card.

**Recording one yourself** takes a machine that can run the BF16 model (about 335 GB for Flash-Next). Add this to the model's
config. The corpus is a file with one
`{"source": ..., "prompt": ...}` a line:

```yaml
    kv-cache-dtype: bf16
    tp-wire: exact                   # with more than one card
    num-speculative-tokens: 0
    deterministic: true
    kld-record: /ref
    kld-corpus: /corpus.jsonl
    kld-top: 512                     # leave out for the full vocabulary
```

For a Qwen3.8 model, the challenge dataset's `corpus/public.jsonl` (1.69M tokens) is a good text to record: it is public and
already has a mask, made for the Qwen3.8 tokenizer and chat template. If you publish a recording, open an issue and we'll add it to the list.

## Scoring a pack

With the card free, and numpy installed:

```
MODEL=PACK.rad tools/measure.sh flash-next-q2_0 kl REFDIR
```

The name is a `tools/serve_default.sh` one. It runs Radiance's `kld-ref` with a BF16 KV cache, no drafts and `deterministic: true`,
takes the mean, median, p99 and top-1 agreement over all positions and over the masked ones, and adds them to the table. The
report stays in `build/measure/PACK/`. Keep the pack on an SSD: the n-gram table is read for every token of the text.

To check your setup first, record a few documents with the pack itself and score it against that. KL must come out as 0 and
top-1 agreement as 100 %.

## What the score leaves out

**On plain text Hy4.1-flash jumps at a few steps** in every engine, so score it with its own chat template as well ([RESULTS.md](RESULTS.md#accuracy-what-the-server-writes-against-llamacpp)).

- **The int8 expert decode kernels.** `kld-ref` reads the text as a prompt, at least 64 tokens a step, and those kernels run only
  when generating. On their own they add about 0.4 % to each expert's output (`tests/so_tests.sh wmma_check`).
  `tests/kld_decode.py` measures generated text instead, against llama.cpp: the server writes greedy text and lists its 20 likeliest
  tokens a step, and `tests/llama_score.cpp` has llama.cpp score the same tokens. The control is the build served today.
  Standard texts: the 164 HumanEval prompts (openai/human-eval, MIT) and 100 paragraphs of WikiText-2 raw's test split
  (Salesforce/wikitext, CC BY-SA), evenly spaced among those of 600 characters or more, cut at a word before 500.
- **The served KV format.** The score uses a BF16 KV cache, as the published ones do; the shipped configs use `i8`.

## How much may a faster kernel cost?

As much as the whole model can spare, and only where it buys speed. The budget runs from the whole to the parts, and back once at the end:

1. **What the model must do:** write text as close to the original's as the published pack allows. These packs are compressed to fit at all, so the measure of "minor" is the pack's own distance from its
   original: a further loss that is small beside it should change the text only slightly (maintainer, 24 Dec). Speed is the usual problem, because of the experts needed on the card.
2. **What is ours to spend:** the calculation. The pack's weights and the `i8` KV cache are fixed inputs with accounts of their own.
3. **What each part may take:** much where the text hardly minds and time is to be had, nothing where it minds or the kernel is already at its time floor.
4. **Which kernel** follows from that.
5. **The whole again:** the served setup against the original, beside the same pack run exactly. For a model with no recording of the original, against its own exact run.

The order of work is [accuracy first, then speed](OPTIMISING.md#two-tracks-accuracy-first-then-speed); the skills `map-accuracy` and `accuracy-budget` have the steps. What others found is in [REFERENCES.md](REFERENCES.md).

### The layers of loss

| Layer | From | To | Whose |
|---|---|---|---|
| 1. Engine (calculation) | the algorithm in exact arithmetic, full-precision weights | the same weights in an engine's bf16 and f32 | any engine has it |
| 2. Weights (data) | full-precision weights | the published pack, everything else the same | the pack's maker; we serve it unchanged |
| 3. KV format (data) | bf16 KV | `i8`, `i4r` and so on | our setting; **fixed at `i8`** (maintainer, 24 Dec) |
| 4. Kernels (calculation) | the exact kernels | the faster forms | ours, and all a kernel may spend from |

**Data and calculation are separate accounts.** Layers 2 and 3 are errors in what a kernel is given, layers 1 and 4 in what it does with it (numerical analysis: *data error* and
*computational error*). So a kernel's error is its output against the exact result from the same weights and the same cache, and a large data error is no room for a calculation
error. Both arms of a score run `i8` KV; only the reference of the accuracy track runs `bf16`.

KL figures compare only on the same model, pack, texts and method. A figure without its noise floor and number of positions can't settle a small difference, ours or anyone's.

### Where accuracy has gone already

The Coder on 2.13.0. "Moves the text" is a typical step against a harmless change; the first three rows come from
132 short texts, the two with a KL from WikiText-2, so 1.2 and 1.07 don't compare directly ([figures](attempts/2026-12-24-kernel-experiment.md)).

| Change | Kind | Account | Moves the text | Buys | State |
|---|---|---|---|---|---|
| `i8` KV | fewer bits | data | 3.8 on the short texts; nothing seen on WikiText-2 (KL 0.00001), unexplained | context | on, fixed |
| Int8 inputs to the experts | fewer bits | kernels | 1.2; worst error in a step 0.5-0.75 % for 0.15 | speed | on |
| Pair forms of the dense and output rows | order of sums | kernels | 1.07, about noise | speed | on |
| **The three above and the rest of our decode kernels, without int8 dense rows** | | kernels | **1.07; KL +0.0004** | | on |
| Int8 dense rows, `G4R_GV_I8=4` | fewer bits | kernels | 1.21 with the above; KL +0.0008 more | 0.5-1.2 ms a step | on (2.13.0 branch) |
| 8-bit hyper-connections, with the n-gram scales in RAM (the trial set B) | fewer bits | kernels | KL +0.0027 more, 0.0039 in all | 11-16 % | on for the Coder and IQ3_S (v0.1.6) |
| The linear attention's state in f16 | fewer bits | kernels | nothing more on WikiText-2; KL +0.002 in long sessions | 2.5-3.8 % | on, with the row above |
| Prompt experts on the matrix unit | order of sums | kernels | none seen: KL from the original no higher than without (+0.002 the other way, +-0.004) | speed | on |
| Prompts through linear attention in blocks of 64, inverse in bf16 | another algorithm | engine (Radiance) | not scored; 0.3-0.6 % a step | speed | on |
| The drafter's attention, up to 9 % off in a step | large inputs | engine (Radiance) | no: a wrong draft is rejected | | on |
| Every result between steps in bf16 | fewer bits | engine (Radiance) | not scored; about 1.15 % over all layers, calculated | speed, memory | on |

Perplexity on WikiText-2 is the same with all of our kernels, int8 dense rows included, to about 0.2 %. **What to hold these against:** the Coder pack is KL 0.91 from the original Flash-Next (0.57 on code),
and IQ3_S, which has all its experts, 0.17 ([figures](attempts/2026-12-24-kernel-experiment.md#the-coder-against-the-original-flash-next-24-dec)).

### The accuracy floor

Built like a speed floor: measured inputs, a sum, then the kernel held against it.

| | Speed floor | Accuracy floor |
|---|---|---|
| The card's limit | memory speed, matrix-core rate | the error of one rounding in each number format |
| What the model asks | bytes and operations of each step | the shape of its real activations: one large value spoils its whole group of 32 in int8 |
| Fixed cost we can't remove | a launch | the bf16 result the engine passes on, 0.17 % |
| The order of the calculation | what can overlap, what must wait | side by side is blended and partly cancels; one after another builds up: n steps make root n, or n if they lean |
| Held against | the traced time | the kernel's output against a double-precision sum |
| What it is worth | ms a step, the same everywhere | how far the text moves, different for each part |

**What can be calculated:** the error inside a kernel. For int8 with one scale per 32 values it follows from how far the largest stands out from the typical one
([formula](REFERENCES.md#building-the-error-budget)). **What can't:** how far the text moves. In a model with experts small errors flip which experts run, so close to the noise
floor parts don't add up. Well above it they did, on the one model tried. That is measured.

### The accuracy model

What each part of the Coder stands, from a known error added to it ([figures and limits](attempts/2026-12-24-kernel-experiment.md)). A typical step, times a harmless change:

| Error added | Experts | Dense layers | Output layer |
|---|---|---|---|
| 0.5 % | 1.1 | 1.2 | |
| 1.5 % | 1.5 | 1.9 | 11 |
| 5 % | 4.5 | 8.0 | 185 |

- **There is a floor any change reaches,** then a steady climb. No flat part followed by a cliff.
- **The order of the calculation shows in it:** ten experts are blended, so they stand most; nothing follows the output layer, so it stays exact.
- Leaning errors did a little more harm than random ones of the same size.
- Added noise is separate for each output; a rounded input shifts all outputs of a layer together. So noise ranks the parts, and the real rounding decides.

Nothing carries over: another model, or another pack, is measured again.

### Each place's tolerance

The maintainer's rule (27 Dec), from manufacturing: the finished part has a limit, every step in making it takes a share, and each is inspected against its share. Here the finished part is the next token.
**The tolerance belongs to a place in the calculation, not to a kernel.** One dense kernel runs at nine places, and the same error costs up to four times as much at one as at another.

**The chain, in order:**

1. **Theory:** what an error at each place should cost, from the model's structure ([by-step.md](accuracy-budget/by-step.md)). It gives the shape of the budget before any run.
2. **Experiment:** the same known error at a group of places, measured. It corrects the theory's size; the split inside a group stays the theory's until each place has its own run.
3. **Time:** what each place takes in a traced step, and its floor. Only what lies between them can be bought.
4. **Sort:** where time is left and an error is cheap, fewer bits; where an error is dear or no time is left, the exact kernel stays.
5. **Kernels by place.** The first kernel for any weight type is **as exact as it can be made, for the weights the GGUF gives.** Faster forms come after it, one or several, and each place takes the cheapest that meets its limit.
6. **Inspect** each form at each place in the bench, on the model's own inputs.
7. **The whole set together** has the last word, by its score.

`tools/tolerance.py chart` does 1 to 4 from a saved trace, with no card. `tools/tolerance.sh` does 6 on the card. The places, laws, limits and forms are in `tools/tolerances.toml`.

**How errors stack over 48 layers** is why size alone isn't enough. Think of a rod with 30 bends that has to end up pointing the right way:

| The error | Over n layers | What to watch |
|---|---|---|
| goes either way, like bends that vary around the right angle | root n | its spread |
| leans the same way each time, like every bend a little short | up to n | its centre; that takes far more samples to know than the spread |
| leans one way here and the other way there | cancels, wholly or partly | the lean of each layer with its sign, not its size |

The bench reports spread, centre and both sums over the chain. **What was measured is milder than the rod:** at attention's and the output projections, errors leaning one way cost no more than random ones of the same size
([record](attempts/2026-12-24-injection.md#the-injection-runs-measured-26-27-dec)), because each layer's error points somewhere else in a 2,560-wide space and later layers rescale it. So a lean is reported and priced by its size, and flagged
where it outweighs the spread.

**Places that choose** (the router's ten experts, attention's blocks) have no size of error: the choice is the same or it isn't. Their measure is how often it changes, and how much weight goes with it (`tools/tolerance.py choice ROUTE.log`).

**Samples:** an rms from 64 outputs is known to 17 %, from 200 to 10 %, from 800 to 5 %. At least 800 outputs over 8 input rows, or the answer is MORE SAMPLES, not PASS. The bench has to read back a 3 % error put in on purpose, or nothing it says counts.
It reaches where the text's score can't: a cost under about 0.0013 KL is hidden by harmless changes, but a kernel's own error can be known to a few per cent.

### The total: about 0.02, as guidance

The maintainer's figure (27 Dec): **about KL 0.02 for all our kernels together, scored on long agent sessions** against the exact kernels on the same pack, beyond what harmless changes give. **It is guidance, not a limit.** Nothing fails for passing it and
nothing is accepted for staying under it: it says when a shortcut deserves a harder look at what it buys. Long sessions, because that is how the Coder is used and because kept values (the linear attention's state) show nothing on short text.

What the Coder's faster settings have used, before the five dense steps went back to exact:

| Shortcut | WikiText-2 | Long sessions | Buys, ms a step |
|---|---|---|---|
| 8-bit hyper-connections | 0.0027 | 0.0068 | 0.61 |
| 8-bit inputs, experts and dense rows | 0.0012 | 0.0040 | 4.9 |
| f16 state, linear attention | about nothing | 0.0020 | 0.16 |
| **All** | **0.0039**, 0.0031 with the five exact | **0.0128** (0.0105 to 0.0153) | |

- For scale: the pack itself is 0.534 from the full model, so 0.02 is about 4 % of that on the Coder, and about 14 % on IQ3_S (0.144).
- The split of the long sessions comes from differences between sets, so it is rougher than their total.
- With the five dense steps exact, as v0.1.6 serves them, the long sessions come to about 0.010.
- **The other packs, on 24 agent texts of 9,000 tokens,** prompt and reply together, beyond a harmless change ([record](attempts/2026-12-28-prompts-and-copies.md)): IQ3_XXS about 0.007, IQ3_S and IQ2_XS 0.010, Q2_0 0.016 (0.008 to 0.024). A rougher measure
  than the Coder's: each range is about 0.015 wide.
- KL says how far the text moves, not whether it gets worse, which real tasks would show: maths questions and tool calls (`checks.toml`, `tasks`), not run for v0.1.6.

### Where the Coder's budget goes

Calculated on 27 December for the B fastest set: theory corrected by the injections, the 26 December trace, floors at 639 GB/s. Prices are the KL of a 0.6 % error, about what int8 inputs make, at every layer of the place.

| What | Places | Time left over the floor |
|---|---|---|
| **In 8 bits already** | experts (gate and up 0.68 ms, down 0.70), linear attention's output 0.52, its qkv 0.19, attention's output 0.15, linear attention's gate 0.10 | 2.4 ms: exact work on the kernels, no accuracy to spend |
| **Keep at peak precision** | the router (KL 0.0058 for at most 0.19 ms), linear attention's state (0.025 by theory, 0.33 ms), the activations and the experts' sum (0.006 by theory, 0.12 ms) | 0.6 ms: too dear |
| **Exact, nothing to gain** | output layer, writing the stream, the n-gram layer, attention's scores, the final read | under 0.1 ms each |

- **No place is left where 8-bit inputs would buy speed cheaply.** What int8 can buy on the Coder is bought.
- **The theory is right about the structure, not the sizes.** Measured over predicted: dense 0.11 to 0.19, experts 0.3 to 0.5, router 1.8 to 2.0, output layer 0.03. So a price marked "theory" can be wrong by ten times or more. The state's is
  the one to measure first: it's the largest, and nothing has tested it.

**By place:** the kernels' own errors are inspected ([record](attempts/2026-12-27-skill-trial.md#each-kernel-at-each-step-first-time-on-the-card)), and `G4R_GV_I8_WIDE=1` keeps the five dense steps exact where 8 bits bought nothing. Shares by place follow from the total above and stay guidance too.

### What a score can and can't say

- **The noise floor** is what several harmless changes give (other last bits in one kernel): about 0.003 in mean KL on the Coder's short texts.
  **It is a range, not one number:** on the 32,000 WikiText-2 steps four gave 0.0067 and three 0.0077 to 0.0079, by the kind of change. A cost under about 0.0013 there can't be told from none
  ([27 Dec](attempts/2026-12-24-injection.md#the-error-bars-were-too-narrow-27-dec)).
- **The mean** is what counts, and it is coarse: 132 texts show 0.002, and half of it comes from 1 % of the steps.
- **The typical step** is a ratio of very small numbers. It ranks shortcuts; it doesn't pass or fail one.
- **Only steps with the same past are compared,** so texts drop out when they part: of 132, 105 are left at token 12 and 53 at token 47, the confident ones. Short replies say nothing about
  long ones, where the running state of the linear attention could carry an error on.
- **Force one text on every version** and none drops out: `tests/enough.py cipher` (a request's `grammar` can allow one sequence of tokens, and the logprobs are taken before its mask). Force
  the tokens, not only the words. One text of 8,000 tokens gives half the spread of the 132 short ones. Keep a version made bad on purpose among them: a test that passes it is no test.
- **KL says how far the text moves, not whether it gets worse.** On a forced text perplexity says that. Before a release, real tasks.
- **For a figure to publish:** WikiText-2 raw's test split, eight places evenly spaced, 1,000 tokens to read and 4,000 forced (`KLD_FORCE=wiki.test.raw KLD_PARTS=8`), against the exact kernels.
  Report it as a measurement, not a pass or a fail: no limit here has a basis yet. One would have to come from the original, such as the pack with fast kernels scoring the same against it as
  the pack run exactly.
- **Look for one text that carries the mean,** and say so. One chat of 197 gave more than half of what 4-bit KV added on the 27B.
- **Check that a control changed something.** Kernels in another order can pick the same kernels: compare the outputs' bytes, and the same bytes mean no control.

## Qwen3.8-27B: any GGUF, today

For the 27B everything is public: the corpus, the BF16 recording, the mask and the tools, in the
[challenge dataset](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge). Its `tools/llama_kld.cpp` scores a
GGUF in llama.cpp with the same arithmetic as Radiance, without these plugins. It builds against a prebuilt llama.cpp, with the
headers of the same version:

```
g++ -O3 -march=native -std=c++20 -I LLAMA_HEADERS llama_kld.cpp -o llama_kld -L LLAMA_LIBS -l:libllama.so -l:libggml.so \
  -l:libggml-base.so -lpthread -Wl,-rpath,LLAMA_LIBS -Wl,--allow-shlib-undefined
./llama_kld --model MODEL.gguf --ref golden/public --out report.json
python3 mergerep.py golden/public scored.json report.json      # the score over the model's own text
```

On llama.cpp's Vulkan backend, apply `tools/llama_kld-vulkan.patch` first (`patch -p1` in the dataset's folder): without it the
scorer's threads all synchronize the context at once, and it hangs or crashes. The scores don't change. `-ffast-math
-fno-math-errno` makes it faster, with the same mean to nine digits.

The leaderboard uses a private text drawn the same way, so a score on the public set should be close to a leaderboard one, but not equal.
