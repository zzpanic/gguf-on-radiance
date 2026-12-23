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
| Qwen3.8-Flash-Next (and the Coder) | [jyohukuchan's BF16 logits](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits), recorded with exllamav3: 32,359 positions of prose, code and WikiText-2, no mask. `tools/kld_import.py` turns them into this format (32 GB read, 0.13 GB kept). Another text and engine, so its scores don't compare with the row above. Not used yet | yes |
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

- **The int8 expert decode kernels.** `kld-ref` reads the text as a prompt, at least 64 tokens a step, and those kernels run only
  when generating. On their own they add about 0.4 % to each expert's output (`tests/so_tests.sh wmma_check`).
  `tests/kld_decode.py` measures generated text instead, against llama.cpp: the server writes greedy text and lists its 20 likeliest
  tokens a step, and `tests/llama_score.cpp` has llama.cpp score the same tokens. The control is the build served today.
  Standard texts: the 164 HumanEval prompts (openai/human-eval, MIT) and 100 paragraphs of WikiText-2 raw's test split
  (Salesforce/wikitext, CC BY-SA), evenly spaced among those of 600 characters or more, cut at a word before 500.
- **The served KV format.** The score uses a BF16 KV cache, as the published ones do; the shipped configs use `i8`.

## How much may a faster kernel cost?

`tools/ab/accuracy.sh` runs this. KL has no known value at which people notice, so the limit is measured on the model itself. The floor on the Coder is about
0.003 on short texts ([results](attempts/2026-12-24-kernel-experiment.md)); what others found is in [REFERENCES.md](REFERENCES.md).

1. **The floor:** the KL between two runs that differ only in something harmless, such as the order a sum is added in. A shortcut that costs no more than that is free.
2. **Above the floor** it has to buy speed: compare KL added for each ms a step saved, and take the best first.
3. **One at a time, then all together.** The separate figures added up tend to overstate the total, so the run with everything on decides.
4. **Then tasks.** KL counts how often the answer moves, not whether it gets worse. An error that always leans one way can do harm at a small KL.

### The layers of loss

Each layer is judged against the one above it, never all in one figure:

| Layer | From | To | Whose |
|---|---|---|---|
| 1. Engine (calculation) | the algorithm in exact arithmetic, full-precision weights | the same weights in an engine's bf16 and f32 | any engine has it |
| 2. Weights (data) | full-precision weights | the published pack, everything else the same | the pack's maker; we serve it unchanged |
| 3. KV format (data) | bf16 KV | `i8`, `i4r` and so on | our setting; **fixed at `i8`** (maintainer, 24 Dec) |
| 4. Kernels (calculation) | the exact kernels | the faster forms | ours |

Calculate each layer first, from the number formats and the order of the calculation; measure to check the calculation and to get what it can't give, how far the text moves. Layer 4 is
the only one a kernel spends from. With the KV format fixed, kernels are scored with `i8` KV in both arms: exact kernels against fast ones. KL figures of different layers don't simply add, and compare only on the same model, pack and texts.

**Data and calculation are separate accounts.** Layers 2 and 3 are errors in what a kernel is given: the stored weights and the stored keys and values. Layers 1 and 4 are errors in what
it does with them. Numerical analysis splits them the same way: *data error*, exact arithmetic on inexact input, and *computational error*, inexact against exact arithmetic on **the same**
input. So:

- a kernel's error is its output against the exact result from the same weights and the same cache; how inexact those are doesn't enter;
- its budget comes from its own floor and what the text stands, never from the size of the KV or weight loss. That a large data error hides a small calculation error gives no room;
- scoring with `i8` KV in both arms gives both the same kind of input, as served. The yardstick is still a harmless change of the calculation.

### The accuracy floor

Built like a speed floor: measured inputs, a sum, then the kernel held against it.

| | Speed floor | Accuracy floor |
|---|---|---|
| The card's limit, measured | memory speed, matrix-core rate | the error of one rounding in each number format |
| What the model asks | bytes and operations of each step | the shape of its real activations: one large value spoils its whole group of 32 in int8 |
| Fixed cost we can't remove | a launch | the bf16 result the engine passes on |
| The order of the calculation | what can overlap, what must wait | what runs side by side is blended and partly cancels; what follows one another builds up: n steps make root n, or n if they lean |
| How parts combine | times add up, unless they overlap | errors add as the root of the sum of squares; those that lean one way add in full |
| Held against | the traced time | the kernel's output against a double-precision sum |
| What it is worth | ms a step | how far the text moves (KL against the noise floor): a sensitivity, measured by adding a known error |

The skill `accuracy-budget` has the steps. It is the uncertainty budget of a physics experiment ([REFERENCES.md](REFERENCES.md#building-the-error-budget)). Two things follow. Independent errors add as squares, so the largest rule:
halving a small one changes nothing. And an error counts only as far as what comes after it magnifies it, so the place to be exact is in front of a choice, such as which experts run.

The last row has no match in speed: a millisecond counts the same wherever it is saved, but the same error can matter in one kernel and not in another. So a kernel's budget is its
floor, its error now, **and** how much error the model stands there. The activations are not measured yet; figures in `attempts/` that say "made-up activations" wait for that. Radiance's
`RADIANCE_DUMP_BUF` writes out named values, as each step leaves them.

### The accuracy model

Before spending accuracy on a model, find out which of these it follows. It decides what the budget means.

| Kind | Sign | What to do |
|---|---|---|
| **Adds up** | each part's effect grows with its error, and parts together as the root of the sum of squares | spend on the kernels with the most ms for each bit of error; the largest error rules |
| **Trigger** | any change moves the text by about the same amount, one kernel or all of them, until an error is large enough | find where the flat part ends for each kernel group; everything below it is free, and exactness there buys nothing |
| **Builds up** | the effect grows with context or reply length | judge it at the longest use; stored values first |
| **Leans** | the effect of a one-way error is larger than that of a random one of the same size | look for cut-offs, clamps and tie rules before size |

A model can follow more than one: here the Coder's kernels look like a trigger on short texts, its `i8` KV cache is above the flat part and doesn't build up to 28K
([figures](attempts/2026-12-24-kernel-experiment.md)). Nothing carries over: another model, or another pack of the same one, is measured again. About an hour of card time for a pack.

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
