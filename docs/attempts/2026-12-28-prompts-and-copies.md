# 28 December 2026: prompts, copied drafts and the linear-attention state

Radiance 2.13.0, the v0.1.6 build (86a07b0) unless a section says otherwise, the five exact dense steps on. Ranges are 95 %. *Warm* means the text's n-gram rows are already in RAM.

## Drafts copied from earlier text, on real agent turns

Outcome: Up to 7 copied drafts gain 6.5 % on ordinary agent turns, half as much again on whole-file rewrites and nothing on chats. Settings only. Not on yet: two requests at once are untested

Radiance's `draft-suffix`: when the last 12 tokens have occurred before, the tokens that followed them are the draft (`draft-suffix-min-match: 12`, `-min-score: 0.8`, `-max: 3` or `7`); everywhere else the draft head's one draft, as today.
56 prompts, sampled, replies up to 512 tokens that end where the model ends them, one request, two boots an arm: 36 agent turns drawn at random from nine recorded sessions, the 8 edits with the most to copy, 4 whole-file rewrites, 8 chats.

| Tokens a second, gain over the draft head alone | Up to 3 | Up to 7 | Copied drafts right, 3 and 7 |
|---|---|---|---|
| agent turns (random) | +4.4 % (3.0 to 6.1) | +6.5 % (4.8 to 8.1) | 87 and 76 % |
| edits (**picked for their copying**, so a best case) | +6.9 % (2.0 to 12.7) | +12.4 % (9.1 to 15.9) | 89 and 83 % |
| whole-file rewrites | +36.8 % (33.6 to 40.1) | +49.6 % (46.1 to 53.2) | 98 and 97 % |
| chats | 0.0 % (-2.0 to 2.1) | +0.8 % (-1.6 to 3.6) | 73 and 50 %, on about 1 % of steps |

- **The first boot of a round is 5-6 % slow** on agent turns and chats: it reads the n-gram rows from the drive. The head alone had that place once, 7 once, 3 never, so the plain averages flatter 3 (+6.8 % on agent turns). The table has the effect fitted out
  (log time a token = round + arm + first in the round). It is a correction made after seeing the data; 7 against the head is balanced without it (+6.3 %).
- **Each further draft costs 3.4 ms,** the same as in earlier rounds. A copied step's fixed part is about 1.7 ms *less* than a plain step's, where a late start had been expected to add up to 2. Probably it skips the draft head's pass; not checked in a trace.
- That is why the gain is above the 2-3 % worked out beforehand from the same sessions.
- History lookup lost on 14 December with Radiance's own rule (match 6, score 0.3) on prompts that repeat little. On the recorded sessions that rule is right 44-56 % of the time, about break-even; the strict rule 67-80 %.
- The text differs between arms in about 4 replies of 10. Other row counts run other kernels, and coupled drafts don't keep a seed's text; no KL was taken.
- **Open:** two requests at once (7 copied drafts each make 16 token rows, where the decode kernels end), and a round with every arm warm.

## Prompts read 3,072 tokens at a time on the packs larger than the card

Outcome: 31 % faster prompts on IQ3_S and IQ3_XXS, writing no slower, for 0.5 GB of expert space. Settings only. Not on yet: the text can change, so its KL comes first, and 4,096 may be better still

`max-num-batched-tokens` and `checkpoint-interval` at 3,072 against 2,048. One text of 34,234 tokens, warm, three reads a boot, two boots an arm.

| Pack | 2,048 | 3,072 | Writing, ms a step (two boots) |
|---|---|---|---|
| IQ3_S | 39.7 s, 861 tok/s | 30.4 s, 1,126 tok/s | 33.4, 33.2 against 31.5, 30.3 |
| IQ3_XXS | 28.3 s, 1,208 tok/s | 21.6 s, 1,587 tok/s | 24.5, 25.1 against 24.8, 24.2 |

- **A chunk copies nearly every expert that isn't on the card, whatever its size,** so fewer chunks mean fewer copies. From the two sizes: a chunk costs about 1.9 s fixed on IQ3_S and 1.3 s on IQ3_XXS; everything else in the prompt takes 8.1 and 5.5 s.
- By that sum 4,096 would read at about 1,380 and 1,950 tok/s. Calculated, not run.
- The working memory grows from 1.17 to 1.64 GiB, but Radiance lends it to the experts while steps are small, so writing keeps its speed.
- The Coder has few experts to copy and was slower at 3,072 (19 December). It stays at 2,048.

## A prompt's attention in one launch instead of eight

Outcome: 1.4 % faster prompts, the KL unchanged, no extra memory. Kept, off by default (`G4R_ATTN_WIDE`, branch `attn-one-launch-20261227`), to go in with the folded prompt kernels

Stock has no `i8` attention kernel for 24 query heads over 2 KV heads at more than 256 rows, so a 2,048-token chunk is sent as eight launches, one after another. Our model plugin can send the same work as one.

| 34,234 tokens, warm, six reads a boot, two boots an arm | Eight | One |
|---|---|---|
| Prompt | 10.21 s | 10.07 s, -0.14 s (-0.19 to -0.12) |
| Writing afterwards, ms a step | 13.57 | 13.56, the same text |

- Scaled to 135,000 tokens that is about 0.55 s of 42. The mark set beforehand was 0.5 s, so it passes narrowly.
- 594 of 124,599 scored positions differ, all in the leftover end of 6 texts of 30; mean KL 0.016500 against 0.016502.
- **Two tests before this one showed nothing.** In the first the engine had lost its memory loan (a sizing run was refused); in the second some 36 s of drive reads hid the gain. A prompt test needs its n-gram rows in RAM.

## How much error the linear-attention state can stand

Outcome: About seven times less than theory said, but the f16 state's own rounding is far below what shows. The f16 state stays; nothing coarser than 16 bits belongs there

A known random error on the state the linear attention keeps from token to token, at each of its eight places a step, against exact kernels: 32,000 forced steps of WikiText-2.

| Error, % of each value | 0.4 | 0.8 | 1.6 | 3.2 | f16, emulated (0.021) | f16, the served form |
|---|---|---|---|---|---|---|
| KL beyond a harmless change | 0.0068 | 0.0244 | 0.0793 | 0.363 | -0.0006 | -0.0004 |
| r, the excess of a typical step | 1.06 | 3.64 | 12.5 | 64 | -0.13 +- 0.11 | -0.11 +- 0.11 |

- **r = 5.69 x error^1.98** (+- 0.14 on the power); theory had 0.8 x error^1.8. Corrected in `tools/inject/model.toml`.
- Read back from that line, f16 rounding costs a KL of about 0.00002. The run can't tell it from a harmless change (smallest r it could see: 0.16).
- In long sessions a kept error has longer to build up. The f16 state's part there was 0.0008 (five exact steps with it 0.0100, without it 0.0092), not told apart.
- The bench read its made-up errors back at their size, a run with the error at zero kept every bit, and the 3.2 % version was caught.
- **Three starts were needed.** Two scripts both used a variable `STEP`, and the reference took on newly served switches from the environment. `plan.py` now builds its reference from a clean list and stops at a switch nobody has classed.
