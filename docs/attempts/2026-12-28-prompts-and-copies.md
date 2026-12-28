# 28 December 2026: prompts, copied drafts and the linear-attention state

Radiance 2.13.0, the v0.1.6 build (86a07b0) unless a section says otherwise, the five exact dense steps on. Ranges are 95 %. *Warm* means the text's n-gram rows are already in RAM.

## Drafts copied from earlier text, on real agent turns

Outcome: On with up to 3 copied drafts: agent turns gain 4 % with one request and with two, whole-file rewrites 37 and 12 %, chats nothing. Up to 7 is better with one request but loses 4 and 29 % with two. Settings only; goes into v0.1.6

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

**Two requests at once,** the same prompts in 28 pairs, three boots an arm, each arm first in a round once. Tokens a second of both together:

| | Head alone | Up to 3 | Up to 7 |
|---|---|---|---|
| agent turns, 18 pairs | 167.5 | 174.3, +4.0 % (2.1 to 6.1) | 160.3, -4.3 % (-8.0 to -1.2) |
| edits, 4 pairs (best case) | 166.6 | 185.5, +11.3 % (7.0 to 19.2) | 168.7, +1.2 % (-4.5 to 4.7) |
| whole-file rewrites, 2 pairs | 214.9 | 240.8, +12.1 % (11.6 to 12.6) | 151.8, -29.4 % (-30.1 to -28.7) |
| chats, 4 pairs | 178.2 | 178.3, 0.0 % (-3.4 to 3.5) | 176.1, -1.1 % (-4.4 to 2.0) |

- The marks were set before the run: on if agent turns lose nothing and rewrites gain, 7 unless 3 is more than 2 % better on agent turns. So 3. All three rounds agree on the agent turns.
- A rewrite step takes 67 ms with up to 7 and 28 with up to 3. Two requests of 1 + 7 rows are 16 token rows, past the decode kernels; that this is the whole reason is likely, not traced.
- Radiance has one limit for every step, so the better 7 for a lone request can't be had without the loss with two.

## Prompts read 3,072 or 4,096 tokens at a time on the packs larger than the card

Outcome: Both go into v0.1.6: IQ3_XXS takes 4,096 (prompts 73 % faster than at 2,048), IQ3_S 3,072 (31 % faster). Writing is no slower and no KL is seen

`max-num-batched-tokens` and `checkpoint-interval`, 2,048 as shipped. One text of 34,234 tokens, warm, three reads a boot, two boots a size (one for IQ3_S at 4,096 and IQ3_XXS at 6,144).

| Pack | 2,048 | 3,072 | 4,096 | 6,144 |
|---|---|---|---|---|
| IQ3_S, prompt | 39.7 s, 861 tok/s | 30.4 s, 1,126 tok/s | 74.7 s: no staging | doesn't start |
| writing, ms a step | 33.2, 33.4 | 30.3, 31.5 | 33.3 | |
| IQ3_XXS, prompt | 28.3 s, 1,208 tok/s | 21.6 s, 1,587 tok/s | **16.4 s, 2,090 tok/s** | 56.1 s: no staging; 1 start of 2 |
| writing, ms a step | 24.5, 25.1 | 24.2, 24.8 | 24.8, 25.4 | 26.2 |

- **A chunk copies nearly every expert that isn't on the card, whatever its size,** so fewer chunks mean fewer copies. From the two sizes: a chunk costs about 1.9 s fixed on IQ3_S and 1.3 s on IQ3_XXS; everything else in the prompt takes 8.1 and 5.5 s.
- **Past a size, prompts get two to three times slower, without a warning.** The engine copies off-card experts in bulk through a ring of two layers' worth ("prefill staging", 1.1-1.4 GiB). It makes the ring only if the experts it pushes off the card fit in
  `host-pool-mib` (`core/mem/vram_budget.cpp`). A bigger chunk needs more working memory, so the experts have less of the card, and past a point there is no ring: the card reads them over the link one by one. The sign is a start-up table with no `prefill staging` line.
  IQ3_XXS at 4,096 has the ring with at most 1 GiB to spare: a smaller host pool can lose it. IQ3_S at 4,096 would need up to half a GiB more RAM, on a pack already at the machine's limit.
- **The servers that didn't start** died with `double free` or `unaligned tcache chunk`: a bug of ours, a list shared by start-up threads (fixed; `tests/float_types_check.sh`). At 6,144 the old plugin died in 2 starts of 10, the fixed one in none of 30. It is in v0.1.5 too; no other stored server log shows it.
- The working memory grows from 1.17 to 1.64 GiB, but Radiance lends it to the experts while steps are small, so writing keeps its speed.
- The Coder has few experts to copy and was slower at 3,072 (19 December). It stays at 2,048.

**What the bigger chunk costs in accuracy.** Agent texts, 9,000 tokens read and 400 forced, one request, no drafts, against the exact kernels at 2,048. First 12 texts; IQ3_S missed the mark there on its range, not its middle, so 24 more were scored, none shared with the first 12:

| Bigger less 2,048, mean KL | 12 texts | 24 more | All 36 |
|---|---|---|---|
| IQ3_XXS, 4,096 | -0.0021 (-0.0144 to 0.0095): kept | | |
| IQ3_S, 3,072 | +0.0023 (-0.0076 to 0.0128): over the mark | -0.0021 (-0.0121 to 0.0073) | **-0.0007 (-0.0079 to 0.0065): kept** |

- The mark, set beforehand: under 0.003 more, with the range's upper end under 0.01; for IQ3_S on all 36 texts, and no more after that.

**What the settings we serve cost on these two packs,** on the 24 texts. The harmless change here reaches the prompt as well as the reply: another order of sums in the hyper-connections and in the prompt matrices of three types (`G4R_HC=2`, `G4R_NO_WMMA=iq2_s,q4_K,iq4_nl`).

| Mean KL from the exact kernels | A harmless change | v0.1.6's settings | Beyond the harmless change |
|---|---|---|---|
| IQ3_S, chunks of 2,048 | 0.0727 | 0.0847 | +0.0121 (0.0001 to 0.0232) |
| IQ3_S, chunks of 3,072 | 0.0727 | 0.0826 | +0.0099 (0.0016 to 0.0182) |
| IQ3_XXS, chunks of 4,096 | 0.0693 | 0.0766 | +0.0073 (-0.0006 to 0.0155) |

- So about 0.007 to 0.012, inside the 0.02 taken as guidance, as on the Coder. The first reading, 0.027 and 0.033, was against a harmless change that left the prompt's bits alone (`G4R_HC=2` only), while ours change them.
- **A reply after a prompt is a rougher measure than one long forced text:** a harmless change alone moves these by 0.07, against about 0.003 on the Coder's short texts.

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
