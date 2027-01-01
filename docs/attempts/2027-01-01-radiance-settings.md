# 1 January 2027: which Radiance settings have we missed?

The maintainer's ask: go through Radiance's code for flags we haven't used. Read in the 2.14.0 source: all 227 names in `core/config.cpp` and the 227 environment variables that the engine, its tests and its tools read, against `serve/coder-default.yaml`, `coder-default.env`,
the Coder's own start-up log of 31 December and `tools/attempts.py`. No switch does something large and unused. Four settings and one default are worth a served test.

## Worth a test

Outcome: Three of the five are timed and none is worth serving; the two for reading prompts are further down

| Setting | Today | What it does | Output |
|---|---|---|---|
| **`draft-hybrid: off`** | **on, by Radiance's default, never chosen or tested** | a second copier beside `draft-suffix`: from 8 matching tokens it verifies a copied draft in place of the head's. While a match is long or about to be, the next step isn't prepared before the last one is read. In one minute of agent turns it took 106 proposals in 1,226 steps and held back 277 steps (23 %) | same law, other draws |
| `draft-depth: adaptive` with `draft-depth-load: on`, up to 3 drafts | one draft | Radiance picks each step's depth from how sure the head is, and fewer when two requests run: a way to keep the [deeper drafts' gain](2027-01-01-night-on-the-card.md#more-than-one-draft-from-the-draft-head) on agent turns without the loss on chats | rounds |
| `expert-profile` | off | the experts to keep on the card are ranked by counts from decoding instead of the pack's. It won 0.4-0.7 ms on 21 December and was within noise on 22; never decided, as its counts came from the text it was timed on | same |
| `prefix-resume: nearest` | exact | the next turn resumes at the deepest snapshot, not at the last whole chunk: up to 2,048 tokens fewer to read again | rounds |
| `prefill-span: 2`, `max-num-batched-tokens: 4096`, `prefill-span-min: 0` | 1, 2,048 | a prompt alone on the card is read two intervals a step, each expert's weight once for both. Named for Flash-Next in the help; our model plugin has the code. A plain chunk of 3,072 lost on 19 December, but it moved the snapshots too | rounds |

## Three settings timed: the hidden copier off, up to 3 drafts by Radiance's choice, `expert-profile`

Outcome: Lost: at two requests up to 3 drafts costs chats 9.4 %; the other two gain nothing at one request

The Coder as served against one change each, 56 prompts, three rotated rounds. Marks set beforehand: agent turns up by more than 1.0 % with the range above 0, and no kind of text down by more than 3 %. Up to 3 drafts has to pass at one request and at two.

**One request** (today 144.3, 142.5, 200.2 and 135.6 tok/s). Ranges resample prompts and rounds:

| | agent turns | edits | rewrites | chats |
|---|---|---|---|---|
| `draft-hybrid: off` | +0.6 % (-1.3 to +2.9) | -3.2 % (-10.7 to +2.4) | -0.8 % | -3.6 % (-9.2 to +2.6) |
| `expert-profile` | -0.0 % (-1.9 to +2.3) | +0.2 % (-2.0 to +2.7) | -0.3 % | -1.8 % (-6.7 to +6.3) |
| up to 3 drafts, `draft-depth: adaptive`, `draft-depth-load: on` | **+12.8 %** (+8.9 to +17.2) | +5.9 % (-1.2 to +12.8) | -0.7 % | +0.6 % (-5.2 to +7.2) |

**Two requests**, against the served settings' 9 to 10 starts of the night (172.5, 175.6, 234.7 and 167.0 tok/s):

| | agent turns | edits | rewrites | chats |
|---|---|---|---|---|
| `draft-hybrid: off` | +3.5 % | -3.0 % | -0.0 % | +4.8 % |
| `expert-profile` | +2.2 % | +0.9 % | +0.3 % | +5.2 % |
| up to 3 drafts | +5.4 % | +5.7 % | -0.7 % | **-9.4 %** (-13.9 to -5.8) |

- **`draft-depth-load` hardly cuts the drafts at two requests:** 4.46 a step, against 4.55 with a fixed 3.
- **`expert-profile` wrote the same text as today in all 56 prompts at one request,** so that is the cleanest comparison here: +2.4, -1.0 and -1.7 % on agent turns by round. Its gain at two requests is against starts from other runs, and starts of the same settings differ by up to 5 % on chats.
- **Two disturbed stretches, left out for every arm:** the first three prompt pairs of today's third start at two requests (just after 04:00) ran 1.4 to 2.6 times slower, and the first four prompts of `expert-profile`'s third start at one request (about 04:50) 1.15 to 1.5 times slower. Cause unknown: nothing in the guest's kernel log, clocks and temperatures as in other starts. The first also spoiled that run's own comparison, hence the night's other starts.

## Looked at and left

Outcome: Nothing here for the Coder

| Setting | Why |
|---|---|
| `RADIANCE_CPU_TAIL` (experts in RAM computed by the CPU) | no kernel for GGUF blocks, and four cores |
| `copyless-residents` | needs every expert in system RAM as well |
| `RADIANCE_REL_COMPACT_MIN=1` with `RADIANCE_REL_VARIANT=2` | 9-18 % on long verify steps by Radiance's own comment, on a gfx1201 card, but for `attn_rel`, which this model doesn't use. **Worth remembering for a model that does** |
| `RADIANCE_QWEN35_MOE_CHAIN`, `RADIANCE_HC_G`, `RADIANCE_GDN_ANCHOR`, `RADIANCE_DS41_*`, `RADIANCE_HY4_*` | other models, or a raw entry Radiance doesn't take |
| `RADIANCE_R4D_CHAIN_SKIP`, `RADIANCE_AQL_CHAIN*`, `RADIANCE_TUNE`, `RADIANCE_DEBUG_*`, `*_TRACE` | for finding faults: they take something away |
| `draft-verify: block` or `traversal` | tried with depth 2 on 17 December. At one draft there is nothing to decide; open again if a deeper draft is served |
| `draft-depth-load`, `draft-max-lanes` | from 5 requests up by default, or block drafters |
| `draft-window: adaptive` | **refused at start** beside `draft-suffix`, which is served and worth more (`engine_bringup.cpp:1893`) |
| `spec-ngram` | it replaces the draft head |
| `state-cache-dtype: f16` | `G4R_GDN_F16=1` is ours for the same; `checkpoint-dtype` saves RAM, not time |
| `prefill-staging: off` | the ring is what makes prompts fast here ([28 December](2026-12-28-prompts-and-copies.md)) |
| `busy-prefill-chunk`, `prefill-interleave`, `preempt-wait-ms` | tried in December; the defaults have since become those values |
| `weight-prefetch`, `p2p`, `shard-*`, `expert-split`, `tp-wire` | several cards |
| `pinned-numa-*`, `http-threads`, `queue-reserve` | one NUMA node; nothing waits there |

**A correction:** two records of 28 December call `expert-profile` "served". It isn't in the served config and never was.

## Reading prompts: `prefix-resume: nearest` and `prefill-span: 2`

Outcome: Won: `prefix-resume: nearest` alone cuts the wait for a next turn by 13 % at KL 0.005 and doesn't slow writing; **the default since v0.1.11**. With `prefill-span: 2` as well the wait falls 33 %, but rewrites are written 4 % and edits 5 % slower: lost

Three rotated rounds, one request at a time, three texts a size. "Next turn": the same text, the server's 200-token reply and 300 new tokens. Seconds to the first token, mean of nine:

| | today (`exact`) | `nearest` | `prefill-span: 2` with 4,096 |
|---|---|---|---|
| Next turn after 8,000 tokens | 0.86 | **0.37** | 1.43 |
| tokens found in the cache | 6,144 | 8,000 | 4,096 |
| Next turn after 32,000 tokens | 0.68 | 0.62 (0.45 to 0.84) | 1.21 |
| tokens found in the cache | 30,720 | 32,000 | 28,672 |

- **These two lengths flatter `nearest`:** they leave 1,856 and 1,280 tokens after the last whole chunk, against 1,024 for an average prompt.
- **What it gives up:** with `exact` a resumed prompt answers bit for bit as a cold one. With `nearest` the chunks fall elsewhere, so the last bits differ. All 18 next turns began with the same token.
- **It isn't new here:** the maintainer's 27B and NemoChonk configs serve `nearest` already. The Coder's never set it.
- **`prefill-span: 2`** reads new text about 4-5 % faster in the rounds where neither arm went first, but its snapshots lie 4,096 apart, so with `exact` every next turn reads 2,048 tokens more. It is tried again together with `nearest`.
- **A fault of the method:** the first arm of a round read each round's texts first, and with them the n-gram table's pages from the drive: 4.3 s in place of 2.4 at 8,000 tokens. So the reading speeds here can't be compared over all nine. The next run reads every text once beforehand.

**The fairer test.** Six agent-like conversations opening at 7,000 to 100,000 tokens, then eight turns each: a 100-token reply and 150 to 2,000 new tokens. Same texts in every arm, three rotated rounds, one request at a time. Marks set beforehand: the next turn's wait down by 10 % or more with its range below 0, first prompts no more than 3 % slower, KL no more than about 0.01.

| | today (`exact`) | `nearest` | `nearest`, `prefill-span: 2`, 4,096 |
|---|---|---|---|
| Next turn (144), mean wait | 0.939 s | 0.814 s, **-13.3 %** (-0.150 to -0.101 s) | 0.630 s, **-32.9 %** (-0.365 to -0.263 s) |
| tokens read again or new | 2,148 | 1,428 | 1,352 |
| First prompt (18), mean wait | 13.14 s | 13.13 s, -0.1 % | 12.27 s, **-6.6 %** (-1.28 to -0.50 s) |
| KL of 5,400 forced reply tokens from today's | 0 | 0.0054 (0.0034 to 0.0075) | 0.0065 (0.0043 to 0.0093) |
| loss on the text's own next token | 0 | +0.0012 (-0.0017 to +0.0041) | +0.0009 (-0.0026 to +0.0047) |

- **Both pass the marks,** in every round and at every length: next turns 6 to 23 % sooner with `nearest`, 26 to 42 % with both.
- **The accuracy cost:** today a resumed prompt gives a cold run's scores exactly (KL 0 in all rounds). The other two don't, but the loss on the real next token doesn't move.
- **What the pair takes:** the wider step leaves 17.90 GiB of experts on the card at the start in place of 18.64, so more are read from RAM and writing could slow down.

**What the pair costs.** Four rotated rounds, 28 prompts, `nearest` with `prefill-span: 2` and 4,096 against today. Marks set beforehand: no kind of text more than 3 % slower with its range below 0, agent turns no more than 1 % slower, a running reply's pause and a second prompt's wait no more than 25 % longer.

| Writing speed | agent turns | edits | rewrites | chats |
|---|---|---|---|---|
| one request | -1.9 % (-4.9 to +1.1) | **-4.9 %** (-11.6 to -0.7) | **-4.1 %** (-6.6 to -1.2), same text 8 of 8 | +0.3 % (-6.6 to +7.6) |
| two requests | +1.3 % (-3.0 to +5.3) | -2.5 % (-18.5 to +15.9) | -0.8 % (-1.8 to +0.1) | +2.5 % (-3.7 to +8.6) |

- **It fails on edits and rewrites with one request,** and on agent turns by its middle value.
- **A second prompt while a reply runs** (20 a side): it waits 6.99 s in place of 6.22 (+12 %), and the reply's longest pause is 0.74 s in place of 0.66 (+13 %). Both within the mark.
- **`nearest` alone keeps today's memory layout.** In the conversations above its forced replies were written at 128.6 tok/s against 125.4 (+2.5 %, 2.1 to 2.9 by round), the pair's at 124.6. Its sampled writing and two requests weren't timed.
- **Left out:** the first three prompts of today's fourth start, 1.5 to 2.2 times slower than the other arm: a third disturbed stretch, about 06:24.
- **Who goes first matters:** chats swung +7.6, -6.2, +7.2, -6.8 % by round, each time against the arm that went first, though all 16 texts were the same. A likely cause, not checked: the first arm fetches the new text's n-gram rows from the drive and the second finds them in RAM. So use an even number of rounds with two arms.

## Two drafts and `prefix-resume: nearest` on the full Flash-Next

Outcome: Won on IQ2_XS: agent turns 30 % faster, chats 8 %, next turns 7 % sooner; **the default of all five Flash-Next packs since v0.1.11**

The maintainer asked for both settings in every Flash-Next release config. IQ2_XS is the one full pack still on the box. Its release config as it was against the new one, one request, two rounds in swapped order, 28 prompts:

| | agent turns | edits | rewrites | chats |
|---|---|---|---|---|
| one draft | 114.9 tok/s | 118.7 | 139.5 | 121.3 |
| two drafts | 149.5, **+30.1 %** (28.8, 31.3) | 149.6, +26.0 % (30.3, 22.8) | 169.6, +21.6 % (23.4, 19.7) | 130.5, +7.5 % (5.0, 9.9) |
| ms a step | 16.7 to 18.6 | 16.2 to 18.4 | 14.3 to 17.4 | 15.0 to 18.5 |

- **More than on the Coder,** whose copied drafts already take part of this gain; these configs have no `draft-suffix`. Of two drafts 1.75 are accepted on agent turns. The worry that a second draft would fetch too many experts from RAM didn't hold: a step is 1.9 to 3.5 ms longer.
- **Next turns** (three conversations, 36 turns): 1.64 to 1.52 s, -7.3 % (-0.200 to -0.044 s), 3,238 to 1,276 tokens read; the middle turn is level (1.45 and 1.49 s). First prompts level. KL 0.0034 from the exact resume.
- **Two requests at once,** on the maintainer's live set-up (Radiance 2.13.0, plugins v0.1.6, 2 x 256K; 14 prompts, old, new, new, old): agent turns 153.9 to 167.9 tok/s (+12.3, +6.1 %), the two chats 141.7 to 144.3 (+1.4, +2.3 %), the two rewrites 197.0 to 191.4 (-3.3, -2.4 %). With one request there: agent turns +35.6 %, rewrites +21.4 %, chats +10.1 %. Served there since.
- **When `nearest` does nothing:** Radiance takes the later snapshot only if it lies at least a quarter of `checkpoint-interval` past the chunk boundary (read in the 2.9.0 scheduler, seen on 2.13.0): 1,024 tokens on IQ2_XS, 512 on the Coder. A four-turn chat of 5,000 tokens resumed at 4,096 every time.
- **Not measured:** the KL of two drafts on this pack (0.010 on the Coder), and the other three packs.
