# 1 January 2027: a night of card tests on the Coder

The maintainer's ask: 3 or 7 copied drafts with and without `G4R_WM_SMALLM`, then the draft head's depth, then the ideas in the development list, then a look for Radiance settings we had missed. Build `87bcb87`, Radiance 2.14.0, pack v0.1.8, 0 mV, 300 W.
Run on a development build: `G4R_WM_SMALLM`, `G4R_GV_EARLY` and the bench scripts named here are not in any release.
Sampled replies to the 56 prompts of 28 December (36 agent turns, 8 edits, 4 rewrites, 8 chats), up to 512 tokens with their natural end. Settings only: no default changed.

**How far two servers with the same settings differ.** With one request and 3 copied drafts `G4R_WM_SMALLM` has nothing to act on (4 token rows at most, it starts at 8), and all 224 pairs of replies were the same text. The two still differed by 0.9 % on agent turns and 5 % on chats over
four rounds, outside the 95 % range drawn from the prompts. The first server of a round also runs 4-5 % slow. So a gain of about 1 % on agent turns is nothing, whatever its range says.

## Up to 7 copied drafts, and `G4R_WM_SMALLM`

Outcome: Nothing changes: 7 copied drafts gain 8 % on rewrites alone and lose 9 % on agent turns and 37 % on rewrites with two requests; `G4R_WM_SMALLM` doesn't repair it

Against today's 3 copied drafts without the switch (tokens a second; both requests together where there are two). One request: the two arms with 3 drafts pooled, as they are the same thing there.

| | today, tok/s | 7 drafts | 7 with SMALLM | 3 with SMALLM |
|---|---|---|---|---|
| One request: agent turns | 143.8 | -0.3 % (-1.2 to +0.5) | +0.3 % (-0.3 to +1.0) | the same |
| edits | 142.3 | +1.2 % (-2.7 to +5.5) | -0.7 % (-3.5 to +1.0) | the same |
| rewrites | 200.0 | **+8.1 %** (+7.0 to +9.2) | +6.8 % (+5.3 to +8.2) | the same |
| chats | 131.9 | -1.9 % (-4.4 to +0.9) | -0.3 % (-1.5 to +1.5) | the same |
| Two requests: agent turns | 172.9 | **-9.4 %** (-12.8 to -7.2) | **-8.0 %** (-12.2 to -5.4) | +1.2 % (+0.4 to +2.0) |
| edits | 176.3 | -8.1 % (-8.8 to -7.0) | -4.4 % (-7.8 to -2.5) | +2.1 % (+0.5 to +3.1) |
| rewrites | 234.4 | **-36.7 %** (-37.8 to -35.6) | **-36.2 %** (-37.4 to -35.0) | -0.6 % (-0.9 to -0.4) |
| chats | 173.2 | -2.0 % (-3.3 to -0.9) | -1.1 % (-3.0 to +1.1) | +1.5 % (-1.5 to +4.0) |

- **Why 7 loses with two requests:** a rewrite's step grows from 28.8 to 69.8 ms while its drafts accepted go from 4.8 to 8.5.
- **`G4R_WM_SMALLM` at 7 drafts** is 1.5 % faster on agent turns with two requests and 1.2 % slower on rewrites with one: near the noise either way. It stays off.
- **No KL run:** no arm won. The mark set beforehand (agent turns' range above 0, rewrites and chats not below) would pass both arms with the switch at one request, but one of them can't differ there and the other gains no more than that; with two requests none passes.
- A limit by the number of requests would keep the 8 % on rewrites. Stock can't do it (reading of 31 December): an upstream request.
- One boot of the one-request run (7 with SMALLM, round 2) ran beside a download. Its figures lie within the other rounds'.

## A launch against a barrier

Outcome: A barrier over the whole grid costs 7.3 us at 64 blocks and 53 at 192, a new launch 2.8 to 3.0: persistent layers don't pay

`tests/launch_barrier.sh` with 8 and 32 blocks added, three runs alike within 0.1 us. The table is in the development branch's plan. It is the simplest barrier, one counter that every block polls; a tree of counters wasn't tried.

## Does every chained launch write the cache back?

Outcome: No. Read in Radiance 2.14.0, nothing to gain

`core/device/aql.cpp`: a launch releases at agent scope, and a chained one behind another takes no acquire at all. System scope comes only where something off the card reads next (a copy to or from the host, a launch that releases an expert copy) and once every half turn of the queue.

## More than one draft from the draft head

Outcome: 2 or 3 drafts gain 10-13 % on agent turns with one request and 3-6 % with two, at no measurable KL, but lose 5-14 % on chats with two; [Radiance's own chooser up to 3](2027-01-01-radiance-settings.md#three-settings-timed-the-hidden-copier-off-up-to-3-drafts-by-radiances-choice-expert-profile) loses 9 % there too. **Two, since v0.1.11** on the maintainer's word

`num-speculative-tokens` 1 (served), 2, 2 adaptive (`draft-depth: adaptive`, `draft-depth-stop: 0.7`) and 3, copied drafts as served. Four rotated rounds with one request, three with two. Change from 1 draft, 95 % range over the prompts:

| | 1 draft, tok/s | 2 | 2 adaptive | 3 |
|---|---|---|---|---|
| One request: agent turns | 142.7 | +9.5 % (+8.2 to +10.6) | +10.3 % (+8.4 to +11.9) | **+13.0 %** (+10.3 to +15.3) |
| edits | 142.0 | +2.2 % (-1.2 to +6.6) | +5.2 % (+3.3 to +7.0) | +4.6 % (+2.2 to +6.7) |
| rewrites | 199.5 | -0.1 % | +0.2 % | -0.3 % |
| chats | 130.6 | +3.4 % (+0.8 to +6.1) | +5.1 % (+2.7 to +7.2) | +4.3 % (+0.8 to +8.6) |
| Two requests: agent turns | 171.1 | not run | +3.2 % (+0.1 to +5.7) | **+6.5 %** (+2.2 to +11.1) |
| edits | 173.1 | | +2.1 % (-5.9 to +8.3) | +1.6 % (-5.7 to +10.5) |
| rewrites | 234.0 | | -1.3 % (-2.0 to -0.7) | -3.1 % (-4.9 to -1.2) |
| chats | 166.7 | | **-4.6 %** (-9.0 to -0.2) | **-13.6 %** (-18.2 to -10.0) |

- **The first two-request boot of 1 draft ran slow** (165.7 against 175.0 and 172.9 on agent turns). Without each arm's first boot 3 drafts gain 4.8 % (-0.0 to +9.3) on agent turns with two requests, 2 adaptive 2.2 % (-1.0 to +5.0).
- **Each further draft costs about 3.5 ms** with one request, check and draft pass together. On agent turns the second and third are right 0.89 and 0.88 of the time they are reached, on chats 0.75. The estimate of 18 December had 0.61.
  The places include drafts copied by `draft-hybrid`, taken for the head's here, so the head alone may be lower.
- **KL** (forced WikiText-2, 32,000 steps, two requests at once): from exact 0.01012 with 1 draft, 0.00991 with 2 adaptive, 0.01003 with 3; differences -0.0002 (-0.0006 to +0.0001) and -0.0001 (-0.0004 to +0.0002). A harmless change gives 0.0070.
- **Marks, set beforehand:** with one request, agent turns up and no kind down: all three pass. With two, no kind may lose more than 3 %: both fail on chats, 3 drafts on rewrites as well.

- **Capped at 2, the adaptive chooser never chose:** Radiance's own count is 2.000 drafts a row in every run, at one request and at two, so "2 adaptive" above is a fixed 2. Capped at 3 it made 3 in 81 % of steps with one request and 96-98 % with two, and never 1.
- **Served since 1 January** on the maintainer's word, with `prefix-resume: nearest`. Tried first on the live server's Radiance 2.13.0 and plugins v0.1.6, 14 prompts, two starts with the new settings and one with the old: agent turns 141 to 166 tok/s and chats 129 to 136-144 with one request; 200 to 202-204 and 178 to 160-168 with two.

## Experts far apart

Outcome: Real, and not ours to place: with experts spread over 20 GiB a down launch takes 16 % longer and a gate and up launch 3 %, about 0.3 ms a step

`tests/vram_span.sh`: 1 MiB pieces at random over 0.25 GiB read at 597 GB/s, over 1 to 24 GiB at 579-582: 3 % less, and flat from 1 GiB. `moe_bench` with `EXPERT_SPREAD_GIB=20`, two token rows, 10 experts each, two runs of each alike within 0.3 us, same checksums:

| | experts together | 80 MiB apart |
|---|---|---|
| iq2_s 1280 x 2560 (gate and up) | 43.7, 43.6 us | 45.2, 44.9 us |
| iq4_nl 2560 x 640 (down) | 31.7, 31.7 us | 36.7, 36.8 us |

Over 48 layers that is 0.3 ms of a 14.9 ms step, if the served pool behaves as the bench's one buffer does. The mark to stop was both within 2 %, so this stays open. Where the experts lie is Radiance's choice.
**An idea, not built:** gate and up run before down with the same experts, so that launch could touch one word of each down matrix and have its address looked up by the time it is read. At most 0.24 ms.

## How many experts two rows share

Outcome: 16.5 of 20 are different, so the experts' floor is 2.64 ms of the 3.74 measured; what is left is mostly explained, at most 0.2-0.3 ms isn't

The route log, one request, 12 prompts (8 agent turns, 2 edits, 2 chats), steps of the draft head alone: 34,752 layer steps of two token rows. A layer reads 16.53 different experts where two rows ask for 20 (1.65 times one row's, 35 % shared), 15.6 to 18.8 by layer; layer 0 shares least.
With the copiers on, as served: 16.47 at two rows, 21.3 of 30 at three, 28.6 of 40 at four. Rows of two different requests weren't counted and should share less.

| The experts' 3.74 ms a step at two rows (trace of 30 December) | ms |
|---|---|
| reading 1.65 times one row's experts at memory speed (1.6 ms a row) | 2.64 |
| 96 routed launches at 4-5 us | 0.4-0.5 |
| experts lying far apart (above) | 0.3 |
| waiting for copies | 0.11 |
| not explained | 0.2-0.3 |

So there is no large hidden loss in the expert kernels. The parts that could still go are the launches and the far addresses, about 0.7 ms of a 14.9 ms step together, and no way to remove either is proven.

## Weight loads before the int8 staging (`G4R_GV_EARLY`)

Outcome: Lost: one row is up to 29 % slower, same bits

Median us a launch, off and on, repeats within 0.9 %:

| | 6144 x 2560: 1 row | 2 | 4 | 12288 x 2560: 1 row | 2 | 4 |
|---|---|---|---|---|---|---|
| q4_K | 19.0, 24.5 | 22.2, 22.8 | 31.0, 31.9 | 33.0, 40.5 | 39.7, 40.2 | 55.5, 56.0 |
| q5_K | 22.2, 27.9 | 23.2, 24.9 | 31.9, 32.9 | 39.2, 46.5 | 42.2, 43.1 | 56.9, 57.9 |
| q6_K | 25.1, 25.4 | 25.7, 27.3 | 33.3, 33.0 | 45.4, 45.4 | 46.4, 47.5 | 59.8, 57.6 |

One of 18 gains 3 % or more (q6_K, 4 rows, 3.7 %), which by the letter of the mark would earn a served run. It gets none: the switch acts on every row, and the served steps have mostly one to three.

## The weird list

Outcome: Nothing to build: no slow compute unit, no better way to wait, no write-back to save

- **How the host waits** (`tests/host_wait.sh`): a launch and a sync take 23.2-23.9 us, 20-21 of them the host's side, whether the runtime spins, blocks, yields or polls (`HSA_ENABLE_INTERRUPT=0`). There is no interrupt path to win back here.
- **Slow compute units** (`tests/cu_speed.sh`, twice): all 32 WGPs within 0.3 % on arithmetic and 0.1 % on memory reads. No work to share out differently.
- **Wave priority** (`tests/wave_prio.sh`, six runs): nothing on memory reads (0.762 ms either way), 9 % sooner on arithmetic (0.718 to 0.655 ms). Five more runs agree: 0.760-0.762 ms on memory with or without, 5-9 % sooner on arithmetic. Our overlapping launches wait on memory.
- **The guest** (`/proc`, a minute of one-request decoding): 83 `amdgpu` interrupts a second, about 4 a decode step; 0.7 % steal; the vCPUs 90 % idle. AVX2, FMA and F16C are there. The slot's own link and ASPM can't be read from inside the VM.
