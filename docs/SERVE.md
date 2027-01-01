# Serving

```
tools/serve_default.sh            # foreground; Ctrl-C or `podman stop g4r-serve` stops it
tools/serve_default.sh --bg       # background; returns once /health answers, log in build/serve-default.log
tools/serve_default.sh --check    # the engine checks the config and the pack, then exits
```

`tools/serve_default.sh flash-next` serves Flash-Next IQ3_S instead of Flash-Next Coder, with the same options; its config is
`serve/flash-next-iq3s.yaml`. `flash-next-q2_0`, `flash-next-iq2_xs` and `flash-next-iq3_xxs`
serve the other builds, each with its config in `serve/`. `hy41-flash` (IQ2_XXS), `hy41-flash-iq2_s`, `hy41-flash-q2_k_xl` and `hy41-flash-q3_k_s` serve [Hy4.1-flash](#hy41-flash).

The server listens on `127.0.0.1:5810` only and serves the model as `qwen3.8-flash-next-coder` (or `qwen3.8-flash-next`, for every Flash-Next build, and `hy4.1-flash`)
through Radiance's OpenAI-compatible API. Nothing else may use the card while it runs.

`MODEL=PATH` serves another pack, `G4R_IOURING=1` lets the container read a lookup table in parallel (Hy4.1-flash: more than twice as fast on new text), `G4R_HOME=DIR` another plugin build (`tools/build.sh` makes
`build/release/radiance_home`). `G4R_ENV` adds `podman` flags.

## Smoke test

```
curl -s http://127.0.0.1:5810/health
curl -s http://127.0.0.1:5810/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next-coder","messages":[{"role":"user","content":"Say hello."}],"max_tokens":40}'
```

For another model put its name from above in place of `qwen3.8-flash-next-coder`; `curl -s http://127.0.0.1:5810/v1/models` shows the one being served. A model that thinks first may use up 40 tokens before it answers.

## The default config

Two files. `serve/coder-default.yaml` is the engine's config; `serve/coder-default.env` holds the switches,
passed to the container with `podman --env-file`.

The switches are named `G4R_*`. Before the rename to g4r they were `Q4G_*`, and the old names still work wherever a new one isn't set.
Setting both names to different values stops the engine (or the script) with both named, and so does a row cap such as
`G4R_I8_ROWS` set past what the build holds, or `G4R_DRAFT_RERANK=1` over a head the rerank rows don't read: nothing is
picked, lowered or switched off quietly.

| setting | key | value |
|---|---|---|
| two requests at once | `max-num-seqs` | 2 |
| KV pool, elastic, shared by both | `flex: kv: min-tokens, max-tokens` | 131072, 524288 |
| context of each request | `max-model-len` | 262144 |
| MTP depth | `num-speculative-tokens`, `draft-depth`, `-max`, `-stop` | 2, `adaptive`, 2, 0.7: two drafts a step from the draft head. Capped at 2, Radiance's chooser has always taken 2. Against one draft on the Coder: agent turns 10 % faster with one request and 3 % with two, chats 5 % faster with one and **5 % slower with two**. Two chats at once are better off with `num-speculative-tokens: 1` and no `draft-depth` lines |
| draft coupling | `draft-coupling` | `on`: on sampled requests the draft is coupled to the request's own sample, so more drafts are accepted and the output keeps the same distribution; greedy requests are unaffected. Needs `G4R_DRAFT_RERANK=1`: without it the plugin declares no coupled draft and the server stops at startup (`the architecture declared no coupled MTP planes`) |
| drafts copied from earlier text | `draft-suffix`, `-min-match`, `-min-score`, `-max` | `on`, 12, 0.8, 3: where the last 12 tokens have occurred before, the tokens that followed them are the draft; elsewhere the draft head's. Agent turns about 4 % faster with one request or two, whole-file rewrites 37 and 12 %, chats no different. A maximum of 7 gains more with one request and loses 4 to 29 % with two |
| vision tower placement | `vision-tower-placement` | `ram` |
| KV cache | `kv-cache-dtype` | `i8` |
| weight placement | `placement` | `expert_tiered`: experts that don't fit in VRAM live in the host pool |
| host pool | `host-pool-mib` | 8192 |
| n-gram table | `ngram-placement` | `disk`: read through the page cache |
| prefix cache in host RAM | `prefix-cache-mib`, `prefix-cache-ttl` | 7168, 0: a finished conversation's KV moves to pinned host memory (527,524 tokens, two full sessions) and is kept until the memory is wanted |
| where a next turn resumes | `prefix-resume` | `nearest`: at the deepest snapshot instead of the last whole prompt chunk. The Coder's next replies start about 13 % sooner. The last bits differ from a cold run (KL 0.003 to 0.005); `exact` gives a cold run's answer bit for bit |
| linear-state snapshots | `checkpoint-slots` | 30, at 58 MiB each |
| default reasoning effort | `reasoning-effort` | `medium`. The model's template takes `low`, `medium` and `xhigh`; `high` is read as `xhigh`, and unset means `xhigh`. A request's own `reasoning_effort` wins |
| prefill beside decode | `busy-prefill-chunk`, `prefill-interleave`, `prefill-room-gate`, `preempt-wait-ms` | not set: Radiance's defaults, which are the faster choice here |
| sampling defaults | `defaults:` | temp 1.0, top-p 0.95, top-k 20; request fields override |
| VRAM left free | `gpu-headroom-mib` | 96 |

| switch | effect |
|---|---|
| `G4R_I8=1` | the int8 expert decode kernels (needs the `-DG4R_I8` build) |
| `RADIANCE_AQL_HOST_CHAIN=1` | chained launches. With a 256 MiB BAR the engine keeps kernel arguments in host memory and leaves chaining off unless this forces it on |
| `G4R_I8_TRI=1` | the int8 down kernels take three rows a wave (B1) |
| `G4R_I8_WIDE=1` | the int8 gate_up kernels issue their row loads together (B2-W) |
| `G4R_I8_HOLD=3` | the int8 gate_up kernels hold the activation scales and all three units' int8 activations in registers, instead of reading them from LDS for every weight row (B19.h3). Stacks on `G4R_I8_WIDE`. Any other value is the form without it |
| `G4R_HC=0` | the hyper-connection mixes run on Radiance's own kernels, which are faster than the plugin's (`2` turns those on) |
| `G4R_DRAFT_RERANK=1` | the draft head's 8 best candidates are rescored against the model's own output layer before one is taken, so more drafts are accepted (85 % against 75 %) with the same output. The output layer must be q6_K or q8_0. Draft coupling needs it |
| `G4R_GV_K56=1` | the plugin serves the q5_K and q6_K dense layers, for the next row's form. Slower without it |
| `G4R_GV_FACT=2` | q4_K, q5_K and q6_K dense layers apply each eight weights' scale once, on pairs of bf16 values: about 1 ms a step faster. The weights are unchanged; the output's last bits differ, with no measurable quality loss |
| `G4R_GV_IQ4DOT=1` | the same for iq4_xs and iq4_nl dense layers |
| `G4R_GV_DOTX=1` | the same for q3_K, q4_0, q5_0, q2_0 and iq3_s dense layers: the other Flash-Next packs have them, the Coder none |
| `G4R_GV_LOGITS=1` | the same for the output layer, where its type's switch above is on. The text was the same in every test |
| `G4R_GV_I8=4` | q4_K, q5_K and q6_K dense layers on int8 inputs, at up to four token rows: 0.47 ms a step faster with one request, 1.2 ms with two. The weights are unchanged; the output differs by KL 0.0008 on WikiText-2 (not told apart from a harmless change), with no change in perplexity seen ([KL.md](KL.md#where-accuracy-has-gone-already)). `1` for one and two rows only, `0` off |
| `G4R_GV_I8_WIDE=1` | `G4R_GV_I8`'s int8 inputs only at layers with more outputs than inputs (the attentions' qkv, q and gate); the other five steps keep the exact bf16 pairs. They made 84 % of that switch's error and saved no time |
| `G4R_GV_TIGHT=2`, `G4R_GV_TIGHT_RPW=1` | dense and output layers in kernels built for exactly one to four token rows, where that is faster (`1`: one and two only); the second switch takes two weight rows a wave at three and four, so each value read from LDS serves both. Same output |
| `G4R_I8_LEAN=1` | int8 expert kernels with fewer waits before their first weight. Same output |
| `G4R_GV_PAD=1`, `G4R_GV_FENCE=1`, `G4R_GV_XS12=1`, `G4R_DOWN_RGPI=50` | four small ones tested together: about 1.5 % faster with two requests, nothing with one. In order: an empty block after each dense launch; int8 dense rows' weight loads kept together at three and four token rows; iq4_xs dense rows at two token rows built for 12 waves a SIMD; int8 expert downs (`iq4_nl`, `q2_0`) in blocks half the size (`N` % of the usual) from two token rows up. Same output |
| `G4R_OVERLAP=1` | launches that don't read each other's output run side by side: about 0.8 ms a step. Same output |
| `G4R_HEAT_DECODE=2` | a prompt's full chunks don't count toward which experts stay on the card: 81 to 95 tok/s at 128K. `1` leaves out every prompt step. Take it out if experts are on the disk tier. Same output |
| `G4R_NGRAM_SCALES=1` | the n-gram table's scales (3 GiB) are copied into system RAM, so a row that isn't there costs one read from the drive, not two: 2.5 % faster with one request, 4.6 % on new text. Left out, with a line in the log, when 3 GiB aren't free. Same output |
| `RADIANCE_HC_QUANT_E4M3=1` | Radiance's own switch: the hyper-connection weights rounded to 8 bits as they load. With the scales above 11 % faster with one request, 16 % with two. Rounds: KL 0.0039 on WikiText-2 ([record](attempts/2026-12-27-fast-set.md)) |
| `G4R_GDN_F16=1` | the linear attention's state in f16: 2.5-3.8 % faster with one request on top of the 8-bit hyper-connections. Rounds: nothing seen on WikiText-2, a little in long sessions |

The last three are **the faster path**, new in v0.1.6, for the Coder and every Flash-Next pack; what they cost in accuracy is in [KL.md](KL.md#the-total-about-002-as-guidance). To leave them out, add
`-e G4R_NGRAM_SCALES=0 -e RADIANCE_HC_QUANT_E4M3=0 -e G4R_GDN_F16=0` after `--env-file`, and take the bigger prompt chunk out of the pack's config ([why](#other-configs)).

The serve log names each plugin switch that is on.

**Off, still being tested.** One that loses is taken out of the source.

| switch | effect |
|---|---|
| `G4R_GV_W16=1` | dense layers in blocks of 16 waves, at two or more token rows. About 3 % faster with two requests, 1-2 % slower with one. Same output |
| `G4R_GV_W16=2` | the same from three token rows on. No gain served ([25 Dec](attempts/2026-12-24-kernel-push.md#the-run-25-dec)). Same output |
| `RADIANCE_DF2_TAP=mean` | a DFlash2 drafter reads the mean of the four streams of a layer's finished output, which incoai's Flash-Next drafter was trained on, in place of the next layer's normed input. Only for a pack with the drafter in it. Not built or measured yet. Same output |
| `G4R_NGRAM_LOG=1` | a line in the log for each decode step's n-gram rows, for `tools/profile/ngram_wait.py`. For measuring only |
| `G4R_WM_PREFETCH=0` | prompts: the iq2_s, iq3_s and iq2_xs experts without early reads of their weights. Same output; 2-4 % faster on a bench, nothing served at 128K |
| `G4R_MOE_SPLIT=1` | each expert gets an equal share of a 256-block grid, so no block waits for a second round. Same output |
| `G4R_I8_NLP=1` | the int8 `iq4_nl` expert rows look up their values with two byte permutes and no multiply. Same output; not built or measured yet, little expected (those rows already run at memory speed) |
| `G4R_TOPK=N` | each token runs its N likeliest experts (1 to 9) in place of the pack's 10, the draft head too. Fewer experts copied from system RAM on the packs larger than the card (IQ3_S, IQ3_XXS). **Other text:** a shortcut through the accuracy budget, to be scored ([SHORTCUTS.md](SHORTCUTS.md)). Not built or measured yet |
| `G4R_ROUTE_LOG=FILE` | every decode step's routing is appended to FILE, for `tools/route_study.py`. The stream waits after each layer: for measuring only, never timed |

### Memory

- **VRAM (32 GB):** the rest of the weights, the KV cache, the experts that fit, and 96 MiB free. The KV cache grows
  with the requests, up to 524,352 tokens (7.39 GiB), and what it doesn't hold is lent to the experts. So a long
  context moves experts to the host pool, and decode slows. With the vision tower in host RAM its 857 MiB go to
  experts.
- **Host (31 GB container):** about 19.4 GiB pinned (the 8 GiB expert pool, the 7 GiB prefix cache, 3.25 GiB of
  snapshots, the 857 MiB vision tower and the 322 MiB token embedding), and the page cache that holds as much of the
  26.8 GiB n-gram table as fits. Pinning more leaves less page cache: with a 20 GiB expert pool, prompts ran 10-20 %
  slower. On a host with less RAM, lower `prefix-cache-mib` first (3563 holds one full session).

## Hy4.1-flash

`tools/serve_default.sh hy41-flash` serves IQ2_XXS with `serve/hy41-flash-iq2_xxs-draft.yaml`, and `hy41-flash-iq2_s`, `-q2_k_xl` and `-q3_k_s` the other builds, each with its own `-draft.yaml`. Q2_K_XL has been served too, on a 40 GB machine, and IQ2_S has been started there and answers ([record](attempts/2026-12-28-hy41-flash.md#istas-other-three-builds-types-kernels-and-memory)); it hasn't been timed. **Q3_K_S has not been run:** every weight type in it has a kernel, but its pool and memory are worked out. Where they differ from the Coder's config:

| setting | value | why |
|---|---|---|
| `max-num-seqs`, `max-model-len` | 2, 131072 | two requests of 128K; longer hasn't been tried |
| `num-speculative-tokens` | 2 | its DFly2.1 draft model: 51 to 67 tok/s on four short texts. Three and more lose, a drafted token costs about 5 ms |
| `host-pool-mib` | 18432 (IQ2_XXS), 27136 (IQ2_S), 31232 (Q2_K_XL), 41088 (Q3_K_S) | the experts that don't fit on the card. Too small, and new prompts lose the buffer they copy experts through: IQ2_S and Q2_K_XL start without it at these sizes |
| `host-headroom-mib` | 3072 (Q2_K_XL) | on a 40 GB machine the default 4096 refuses to start. About 3 GiB of RAM stays free; **for more room, two requests of 56K:** `max-model-len` and `min-tokens` 57344, `max-tokens` 114688, `host-pool-mib` 28672 leave about 5.5 |
| `vision-tower-placement` | `ram` | on the card the image tower leaves no room for that buffer, and new prompts take 1.6 times as long |
| `reasoning-effort` | not set | the template takes `high` (its default) and `no_think`, and answers 400 to anything else |
| `defaults` | temp 0.9, top-p 1.0 | Tencent's own recommendation |
| draft copies (`draft-suffix`) | off | no gain on this model |

Three switches differ from `serve/coder-default.env`, and the launcher sets them: `G4R_DRAFT_RERANK=0` (its draft model shares the output layer already), `RADIANCE_HC_QUANT_E4M3=0` (its hyper-connections are small and stay exact)
and, for Q2_K_XL and Q3_K_S, `G4R_Q2K=1`. It also allows `io_uring` in the container (`G4R_IOURING=1`): the 118 GiB lookup table is read from the drive, and without it new text ran at 16 tok/s instead of 40.

`serve/hy41-flash-iq2_xxs.yaml` is the exact, undrafted form for scoring; `-images.yaml` raises the picture limit so that 2,048 x 2,048 is accepted.

## How much system RAM

The README gives the system RAM for one and two contexts with the default `i8` KV cache. Here is the rest, for Flash-Next; Hy4.1-flash has [its own tables](#hy41-flash-istas-four-builds).

### What fits

Requests at once x context of each, by the machine's **system RAM** (not the card's memory: the card is one 32 GB R9700
throughout):

<!-- ram-fit: tools/results.py ram -->
| model | GGUF quant | KV cache | 16 GB system RAM | 24 GB | 32 GB | 40 GB | 48 GB | 64 GB |
|---|---|---|---|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | `i8` (default) | 1 x 256K | 2 x 256K | 3 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next Coder | IQ1_M | `i6r` | 1 x 256K | 2 x 256K | 4 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next Coder | IQ1_M | `i4r` | 1 x 256K | 3 x 256K | 4 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | Q2_0 | `i8` (default) | - | - | 2 x 256K | 3 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | Q2_0 | `i6r` | - | 1 x 256K | 2 x 256K | 3 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | Q2_0 | `i4r` | - | 1 x 256K | 2 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ2_XS | `i8` (default) | - | - | 1 x 256K | 3 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ2_XS | `i6r` | - | - | 2 x 256K | 3 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ2_XS | `i4r` | - | - | 2 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ3_XXS | `i8` (default) | - | - | - | 2 x 256K | 3 x 256K | 4 x 256K |
| Flash-Next | IQ3_XXS | `i6r` | - | - | - | 2 x 256K | 3 x 256K | 4 x 256K |
| Flash-Next | IQ3_XXS | `i4r` | - | - | 1 x 256K | 2 x 256K | 4 x 256K | 4 x 256K |
| Flash-Next | IQ3_S | `i8` (default) | - | - | - | 1 x 256K | 2 x 256K | 4 x 256K |
| Flash-Next | IQ3_S | `i6r` | - | - | - | 1 x 256K | 2 x 256K | 4 x 256K |
| Flash-Next | IQ3_S | `i4r` | - | - | - | 1 x 256K | 3 x 256K | 4 x 256K |
<!-- end ram-fit -->

Each context comes with its GDN state and 20 GDN snapshots, and 6 GiB is left for the rest of the system. For three or
four requests at once see [CONCURRENCY.md](CONCURRENCY.md). The 16 to 40 GB
columns were checked by starting Radiance with each config for Flash-Next Coder IQ1_M and Flash-Next IQ3_S; the rest is
worked out the same way. What to set for each machine is below.

### Other context sizes

System RAM for **one request with a 128K context**, by KV cache, with its 20 snapshots and 6 GiB for the rest of the system:

<!-- ram-base: tools/results.py ram -->
| model | GGUF quant | `i8` (default) | `i6r` | `i4r` |
|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | 14.1 GiB | 13.6 GiB | 13.2 GiB |
| Flash-Next | Q2_0 | 22.7 GiB | 22.3 GiB | 21.9 GiB |
| Flash-Next | IQ2_XS | 24.2 GiB | 23.8 GiB | 23.4 GiB |
| Flash-Next | IQ3_XXS | 31.2 GiB | 30.8 GiB | 30.4 GiB |
| Flash-Next | IQ3_S | 37.6 GiB | 37.2 GiB | 36.8 GiB |
<!-- end ram-base -->

Add or take away for more or fewer tokens, up to 256K a request. The card holds the KV cache, and every GiB of it pushes a GiB
of experts out to system RAM:

<!-- ram-cost: tools/results.py ram -->
| KV cache | 100,000 tokens | tokens a GiB | against `i8` |
|---|---|---|---|
| `i8` (default) | 1.33 GiB | 75,400 | - |
| `i6r` | 1.02 GiB | 98,000 | +30% tokens |
| `i4r` | 0.71 GiB | 141,700 | +88% tokens |
<!-- end ram-cost -->

Each further request adds 2.8 GiB for its state and snapshots, and then its tokens. For example, Flash-Next Q2_0 (`i8`) with
two requests of 128K: 21.5 + 2.8 + 1.31 x 1.33 = 26 GiB.
The formats' effect on quality hasn't been measured.

### What the shipped configs take

Measured with v0.1.6 on Radiance 2.13.0, 28 December 2026. The tables above rest on the 23 December readings, up to 1 GiB higher, because their cells were started with those:

<!-- ram-took: tools/results.py ram -->
| model | GGUF quant | shipped config | server holds, after a 217,000-token prompt |
|---|---|---|---|
| Flash-Next Coder | IQ1_M | 2 x 256K, 30 snapshots | 19.4 GiB |
| Flash-Next | Q2_0 | 1 x 256K, 20 snapshots | 17.9 GiB |
| Flash-Next | IQ2_XS | 1 x 256K, 20 snapshots | 19.7 GiB |
| Flash-Next | IQ3_XXS | 1 x 256K, 20 snapshots | 27.0 GiB |
| Flash-Next | IQ3_S | 1 x 256K, 20 snapshots | 32.4 GiB |
<!-- end ram-took -->

The **n-gram scales** (`G4R_NGRAM_SCALES`, 3 GiB more) are left out of every table here: the replies in this test were too short for them to finish loading, and a server without room for them runs without. With them, and
two requests of 128K, the servers held 15.3 (Coder), 20.3 (Q2_0), 21.8 (IQ2_XS) and 28.9 GiB (IQ3_XXS) at the end of a whole benchmark; IQ3_S leaves them on the drive on 40 GB and held 32.0.

### What it counts


The table counts, for each context, its GDN state (219 MiB, in the KV pool) and 20 GDN snapshots in system RAM (111 MiB
each, 2.2 GiB), and a 1 GiB prefix cache for all of them. A bigger prefix cache comes on top. Fewer snapshots
(`checkpoint-slots`, the total for all contexts) fit more contexts, but more of a conversation is read again when it
is resumed.

**What is left over.** Radiance won't start unless 4 GiB stay free. Once loaded, the tested machines had 4 to 10 GiB
free beside the server and the system. The tightest cells are 1 x 256K on 16 GB and on 40 GB, with about 4-5 GiB free;
that also has to cache the n-gram table, so don't plan on running much else there.

The table stops at 4; more was never tried.

Every cell up to 40 GB was checked by starting Radiance with that config: it accepted the number shown and, below 4,
refused one more (the machines under 40 GB were simulated by locking part of the test host's RAM). Flash-Next
wasn't tried on 16 or 24 GB, as 32 GB was already too little. The 48 and 64 GB columns use the same sum. Flash-Next Coder was also run with two long prompts at once on 16, 24 and 32 GB, with fewer
snapshots on the first two.

A shorter context saves Flash-Next little RAM: even at 32K it doesn't fit a machine with 32 GB.

What to set (in the model's YAML; everything not listed stays at the shipped config):

| system RAM | to run | settings |
|---|---|---|
| 32 GB or more | Flash-Next Coder, 2 x 256K | the shipped config (30 snapshots, a 7 GiB prefix cache) |
| 24 GB | Flash-Next Coder, 2 x 256K | `prefix-cache-mib: 1024` |
| 16 GB | Flash-Next Coder, 1 x 256K | `max-num-seqs: 1`, `max-tokens: 262144`, `host-pool-mib: 4096`, `prefix-cache-mib: 1024`, `checkpoint-slots: 20` |
| 16 GB | Flash-Next Coder, 2 x 256K, hardly any snapshots | `host-pool-mib: 8704`, `prefix-cache-mib: 256`, `checkpoint-slots: 2`, `vision-tower-placement: vram`; short requests run 15-25 % slower |
| 40 GB or more | Flash-Next, 1 x 256K | the shipped config (20 snapshots); on 40 GB little else can run beside it |
| 40 GB | Flash-Next, 2 x 256K, few snapshots | `kv-cache-dtype: i4r`, `max-num-seqs: 2`, `max-tokens: 524288`, `host-pool-mib: 29184`, `checkpoint-slots: 4` |

Each further 256K context needs `max-num-seqs` one higher, `max-tokens` 262144 higher, `checkpoint-slots` 20 higher and
`host-pool-mib` about 4200 higher (`i8`), 3300 (`i6r`) or 2400 (`i4r`).

**The KV formats.** A token takes 13.9 KiB as `i8`, 10.7 as `i6r` and 7.4 as `i4r`. All three found a code hidden in
prompts of 216K and 245K tokens on Flash-Next Coder, at about the same speed. Their effect on quality hasn't been
measured.

**If it doesn't start.** IQ3_XXS needs about 30 GiB of system RAM free at that moment, and IQ3_S more. Radiance wants 4 GiB of system RAM left over and says so when there isn't
(`host-headroom-mib`, under `memory:`). Anything else running on the machine counts against it. Spare RAM isn't
wasted: it caches the n-gram table.

**If replies freeze.** With a pack larger than the card (IQ3_S, IQ3_XXS), replies that stop for 5 to 40 seconds, or a server that ends after a minute with "the device has advanced nothing", mean experts
kept in RAM are being swapped out: the driver stops the card each time. The start-up log then says "could not be locked against swap". Podman without root can't lift the shell's limit (`ulimit -Hl` shows it;
it has to say `unlimited`). For one shell: `sudo prlimit --pid $$ --memlock=unlimited:unlimited`. For good: a line `YOURNAME - memlock unlimited` in a file under `/etc/security/limits.d/`, then log in again; for a
systemd service, `LimitMEMLOCK=infinity`. Seen here on 40 GiB of RAM with IQ3_S and about 5 GiB free.

### Hy4.1-flash, ISTA's four builds

Worked out, not measured, except where marked; `tools/hy41_quants.py ram` writes both tables. IQ2_XXS, Q2_K_XL and IQ2_S have been served; Q2_K_XL's server peaked at 34.4 GiB with 2 x 128K and 31.9 with 2 x 56K, and IQ2_S held 30.3 with 2 x 128K after two short questions, both less than worked out here. The card holds the dense part (about 6 GiB in every build), the cache
and as many experts as fit; the rest of the experts, the embedding and the image tower go to system RAM. The sum is calibrated on IQ2_XXS served in December 2026: at 65,536 tokens of `i8` cache
the engine left 23.17 GiB of the card for experts and cache (measured), with prompt chunks of 2,048, the image tower in RAM and no draft model. The benchmark's server (2 x 128K, the draft model, a 1 GiB prefix cache) held 21.9 GiB,
3.4 more than that sum, so 3.4 GiB is added to every figure here.

<!-- ram-hy41-one: tools/hy41_quants.py ram -->
| GGUF build | all weights, GiB | experts, GiB | experts on the card, 1 x 128K | experts in system RAM | system RAM, 1 x 32K | 1 x 128K | 1 x 256K | 2 x 256K | 1 x 128K with the draft model |
|---|---|---|---|---|---|---|---|---|---|
| IQ2_XXS | 41.4 | 34.7 | 22.3 | 12.4 | 24.8 GiB | 25.4 GiB | 26.3 GiB | 28.0 GiB | 27.0 GiB |
| IQ2_S | 50.4 | 43.7 | 22.2 | 21.4 | 33.8 GiB | 34.5 GiB | 35.3 GiB | 37.1 GiB | 36.1 GiB |
| Q2_K_XL | 54.9 | 48.2 | 22.3 | 25.9 | 38.3 GiB | 39.0 GiB | 39.8 GiB | 41.6 GiB | 40.6 GiB |
| Q3_K_S | 64.0 | 57.2 | 22.2 | 35.0 | 47.4 GiB | 48.0 GiB | 48.9 GiB | 50.6 GiB | 49.6 GiB |
<!-- end ram-hy41-one -->

What fits, requests at once x 256K each, `i8` cache unless named (the table stops at 4; two requests of 128K are the most tried on Hy4.1).
**Without the draft model, which the drafting config uses:** it takes 1.6 GiB more, so where a build only just fits, count one request less. The [front page](../README.md#what-fits-in-your-system-ram) counts it in.

<!-- ram-hy41-fit: tools/hy41_quants.py ram -->
| GGUF build | KV cache | 24 GB system RAM | 32 GB | 40 GB | 48 GB | 64 GB | 96 GB |
|---|---|---|---|---|---|---|---|
| IQ2_XXS | `i8` (default) | - | 4 x 256K | 4 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| IQ2_XXS | `bf16` | - | 2 x 256K | 4 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| IQ2_S | `i8` (default) | - | - | 3 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| IQ2_S | `bf16` | - | - | 1 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Q2_K_XL | `i8` (default) | - | - | 1 x 256K | 4 x 256K | 4 x 256K | 4 x 256K |
| Q2_K_XL | `bf16` | - | - | - | 2 x 256K | 4 x 256K | 4 x 256K |
| Q3_K_S | `i8` (default) | - | - | - | - | 4 x 256K | 4 x 256K |
| Q3_K_S | `bf16` | - | - | - | - | 4 x 256K | 4 x 256K |
<!-- end ram-hy41-fit -->

- **The file sizes check the sum:** the same shapes and the publisher's type lists give each build's file size to 0.01 GB (`tools/hy41_quants.py sizes`).
- **The cache:** 6.8 KiB a token as `i8` and 13.5 as `bf16`; only the 12 sparse layers keep the whole context. Hy4.1 has no linear attention, so no snapshots. Every GiB of cache moves a GiB of experts to RAM.
- **The draft model** takes 1.6 GiB of the card (measured on IQ2_XXS: the host pool had to grow from 14,336 to 16,384 MiB), so 1.6 GiB more experts go to RAM.
- **Not counted:** the 118 GiB lookup table, read from the drive through the page cache. Whatever RAM is left over caches it, and new text waits less (40 tok/s with `io_uring` on IQ2_XXS, 16 without).
  6 GiB is left for the system, as for Flash-Next, and 1 GiB of room in the pool.
- **Speed follows what sits in RAM:** IQ2_XXS keeps about 12 GiB there; Q3_K_S would keep about 35, three times the copies each step. Of the other three only Q2_K_XL, with about 26 there, has been timed: 33.1 tok/s against 56.9.

## Other switches

| switch | effect |
|---|---|
| `G4R_I8_UNI=0` | the int8 expert kernels stop taking their wave-uniform values through scalar registers (on by default, G10) |
| `G4R_I8_TYPES=a,b` | the expert types that take the int8 kernel (default all five) |
| `G4R_NO_WMMA=1` | the matrix-core prompt rows off |
| `G4R_NO_CHAIN=1` | the plugin answers "no chaining" for every row |
| `G4R_FORCE_DECODE=1` | test only: the decode kernels on prompts too (KLD) |
| `G4R_HC=1` | test only: the plugin's hc rows with Radiance's kernels copied as they are (HC0); proves the rows, no gain |
| `G4R_HC=4` | Radiance 2.13.0's hyper-connection decode form G with the write folded in, one launch fewer a connection: 1.1 % faster; same bits as Radiance's. Not with `RADIANCE_HC_QUANT_E4M3=1`. `5` is the copy without the fold, for its byte check |
| `G4R_GDN_RG=1` | the linear attention's decode update stores its heads in the GGUF's order, so the 36 regroup launches a step go; same bits, no gain served |
| `max-num-seqs: 2` (YAML) | two requests at once; the default ([CONCURRENCY.md](CONCURRENCY.md)) |
| `G4R_I8_ROWS=N` | the most token rows a step may have and still take the int8 expert kernels (default: the build's `-DG4R_I8_MAXM`, 8). For S requests at once set 2 S, on a build of at least that ([CONCURRENCY.md](CONCURRENCY.md)) |
| `G4R_HC_ROWS=N` | the most rows the plugin's hc rows take (default 8; up to 16 on a `-DG4R_HC_MAXM=16` build) |
| `G4R_MOE_CHAIN_ROWS=N` | the most token rows of an expert step that launch chained (default 8); speed only |
| `RAD_R4D_TRACE=1` | `tools/serve.sh` passes it through: a row that refuses its operands prints the exact check (`[r4d] FILE:LINE refused`) |
| `G4R_Q2K=1` | Hy4.1-flash's Q2_K_XL and Q3_K_S: their `q2_K` experts on the plugin's exact decode and matrix-core prompt kernels. Nothing else serves `q2_K`, so those builds need it. Right on the card against llama.cpp's decoder, and served in Q2_K_XL; exact, without an int8 form |
| `G4R_Q5K_MOE=1` | the one `q5_K` expert layer of Q2_K_XL on the plugin's exact kernels, above stock's rows; needed only if stock doesn't take it. Not run on a card yet |
| `G4R_CR=1` | needs a `-DG4R_CR` build: every dense, expert and output-layer decode row correctly rounded, the true sum rounded once, in place of all the forms above. The same bits at any token-row count. A third of the speed with one request, a quarter with two; for scoring ([EXACT.md](EXACT.md)). `2` sends prompts through the same kernel too (slow, for scoring only) |

A switch that isn't here was tried and taken out: `tools/attempts.py find NAME` says how it did.

## Other configs

Each `serve/flash-next-*.yaml` is one Flash-Next pack; they differ in the pack, the host pool and the prompt chunk (`max-num-batched-tokens` with `checkpoint-interval`:
3,072 for IQ3_S, 4,096 for IQ3_XXS and IQ2_XS, Radiance's 2,048 for Q2_0 and the Coder). A bigger chunk copies the experts in host RAM fewer times: a 34,000-token prompt is read at 1,126 tok/s instead of 861 on IQ3_S, 2,090 instead of 1,208 on IQ3_XXS, and 3,068 instead of 2,222 on IQ2_XS
([record](attempts/2026-12-28-prompts-and-copies.md)).
All four take the Coder's two drafts a step and `prefix-resume: nearest`. On IQ2_XS with one request that made agent turns 30 % faster and chats 8 %; the other three weren't tested with this change alone. All five are [timed with it](RESULTS.md).

**Look for the line `prefill staging` in the start-up table.** The engine copies those experts in bulk only if the ones it pushes off the card for that buffer fit in `host-pool-mib`; if they don't, it says nothing and prompts take two to
three times as long. A bigger chunk, a longer context, a smaller host pool or **turning the faster path off** can cross that line: its 8-bit hyper-connections leave 0.6 GiB more of the card free. IQ3_XXS without them took 57 s for a 34,000-token prompt
instead of 16.5, so take `max-num-batched-tokens` and `checkpoint-interval` out as well.

`serve/nemochonk-iq2_xs.yaml` is
NemoChonk's, not measured yet.

`serve/coder.yaml` is the plainest one: one request, no drafts, no switches. `tools/serve.sh MODEL.rad` serves it with the exact build, and
the correctness tests use it. To give a config the default's build and switches, run `tools/serve.sh` from the repository root with
`G4R_HOME=build/release/radiance_home G4R_ENV="--env-file serve/coder-default.env"`.

## Limitations

- One machine, one card, two models. Flash-Next has had less testing than Flash-Next Coder and no BetterBench run.
- The MTP head comes from another container (StillDeadcode's IQR-V4 quant); [docs/PACK.md](PACK.md)
  says how.
- Decode is about a third slower near the full 262,144-token context than on a short prompt ([RESULTS.md](RESULTS.md#what-changes-the-speed)). The
  longest prompts sent were about 251,000 tokens.
- With two requests at once, or a prompt arriving beside a decode, a request's text can differ from what it gives alone.
- Images and tool calls have not been re-tested since draft coupling was turned on.
- On long prompts (44K tokens) the greedy text at MTP depth 1 differs from depth 0 after a few hundred
  characters; short prompts match byte for byte.
