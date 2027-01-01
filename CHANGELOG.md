# Changelog

One entry per release. Each release's notes (what is in it, what was checked, the known limits) are in
`docs/releases/`; what was tried and dropped along the way is in [docs/attempts/README.md](docs/attempts/README.md).

## v0.1.11 (1 Jan 2027)

For Radiance 2.14.0 (plugin ABI 54), gfx1201. [Release notes](docs/releases/v0.1.11.md). New settings in all five Flash-Next configs, and their speeds measured again; the compiled plugins are the same files.

- **Two drafts a step from the draft head**, one before. On the Coder agent turns are 10 % faster with one request and 3 % with two; chats are 5 % faster with one request and 5 % slower with two. Flash-Next IQ2_XS, one request: agent turns 30 % faster, edits 26 %, rewrites 22 %, chats 8 % (28 prompts, two rounds). Mostly two chats at once? Set `num-speculative-tokens: 1` and drop the `draft-depth` lines.
- **`prefix-resume: nearest`**: the Coder's next replies in a conversation start about 13 % sooner, IQ2_XS's 7 %. A resumed conversation no longer gives a cold run's answer bit for bit (KL 0.003 to 0.005).
- **All five Flash-Next packs timed again** with these settings, on Radiance 2.14.0 ([results](docs/RESULTS.md)): 8 to 22 % faster with one request than on 28 December. Two requests together: Q2_0 2 % faster, IQ3_XXS level, IQ3_S 6 %, the Coder 7 % and IQ2_XS 8 % slower. Radiance and the card's voltage changed too, so this isn't the settings alone.

## v0.1.10 (31 Dec 2026)

For Radiance 2.14.0 (plugin ABI 54), gfx1201. [Release notes](docs/releases/v0.1.10.md). Two repairs to building packs while they download; the compiled plugins are the same files.

- **Fixed: `tools/wstream.py build` stopped at once in a fresh clone** for every Flash-Next pack: it didn't make the folder for the draft head.
- **Fixed: a Hy4.1-flash pack fetched part of its GGUF twice** (1.1 GiB of 171 for IQ2_S).
- **The trace tools** follow the current kernel signatures, and the kernels were assessed on all five v0.1.6 traces ([record](docs/attempts/2026-12-30-kernel-assessment.md)).

## v0.1.9 (30 Dec 2026)

For Radiance 2.14.0 (plugin ABI 54), gfx1201. [Release notes](docs/releases/v0.1.9.md). A repair to building packs while they download; the compiled plugins are the same files.

- **Fixed: `tools/wstream.py` fetched a Flash-Next pack about three times over.** It downloads each byte once now: the Coder took 55.24 GiB and 34 minutes, against 158 GiB and 1 hour 50 minutes, for the same pack.
- **The check of a streamed Flash-Next pack** compares it with the published checksums and doesn't read the GGUF again.
- **Piece checksums** for the Coder's three files in `streams/`, and eight downloads at once.

## v0.1.8 (29 Dec 2026)

For Radiance 2.14.0 (plugin ABI 54), gfx1201. [Release notes](docs/releases/v0.1.8.md). Repairs to v0.1.7; the compiled plugins are the same files.

- **Fixed: `tools/wstream.py` fetched the same pieces again and again** on a large pack. One whole pack, Hy4.1-flash Q2_K_XL, has now been built with it.
- **Fixed: Q2_K_XL's settings** didn't start on a 40 GB machine.
- **Q2_K_XL measured:** 33.1 tok/s with two requests of 56K. `SPEED_CONTEXT` in `tools/measure.sh` sets such a size, and the tables name it.

## v0.1.7 (29 Dec 2026)

For Radiance 2.14.0 (plugin ABI 54), gfx1201. [Release notes](docs/releases/v0.1.7.md). A second model family, and packs built while they download.

- **Hy4.1-flash GSQ-RCO** (`plugins/hyv4flash_gguf`): text, images, and its DFly2.1 draft model with two drafts a step. IQ2_XXS is measured; `serve/hy41-flash-*.yaml`, `tools/serve_default.sh hy41-flash`. The other three builds have configs too (`hy41-flash-iq2_s`, `-q2_k_xl`, `-q3_k_s`), not all of them run here.
- **New expert types:** `q1_0` for every Hy4.1-flash IQ build, and `q2_K` for Q2_K_XL and Q3_K_S (`G4R_Q2K=1`; right on the bench, never served). `G4R_Q5K_MOE=1` puts Q2_K_XL's one `q5_K` expert layer on our kernels.
- **Streamed packs:** `tools/wstream.py build PACK` downloads the publisher's files while the converter reads them, checks each against a pinned sha256, and never holds more than 8 GiB of them. All nine packs are in `streams.toml`; no whole one has been built this way yet.
- **Radiance 2.14.0's changes** to the copied code.
- **The launcher stops at once** when the server refuses its config, with the reason, instead of waiting six minutes. A benchmark whose warm-up requests fail stops too.
- **System RAM for all four Hy4.1-flash builds** in [docs/SERVE.md](docs/SERVE.md#hy41-flash-istas-four-builds), worked out.

## v0.1.6 (28 Dec 2026)

For Radiance 2.13.0 (plugin ABI 53), gfx1201. [Release notes](docs/releases/v0.1.6.md). A faster path for the Coder and every Flash-Next pack.

- **Faster decode on every pack:** the Coder 124.4 to 139.4 tok/s in BetterBench, both versions on the same day. 8-bit hyper-connection weights (`RADIANCE_HC_QUANT_E4M3`), the
  linear attention's state in f16 (`G4R_GDN_F16`) and the n-gram table's scales in RAM (`G4R_NGRAM_SCALES`). The first two round: what that costs is in the
  release notes.
- **Int8 inputs for `q4_K`, `q5_K` and `q6_K` dense layers** (`G4R_GV_I8=4`), up to four token rows, at the three steps of eight where they save time (`G4R_GV_I8_WIDE`). Rounds.
- **Drafts copied from earlier text on the Coder** (Radiance's `draft-suffix`, up to 3 after a match of 12): agent turns about 4 % faster, whole-file rewrites 37 %, 12 % with two requests.
- **Bigger prompt chunks on the packs larger than the card:** 4,096 tokens on IQ3_XXS (73 % faster prompts) and IQ2_XS (38 %), 3,072 on IQ3_S (31 %).
- **Fixed: a crash at startup** ("double free", "unaligned tcache chunk"), from a list the model plugin shared between Radiance's start-up threads. In v0.1.5 too.
- **Four small ones that change no output:** `G4R_GV_PAD`, `G4R_GV_FENCE`, `G4R_GV_XS12`, `G4R_DOWN_RGPI`; `q4_K` dense rows at two token rows built for 10 waves.
- **KL against the full BF16 model,** for our server and for llama.cpp on the same text ([docs/RESULTS.md](docs/RESULTS.md)).
- **An exact mode for checking** (`G4R_CR`): every decode output is the true sum rounded once. About a third of the speed.
- Radiance 2.13.0's changes to the copied code, and a guard for the block index it fixed in its own kernels.

## v0.1.5 (23 Dec 2026)

For Radiance 2.12.0 (plugin ABI 52), gfx1201. [Release notes](docs/releases/v0.1.5.md). Faster Flash-Next Coder, every tensor in its published
type, and the settings renamed.

- **Faster decode,** 96.0 to 118.4 tok/s on Flash-Next Coder in the published benchmark: dense and output layers on bf16 pairs (`G4R_GV_FACT=2`, `G4R_GV_IQ4DOT`,
  `G4R_GV_LOGITS`, with `G4R_GV_K56`) and in kernels built for one or two token rows (`G4R_GV_TIGHT`), leaner int8 expert kernels
  (`G4R_I8_LEAN`), independent launches side by side (`G4R_OVERLAP`), and Radiance's own hyper-connection kernels in place of ours.
- **Long prompts no longer fill the card with the wrong experts** (`G4R_HEAT_DECODE=2`): 81 to 95 tok/s after a 128K prompt; 104 with everything above.
- **The other Flash-Next packs' dense layers** in the same faster form (`G4R_GV_DOTX`): on Q2_0, 101 to 112 tok/s at 1K, 117 to 124 at 128K.
- **Every tensor in its published type.** Q2_0's n-gram key projection is read as q2_0, and the n-gram convolution as f16 by a new kernel
  (`g4r_ple_conv`). The pack script converts nothing and refuses, by name, what it can't keep. Packs made earlier hold a few of these as bf16.
- **The pack round trip:** `tools/pack.sh` ends by rebuilding every GGUF tensor from the pack and comparing it byte for byte.
- **Settings are named `G4R_*`.** The old `Q4G_*` names still work; the two set to different values stop the server with a message.
- **Up to four requests at once** in the int8 expert kernels (8 token rows, 4 before).
- Radiance's changes to the copied attention, expert and draft-head code since 2.10.1.
- A release is packaged only from a build that passed the checks in `checks.toml`; the record is in the tarball (`CHECKS.json`).
- KL of what the server writes, scored by llama.cpp on the original GGUF, for all five ([docs/RESULTS.md](docs/RESULTS.md#do-we-run-the-file-correctly)).
- **The first published speeds for the four Flash-Next builds,** all five models from one commit, with the raw runs in `benchmark/runs/`.
- Licence texts in `LICENSES/`; `sources.toml` lists every copied file and where it came from.
- Gone: the DFlash2 drafter's converter, `tools/fetch_ple_key.py`, five test configs and the finished rounds' scripts.

## v0.1.4 (21 Dec 2026)

For Radiance 2.10.1 (plugin ABI 51), gfx1201. [Release notes](docs/releases/v0.1.4.md). Adds ISTA-DASLab's other three Flash-Next
builds (Q2_0, IQ2_XS, IQ3_XXS). Flash-Next Coder and Flash-Next IQ3_S are unchanged.

- Kernels for every block type in ISTA-DASLab's other Flash-Next builds (Q2_0, IQ2_XS, IQ3_XXS): `iq2_xs` and `iq1_m`
  experts (int8 and exact decode, matrix-core prompt), int8 decode for `iq2_xxs` experts and for `q2_0` gate and up
  projections, `q3_K`, `q4_0` and `q5_0` dense layers, an `iq4_xs` output layer, and draft rescoring over `q5_K` and
  `iq4_xs` heads. Checked against
  llama.cpp on the CPU and on the card.
- `tools/pack.sh` packs those builds. Q2_0's n-gram key projection is stored as bf16, as in the other builds
  (`tools/fetch_ple_key.py`). `PACK_PLAN=1` stops after the plan, `PACK_MBPS` limits the write rate.
- `tools/serve_default.sh flash-next-q2_0`, `flash-next-iq2_xs` and `flash-next-iq3_xxs`.
- `tests/so_tests.sh`: the card tests run against a finished plugin, so they build in half a minute and test the build
  that ships (`tests/so_shim.cpp`).
- `tests/host_check.sh`: the int8 dots, prompt fragments, packers and rescoring formulas on the CPU.
- README: one system RAM table for all five builds (one request of 128K or 256K, two of 256K); the fit by machine size, the
  other KV formats and what tokens cost are in docs/SERVE.md (`tools/results.py ram` writes both). The README is shorter: the
  results detail, limitations and repository layout moved to docs/RESULTS.md, docs/SERVE.md and docs/BUILD.md.
- [docs/RESULTS.md](docs/RESULTS.md): one table row per pack, quality and speed measured the same way for each
  (`tools/measure.sh`, `tools/results.py`).
- `tools/package.sh` accepts a build made from the same plugin sources (`tools/source_id.sh`), so a commit that touches
  only docs, configs or tests needs no new build. `BUILT=DIR` packages one kept outside `build/`.

## v0.1.3 (20 Dec 2026)

For Radiance 2.10.1 (plugin ABI 51), gfx1201. [Release notes](docs/releases/v0.1.3.md). Fixes the pack script and adds a
second model. The plugin code is v0.1.1's.

- **`tools/pack.sh` built a broken pack from the donor `tools/fetch_mtp_head.py` makes.** The converter copied every
  matching weight from the donor, not only the draft head; outside the head that file is empty, so part of the
  trunk, the vision tower and the n-gram tables came out as zeros, and the model writes gibberish. The head's norm
  gains also lost their +1, with any donor but a pack of our own. A pack built with v0.1.2's steps has to be built again
  ([docs/PACK.md](docs/PACK.md#3-pack)).
- `tools/pack.sh` stops if the converter copies anything else from the donor, or if a weight of the finished pack is
  all zeros (`tools/check_pack.py`, which also checks an existing pack).
- Flash-Next, the unpruned model, as IQ3_S: `tools/pack.sh` packs it, `tools/serve_default.sh flash-next` serves it,
  one request at a time with up to 256K tokens on a 40 GB machine ([docs/RESULTS.md](docs/RESULTS.md#speed)).
- [README](README.md#what-fits-in-your-system-ram): how many 256K contexts fit in your system RAM, for each model and KV
  format.
- `tools/pack.sh` runs the converter in 4 GB of RAM instead of 24, and without its error report.

## v0.1.2 (20 Dec 2026)

For Radiance 2.10.1 (plugin ABI 51), gfx1201. [Release notes](docs/releases/v0.1.2.md). A QA release: fixes to the
default config, the pack tools and the documentation. The plugin code is v0.1.1's, and a short request decodes at the
same speed.

- The four prefill scheduling keys are out of the default config: with them a stream decoded at about half the rate
  while another request's long prompt was read (16.8 against 31.9 chunks/s).
- The host-RAM prefix cache holds two full sessions (`prefix-cache-mib: 7168`, `prefix-cache-ttl: 0`,
  `checkpoint-slots: 30`): short requests keep their speed after long sessions, and a repeated 246K prompt takes
  5.5 s. Pinned host memory is about 19.4 GiB in total, about 7 GiB more than v0.1.1 on the test host.
- `reasoning-effort: medium` by default; it was unset, which the model reads as `xhigh`.
- `tools/fetch_mtp_head.py`: fetches the MTP head alone (1.6 GB) instead of its 122 GB container.
- `tools/pack.sh`: a pack used as the donor no longer gets 1 added to its head's norm gains twice.
- Documentation reviewed: corrected disk space, download and benchmark instructions, measured
  figures for long contexts and for three and four requests, and old run sheets marked as records.
- [docs/attempts/README.md](docs/attempts/README.md): the 19-20 Dec round of speed ideas, none kept.
- `tools/attn/` and the last unmerged experiments' code moved into the repository from their branches, which are
  retired.

## v0.1.1 (18 Dec 2026)

For Radiance 2.10.1 (plugin ABI 51), gfx1201. [Release notes](docs/releases/v0.1.1.md).

- Draft coupling on in the default config (`draft-coupling: on`): on sampled requests more drafts are accepted
  (66 % to 76-79 %, one request 91.6 to 97.3 tok/s), with the same output distribution; greedy text unchanged. A
  sampled request with a fixed seed no longer gives v0.1.0's tokens.
- The int8 expert kernels take wave-uniform values through scalar registers by default (`Q4G_I8_UNI=1`).
- Off by default, same bits: `Q4G_GV_K56`, `Q4G_GV_RPW`, `Q4G_GV_RPW_M2`, `Q4G_GV_RPW_M3`, `Q4G_I8_UNIP`,
  `Q4G_I8_WAVES`.
- Test tools: `tests/gemv_so_bench.cpp`, the `fma` build variant, `tests/moe_bench_w64.sh` and
  `tests/moe_bench_w64_ab.sh`, `tools/rows/`.
- Benchmark: v0.1.1's BetterBench run and the earlier ones (`benchmark/runs/`).

## v0.1.0 (16 Dec 2026)

The first release with prebuilt plugins, for Radiance 2.10.1 (plugin ABI 51), gfx1201.
[Release notes](docs/releases/v0.1.0.md).

- The Coder served from its own GGUF blocks on stock Radiance 2.10.1, two requests at once, MTP depth 1 with drafter
  rescoring, int8 expert decode and chained launches.
- Prebuilt plugin tarball, `plugin-manifest.json`, `Dockerfile.overlay` and `tools/package.sh`.
