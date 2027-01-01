# gguf-on-radiance: Qwen3.8 Flash-Next and Hy4.1-flash (GGUF) on one AMD R9700

Runs ISTA-DASLab's **Qwen3.8-Flash-Next**, **Flash-Next Coder** and **Hy4.1-flash** GGUFs on a single 32 GB **Radeon AI PRO R9700**, with up to 256K
tokens of context (128K so far on Hy4.1-flash). It is a set of plugins for the **Radiance 2.14.0** inference server. Text and images work on all of them, tool calls on Flash-Next (not tried on Hy4.1-flash).

**About 139 tokens a second** for Flash-Next Coder, and 187 in total with two requests at once; 57 for Hy4.1-flash ([every model](#results)).
The weights are served exactly as published, and Radiance is not patched.

[What you need](#what-you-need) · [Quick start](#quick-start) · [Prebuilt plugins](#install-the-prebuilt-plugins) · [Results](#results) ·
[Settings](docs/SERVE.md) · [All documentation](docs/README.md)

## Models

| Model | GGUF quant | Download | ISTA-DASLab's report, not measured here |
|---|---|---|---|
| [Flash-Next Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) | IQ1_M | 58.4 GB | half the experts removed, kept for code, tools and vision; 100 % of the original on LiveCodeBench v6, 95.7 % on SWE-bench Verified |
| [Flash-Next](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | Q2_0 | 66.4 GB | 95.7 % of the original's task average; fastest |
| | IQ2_XS | 68.0 GB | 95.7 %; smallest at equal quality |
| | IQ3_XXS | 75.8 GB | 99.4 % |
| | IQ3_S | 83.6 GB | recommended; matches or exceeds the original on every task |
| [Hy4.1-flash](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) | IQ2_XXS | 173.9 GB | 220B parameters, 12B used a token. 2.25 bits a weight, the smallest |
| | IQ2_S | 183.6 GB | 2.75 bits a weight; runs here, not timed yet |
| | Q2_K_XL | 188.4 GB | 3.00 bits a weight; a tight fit in 40 GB of RAM, and slower |
| | Q3_K_S * | 198.1 GB | 3.50 bits a weight, the largest; needs a 64 GB machine |

\* Not run here yet. Every weight type in it has a kernel, so we expect it to work; its settings and memory needs are worked out from IQ2_XXS, not measured.

**Which Hy4.1-flash build?** More bits should mean closer to the original, but ISTA's scores can't show a difference between the four: all are within 2.5 points of the original on its three repeated tests, and its two agent tests ran once per model, where a few tasks either way is chance.
IQ2_XXS needs the least memory, and is the faster of the two we have timed.

New here? Start with Flash-Next Coder: it is the main target, and needs the least memory. Hy4.1-flash's downloads include its 127 GB lookup table, the same file for every build.

## Results

Speeds are measured with [BetterBench](https://github.com/GGZ14/BetterBench) on one R9700 (resizable BAR on), set up for two requests of 128K. Flash-Next was timed with v0.1.11, Hy4.1-flash with v0.1.7. Q2_K_XL was set up for two requests of 56K:

<!-- results-top: tools/results.py table -->
| model | GGUF quant | decode, tok/s | concurrency 1, total tok/s | concurrency 2, total tok/s | prefill at 32K, tok/s | KL against llama.cpp, same GGUF | same top token |
|---|---|---|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | **154.3** | 146.9 | 173.6 | 3,185 | 0.0110 | 96.75 % |
| Flash-Next | Q2_0 | **171.4** | 144.7 | 178.7 | 2,693 | 0.0066 | 98.06 % |
| Flash-Next | IQ2_XS | **169.1** | 135.6 | 154.0 | 3,115 | 0.0109 | 97.42 % |
| Flash-Next | IQ3_XXS | **128.0** | 85.4 | 99.9 | 2,037 | 0.0107 | 97.36 % |
| Flash-Next | IQ3_S | **95.2** | 59.5 | 62.2 | 1,136 | 0.0128 | 97.37 % |
| Hy4.1-flash | IQ2_XXS | **56.9** | 43.8 | 54.0 | 1,108 | 0.0138 | 97.19 % |
| Hy4.1-flash | Q2_K_XL (2 x 56K) | **33.1** | 25.3 | 27.8 | 429 | not measured | - |
<!-- end results-top -->

Decode is BetterBench's own combined figure for one request at a time: the speed on each kind of text, weighted code 30 %, reasoning 20 %, prose 15 %, JSON 15 %, file edits 10 %, summaries 10 %.
Concurrency is all tokens over all the time, waits included. The two KL columns aren't BetterBench's: KL says how closely we match llama.cpp on the same
file (0 is identical), not what the quant lost; those two columns were measured with v0.1.5 for Flash-Next, and v0.1.6's faster path adds a little
([how much](docs/RESULTS.md#what-did-the-small-file-lose)). New text runs somewhat slower than this. How each was measured, and every other figure:
[docs/RESULTS.md](docs/RESULTS.md).

**Apart from the card, the test machine is ordinary and old:** a 4-core Intel Core i5-7600, DDR4-2400 memory and PCIe 3.0, in a virtual machine with 40 GB of RAM. A newer one should do better on the builds that don't fit on the card, as their experts are copied over that link; we haven't tried one.

## What you need

- A Radeon AI PRO R9700 (gfx1201; no other card works), Linux with the ROCm kernel driver, and podman.
- An SSD. You make the model pack yourself. Built [as it downloads](docs/PACK.md#streamed-packs), it takes about 13 to 15 GB more than the pack while it's made, and the pack alone to serve:

  | model | free disk to build | to serve |
  |---|---|---|
  | Flash-Next Coder | 75 GB | 61 GB |
  | Flash-Next | 83 GB (Q2_0) to 101 GB (IQ3_S) | 69 to 87 GB |
  | Hy4.1-flash | 189 GB (IQ2_XXS) to 214 GB (Q3_K_S) | 176 to 201 GB |

  Add about 26 GB for the container images (2 GB for a Hy4.1-flash pack with the prebuilt plugins). From files you downloaded yourself, the GGUFs need room too: 59 GB more for the Coder, 66 to 84 for Flash-Next, 174 to 198 for Hy4.1-flash.
- Enough system RAM, because the experts that don't fit on the card live there:

### What fits in your system RAM

System RAM the machine needs in all, by requests at once x context of each:

<!-- ram-top: tools/results.py ram -->
| model | GGUF quant | 1 x 128K | 1 x 256K | 2 x 256K |
|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | 14.1 GiB | 15.8 GiB | 22.1 GiB |
| Flash-Next | Q2_0 | 22.7 GiB | 24.4 GiB | 30.7 GiB |
| Flash-Next | IQ2_XS | 24.2 GiB | 26.0 GiB | 32.2 GiB |
| Flash-Next | IQ3_XXS | 31.2 GiB | 33.0 GiB | 39.2 GiB |
| Flash-Next | IQ3_S | 37.6 GiB | 39.4 GiB | 45.6 GiB |
| Hy4.1-flash | IQ2_XXS | 27.0 GiB | 27.9 GiB | 29.6 GiB |
| Hy4.1-flash | IQ2_S | 36.1 GiB | 36.9 GiB | 38.7 GiB |
| Hy4.1-flash | Q2_K_XL | 40.6 GiB | 41.4 GiB | 43.2 GiB |
| Hy4.1-flash | Q3_K_S * | 49.6 GiB | 50.5 GiB | 52.2 GiB |
<!-- end ram-top -->

Hy4.1-flash is counted with its draft model. IQ2_XXS's row rests on one measured run (2 x 128K: 28 GiB); the others are worked out from it, a little high: Q2_K_XL with 2 x 128K ran on the 40 GB test machine with about 3 GiB to spare, IQ2_S with about 7 (the row marked * hasn't been run, [how](docs/SERVE.md#hy41-flash-istas-four-builds)).

This includes 6 GiB for the rest of the system. The server also puts 3 GiB of n-gram scales in RAM when that much is free, and runs without them when it isn't. Other cache formats and what to set: [docs/SERVE.md](docs/SERVE.md#how-much-system-ram).

## Quick start

From a clone of this repository:

```
tools/build.sh                         # the SDK image and the plugins (long the first time)
tools/pack.sh MODELDIR DONOR.rad       # the model pack, from files you downloaded; docs/PACK.md says what the two are
tools/serve_default.sh --bg            # Flash-Next Coder on 127.0.0.1:5810; `flash-next --bg` for Flash-Next
curl -s http://127.0.0.1:5810/health
```

For Hy4.1-flash, the pack is built while its files download, and there is no donor. One whole pack has been built this way so far (Q2_K_XL, in 1 hour 50 minutes); if it fails, [docs/PACK.md](docs/PACK.md) has the ordinary way:

```
tools/wstream.py build hy4.1-flash-iq2_xxs
tools/serve_default.sh hy41-flash --bg
```

The server speaks the OpenAI API. By default Flash-Next Coder takes two requests at once with up to 256K tokens of context each, drafts two tokens a
step, and keeps an int8 KV cache. [docs/SERVE.md](docs/SERVE.md) explains each setting.

## Install the prebuilt plugins

This saves the build, not the pack. Download the tarball and its `.sha256` from
[Releases](https://github.com/zzpanic/gguf-on-radiance/releases). v0.1.7 to v0.1.11 need the 2.14.0 image, v0.1.6 the 2.13.0 image, v0.1.5 the 2.12.0 or 2.12.1 image, releases up to v0.1.4 the 2.10.1 image.

```
sha256sum -c gguf-on-radiance-*.tar.gz.sha256
tar -xzf gguf-on-radiance-*.tar.gz
cd gguf-on-radiance-*-gfx1201 && mkdir -p cache
podman run --rm --user 0:0 --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
    --memory 31g -p 127.0.0.1:5810:5810 --env-file serve/coder-default.env \
    -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance \
    -v "$PWD/radiance_home:/plugins:ro" -v "$PWD/serve/coder-default.yaml:/config.yaml:ro" \
    -v /path/to/model-dir:/model:ro -v "$PWD/cache:/cache" \
    docker.io/stilldeadcode/radiance:2.14.0 --config /config.yaml
```

- `model-dir` holds `qwen3.8-flash-next-coder-iq1_m.rad`, which you make ([docs/PACK.md](docs/PACK.md)): clone this repository at the release's tag,
  copy the tarball's `convert/build` into it as `build`, and run `tools/pack.sh`, or `tools/wstream.py build PACK` to build it as it downloads.
  A Flash-Next pack is checked against its GGUF in the SDK image, so make that first (25 GB, no plugin build): `podman build -t localhost/radiance-sdk:2.14.0 -f sdk/Containerfile sdk`. Hy4.1-flash doesn't need it.
- `--user 0:0`: the image runs as an unprivileged user, which may not be able to read your files (`cannot read the configuration: Permission
  denied`). With rootless podman, user 0 in the container is your own account.
- For Flash-Next IQ3_S use `serve/flash-next-iq3s.yaml`, `--memory 37g` and its pack. Q2_0, IQ2_XS and IQ3_XXS have
  their own `serve/flash-next-*.yaml`, with `--memory` 26g, 28g and 34g.
- For Hy4.1-flash, use `tools/serve_default.sh hy41-flash` from the clone with `G4R_HOME` set to the tarball's `radiance_home`: it needs three switches and a permission that the command
  above doesn't give ([docs/SERVE.md](docs/SERVE.md#hy41-flash)).
- To bake the plugins into an image instead, see [docs/BUILD.md](docs/BUILD.md#an-image-with-the-plugins-in-it).

## What's in it

| plugin | does |
|---|---|
| `plugins/ggufimport` | reads the GGUF's blocks during conversion |
| `plugins/hyv4flash_gguf` | Hy4.1-flash's architecture, with its DFly2.1 draft model |
| `plugins/qwen4exp_gguf` | Flash-Next's architecture: serves the GGUF's own blocks, with the MTP draft head |
| `plugins/g4r_kernels` | the GPU kernels for the GGUF types: prompt, decode and int8 expert kernels, chained launches |
| `plugins/g4r_ref` | CPU reference rows, used only by the checks |
| `plugins/nemochonk_gguf` | unfinished: NemoChonk-Nano, written for Radiance 2.11.0, not supported and not in the releases ([record](docs/attempts/2026-12-21-nemochonk-nano.md)) |

Bugs and questions: open an issue ([CONTRIBUTING.md](CONTRIBUTING.md)). Security problems: [SECURITY.md](SECURITY.md).
[CHANGELOG.md](CHANGELOG.md) has the releases.

## Licences

Apache-2.0 (`LICENSE`). The licence texts of copied code are in `LICENSES/`. Third-party code (Radiance, llama.cpp, a part ported from
`mikoskinen/r9700-exact-serving`) and the model licences are in `third_party/THIRD_PARTY.md`. You download the model
files and convert them yourself; a pack that holds the weights must not be published from here.
