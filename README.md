# gguf-on-radiance: Qwen3.8 Flash-Next (GGUF) on one AMD R9700

Runs ISTA-DASLab's **Qwen3.8-Flash-Next** and **Flash-Next Coder** GGUFs on a single 32 GB **Radeon AI PRO R9700**, with up to 256K
tokens of context. It is a set of plugins for the **Radiance 2.14.0** inference server. Text, tool calls and images work.

**About 118 tokens a second** for Flash-Next Coder, and 156 in total with two requests at once ([all five models](#results)).
The weights are served exactly as published, and Radiance is not patched.

[What you need](#what-you-need) · [Quick start](#quick-start) · [Prebuilt plugins](#install-the-prebuilt-plugins) · [Results](#results) ·
[Settings](docs/SERVE.md) · [All documentation](docs/README.md)

## Models

| Model | GGUF quant | Download | ISTA-DASLab's report, not measured here |
|---|---|---|---|
| [Flash-Next Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) | IQ1_M | 58.4 GB | half the experts removed, kept for code, tools and vision; 100 % of the original on LiveCodeBench v6, 95.7 % on SWE-bench Verified |
| [Flash-Next](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | IQ3_S | 83.6 GB | recommended; matches or exceeds the original on every task |
| | IQ3_XXS | 75.8 GB | 99.4 % of the original's task average |
| | IQ2_XS | 68.0 GB | 95.7 %; smallest at equal quality |
| | Q2_0 | 66.4 GB | 95.7 %; fastest |

New here? Start with Flash-Next Coder: it is the main target, and needs the least memory.

## Results

One R9700 (v0.1.6, resizable BAR on), set up for two requests of 128K:

<!-- results-top: tools/results.py table -->
| model | GGUF quant | decode, tok/s | concurrency 1, total tok/s | concurrency 2, total tok/s | prefill at 32K, tok/s | KL against llama.cpp, same GGUF | same top token |
|---|---|---|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | **139.4** | 134.1 | 186.6 | 3,322 | 0.0110 | 96.75 % |
| Hy4.1-flash | IQ2_XXS | **56.9** | 43.8 | 54.0 | 1,108 | 0.0138 | 97.19 % |
| Flash-Next | Q2_0 | **140.8** | 117.0 | 175.5 | 2,487 | 0.0066 | 98.06 % |
| Flash-Next | IQ2_XS | **145.8** | 117.0 | 166.7 | 3,002 | 0.0109 | 97.42 % |
| Flash-Next | IQ3_XXS | **116.4** | 81.5 | 100.4 | 1,947 | 0.0107 | 97.36 % |
| Flash-Next | IQ3_S | **88.0** | 57.2 | 66.4 | 1,181 | 0.0128 | 97.37 % |
<!-- end results-top -->

Decode is how fast one answer is written; concurrency is all tokens over all the time, waits included. KL says how closely we match llama.cpp on the same
file (0 is identical), not what the quant lost; those two columns were measured with v0.1.5, and v0.1.6's faster path adds a little
([how much](docs/RESULTS.md#accuracy-against-the-full-model)). New text runs somewhat slower than this. How each was measured, and every other figure:
[docs/RESULTS.md](docs/RESULTS.md).

## What you need

- A Radeon AI PRO R9700 (gfx1201; no other card works), Linux with the ROCm kernel driver, and podman.
- An SSD. You make the model pack yourself: about 160 GB of disk while Flash-Next Coder's is made and 65 GB to serve it; 210 and 90 for Flash-Next.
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
<!-- end ram-top -->

This includes 6 GiB for the rest of the system. The server also puts 3 GiB of n-gram scales in RAM when that much is free, and runs without them when it isn't. Other cache formats and what to set: [docs/SERVE.md](docs/SERVE.md#how-much-system-ram).

## Quick start

From a clone of this repository:

```
tools/build.sh                         # the SDK image and the plugins (long the first time)
tools/pack.sh MODELDIR DONOR.rad       # the model pack; docs/PACK.md says what the two are
tools/serve_default.sh --bg            # Flash-Next Coder on 127.0.0.1:5810; `flash-next --bg` for Flash-Next
curl -s http://127.0.0.1:5810/health
```

The server speaks the OpenAI API. By default Flash-Next Coder takes two requests at once with up to 256K tokens of context each, drafts one token a
step, and keeps an int8 KV cache. [docs/SERVE.md](docs/SERVE.md) explains each setting.

## Install the prebuilt plugins

This saves the build, not the pack. Download the tarball and its `.sha256` from
[Releases](https://github.com/zzpanic/gguf-on-radiance/releases). v0.1.6 needs the 2.13.0 image, v0.1.5 the 2.12.0 or 2.12.1 image, releases up to v0.1.4 the 2.10.1 image.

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
  copy the tarball's `convert/build` into it as `build`, and run `tools/pack.sh`.
- `--user 0:0`: the image runs as an unprivileged user, which may not be able to read your files (`cannot read the configuration: Permission
  denied`). With rootless podman, user 0 in the container is your own account.
- For Flash-Next IQ3_S use `serve/flash-next-iq3s.yaml`, `--memory 37g` and its pack. Q2_0, IQ2_XS and IQ3_XXS have
  their own `serve/flash-next-*.yaml`, with `--memory` 26g, 28g and 34g.
- To bake the plugins into an image instead, see [docs/BUILD.md](docs/BUILD.md#an-image-with-the-plugins-in-it).

## What's in it

| plugin | does |
|---|---|
| `plugins/ggufimport` | reads the GGUF's blocks during conversion |
| `plugins/qwen4exp_gguf` | the architecture: serves the GGUF's own blocks, with the MTP draft head |
| `plugins/g4r_kernels` | the GPU kernels for the GGUF types: prompt, decode and int8 expert kernels, chained launches |
| `plugins/g4r_ref` | CPU reference rows, used only by the checks |
| `plugins/nemochonk_gguf` | unfinished: NemoChonk-Nano, written for Radiance 2.11.0, not supported and not in the releases ([record](docs/attempts/2026-12-21-nemochonk-nano.md)) |

Bugs and questions: open an issue ([CONTRIBUTING.md](CONTRIBUTING.md)). Security problems: [SECURITY.md](SECURITY.md).
[CHANGELOG.md](CHANGELOG.md) has the releases.

## Licences

Apache-2.0 (`LICENSE`). The licence texts of copied code are in `LICENSES/`. Third-party code (Radiance, llama.cpp, a part ported from
`mikoskinen/r9700-exact-serving`) and the model licences are in `third_party/THIRD_PARTY.md`. You download the model
files and convert them yourself; a pack that holds the weights must not be published from here.
