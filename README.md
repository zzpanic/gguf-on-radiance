# gguf-on-radiance: Qwen3.8 Flash-Next (GGUF) on one AMD R9700

Runs ISTA-DASLab's **Qwen3.8-Flash-Next** and **Flash-Next Coder** GGUFs on a single 32 GB **Radeon AI PRO R9700**, with up to 256K
tokens of context. It is a set of plugins for the **Radiance 2.12.0** inference server. Text, tool calls and images work.

**About 121 tokens a second** for Flash-Next Coder, 104 after a 128K-token prompt, and 160 in total with two requests, in our own speed test.<!-- @@ published figures -->
The weights are served exactly as published, and Radiance is not patched.

[What you need](#what-you-need) · [Quick start](#quick-start) · [Prebuilt plugins](#install-the-prebuilt-plugins) · [Results](docs/RESULTS.md) ·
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
| Flash-Next | Q2_0 | 21.5 GiB | 23.2 GiB | 29.5 GiB |
| Flash-Next | IQ2_XS | 24.0 GiB | 25.7 GiB | 32.0 GiB |
| Flash-Next | IQ3_XXS | 30.9 GiB | 32.7 GiB | 38.9 GiB |
| Flash-Next | IQ3_S | 37.5 GiB | 39.3 GiB | 45.5 GiB |
<!-- end ram-top -->

This includes 6 GiB for the rest of the system. Other cache formats and what to set: [docs/SERVE.md](docs/SERVE.md#how-much-system-ram).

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
[Releases](https://github.com/zzpanic/gguf-on-radiance/releases). Releases up to v0.1.4 need the 2.10.1 image instead.

```
sha256sum -c gguf-on-radiance-*.tar.gz.sha256
tar -xzf gguf-on-radiance-*.tar.gz
cd gguf-on-radiance-*-gfx1201 && mkdir -p cache
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
    --memory 31g -p 127.0.0.1:5810:5810 --env-file serve/coder-default.env \
    -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance \
    -v "$PWD/radiance_home:/plugins:ro" -v "$PWD/serve/coder-default.yaml:/config.yaml:ro" \
    -v /path/to/model-dir:/model:ro -v "$PWD/cache:/cache" \
    docker.io/stilldeadcode/radiance:2.12.0 --config /config.yaml
```

- `model-dir` holds `qwen3.8-flash-next-coder-iq1_m.rad`, which you make ([docs/PACK.md](docs/PACK.md)): clone this repository at the release's tag,
  copy the tarball's `convert/build` into it as `build`, and run `tools/pack.sh`.
- For Flash-Next IQ3_S use `serve/flash-next-iq3s.yaml`, `--memory 37g` and its pack.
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
`mikoskinen/r9700-exact-serving`) and the model licences are in `THIRD_PARTY.md`. You download the model
files and convert them yourself; a pack that holds the weights must not be published from here.
