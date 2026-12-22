# gguf-on-radiance: Qwen3.8 Flash-Next and Flash-Next Coder (GGUF) on one AMD R9700

Plugins that let the **Radiance 2.12.0** inference server run llama.cpp **GGUF** files on a single 32 GB **Radeon AI PRO
R9700** (gfx1201), with up to 256K tokens of context.

Currently supported models, ISTA-DASLab's **Qwen3.8-Flash-Next GSQ-RCO** GGUFs:

| name here | model | GGUF quants |
|---|---|---|
| **Flash-Next Coder** | [Qwen3.8-Flash-Next GSQ-RCO Coder](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) (256 experts a layer) | IQ1_M |
| **Flash-Next** | [Qwen3.8-Flash-Next GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (unpruned, 512 experts a layer) | Q2_0, IQ2_XS, IQ3_XXS, IQ3_S |

## What fits in your system RAM

System RAM the machine needs, by requests at once x context of each, with the default `i8` KV cache (the card is one 32 GB
R9700 throughout):

<!-- ram-top: tools/results.py ram -->
| model | GGUF quant | 1 x 128K | 1 x 256K | 2 x 256K |
|---|---|---|---|---|
| Flash-Next Coder | IQ1_M | 14.1 GiB | 15.8 GiB | 22.1 GiB |
| Flash-Next | Q2_0 | 21.5 GiB | 23.2 GiB | 29.5 GiB |
| Flash-Next | IQ2_XS | 23.0 GiB | 24.7 GiB | 31.0 GiB |
| Flash-Next | IQ3_XXS | 30.3 GiB | 32.0 GiB | 38.3 GiB |
| Flash-Next | IQ3_S | 37.5 GiB | 39.3 GiB | 45.5 GiB |
<!-- end ram-top -->

Counted with 20 snapshots (per concurrent slot) and 6 GiB for the rest of the system. The other KV
formats, the machine sizes and what to set are in [docs/SERVE.md](docs/SERVE.md#how-much-system-ram).

## About the models

ISTA-DASLab made these GGUFs with their own methods, [GSQ](https://arxiv.org/abs/2604.18556) and
[RCO](https://arxiv.org/abs/2605.00649): a quant type chosen per tensor under a size budget. Their figures, against the BF16
model (354 GB) at xhigh reasoning effort, not measured here:

| model | GGUF quant | download | ISTA-DASLab report |
|---|---|---|---|
| Flash-Next Coder | IQ1_M | 58.4 GB | half the experts removed, kept for code, tools and vision; 100 % of LiveCodeBench v6, 95.7 % of SWE-bench Verified |
| Flash-Next | IQ3_S | 83.6 GB | recommended; matches or exceeds the base on every task |
| Flash-Next | IQ3_XXS | 75.8 GB | 99.4 % of the base's task average; matches it on AIME25 |
| Flash-Next | IQ2_XS | 68.0 GB | 95.7 %; smallest at equal quality |
| Flash-Next | Q2_0 | 66.4 GB | 95.7 %; fastest, no lookup-table formats |

Flash-Next Coder is the main target here (about 96 tok/s); Flash-Next is newer ([figures](docs/RESULTS.md#flash-next-the-unpruned-model)).
The weights are served as published and Radiance is not patched. Text, tool calls and images work.

## Results

Flash-Next Coder IQ1_M on one R9700, Radiance 2.10.1, the default config (BetterBench, 18 Dec 2026, `reasoning-effort: low`,
temperature 0.7):

| | value |
|---|---|
| weighted single-stream decode, tok/s | 96.0 |
| time to first token, p50 | 124 ms |
| update gap, p99 | 30.1 ms |
| prefill 2K / 8K / 16K / 32K / 64K, tok/s | 2,675 / 2,969 / 3,003 / 3,124 / 3,215 |

| requests at once | total tok/s | decode per request, tok/s (median) | TTFT p50 |
|---|---|---|---|
| 1 | 93.3 | 99.9 | 123 ms |
| 2 | 127.1 | 67.7 | 143 ms |

The method, draft coupling, greedy speeds, how decode slows with context, and every pack's KL are in
[docs/RESULTS.md](docs/RESULTS.md).

## What's in it

| plugin | does |
|---|---|
| `plugins/ggufimport` | reads the GGUF's blocks during conversion |
| `plugins/qwen4exp_gguf` | the architecture: serves the GGUF's own blocks, with the MTP draft head |
| `plugins/g4r_kernels` | GPU rows for q4_K, iq4_xs, iq2_s, iq3_s and Q2_0 (stock Radiance had none at 2.9.0, when they were written); matrix-core (WMMA) prompt rows for them and for iq4_nl; int8 expert decode for iq2_s, iq4_nl, iq3_s, q2_0 and iq3_xxs; chained forms of the decode launches; its own decode rows for the bf16 hc mixes (`hc_read`, `hc_write_read`, the four-stream mixing around each layer), copied from Radiance 2.9.0 and sped up; `logit_rerank` rows over the q6_K and q8_0 output layers, which rescore the MTP head's draft candidates |
| `plugins/g4r_ref` | CPU reference rows, used only by the checks |
| `plugins/nemochonk_gguf` | unfinished: NemoChonk-Nano, written for Radiance 2.11.0, not supported and not in the releases ([record](docs/attempts/2026-12-21-nemochonk-nano.md)) |

## The default setup (Flash-Next Coder)

Two requests at once, up to 256K tokens of context each, with one draft token a step and a medium reasoning effort for requests that name
none. The KV cache is int8; experts that don't fit on the card, finished conversations and the vision tower live in system RAM.

[docs/SERVE.md](docs/SERVE.md) explains each setting and the memory it takes.

## Install the prebuilt plugins

You need an R9700, the ROCm kernel driver, podman, and 32 GB of host RAM for Flash-Next Coder's default config or 40
GB for Flash-Next ([docs/SERVE.md](docs/SERVE.md#how-much-system-ram)). Making Flash-Next Coder's pack takes about 160 GB of
disk at its peak and serving it about 65 GB; Flash-Next takes about 210 and 90 ([docs/BUILD.md](docs/BUILD.md#host)).

gfx1201 only, for stock Radiance 2.12.0 (releases up to v0.1.4 are for 2.10.1: use that image in the commands below).
Download the tarball and its `.sha256` from
[Releases](https://github.com/zzpanic/gguf-on-radiance/releases), then:

```
sha256sum -c gguf-on-radiance-*.tar.gz.sha256
tar -xzf gguf-on-radiance-*.tar.gz
cd gguf-on-radiance-*-gfx1201
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
    --memory 31g -p 127.0.0.1:5810:5810 --env-file serve/coder-default.env \
    -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance \
    -v "$PWD/radiance_home:/plugins:ro" -v "$PWD/serve/coder-default.yaml:/config.yaml:ro" \
    -v /path/to/model-dir:/model:ro -v "$PWD/cache:/cache" \
    docker.io/stilldeadcode/radiance:2.12.0 --config /config.yaml
```

Make `cache/` first. `model-dir` holds `qwen3.8-flash-next-coder-iq1_m.rad`, which you convert yourself
([docs/PACK.md](docs/PACK.md)). For Flash-Next use `serve/flash-next-iq3s.yaml`, `--memory 37g` and its pack in the
command above. To convert: clone this repository at the release tag, copy the tarball's `convert/build`
into it as `build`, and run `tools/pack.sh`.

To bake the plugins into an image instead, run this from the clone, pointing at the unpacked tarball:
`podman build -f Dockerfile.overlay -t gguf-on-radiance:2.12.0 path/to/gguf-on-radiance-*-gfx1201/`. Run that image with
the command above, without `--env-file`, `-e RADIANCE_HOME` and the `/plugins` mount; it still needs the config, the
model and the cache mounted.

To build from source, see Quick start.

## Quick start

From the repository root, on a host with podman and the card's ROCm driver:

```
tools/build.sh                         # SDK image and plugins (long the first time)
tools/pack.sh MODELDIR DONOR.rad       # the model pack: build/model/qwen3.8-flash-next-coder-iq1_m.rad
tools/serve_default.sh --bg            # Flash-Next Coder on 127.0.0.1:5810; `flash-next --bg` for Flash-Next
curl -s http://127.0.0.1:5810/health
tools/bench_default.sh my-run          # optional: BetterBench, no concurrency phase, into build/bench/my-run/
```

[docs/README.md](docs/README.md) lists every page: building, packing, settings, results, and working on the project.
[CHANGELOG.md](CHANGELOG.md) has the releases.

## Licences

Apache-2.0 (`LICENSE`). The licence texts of copied code are in `LICENSES/`. Third-party code (Radiance, llama.cpp, a part ported from
`mikoskinen/r9700-exact-serving`) and the model licences are in `THIRD_PARTY.md`. You download the model
files and convert them yourself; a pack that holds the weights must not be published from here.
