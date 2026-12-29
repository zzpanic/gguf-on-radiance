# Building the plugins

Everything compiles in a container, so the host needs no ROCm compiler.

## Host

- Linux with the ROCm kernel driver for the R9700. Your user must be able to open `/dev/kfd` and `/dev/dri`.
- `podman` (rootless works), `git`, `python3`, `curl`. `numpy` only for some checks.
- Disk, for a pack built [as it downloads](PACK.md#streamed-packs): the pack, 4 GB of work files, at most 8 GiB of downloaded pieces and, for Flash-Next, the 1.6 GB draft head. That is 75 GB for
  Flash-Next Coder, 83 to 101 for Flash-Next and 189 to 214 for Hy4.1-flash ([sizes by build](PACK.md)). From local files, the GGUFs as well: about 125 GB for the Coder and 175 for Flash-Next IQ3_S.
  The container images take about 26 GB more (the SDK image is 24 GB and shares its layers with the ROCm image it is built on), plus the compiler cache. Once a pack is made you can delete
  everything but the pack and the 1.5 GB runtime image. `--no-mtp` packs without the head, but the default config then can't draft.
- System RAM: 4 GB for the container during the pack. What serving needs depends on the model and the context:
  [SERVE.md](SERVE.md#how-much-system-ram). The test host has 39 GiB.
- Keep the pack on an SSD. The n-gram table is read from it at random while the model runs; from a hard disk new text
  decodes at about 4-5 tok/s.

## Build

```
tools/build.sh
```

It builds the SDK image from `sdk/Containerfile` if podman doesn't have `localhost/radiance-sdk:2.14.0` yet,
then three things, each in that image with the tree mounted at `/p`:

| output | flags | used by |
|---|---|---|
| `build/release/radiance_home` | `-DG4R_I8` | the server (`tools/serve_default.sh`) |
| `build/cmake/radiance_home` | none | the pack and the checks |
| `build/stub_home` | | the pack: stub rows that a CPU conversion needs declared |

Commit your changes first and leave the sources alone until it finishes: an edit made during a build isn't in the result, and nothing says
so. `build/release/COMMIT` and `SOURCES` record what it was built from.

The first build takes 40 minutes or more; `build/ccache` makes later ones short. `JOBS=N` sets the parallel jobs (default 2).

## Compile switches

| switch | effect |
|---|---|
| `-DG4R_I8` | compiles the int8 expert decode kernels (switched on at run time with `G4R_I8=1`) |
| `-DG4R_I8_MAXM=N` | the most token rows the int8 expert kernels are built for, 1-16 (default 8: four requests at MTP depth 1); `G4R_I8_ROWS` lowers it at run time |
| `-DG4R_HC_MAXM=N` | the most rows the plugin's hc rows are built for, 1-16 (default 8); `G4R_HC_ROWS` picks it at run time |
| `-DG4R_I8_XXS_ALLM` | iq3_xxs int8 at every token count (KLD test build only) |
| `-DG4R_CR` | compiles the correctly rounded rows (switched on at run time with `G4R_CR=1` or `2`; [EXACT.md](EXACT.md)). `tests/build_variants.sh cr` |

`tests/build_variants.sh` makes the builds the tests need ([TESTS.md](TESTS.md#test-builds)).

## A new Radiance release

The plugins work with one Radiance version only. [ABI-REBASE.md](ABI-REBASE.md) has the steps for moving them to another.

## Repository layout

| path | holds |
|---|---|
| `plugins/` | the plugins |
| `vendor/libquant/` | block-plane code adapted from Radiance |
| `sdk/Containerfile` | the build image |
| `LICENSES/` | the licence texts of copied code, one file a licence ([third_party/THIRD_PARTY.md](../third_party/THIRD_PARTY.md)) |
| `serve/` | serve configs; `coder-default.yaml` and `coder-default.env` are the default, `flash-next-iq3s.yaml` Flash-Next's, `hy41-flash-*.yaml` Hy4.1-flash's |
| `tools/` | build, pack, serve and bench scripts, and the conversion helpers |
| `tests/` | the checks and benches ([docs/TESTS.md](TESTS.md)) |
| `benchmark/` | BetterBench results |
| `docs/` | [the map of every page](README.md) |
| `tools/ab/`, `tools/profile/`, `tools/card.sh` | served A/Bs; traces and registers; the queue for the graphics card |
| `checks.toml` | the checks a release must pass |
| `sources.toml` | where each copied file comes from (`sources.schema.json` is its format) |
| `streams.toml` | the publisher's files each pack is built from, pinned by revision and checksum |
| `rewrites.toml` | GGUF tensors allowed to be stored in another format: none |
| `mined.toml` | outside projects read for ideas, and what each gave |
| `exports.map` | the symbols a plugin shows to Radiance |

## An image with the plugins in it

From a clone, pointing at an unpacked release:

```
podman build -f Dockerfile.overlay -t gguf-on-radiance:2.14.0 path/to/gguf-on-radiance-*-gfx1201/
```

Run that image with the front page's command, without `--env-file`, `-e RADIANCE_HOME` and the `/plugins` mount. The config, the model and the cache
still need mounting.
