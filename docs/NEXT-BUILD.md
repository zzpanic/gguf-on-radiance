# The next build: infrastructure, then one speed pass

Decided 21 December 2026. v0.1.4 (Flash-Next's three new builds, Radiance 2.10.1) ships first, from its saved kernels, unchanged.
This build comes after it. NemoChonk-Nano is paused until this build is done: see the last section.

## 1. Infrastructure

In this order: each makes the next safer.

| Item | Done when |
|---|---|
| Study radiance-ktq's release tools and its kernel plugins that only add kernels | notes on what to copy, what to skip |
| `THIRD_PARTY.md`'s tables written by `tools/manifest.py` from `sources.toml` (licence and change note an entry) | the page can't disagree with the manifest |
| Drop copied Radiance files our plugin doesn't need, where stock `libr4d` serves the same kernel | `tools/manifest.py check` passes with fewer copies |
| Take switched-off experiments out of the source (`docs/attempts/` keeps the record) | fewer kernels compiled; build time measured before and after |
| The Radiance 2.12.0 move (`docs/ABI-REBASE.md`), including `update --same` and the draft head's norm | every check there ticked |
| A pack check that rebuilds every GGUF tensor from the pack and compares its bytes with the GGUF (as redgum checks its conversion) | a pack that changed any weight can't pass |
| A release check that `tools/package.sh` enforces: each test's result saved with the build's fingerprint | packaging refuses a missing or failed result, warns on a missing KL score |
| Rename to `g4r` (`G4R_*` settings, old `Q4G_*` still read) | its own commit, checksums unchanged |

Each item is its own commit. No served config changes without the maintainer's approval.

## Kernels to write

Packs that the checks stop because no kernel reads a tensor in its GGUF type. Each needs a kernel that reads the GGUF's own
encoding, not a conversion: stock Radiance's only where it is the bit-exact same encoding, ours where none is. Until then the
check stays a hard failure, and the pack round trip fails any tensor stored in another type or format.

Storing a tensor in another format instead is the exception in `AGENTS.md`: only with the maintainer's explicit permission
for that model and tensor type, as an entry in `rewrites.toml`. An `exact` entry is a format of the same width in which every value
decodes to the same number. A `lossy` entry trades a small loss of precision for a format the R9700 runs faster, and needs
a KL score with and without it, a served speed gain and its own commit. The round trip checks each against its entry.

| What | Stopped by | Stock Radiance |
|---|---|---|
| Flash-Next Q2_0: `blk.1.ple_key.weight` is `q2_0` | `tools/skeleton.py` | No `q2_0` kernel in the copied `r4d.h`. Our libquant packs and unpacks `q2_0` planes, so the pack can hold the blocks; the n-gram path needs a GEMM that reads them |
| NemoChonk-Nano: two `mxfp4` expert tensors | `ggufimport` | Stock has an OCP MXFP4 expert format (`mxfp4a8`: e2m1 codes, an e8m0 scale per 32) and its GEMMs, prompt and decode (`r4d.h`). Same codes, values, block of 32 and scale byte as ggml's `mxfp4`, with the values in another order, but the two decode differently at a scale byte of 255 (ggml 2^127, OCP NaN) and at code 8 (ggml +0, OCP -0), so it is not the same encoding (read in radiance-ktq's copy of libquant): using it would need an `exact` entry in `rewrites.toml`, and the round trip would need to decode both formats. Check against a 2.11.0 clone that its libquant packs ggml's `mxfp4` blocks; the model plugin may need its expert format chosen per tensor |
| Floats kept in their GGUF type where the GGUF stores f32 or f16 and the arch read bf16: router weight and bias, shared-expert gate, `ssm_conv1d`, `ssm_alpha`/`ssm_beta`, `ple_conv`, and `token_embd`/`output` when float | Radiance at load, naming the weight | Norms already read f32. The router GEMM reads bf16 weights only in the kernels seen here; a 2.11.0 clone says what else reads f32. `tools/skeleton.py` prints which leaves are f32 or f16 in each GGUF |
| The vision tower's f32 tensors in the mmproj | the round trip | The tower is stock (`arch/common/rad_block_vit.h`): check in a 2.11.0 clone which types it declares |

## 2. One speed pass, per docs/OPTIMISING.md

On the model chosen for it, starting from pass 0: right output, and a KL score or a written reason why there isn't one. The card has
to be free: no pass runs while another job uses it.

## Paused: NemoChonk-Nano

Kernels pass at its shapes (`docs/NEW-KERNELS.md`). Its `mxfp4` experts are in Kernels to write, above. The pack failed on 21 Dec: the importer turns the GGUF's two `mxfp4` expert
tensors into `q8_0`, and 37,613 blocks have scales below f16's range. **That conversion is wrong in principle: this repository serves
blocks as published and never rewrites weights.** To resume: serve those tensors as MXFP4 through Radiance's own MXFP4 expert
format (the same 32 values and power-of-two scale, bytes reordered only, checked bit for bit against the GGUF's decode); the model plugin
may need its expert format chosen per tensor, not per layer. Then pack, then pass 0 starting with a KL score.
