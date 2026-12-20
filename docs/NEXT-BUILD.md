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
| The Radiance 2.11.0 move (`docs/ABI-REBASE.md`), including `update --same` and the draft head's norm | every check there ticked |
| A pack check that rebuilds every GGUF tensor from the pack and compares its bytes with the GGUF (as redgum checks its conversion) | a pack that changed any weight can't pass |
| A release check that `tools/package.sh` enforces: each test's result saved with the build's fingerprint | packaging refuses a missing or failed result, warns on a missing KL score |
| Rename to `g4r` (`G4R_*` settings, old `Q4G_*` still read) | its own commit, checksums unchanged |

Each item is its own commit. No served config changes without the maintainer's approval.

## 2. One speed pass, per docs/OPTIMISING.md

On the model chosen for it, starting from pass 0: right output, and a KL score or a written reason why there isn't one. The card has
to be free: no pass runs while another job uses it.

## Paused: NemoChonk-Nano

Kernels pass at its shapes (`docs/NEW-KERNELS.md`). The pack failed on 21 Dec: the importer turns the GGUF's two `mxfp4` expert
tensors into `q8_0`, and 37,613 blocks have scales below f16's range. **That conversion is wrong in principle: this repository serves
blocks as published and never rewrites weights.** To resume: serve those tensors as MXFP4 through Radiance's own MXFP4 expert
format (the same 32 values and power-of-two scale, bytes reordered only, checked bit for bit against the GGUF's decode); the model plugin
may need its expert format chosen per tensor, not per layer. Then pack, then pass 0 starting with a KL score.
