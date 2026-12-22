# 21 December 2026: NemoChonk-Nano IQ2_XS

## Where it stopped

Outcome: Paused: its pack failed. The importer converts two `mxfp4` tensors, which is against the rules; they need a kernel

Kernels pass at its shapes (below). Its `mxfp4` experts are in [NEW-KERNELS.md](../NEW-KERNELS.md), Kernels still missing. The pack failed on 21 Dec: the importer turns the GGUF's two `mxfp4` expert
tensors into `q8_0`, and 37,613 blocks have scales below f16's range. **That conversion is wrong in principle: this repository serves
blocks as published and never rewrites weights.** To resume: serve those tensors as MXFP4 through Radiance's own MXFP4 expert
format (the same 32 values and power-of-two scale, bytes reordered only, checked bit for bit against the GGUF's decode); the model plugin
may need its expert format chosen per tensor, not per layer. Then pack, then pass 0 starting with a KL score.

## The kernels at its shapes, and its ceiling

Outcome: Expert kernels are right and near their floor; dense layers read 72 % of the bytes. About 66 tok/s expected, not measured

**Ceiling, worked out from the pack plan, nothing measured.** One token reads about 4.86 GB on the card:

| Part | GB a token | Share |
|---|---|---|
| Dense layers (int8, from Mistral's release) | 3.50 | 72 % |
| Output layer (int8) | 0.82 | 17 % |
| Experts (10 of 512 a layer) | 0.54 | 11 % |

- At 640 GB/s that is **132 tok/s** without drafting, so about 66 at the half of peak the Coder reached. The one published single-card
  figure, for a different pack, is 64.9.
- **The expert kernels aren't the main lever** while experts are on the card: they read 11 % of the bytes.
- **Experts in system RAM may be.** If a fifth of expert reads came over PCIe, that alone would add about 9 ms to a token whose card
  reads take about 15.
- **So the first things to test are settings:** KV type, what else leaves the card, and draft depth. Smaller dense layers would cut the
  largest share and free about 1.7 GB for experts, but cost quality, so they need a KL comparison first.

Kernels:

**Measured, 21 Dec** (`moe_bench`, 10 random experts of 256, so colder than served; floor = 9.5 us + bytes / 540 GB/s):

| Kernel, int8, hold 3 | 1 token | floor | exact kernel | 4 tokens |
|---|---|---|---|---|
| down `iq2_xxs` | 28.5 us | 24.5 | 44.4 | 77 |
| down `iq2_xs` | 30.4 us | 26.4 | 47.6 | 82 |
| up `iq3_xxs` | 39.3 us | 31.8 | 65.2 | 134 |
| up `iq2_xxs` | 36.9 us | 24.5 | 63.2 | - |
| up `iq2_xs` | 40.0 us | 26.4 | 64.0 | - |

All 56 expert launches of a token come to about **1.9 ms**, and reaching the floor everywhere would save under 0.4 ms. The up kernels hold most
of that, as the idle lanes suggest. Experts in VRAM aren't where NemoChonk's time goes.

Expert shapes: up K 768, N 4,096; down K 4,096, N 768. Types: `iq2_xxs`, `iq2_xs`, `iq3_xxs`, and `q8_0` for two layers' up.

| Item | State |
|---|---|
| Int8, loads together, chaining, scalar addresses | in; the down kernel's scalar addresses only with hold 3 |
| Right answers | all three types match llama.cpp at both shapes, 1 to 40 tokens (int8 error 0.41-0.42 %, as on the Coder); rows don't change with the number of tokens sharing a step, 1 to 4 (checked for three of the five shapes) |
| K 4,096 | new form works |
| Hold 1 or 3 | **hold 3**: 3-14 % faster, level for `iq2_xs` up |
| **Idle lanes in the up kernel** | **not covered.** K 768 is 24 units, so a wave uses 24 lanes of one pass out of three. The three-rows-a-wave form does this for `q2_0` and `iq4_nl` only. First kernel change to try |
| Passes of 4 rows | built, off; the draft head is made for depth 3, so a step has 4 rows. To be tested |
| `q8_0` up in two layers | Radiance's exact kernel, no int8 form; 2 of 56 tensors |
| Prompts | matrix cores for all its types, ours or Radiance's; not timed |
| Hyper-connections | not applicable: Radiance's own wide-residual kernels |
| Merging relu2 into the expert kernels | not tried; last, see section 6 |
| Draft depth 0 to 3 | to be measured |
