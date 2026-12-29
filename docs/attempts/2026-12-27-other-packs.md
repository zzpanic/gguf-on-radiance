# 27 December 2026: the Coder's forms for IQ2_XS, Q2_0 and IQ3_XXS

Branch `claude/project-thread-s79dai`, from `final-20261226` (`67c2e66`), Radiance 2.13.0. Written and checked in the cloud: compiled with
`tools/devcc.sh` (clang 20, stand-in headers), run on the CPU by `tests/emu_check.py`. **No card, no SDK build, nothing served or scored.**
The figures marked *est.* are worked out from the Coder's measurements; they are what to look for, not results.

## What the three packs lacked, and what was written (27 Dec)

Outcome: Five switches written, all off by default; four keep the bits, `G4R_GV_I8X` rounds. Checked on the CPU; not built in the SDK or timed

Every switch the Coder serves is already on for all four other packs (`tools/serve_default.sh` hands them `serve/coder-default.env`). What
they lacked was coverage: three of the Coder's forms stopped at the Coder's own types.

| Switch | What it adds | Bits | Packs it is for | est. at one request |
|---|---|---|---|---|
| `G4R_GV_I8X=TYPES` | `G4R_GV_I8`'s int8 inputs for dense iq4_xs, iq4_nl, q3_K, q2_0, iq3_s | rounds the inputs, weights exact | IQ2_XS 1,373 MiB, Q2_0 963, IQ3_XXS 534 | 0.15-1.0 ms (the Coder: 0.47 ms on 1,814 MiB, and the iq4 rows run further from their floor) |
| `G4R_GV_HOLDX=1` | `G4R_GV_HOLD` also for q3_K, q2_0, iq3_s | same | Q2_0, IQ2_XS, IQ3_XXS | 0.1-0.3, or a loss: two rows take 153-194 VGPRs |
| `G4R_GV_UNI=1` | now also the DOTX types' pair-form rows | same | all three, at three or more token rows | small |
| `G4R_WM_NOPF_TYPES=a,b` | `G4R_WM_PREFETCH=0` for iq1_m, q2_0, q3_K, iq4_nl, iq4_xs prompts | same | Q2_0, IQ2_XS prompts | 2-4 % of those kernels (the Coder's bench) |
| `G4R_I8_XXS=iq3_xxs`, `=iq2_xxs` | hands one xxs type back to stock's kernels | stock's | IQ3_XXS, IQ2_XS: re-time our iq2_xxs against stock's | either sign |

**Checks done:**

- `tests/emu_check.py` (made to compile again: four names had been added to the kernels since it last did) runs every new kernel on the CPU.
  The hold rows give the exact kernel's bits for all eight hold types at K 256, 2560 and 3072, one and two token rows, two and four rows a wave.
  The int8 rows of all eight int8 types (q4_K, q5_K, q6_K, iq4_xs, iq4_nl, q3_K, q2_0, iq3_s) agree with a double-precision sum of the decoded
  weights and the activations rounded as `gg_stage_i8` rounds them, to 0.9-1.5e-7 of the rms output, at 1 to 4 token rows, 8 and 16 waves, with
  and without the fence. Planted mistakes (a dropped sign, one wrong codebook byte) show as 8e-2 to 1.0, so the check can fail.
- **The Coder's served kernels are unchanged:** the q4_K, q5_K and q6_K int8 rows and every prompt kernel compile to the same instructions as
  `67c2e66`'s (compared kernel by kernel). A first version passed the CPU check but changed the q5_K one-row int8 kernel by 7 instructions, from
  an unused argument; the new types got a function of their own. The whole file compiled before and after: 1,120 shared kernels, all the
  same instructions (`tools/profile/s_compare.py`); 138 new.
- The cloud compiler spills the existing q4_K hold rows at two token rows (144 VGPRs, 30-43 spilled), before and after this change. If the SDK's
  does too, `G4R_GV_HOLD=2` loses on q4_K whatever the new types do.
- All 90 new int8 and 48 new hold kernels compile with no spills (cloud compiler). The int8 rows take 56-102 VGPRs (q2_0 56-85, iq3_s 58-93,
  iq4_nl 60-86, iq4_xs 62-88, q3_K 66-102), as the K-quants' do. The new hold rows take 92-135 at one token row and 153-194 at two: 7-9 waves a
  SIMD where the exact form keeps 15-16, so `G4R_GV_HOLDX` may well lose at two rows.

**Not checked:** the SDK build (`g4r_plugin.cpp` can't be compiled in the cloud: `G4R_I8_XXS`'s row now takes its constraints through a pointer),
`tests/settings_check.py` on the built plugin, `tests/claims_check.sh`, any time on the card, any KL.

**Not written, and why:**

- **The 2-byte grid entry for iq2_xxs, iq2_xs, iq1_m.** These kernels follow their instruction count (SHORTCUTS.md, the expert table), and
  the grid read is one LDS instruction where the 2-byte form spends several on spreading codes. Its ceiling on IQ2_XS is about 0.1-0.2 ms (iq2_xxs
  at 86 % of memory speed, iq1_m at 73 %, 14 of 48 layers). `G4R_I8_BITS` (written) is the first to serve there.
- **Prompt expert kernels of our own for iq3_xxs and iq2_xxs** (they run on stock's): a new matrix-core kernel, days of work. Time the prompts first.
- **Expert copies from RAM:** nothing plugin-side is cheap. The levers are serve settings (below) and `G4R_TOPK` (written, rounds).

## Expert copies from system RAM: what is feasible (27 Dec)

Outcome: One exact setting to try, the KV pool's floor; the rest rounds or is Radiance's code

All three packs are larger than the card: their experts are about 33 (Q2_0), 36 (IQ2_XS) and 42 GiB (IQ3_XXS) against about 18 GiB of room
(the expert bytes a token row in OPTIMISING.md, times 512 experts and 48 layers, over 10). IQ3_XXS's step is about 4 ms longer than its kernels
explain, est.

- **The KV pool's floor (`flex: kv: min-tokens`, 131,072 in every shipped config).** What no request holds is lent to the experts, except this
  floor: at short context about 1.7 GiB of `i8` KV stays empty. 16,384 would lend about 1.5 GiB more, about 8 % more room on IQ3_XXS. The text
  is the same; a long request then pushes experts out as it grows. Measure with `G4R_ROUTE_LOG` and `tools/route_study.py --resident` before and
  after, and served.
- `gpu-headroom-mib` is 96 already; the dense weights, the output layer and the hyper-connections must stay on the card.
- `G4R_TOPK=9` or `8` (written, rounds): fewer experts a token, fewer copies. Scored per pack.
- A router that prefers experts on the card, and a second copy engine: Radiance's code (SHORTCUTS.md).

## Accuracy: what `G4R_GV_I8X` should cost (27 Dec)

Outcome: Expected about the Coder's `G4R_GV_I8` cost again per pack; iq4_xs scored alone first, because its int8 experts once failed

- **What rounds:** each dense input, once per step, to int8 with one scale a 32 values (relative error 0.5-0.8 % a dot, INJECTION.md). The
  weights don't. This is the Coder's `G4R_GV_I8` error on more rows: it cost KL +0.0008 on WikiText-2 for 1,814 MiB. Est. +0.0005 to +0.001
  for each pack's new rows, if their roles are the Coder's K-quant roles (qkv, gate, output projections). Which roles have which type in the
  three packs isn't recorded: `rad-info -v` on each pack settles it.
- **Risk:** `G4R_I8_XS` (int8 inputs for the Coder's one iq4_xs expert layer, layer 47) cost 0.055 KL on 22 Dec and was dropped without the
  cause found. The new dense kernel agrees with a double sum on the CPU, so a kernel mistake like that would show; a layer that can't take int8
  inputs would not. So iq4_xs is scored alone first (`G4R_GV_I8X=iq4_xs`), then each other type, then all.
- **How:** `tools/ab/accuracy.sh` on each pack (`MODEL`, `BASEYAML=serve/flash-next-PACK.yaml`), with arms for each type beside the harmless
  ones; `tests/kld_decode.py` for the written text against llama.cpp; KL compares only within one pack (KL.md). Off for the three packs until scored.
