---
name: add-model
description: Bring a new model, or a new GGUF build of a served one, to this repository - list its tensor types, find missing kernels, import, pack, serve and prove it. Use for "add support for X", "can we run this GGUF", a new quant of Flash-Next or NemoChonk, or sizing whether a model fits one 32 GB card.
---

# Add a model or a GGUF build

This is pass 0 and 1 of `docs/OPTIMISING.md`. Don't tune anything yet.

1. **Is it worth doing?** Does stock Radiance, or a published pack, already run it on one R9700? Then say so and stop.
2. **Does it fit?** Dense weights and output layer on the card, plus KV; experts may spill to system RAM. Work out bytes read a token and the
   ceiling (`docs/NEW-KERNELS.md` section 1). Give the numbers before downloading anything large, and ask before a large download.
3. **List the types.** From the GGUF header only (`tools/gguflib.py`): for each quantised tensor, block type, K, N, layers. Compare with
   `g4r_i8_has` and `g4r_wm_ok` in `plugins/g4r_kernels`, the quiet limits (section 4), and what Radiance serves itself.
4. **Missing a type or shape?** Use the `add-kernel` skill, then come back.
5. **Import and model plugin.** Tensor names and shapes go in `plugins/ggufimport`. Start the model plugin from Radiance's own for that
   architecture, changing only what the GGUF needs. Copy Radiance files with `tools/manifest.py import`, never by hand, then `modified FILE CHANGE` once you change one; it writes `third_party/THIRD_PARTY.md`'s row.
6. **Plan before packing:** `PACK_PLAN=1` with the pack script stops before anything is written. Every tensor must have a kernel or a stated
   fallback.
7. **Pack, then check:** `tools/check_pack.py` (no empty weights). Keep the pack on an SSD.
8. **Serve and prove it:** a config in `serve/` with one request and no drafts, then short prompts with known answers, then a code hidden in a
   near-full-context prompt.
9. **Quality:** KL against the original if a reference exists (`docs/KL.md`). If there is none, write down that it wasn't measured.

Finished when pass 0 in `docs/OPTIMISING.md` is, and the model has a column in its last table. Next: `map-accuracy`, then the `tune-model` skill.
