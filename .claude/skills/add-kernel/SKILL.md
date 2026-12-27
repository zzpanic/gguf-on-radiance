---
name: add-kernel
description: Write, change or extend a GPU kernel in plugins/g4r_kernels - a new GGUF block type, a new K or N, more token rows, or a faster form. Use when a tensor type has no kernel, a shape falls back to a slow path, or a profile shows one kernel far from its floor.
---

# Add or change a kernel

Read `docs/NEW-KERNELS.md` first, and search for the idea (`find-prior-work`). To try a faster form of a kernel that exists, start with `try-kernel-form`.

1. **Is it needed?** Stock Radiance may serve the type, or it may convert without loss to one that is served. For a speed change, work out
   the kernel's floor and the time a step it could save. Under 0.1 ms a step: stop.
   **The first kernel for a type is the most exact one:** the GGUF's own values, summed as exactly as the kernel can, rounded once. It is what every faster form is measured against, and it stays: a
   place that can't stand a faster form keeps it. List the places the kernel will serve before writing the second form; they may not all want it (KL.md, Each place's tolerance).
2. **Batch the edits.** Any edit under `plugins/` invalidates saved release kernels, and a full build takes 40 minutes or more.
3. **The usual places for a new type:** block layout and device decoder (`g4r_dev.h`, `g4r_grids.h`), rows and int8 dot (`g4r_kernels.hip`,
   `g4r_i8_body.inc`), matrix cores for prompts (`g4r_wmma.hip`), shape limits (`g4r_shapes.h`), the host-side type tables in
   `g4r_kernels.hip` (`kGgTypes` for `gg_type`, `gg_tab_bytes`) and the dispatch switches it calls from, registration (`g4r_plugin.cpp`),
   the importer (`plugins/ggufimport`), stubs for conversion (`tests/stub_kernels.cpp`), and the tests' type lists. A type missing from
   any of these is `RAD_E_DTYPE` at runtime: `launch refused` in its `so_tests` gate, invisible on a served model (NEW-KERNELS.md,
   section 4).
4. **CPU first:** `tests/decoder_check.sh` and `tests/host_check.sh` against llama.cpp.
5. **Apply section 3** (what won) where the shape allows it, and note each item that doesn't apply and why.
6. **Build into a new directory,** then `tests/chain_check.sh PLUGIN.so`. Spills or a missing cache flush: fix before using the card.
7. **On the card, right first:** build with `tests/so_tests.sh`, then `SO=PLUGIN.so tests/so_tests.sh wmma_check TYPE`
   (`G4R_CASE_NK=NxK` for another model's shape), then `rows_check`. Forms meant to be identical must print the same checksum, and so
   must every type you didn't touch.
8. **Then time it:** `moe_bench` or `gemv_bench` at the model's real N, K and rows, against the old form and the floor.
9. **Then serve it** (section 8, step 3). The server decides. A form with other last bits also needs `tools/tolerance.sh` at each of its places, then `score-accuracy`.
10. **Write it down either way.** If it lost, record it in `docs/attempts/` and take the code out.
