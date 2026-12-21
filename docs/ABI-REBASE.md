# Moving the plugins to a new Radiance

What to do when Radiance releases a version, written from the 2.10.1 to 2.11.0 move (plugin ABI 51 to 52, December 2026).
That move isn't finished: the last section says what is left.
What to tune again afterwards is in [OPTIMISING.md](OPTIMISING.md).

## What the ABI check does and doesn't tell you

- Radiance refuses a plugin whose ABI number, or layout fingerprint, isn't exactly its own (`abi/rad_abi.h`). So **every ABI change needs a
  rebuild**, even when nothing we use changed, and one binary never serves two ABIs.
- In this move the number went up for audio, cross-attention and image-filter fields that we don't use. **All our plugins compiled with no
  code change.** The operations we serve (`moe_gemm_ggml`, `gemm_nt_ggml`, `logits_gemm_ggml`, `embed_lookup_ggml`) have the same
  schemas in both versions.
- **Compiling proves little.** We carry copies of Radiance files, and nothing warns us when the originals are fixed. That is where the work is.

## Steps

1. **Read the interface changes.** In a Radiance clone:
   `git fetch --depth 1 origin tag OLD tag NEW`, then `git diff OLD NEW -- abi`. Look for changes to structs we fill in and to the
   operations above. Radiance checks our schemas against its own when it loads a plugin.
2. **Check our copies:** `tools/upstream_diff.sh RADIANCE_CLONE NEW` (it reads `sources.toml`, the list of every copied file and its base). It takes seconds and lists, for each copied file, what upstream
   changed since *the version we copied*. Those differ: some files are from 2.9.0 and some from 2.10.0.
   - `same` and 0 lines: nothing to do.
   - `same` with changes: take the new file.
   - `edited` with changes: read the patch (`tools/upstream_diff.sh CLONE NEW FILE`) and port it by hand.
   - `GONE or moved`: find where it went before going on.

   Sort each change into **fix**, **speed**, **new model** or **not ours**. Fixes first. `sources.toml` is written only by
   `tools/manifest.py`:
   - `update CLONE NEW --same` takes the new bytes of every unchanged copy and moves its base.
   - A changed copy is ported by hand (`upstream CLONE NEW FILE` gives the patch), then `rebased FILE NEW`.
   - `import CLONE NEW PATH FILE` brings in a new file; `modified FILE` records that we changed it and adds its MODIFIED line.

   Each of these rewrites `THIRD_PARTY.md`'s tables; `change FILE TEXT` rewords what a port changed. `tools/manifest.py check --radiance CLONE`
   says when the files, the manifest and that page disagree.
3. **Look for work we no longer need.** If Radiance now serves a block type or has the fix, drop ours, or check that ours is still faster.
4. **Make the SDK image** from the new runtime image (`sdk/Containerfile`), and build into a new directory. **Never build over saved release
   kernels.** Any edit under `plugins/`, `vendor/`, `CMakeLists.txt`, `exports.map` or `tests/stub_kernels.cpp` means a 40-minute build.
   The model plugins alone are quick.
5. **Test in this order,** cheapest first:
   1. `tests/chain_check.sh PLUGIN.so`: no card, about a minute.
   2. `tests/so_tests.sh`: answers against llama.cpp, then rows against step size. Compare checksums with the old build: the kernels we
      didn't change must give the same ones.
   3. Serve each model with its usual pack and config. Same prompts, greedy, old version against new: text, **draft acceptance**, speed,
      and one full-length prompt.
   4. Check that old packs still load. If not, that is a change to announce.
6. **Change the version:** `tools/manifest.py set-radiance CLONE NEW` reads the version, commit and ABI from the clone; `tools/package.sh`
   reads them from the manifest. Then
   `tools/manifest.py check` lists every other file that still names the old version as something to run, and leaves records
   ("measured on 2.10.1") alone. The places it will find:
   - Used by scripts: `sdk/Containerfile`, `tools/build.sh`, `tools/pack.sh`, `tools/convert.sh`, `tools/serve.sh`,
     `Dockerfile.overlay`, and the tests' `radiance-sdk` tag.
   - Easily missed: `tools/package.sh` (version, commit **and** ABI number), and the `engine_version` notes in `tools/measure.sh` and
     `tools/bench_default.sh`.
   - Docs: `README.md`, `docs/BUILD.md`, `THIRD_PARTY.md`, `CHANGELOG.md`, the release notes.

7. **Keep the old launcher, plugins and cache directories** until the new ones have served for a while. Use new cache directories.

## Traps

- **A model fix can be silent.** 2.11.0 changed one line in the draft head: its input is normalised as one wide row, not one part at a time.
  Both forms load, and tests of the single operation pass either way; upstream's own comment says only the acceptance rate tells them apart.
- **A kernel can be missing for one path only.** On 2.10.1 the test host's Qwen4-35B passed `--check` and then didn't start, because a new
  merged operation had no kernel for its weights. Start the model; don't trust `--check`.
- **Radiance's own kernels change too.** It serves some types for us (`iq2_xxs` and `iq3_xxs` prompts, for example), so speed and output can move with
  no change in our code.
- **Don't mix the move with anything else.** Renames and new kernels go in separate commits, after the checksums match.

## State of the 2.11.0 move (21 December 2026)

Compared with 2.11.0, all but seven of the files we copied before it have no upstream changes. Those seven are below. (An eighth,
`r4d_ggml_wmma.hip`, was one of six copies that nothing here compiled; they were dropped on 21 December, and stock `libr4d` serves them.)

| Our file | Upstream since our copy | To do |
|---|---|---|
| `qwen4exp_gguf/rad_block_mtp_hc.h` | +7 -5 | **Ported, not measured:** `ngroup = 1`, the draft head's norm over the whole row; `G4R_MTP_GROUPED_NORM=1` gives the old grouped norm on the same build. Ported from this page's description, without upstream's patch: read it (`tools/manifest.py upstream CLONE v2.11.0 FILE`), port the rest of its lines if any, then `rebased FILE v2.11.0`. Then measure acceptance with and without the switch |
| `qwen4exp_gguf/arch/rad_block_attn_gated_q.h` | +5 -1 | **Ported, base now 2.11.0:** a single-sequence prefill whose reach the covered window holds (`covered_prefill`) no longer takes the ring-bound path |
| `qwen4exp_gguf/arch/rad_block_moe_q.h` | +354 -38 | **Ported, base now 2.11.0:** the file is 2.11.0's with our GGUF changes put back (split shared gate and up, `report_experts`). Upstream's new paths (the BF16 sigmoid router's merged launch, the fused i8a8h and MXFP4 gate_up, the relu^2 clamp, calibration row samples) serve formats and routers that these models don't use |
| `g4r_kernels/g4r_hc.hip` | +1022 -277 since 2.9.0 | Read for fixes to the decode path we kept; most will be forms we left out |
| `g4r_kernels/g4r_kernels.hip` | +158 -28 since 2.9.0 | Two speed ideas: the last 8 units of four rows in one step (fills idle lanes), and sign bits without a second table read in the `iq2_xxs` prompt kernel |
| `g4r_kernels/r4d.h`, `r4d_plugin.h` | +31 -4, +35 | Take them: declarations only |

- [x] SDK image for 2.11.0; new kernels' answers correct on the card at NemoChonk's shapes
- [ ] All plugins compile against 2.11.0's headers: not confirmed since the 21 December changes, which were checked against a
      stand-in header only. One of them (`g4r_float_types.h`, an unqualified `decl_w`) didn't compile; it is fixed, and a full
      build is needed to confirm the rest
- [ ] Port the table above: the three arch headers are ported (two rebased on 2.11.0; `rad_block_mtp_hc.h` waits on upstream's patch); the four `g4r_kernels` rows need a clone
- [ ] `so_tests.sh` for every type the Flash-Next builds use, checksums against v0.1.4's kernels
- [ ] Flash-Next and the Coder served on 2.11.0 against 2.10.1
- [x] `sources.toml` says 2.11.0; `tools/package.sh` reads it
- [ ] `tools/manifest.py update CLONE v2.11.0 --same` (r4d.h and r4d_plugin.h take upstream's changes), then a build and tests
- [x] Generate `THIRD_PARTY.md`'s tables from `sources.toml` (licence and change note per entry): `tools/manifest.py render`, and `check`
      fails when the page and the manifest differ
- [x] `tools/manifest.py check` passes (without a clone; `--radiance CLONE` also compares the `same` copies), and the `engine_version` notes in `tools/measure.sh` and `tools/bench_default.sh` say 2.11.0
- [x] Every config in `serve/` passes 2.11.0's `radiance --config FILE --check`
- [x] Take out the switched-off experiments, as its own commit
- [ ] Rename to `g4r`, as its own commit
- [ ] Remove this page's import from `AGENTS.md`
