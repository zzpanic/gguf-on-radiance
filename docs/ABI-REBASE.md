# Moving the plugins to a new Radiance

What to do when Radiance releases a version. The examples are from the moves to 2.11.0 and 2.12.0
(file by file in the [worklog](worklog/) of 21 and 22 December).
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
2. **Check our copies:** `python3 -I tools/manifest.py upstream RADIANCE_CLONE NEW` (it reads `sources.toml`, the list of every copied file and its base). It takes seconds and lists, for each copied file, what upstream
   changed since *the version we copied*. Those differ: some files are from 2.9.0 and some from 2.10.0.
   - `same` and 0 lines: nothing to do.
   - `same` with changes: take the new file.
   - `edited` with changes: read the patch (`python3 -I tools/manifest.py upstream CLONE NEW FILE`) and port it by hand.
   - `GONE or moved`: find where it went before going on.

   Sort each change into **fix**, **speed**, **new model** or **not ours**. Fixes first. `sources.toml` is written only by
   `tools/manifest.py`:
   - `update CLONE NEW --same` takes the new bytes of every unchanged copy and moves its base.
   - A changed copy is ported by hand (`upstream CLONE NEW FILE` gives the patch), then `rebased FILE NEW`.
   - `import CLONE NEW PATH FILE` brings in a new file; `modified FILE` records that we changed it and adds its MODIFIED line.

   Each of these rewrites `third_party/THIRD_PARTY.md`'s tables; `change FILE TEXT` rewords what a port changed. `tools/manifest.py check --radiance CLONE`
   says when the files, the manifest and that page disagree.
3. **Look for work we no longer need.** If Radiance now serves a block type or has the fix, drop ours, or check that ours is still faster.
4. **Make the SDK image** from the new runtime image (`sdk/Containerfile`), and build into a new directory. **Never build over saved release
   kernels.** Any edit under `plugins/`, `vendor/`, `CMakeLists.txt`, `exports.map` or `tests/stub_kernels.cpp` means a 40-minute build.
   The model plugins alone are quick.
5. **Test in this order,** cheapest first:
   1. `tests/chain_check.sh PLUGIN.so`: no card, about a minute. Then `tests/claims_check.sh PLUGIN.so`: the rows the plugin
      claims with no switch set, against `tests/claims.expected` (a claim moved is a served change no checksum shows).
   2. `tests/so_tests.sh`: answers against llama.cpp, then rows against step size. Compare checksums with the old build: the kernels we
      didn't change must give the same ones.
   3. Serve each model with its usual pack and config. Same prompts, greedy, old version against new: text, **draft acceptance**, speed,
      and one full-length prompt.
   4. Check that old packs still load. If not, that is a change to announce.
6. **Change the version:** `tools/manifest.py set-radiance CLONE NEW` reads the version, commit and ABI from the clone; `tools/package.sh`
   reads them from the manifest. Then
   copy the new version's `NOTICE` over `third_party/NOTICE.radiance`, and add the version to `NOTICE`. Then
   `tools/manifest.py check` lists every other file that still names the old version as something to run, and leaves records
   ("measured on 2.10.1") alone. The places it will find:
   - Used by scripts: `sdk/Containerfile`, `tools/build.sh`, `tools/pack.sh`, `tools/serve.sh`,
     `Dockerfile.overlay`, and the tests' `radiance-sdk` tag.
   - Easily missed: `tools/package.sh` (version, commit **and** ABI number), and the `engine_version` notes in `tools/measure.sh` and
     `tools/bench_default.sh`.
   - Docs: `README.md`, `docs/BUILD.md`, `third_party/THIRD_PARTY.md`, `CHANGELOG.md`, the release notes.

7. **Keep the old launcher, plugins and cache directories** until the new ones have served for a while. Use new cache directories.

## Traps

- **A model fix can be silent.** 2.11.0 changed one line in the draft head: its input is normalised as one wide row, not one part at a time.
  Both forms load, and tests of the single operation pass either way; upstream's own comment says only the acceptance rate tells them apart.
- **A kernel can be missing for one path only.** On 2.10.1 the test host's Qwen4-35B passed `--check` and then didn't start, because a new
  merged operation had no kernel for its weights. Start the model; don't trust `--check`.
- **Radiance's own kernels change too.** It serves some types for us (`iq2_xxs` and `iq3_xxs` prompts, for example), so speed and output can move with
  no change in our code.
- **Upstream's new forms are told apart by what they aren't.** On 2.14.0 "not `bf16` and not rotated" meant its new 4-bit experts, and let our GGUF blocks through: the engine loaded, then ended at the first question.
  In each ported file, search the new conditions on the weight's form for one that doesn't name `expert_ggml`.
- **Don't mix the move with anything else.** Renames and new kernels go in separate commits, after the checksums match.
