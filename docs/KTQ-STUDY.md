# radiance-ktq: what to copy, what to skip

Item 1 of [NEXT-BUILD.md](NEXT-BUILD.md). Read 21 December 2026 from [radiance-ktq](https://codeberg.org/keptn42/radiance-ktq)
at `3470b1c` (release `ktq-2.11.0-r0.7.2`, 20 Dec 2026), through a private snapshot because Codeberg was out of reach. `mined.toml` still
says `aa26e62`; run `tools/mined.py read radiance-ktq 3470b1c` from a machine that reaches Codeberg. **Nothing was copied, built or run.**
Every judgement here is from reading the source.

## Licence and what citing needs

All of radiance-ktq is Apache-2.0. Each file carries `SPDX-License-Identifier: Apache-2.0` and one or more `SPDX-FileCopyrightText`
lines. The tools are `Copyright 2026 keptn42`, except:

- `tools/chain_scalar_audit_oot.py`: Deadcode and the radiance contributors, and keptn42 ("Derived from StillDeadcode/radiance
  tests/chain_scalar_audit.py").
- `tools/ktq_level_stamp.py`, `tools/ktq_recipe_check.py`: Hero422 and keptn42.
- Kernel plugins: keptn42, plus Deadcode, Code000, eddie168, C_Tamas and others file by file.

Their `NOTICE` asks that any redistribution of their files, changed or not, keep that NOTICE and each file's SPDX lines (Apache-2.0
section 4(d)). So **copying or adapting one file** needs, before the commit that adds it:

1. The file keeps its SPDX lines and gets our `MODIFIED` line under them, saying what changed.
2. `NOTICE.radiance-ktq`: their NOTICE, whole (it is one page), the way `NOTICE.radiance` carries Radiance's.
3. A line in our `NOTICE` naming radiance-ktq, and a row in `THIRD_PARTY.md`. Its sentence "Nothing is taken from radiance-ktq" goes.
4. An entry in `sources.toml`. **The schema can't hold one yet:** `from` allows only `radiance` and `llama.cpp`, and `base` must be a
   `vX.Y.Z` tag, while radiance-ktq's tags are `ktq-2.11.0-r0.7.2`. `tools/manifest.py check` also compares `same` copies only against a
   Radiance clone. Item 2 should add `from = "radiance-ktq"` with a commit as its base, and a second clone to compare against.

**Taking an idea** (no code) needs what we already do: the source and commit in the doc or comment, and `took` in `mined.toml`.

## Release, check and gate tools

`tools/` holds 23 scripts, Python standard library and bash only, each with its own tests in `tools/tests/`. They fall into four groups.

### The release check (item 7)

| Tool | What it does | Here | Verdict |
|---|---|---|---|
| `check_release_ready.py` | Runs every gate in turn and writes one list of `{name, ok, detail}`: version sync, configs, the release's CHANGELOG section (heading, contributors, link, ASCII only), privacy lint, upstream risk level, tarball against its `.sha256`, `plugin-manifest.json`, the gate report (`overall_pass`, each stage `PASS`, its sha256 equal to the tarball's), and CI and milestone state on Codeberg | The shape item 7 needs | **Adapt.** Keep the list of checks with a verdict and a reason each, and the report tied to a hash. Change: tie results to `tools/source_id.sh`, not the tarball, since our tests run before packaging. Our notes file (`docs/releases/vX.Y.Z.md`) takes the CHANGELOG check's place: it must name the Radiance version, what was checked and what wasn't, and say when KL is missing (a warning, as item 7 says). Drop the Codeberg CI and milestone checks: we have no CI, and publishing is the maintainer's |
| `auto_release_gate.sh` | On the build host: pulls the stock image, takes `/opt/radiance` out of it, builds under a lock, packages, then runs the smoke test, ISA audit and notes draft side by side, and writes `GATE_REPORT_<ver>.json` | Most of it is `tools/build.sh` plus our tests | **Take the idea.** Two parts are worth having: the report as JSON (git commit, image, tarball name, size, sha256, each stage's status), and holding the lock only while it builds. One flaw to avoid: it writes the report only when every stage passed, so a failure leaves nothing behind. Ours should save every result, failed ones too, so packaging can say which one failed |
| `release_oot.sh` | The same chain without the lock or the ISA audit | Covered by the row above | Skip |
| `verify_oot.sh` | Builds everything, runs host tests, installs into a clean `RADIANCE_HOME`, checks every expected `.so` is there, runs `rad-info --plugins` with our plugins over stock and alone (fails on "ABI mismatch" or "failed to load"), runs `rad-schemas` over our kernel `.so` and all stock ones (must print `0 disagree`), the chain audit, and the spill audit; then builds each plugin alone | We have `tools/build.sh` and `tests/chain_check.sh`, and no `rad-info` or `rad-schemas` step in a test | **Adapt three steps** into item 7's list: the expected-plugins list, `rad-info --plugins` over stock (no GPU, seconds), and **`rad-schemas` against stock's kernels**. The last is new to us; see "Missing from our lists". Skip the per-plugin builds: our four plugins share one CMake and a 40-minute build |
| `smoke_docker_oot.sh` | Unpacks the release tarball and runs, on the stock image with `--network none`, both as root and as uid 1000, both bind-mounted and built through `Dockerfile.overlay`: `rad-info --plugins`, `rad-schemas`, `radiance --help` | `prepare-release` step 6 does this by hand ("unpack the result somewhere new and start a server") | **Adapt** for podman: the same four checks on the unpacked `dist/` tarball and through our `Dockerfile.overlay`. GPU-free, so it can run while the card is busy. Starting a server stays a manual step |
| `gpu_gate_oot.sh` | Runs GPU tests, the chain and spill audits, the smoke test and an optional output-parity hook, one stage after another into a JSONL file, then a JSON and Markdown report. Optional card lock (`status`, `acquire NAME REASON`, `release NAME`), forbidden ports and names, CPU pinning | Our rule "one job on the card at a time" is a rule, not a script | **Take the idea:** the stage-by-stage JSONL record (a stage that crashes still leaves the earlier ones), and a small card lock that our test and bench scripts take before touching the card. Skip TP, card lists and port ranges: one card |
| `package_release.sh` | Copies a fixed list of 21 `.so` files, refuses if one is missing, never bundles stock plugins, adds docs and licences, writes the tarball, its `.sha256` and the manifest | Ours copies `radiance_home` whole; it is already reproducible (sorted, fixed owner and time), theirs isn't | **Take two checks** into `tools/package.sh`: every plugin we ship is present, and no stock `.so` (`libr4d.so`, `libref.so`, `libquant.so` ...) is in the tarball. Keep our own packaging |
| `generate_plugin_manifest.py` | Writes and validates a `plugin-manifest.json` (schema 1) for keptn42's own installer `radup`: name, version, licence, Radiance version and ABI, and per asset its OS, CPU, GPU targets (`gfx1201` widened to `gfx1200`, `gfx12-generic`), size, sha256 and the plugins it provides | Ours writes its own manifest with each `.so`'s sha256 | **Skip the format** for now: `radup` is a design in their repo (`docs/designs/radup.md`), not something our users run. **Take `validate_manifest`'s idea**: the release check reads our manifest back and compares its version, Radiance version, ABI and hashes with `sources.toml` and the files |
| `create_draft_release.py` | Makes or updates a draft release on Codeberg, never published, never tagged | Publishing is the maintainer's decision | Skip |

### Checks on the machine code

| Tool | What it does | Here | Verdict |
|---|---|---|---|
| `chain_scalar_audit_oot.py` | Compiles each HIP unit to assembly from `compile_commands.json` and checks chained kernels for rules 1 and 2. Has `--self-test` over recorded fixtures | `tests/chain_check.py` already checks both rules, on the built `.so` rather than the source, which also sees what the compiler moved | **Take one idea: fixtures.** A few recorded disassembly snippets (a pass, a rule-1 fail, a rule-2 fail, the safe argument-segment load in `q4g_hc_read_fused_kernel`) and a `--self-test`, so a change to the checker can't quietly stop it failing. Skip the source-compile route |
| `spill_audit_oot.py` | Reads each kernel's AMDHSA notes with `llvm-readobj --notes` (`.vgpr_spill_count`, `.sgpr_spill_count`, `.private_segment_fixed_size`), counts `v_cmpx_eq_u64` waterfall loops per kernel, writes JSON; `--check`, `--check-scratch`, `--check-waterfall` fail on each | `chain_check.py` reports scratch by spotting `scratch_` instructions, and full registers; no waterfall count (NEW-KERNELS section 7 asks for one) | **Adapt.** Read the notes, which the compiler writes, instead of guessing from instructions; add the waterfall count. Report per kernel family, and fail only on kernels we serve: the `iq3_s` prompt kernels spill a few registers today, and that is known |
| `radisa_audit_oot.py` | Runs Code000's `radisa` over every `gfx1201` code object in parallel, caches results by object hash and tool version, and passes only with 0 errors, 0 incomplete kernels and every instruction decoded | NEW-KERNELS section 7 lists radisa as "not run here yet" | **Take the idea: run radisa as an outside tool, don't vendor it.** The wrapper is mostly parallelism and caching for their 3,470 kernels; we have far fewer, so `python3 -m radisa check` per code object is enough. Check radisa's own licence before copying anything of it. Needs LLVM 20 or later |

### Keeping up with Radiance (item 5 and every later move)

| Tool | What it does | Here | Verdict |
|---|---|---|---|
| `upstream_watch.py` | Every 30 minutes: newest Radiance tag and Docker tag against the target; diffs the two tags and grades the move LOW, MEDIUM or HIGH (HIGH: a copied file changed upstream, an ABI layout row removed from `abi/rad_abi_layout_rows.h`, or no readable `RAD_ABI_VERSION`; MEDIUM: ABI bump, any `abi/`, `arch/common/`, `libr4d/` or watched `arch/` file changed, or a config key not in their allowed list); opens an issue and a draft PR | `tools/manifest.py upstream` lists, per copy, what changed | **Adapt the grading**, not the watcher: `manifest.py upstream CLONE TAG` ends with one line, the level and its reasons, using the same rules with our watched paths (`arch/qwen4exp_fp8/`, `arch/mistrallarge5/`, `arch/common/`, `libr4d/`, `libquant/`, `abi/`). Skip the timer, issue and PR: the maintainer decides when to move |
| `bump_radiance_version.py` | `radiance-target.json` is the one record; `--check` finds every place that names the version or ABI (CMake, Dockerfiles, workflows, scripts) and `--version --abi` rewrites them all | `sources.toml` is our record; `manifest.py check` finds files that name another Radiance as current, but nothing rewrites them | **Take the idea** for item 5: `manifest.py set-radiance` could also rewrite the known places (`sdk/Containerfile`, `Dockerfile.overlay`, `CMakeLists.txt`, the image tags in `tests/` and `tools/`). Small; only if the 2.11.0 move shows it is worth it |
| `validate_ci_configs.py` | Checks every example YAML against the keys stock Radiance 2.11.0 accepts (model, server and memory keys, held as lists in the script), and the KTQ recipes | Nothing checks `serve/*.yaml` | **Adapt** for item 5: a list of 2.11.0's keys and a check of `serve/*.yaml` against it, so a renamed or dropped key fails on the CPU instead of at start-up. The same list feeds the grading above (a new key is MEDIUM) |

### Repository checks

| Tool | What it does | Verdict |
|---|---|---|
| `lint_repo.py` | Markdown links and anchors, ASCII only, an SPDX line in every source file, shell and Python syntax, and `--privacy`: a list of their own host names and mount paths | **Adapt `--privacy`** for AGENTS.md's last rule: home paths, private addresses, session links, and host names from an untracked local list, so the list itself stays private. Take the link check too. Skip SPDX on our own files and the ASCII rule: our files don't use them |
| `ci_change_filter.py` | Skips C++ jobs when only docs changed | Skip: `tools/source_id.sh` does this for builds, and we have no CI |
| `release_notes_draft.py` | Notes and a contributor list from the git log between two tags | Skip: our notes say what was checked and what wasn't, which a log can't |
| `check_pr_labels.py`, `decision_proxy.py`, `ktq_level_stamp.py`, `ktq_recipe_check.py` | PR labels; a proxy for one model; KTQ quant formats | Skip: nothing to do with GGUF or this repository |

Two pieces outside `tools/`:

- **`cmake/ktq_binary_ident.cpp.in`** puts a line in each `.so`'s `.comment` section: plugin name, Radiance version, ABI, git
  revision, copyright, licence. CI checks it is there. **Take the idea, with `tools/source_id.sh`'s hash in place of the git revision.**
  A git revision would change every `.so` at every commit, docs included, and break "checksums unchanged". The source hash changes only
  when the plugins' sources do, so a `.so` found anywhere says which sources made it. That is item 7's fingerprint, inside the binary. It
  edits `CMakeLists.txt`, so it goes in a batch with other build-invalidating edits (AGENTS.md).
- **`tools/tests/`**: unit tests for every tool, standard library only. We have none for `manifest.py`, `mined.py`, `package.sh` or
  `chain_check.py`. Item 7's check will be trusted to refuse a release; it needs a test that it does.

## Kernel plugins that only add kernels

radiance-ktq ships seven "delta" kernel plugins: `libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `libr4d_nemochonk`, `libr4d_bailing`,
`libr4d_hy4flash`, `libr4d_museglimmer`, `libr4d_ricursive`. Each loads in front of stock `libr4d` in `server: kernels:` and holds only
what stock doesn't serve.

### How they are built: adapt, for item 3

This is the pattern item 3 is after. Our `q4g_kernels.so` compiles 4,176 lines of stock `r4d_ds41_ggml.hip` and more besides.

- **Only what stock lacks.** Each README names what stock 2.11.0 already serves and says the plugin leaves it alone ("zero stock kernel
  overrides", "zero band overlap"). Where one does replace a stock row, it declares the stock op's exact schema at a higher priority
  (`libr4d_qwen4_prefill`: priority 250 on `attn_paged_gate_had_quant`).
- **`rad-schemas` reports `0 disagree`** over the plugin and every stock kernel library. This is the check that makes dropping our copies
  safe: a row of ours whose schema differs from stock's, or two rows that clash, fail it.
- **Host-only row tables.** `r4d_rows.cpp` and `r4d_shapes.cpp` include no HIP header, so a "schema probe" build (stub launches, no
  ROCm) runs `rad-schemas` on a CPU in seconds. Our `tests/stub_kernels.cpp` and `build/stub_home` are close to this already.
- **Claim test.** A host program `dlopen`s the `.so` and checks the ABI version and layout, kind, name, schema and row counts, and that
  every row has its launch, scratch, shape and replaces hooks and the chain level it should. Ours would catch a row lost while copies go.
- **Headers still copied.** Each plugin carries its own `r4d_args.h`, `r4d_common.h`, `r4d_emit.h` and `r4d_chain.h`. Dropping the
  large `.hip` copies doesn't mean dropping the headers.

So item 3 becomes: list which of our rows stock 2.10.1 (or 2.11.0) serves with the same schema, drop those sources, and prove it with
`rad-schemas` (0 disagree, run over our plugin and stock's) and a claim test with the new row count. Kernel speed is still checked
(AGENTS.md: keep ours only where it is measured faster).

### Each plugin

| Plugin | What it adds | Fits this repo? | Verdict |
|---|---|---|---|
| `libr4d_qwen4_prefill` | Sparse QSA prefill (`attn_paged_gate_had_quant`) taking 2 or 4 query rows per pass, at `head_dim` 256, 4-token blocks, int8 KV, **GQA 8 and 4 only** | Flash-Next is `head_dim` 256 with 24 query and 2 KV heads: **GQA 12**. Its claims would refuse our shape | Skip. The trick (pairing query rows to fill the 16x16x16 matrix tile, a register-cached merge of the block lists with no LDS) is a lead if prompt attention ever tops pass 1's table |
| `libr4d_qwen4moe` | For Qwen4-35B-A3B: a WMMA `qsa_score` for 9 to 16 indexer heads; MoE gather fused with the hyper-connection write; TP2 all-reduce junctions; f32 router top-k; an opt-in f32 hyper-connection residual stream | Same family as our `qwen4exp_gguf`, but other shapes, and our arch plugin would have to emit their ops. Merging launches lost here (OPTIMISING pass 5). The f32 stream changes bits, so it would need KL | **Idea only.** Two to look at later: whether Flash-Next's indexer has 9 to 16 heads (then their `qsa_score` row could be loaded as is, at run time, for a bench); and their `r4d_chain.h` entry flush, which splits the entry block on an opaque value so the compiler can't hoist argument loads above the flush. Ours passes `chain_check`, so nothing to fix now |
| `libr4d_nemochonk` | NemoChonk-Nano on two cards: MXFP4 expert decode (`moe_mxfp4_up_relu2_fp8`, `moe_mxfp4_down_decode`: E2M1 weights with E8M0 scales, E4M3 activations, up to 32 rows), sparse attention, GDP, draft head, all-reduce junctions | **The closest thing to the paused NemoChonk work** (NEXT-BUILD's last section), which needs MXFP4 experts served as published | **Idea, and a lead for when NemoChonk resumes.** First check whether stock 2.11.0 serves MXFP4 experts itself (stock first). If not, these two kernels show the layout and decode that worked on this card. They are built for their latent-MoE sizes (up K at most 1536) and two cards; read them before writing ours |
| `libr4d_bailing`, `libr4d_hy4flash`, `libr4d_museglimmer`, `libr4d_ricursive` | Kernels for Ling, Hy4-flash, Muse Glimmer and Ripple-65B | Models we don't serve | Skip. Their READMEs are good examples of saying what stock already serves |
| `ktqi` (not delta: the KTQ format's own kernels) | Dense and MoE kernels over trellis-coded weights | A different weight format | Skip |

Two smaller things from these plugins: `libr4d_nemochonk` refuses to open on a card that isn't `gfx12xx` (checked in `rad_plugin_open`),
and `libr4d_museglimmer` builds with `-ffp-contract=off` for results equal to stock's, as our `tests/so_tests.sh` does. The first is cheap
but edits plugin code: batch it with other build-invalidating edits, if at all.

## Missing from our lists

Scripted checks radiance-ktq runs that neither NEXT-BUILD.md nor NEW-KERNELS.md section 7 names yet:

1. **`rad-schemas` against stock kernels, `0 disagree`.** GPU-free. Guards item 3 and every Radiance move.
2. **`rad-info --plugins` over stock and alone, as a test**, failing on "ABI mismatch" or "failed to load". We call `rad-info` in
   `tools/pack.sh` for other reasons only.
3. **A smoke test of the packaged tarball** on the stock image, no network, root and uid 1000, bind-mounted and through the overlay.
4. **Served config keys checked against the Radiance we build for.**
5. **A grade for each Radiance move** (LOW, MEDIUM, HIGH and why), from `manifest.py upstream`.
6. **A privacy check** for AGENTS.md's rule against host names, addresses, home paths and session links.
7. **The build's source hash inside each `.so`.**
8. **Spill, scratch and waterfall counts from the kernels' own notes** (waterfalls are in section 7; the notes route isn't).
9. **A card lock** that tests and benches take, for "one job on the card at a time".
10. **Tests for our tools**, and fixtures for `chain_check.py`.

radisa (section 7: "not run here yet") is named but isn't on NEXT-BUILD's list.

## What this changes in NEXT-BUILD.md

- **Item 1:** these notes. Done once `mined.toml` records `3470b1c`.
- **Item 2 (`THIRD_PARTY.md` from the manifest):** the schema needs `from = "radiance-ktq"`, a commit as base, and a licence and
  copyright per source, before any radiance-ktq file can be copied. Add `NOTICE.radiance-ktq` in the same commit as the first copy.
- **Item 3 (drop copies):** done when, besides `manifest.py check`, `rad-schemas` over our plugin and stock's says `0 disagree` and a
  claim test passes with the new row count.
- **Item 5 (Radiance 2.11.0):** grade the move first, and check `serve/*.yaml` against 2.11.0's keys. One fact to check there:
  radiance-ktq tracks `lq_ggml_planes.{h,cpp}` at `quant/libquant/` in 2.11.0, where our `sources.toml` says `libquant/`. If 2.11.0 moved
  them, `manifest.py upstream` will report them missing, and `update` needs the new path.
- **Item 6 (pack check):** nothing here. redgum-inference stays the model.
- **Item 7 (release check):** start from `check_release_ready.py`'s shape: a named list of checks, each with a verdict and a reason,
  written to a report tied to `tools/source_id.sh`. Every test saves its result there, failed or not. The list: manifest check, chain check,
  spill and waterfall audit (served kernels), `so_tests` per served type, `rad-info` and `rad-schemas`, privacy check, the notes' required
  parts, the plugin manifest read back, and KL (missing is a warning). Then `tools/package.sh` refuses a missing or failed result. radisa
  and the tarball smoke test can join once each has run cleanly once. Write what this repo needs, borrowing their structure; if a file is
  copied after all, cite it as above.
- **A new item to consider, after 7:** the binary ident (source hash in `.comment`). It touches `CMakeLists.txt`, so it rides with the
  next build-invalidating batch, such as item 4.
