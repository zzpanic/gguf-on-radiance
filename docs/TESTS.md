# Checks and tests

None of this is needed to build, pack or serve. Each script's header has its options.

Some need things you supply: a Radiance checkout (`RADIANCE_SRC`), and a prebuilt llama.cpp with `libggml-base.so` (`LLAMA_CPP_DIR`,
tested with b12738 and b13562).

## Every commit

`tools/check.sh`: about ten seconds, no card. `tools/check.sh --install` runs it at each commit, and GitHub runs it on a push.

It parses every script, checks links, looks for private details, fails on a page that isn't on the map, and runs the manifest check and
the tools' own tests.

## The card

One job at a time. `tools/card.sh COMMAND` waits its turn, over all worktrees; `tools/card.sh status` shows what runs and what waits.

`tests/vram_bw.sh` reads the card's memory speed in ten seconds and fails under 600 GB/s (an R9700 gives about 639). Run it before and after
anything timed: a profiling level that isn't undone properly leaves the card at a quarter of its speed, with nothing in any log.

## Is the output right?

| Run | Needs | Checks |
|---|---|---|
| `tests/run.sh GGUF` (`make_synthetic.py` or `subset_gguf.py` make a small one), `decoder_check.sh`, `host_check.sh`, `plan_check.sh`, `tokenizer_check.sh` | CPU, llama.cpp, Radiance | import, block decoders bit for bit against llama.cpp, int8 sums, the plan, the tokenizer |
| `tests/decoder_gguf_py.py`, `host_check.sh --local` | CPU only, no SDK (`pip install gguf numpy`) | where neither llama.cpp nor the SDK image is at hand: the decoders against gguf-py, and host_check with a stand-in header. Stand-ins for the two above, not replacements |
| `tests/ngram_check.sh` | SDK image, or g++ and `ABI=` Radiance's `abi/` | the decode gather of n-gram rows against its definition, bit for bit |
| `tests/chain_check.sh PLUGIN.so` | SDK image | each chained kernel empties the scalar cache before it reads; kernels that spill. A minute |
| `tests/scratch_check.sh PLUGIN.so` | SDK image | kernels that use scratch memory (spills, or a table that didn't fit in registers) against `tests/scratch.expected`: a new one, or one that uses more, fails. Under a minute |
| `tests/claims_check.sh PLUGIN.so` | SDK image | which operations the plugin takes from Radiance with no switch set, against `tests/claims.expected`. No checksum shows a change here. A change you meant: `--write`, with a served A/B |
| `tests/so_tests.sh TEST ARGS` | card | `wmma_check` against llama.cpp; `rows_check`, `moe_bench`, `gemv_bench`, `rerank_gpu_check`; `cr_gpu_check` with `G4R_CR=1` on a `-DG4R_CR` build, every output against the exact sum, no tolerance. All on a finished plugin: `SO=PLUGIN.so`. Run it alone first, to build them |
| `tests/tolerance_test.py` | CPU, in `tools/check.sh` | the recorder, the bench and `tools/tolerance.py` on a made-up plugin with known errors |
| `tools/tolerance.sh TAG` | card, one pack | each kernel form's error at each place in the calculation, on the model's own inputs, against a double-precision sum of the GGUF's values ([KL.md](KL.md#each-places-tolerance)). A 3 % error put in on purpose has to be read back. Its first card run is still to come |
| `tests/kbench_gpu.sh MODEL --op NAME` | card | an operation in Radiance's own bench against `plugins/g4r_ref`, a plain CPU version |
| `SO=PLUGIN.so tests/rows_checks.sh OUT` | card | a token's result doesn't depend on how many tokens share the step, for every int8 expert type |
| `tests/hc_bench.sh 2560 4 320 200` | card | the hyper-connection kernels against Radiance's, every byte and the time; `G4R_HC=4` and `5` (HCG, HCG0) must give libr4d's bytes |
| `tests/stock_folds_check.py` | CPU, in `tools/check.sh` | the two same-bits folds over stock kernels: `G4R_GDN_RG`'s head map is the regroup's, and `G4R_HC=4`'s one-value rounding is `hc_write`'s |
| `tests/ple_conv_check.sh` | card | the f16 n-gram convolution against Radiance's bf16 one, byte for byte, and a double-precision sum |
| `tests/inject_check.sh`, `tests/inject_emu.sh`, `tests/inject_gpu_check.sh` | CPU; CPU; card | `G4R_INJ`'s modes against their definitions; its card code through a stand-in for HIP; the same on the card, bit for bit against the CPU ([INJECTION.md](INJECTION.md#files)) |
| `tests/rerank_ref_test.py`, with `--gpu tests/rerank_so_check.sh` | CPU, card | draft rescoring against a double-precision sum, then the card against the CPU |
| `tools/pack_roundtrip.sh PACK MODELDIR` | SDK image | every tensor of the GGUF rebuilt from the pack, byte for byte ([PACK.md](PACK.md#the-round-trip)) |
| `tests/manifest_test.sh`, `tests/pack_roundtrip_test.sh` | CPU; SDK image | those tools' own cases |
| `tests/wstream_test.py` | CPU, in `tools/check.sh`; its FUSE parts need `fusermount3` (or root) and skip without | `tools/wstream.py` on a made-up repository on this machine: pinned files, reads through the mount by gguflib and by ggufimport's own reader, a small window, dropped connections, wrong bytes caught with and without a manifest, and that a build shaped like a real one downloads each byte once ([PACK.md](PACK.md#streamed-packs)) |
| `tests/float_types_check.sh` | CPU (g++) | the model plugin's list of float types, read by three threads at once as Radiance's startup does; the older shared list must fail. Seconds |
| `tests/cr_check.sh` | CPU (g++, clang++) | `G4R_CR`'s sums against an exact integer sum, in seven orders of summing, with sums placed on and beside a rounding boundary. Seconds |
| `tests/shortcut_check.cpp` (one `clang++` line at its top), `tests/shortcut_count.sh` | CPU; any clang for gfx1201 | the exact shortcuts of [SHORTCUTS.md](SHORTCUTS.md) against the forms they replace, every input; the byte permute's emulator against the compiler's own folding; instruction counts |
| `tests/wave_sum_sink.sh` | the cloud compiler (`tools/devcc.sh`) | the wave sums of our kernels' shapes keep every lane exchange outside a narrowed exec (aiter #9613), with a control it must catch |
| `tools/devcc.sh FILE.hip`, `tools/profile/isa_rules.py` | no card, no SDK (clang 20 and Ubuntu's HIP headers) | the plugin's device code compiled for gfx1201 and its instructions read: lane exchanges under a narrowed exec, quarter-rate multiplies and full load waits in each inner loop. A first look: the SDK's compiler has the last word |

**How good is it?** [KL.md](KL.md) has the method.

| Run | Measures |
|---|---|
| `tools/ab/accuracy.sh` | what each shortcut does to the text against the most exact build, one at a time, beside a harmless change; short texts, by context length, or `cr` for the correctly rounded rows |
| `tools/inject/run.sh STAGE PLUGINS` | a known error at one place, by stage, against what was predicted; the floor, dose fits and sets ([INJECTION.md](INJECTION.md)) |
| `tests/kld_decode.py`, `tests/llama_score.cpp` | KL of what a build **writes**, scored by llama.cpp on the original GGUF. The only one that runs the decode kernels. Another model: `G4R_MODEL_ID=NAME`, and its lookup table after a comma. `SCORE_STEPS=1` scores a token at a time: the control for llama.cpp's own spread |
| `tests/kld_run.sh`, `kld.py` | KL between two builds |
| `tests/enough.py cipher`, `KLD_FORCE=FILE` | KL and perplexity with one text forced on every version, so none drops out. Steps over characters cut across two tokens |
| `RADIANCE_OP_ORACLE=NAMES` in the server's environment | each launch again on Radiance's reference kernels: the worst element's error, step by step. Very slow for experts (limit with `RADIANCE_OP_ORACLE_MAX`), none for `iq4_nl` and `iq3_xxs` |
| `tests/tasks.sh OUT`, `tests/tasks_report.py A B` | real tasks for a release: BFCL's tool calls and GSM8K's maths questions on a running server, then two servers compared question by question (`LM_EVAL_DIR`, `BFCL_VENV`; one to two hours a side) |
| `tests/quality.sh` | GSM8K and IFEval (`LM_EVAL_DIR`, `NLTK_DATA`) |
| `tools/route_study.py LOG` (from a run with `G4R_ROUTE_LOG=FILE`) | how much routing weight fewer experts a token would drop, and how many copies from system RAM they would save; `--self-test` without a log |

## Is it faster?

**Trying a form of one kernel** (skill `try-kernel-form`): `tests/form_bench.sh SWITCH TYPE...` times a switch off and on in one plugin and compares the bits. `tests/quick.sh iq2_s` builds a plugin with that type's kernels only, in about a minute and a half, without the card. Then
`SO=build/quick/iq2_s.so G4R_I8=1 tests/so_tests.sh moe_bench ...`; without `G4R_I8=1` it times the plain expert kernels, not the served ones. It serves no model.

**A served A/B decides:** `tools/ab/ab.sh STEP ARMSFILE`. It boots each version in turn, three times over after a warm-up, and prints
medians, spreads and whether the text changed. It needs `MODEL` and `G4R_CORPUS`, a folder of text files that never changes. The rest only
says where to look:

| Run | Needs | Measures |
|---|---|---|
| `tests/swmmac_bench.cpp` (its `hipcc` line at the top) | card, standalone | the sparse matrix core for dense rows at 1-8 token rows: its layout, whether its bits match the dot path's (bf16: no; int8: must), and its time ([attempts](attempts/2026-12-24-kernel-push.md)) |
| `SO=PLUGIN.so tests/so_tests.sh gemv_bench TYPE N K ROWS` | card | a dense or output-layer kernel. `BENCH_REF=1` adds the error, `BENCH_ROWS=1` each row alone |
| `SO=PLUGIN.so tests/so_tests.sh moe_bench ...` | card | an expert kernel |
| `tests/conc_bench.py ref OUT`, then `conc N OUT REF` | a server | N requests at once against each alone |
| `tests/wmma_peak.cpp` | card | the matrix cores' peak rate |
| `tools/profile/kernel_static.py`, `tools/profile/kernel_resources.sh` | SDK image | registers, waves and spills of every kernel |
| `tools/profile/trace.sh TAG -- DEPTH...` | card, SDK image | makes a kernel trace of a served reply |
| `tools/profile/pack_profile.py NAME=TRACE...` | kernel traces | packs side by side: where a step and a prompt go, part by part, with the wait for experts copied from system RAM on its own line |
| `tests/lambda_scope_check.py` (in `tools/check.sh`) | CPU | no plugin file has startup lambdas in two blocks of its anonymous namespace, which clang names alike |
| `tools/profile/hy41_parts.py` | a kernel trace | Hy4.1-flash's step, part by part, with the wait for copied experts and where the gaps are |
| `tools/profile/trace_excl.py`, `trace_steps.py`, `step_spread.py` | a kernel trace | each kernel's own time a step, and how steps differ |
| `tools/profile/row_cost.py`, `ngram_wait.py` | a kernel trace | what more token rows cost, part by part; what the n-gram wait is made of |

- **Never compare times from two builds.** A kernel whose code crosses a 64 KiB boundary runs 3-6 % slower, and where it lands changes from
  build to build. Compare switches in one build.
- **A bench win may vanish when served,** because kernels overlap.
- Published speed is another thing: [benchmark/](../benchmark/README.md).

## Before a release

`checks.toml` lists what a release needs. `tools/checks.py run NAME BUILD` runs a check and stores its result with the build's fingerprint, so
a result from another build doesn't count. `tools/checks.py status BUILD` shows what is missing, and `tools/package.sh` packages nothing until
every required check has passed. A missing KL score is a warning. A new check starts as `warn` and becomes `required` once it has passed on a
release build.

## Test builds

`tests/build_variants.sh NAME`, in the SDK image:

| Name | For |
|---|---|
| `i8` | what is served |
| `exact` | the pack and the correctness checks |
| `i8next`, `i8alt` | a second and third copy of `i8`, to build while another is under test |
| `i8m16` | int8 experts for up to 16 token rows instead of 8 |
| `i8x` | KL tests: iq3_xxs int8 at every length |
| `fma` | what exact rounding costs; other bits, not for serving |
| `chaintrap` | a chained kernel suspected of hanging: it stops after 0.5 s instead. Not for serving |
