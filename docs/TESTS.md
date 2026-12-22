# Checks and test tools

None of these is needed to build, pack or serve. They check the plugins against llama.cpp and time the
kernels; [NEW-KERNELS.md](NEW-KERNELS.md) is the checklist for a new type, shape or model. Several need references you supply: a Radiance v2.9.0 checkout (`RADIANCE_SRC`, from
<https://codeberg.org/StillDeadcode/radiance>, tag `v2.9.0`) and a llama.cpp release directory with
`libggml-base.so` (`LLAMA_CPP_DIR`, tested with build b12738).


## Every commit

`tools/check.sh`: about ten seconds, no card. It parses every script, checks the links between pages, looks for private paths and addresses
(`tools/doc_check.py`), and runs the manifest check, the release gate's own cases and the A/B tools' (`tests/ab_test.py`, against a made-up
server). `tools/check.sh --install` runs it at each commit. GitHub runs the same on a push.

## The card's queue

`tools/card.sh COMMAND` runs a command when it is its turn on the card, first come first served over all worktrees, and waits while
something else holds the card. `tools/card.sh status` shows what runs, what waits and how the last jobs ended.

## Builds

`tests/build_variants.sh [VARIANT...]`, in the SDK image:

| variant | output | flags |
|---|---|---|
| `exact` | `build/cmake` | none |
| `i8` | `build/cmake-i8`, copied to `build/serve-i8-5` | `-DG4R_I8` |
| `i8m4` | `build/cmake-i8m4` | `-DG4R_I8 -DG4R_I8_MAXM=4` (the cap before 22 Dec; `i8` is built for 8) |
| `i8m16` | `build/cmake-i8m16` | `-DG4R_I8 -DG4R_I8_MAXM=16 -DG4R_HC_MAXM=16` (several requests at once) |
| `i8x` | `build/cmake-i8x` | `-DG4R_I8 -DG4R_I8_XXS_ALLM` |
| `fma` | `build/cmake-fma` | `-DG4R_I8 -DG4R_I8_MAXM=4 -DG4R_FMA`: the kernels with fused multiply-add (`-ffp-contract=fast`), to size what exact rounding costs. Not the same bits; not for serving |

## Correctness

| script | needs | checks |
|---|---|---|
| `tests/run.sh GGUF`, `tests/decoder_check.sh`, `tests/host_check.sh`, `tests/plan_check.sh`, `tests/tokenizer_check.sh` | CPU, `LLAMA_CPP_DIR`, `RADIANCE_SRC` | import, the block decoders (bit-exact against llama.cpp), the int8 dots, prompt fragments and packers, the conversion plan, the tokenizer |
| `tests/manifest_test.sh` | CPU, git | `tools/manifest.py` on a throwaway copy: an import writes its row, `check` fails on an edited `same` copy, a hand-edited `THIRD_PARTY.md` or a manifest whose page wasn't rendered; it must end `all passed` |
| `tests/rerank_ref_test.py` (`tests/rerank_ref_test.cpp`) | CPU, a C++ compiler, numpy | the `logit_rerank` rows over q6_K and q8_0 heads: the kernel's order run on the host against a float64 dot product, ties, pads and rescoring in place |
| `tests/rerank_ref_test.py --gpu tests/rerank_gpu_check.sh` | the card, the SDK image | the same cases on the GPU, which must match the host's run bit for bit, with the head given both as `[rows, row bytes]` and as declared (`[rows, n_embd]`); it must end `all passed` |
| `tools/pack_roundtrip.sh PACK.rad MODELDIR [DONOR.rad]` (`tools/pack_roundtrip.py`, `.cpp`) | the SDK image, the plan pass's files, no GPU | every GGUF and mmproj tensor rebuilt from the pack, byte for byte ([PACK.md](PACK.md#the-round-trip)); `tools/pack.sh` runs it. It must end `PASS` |
| `tests/pack_roundtrip_test.sh` (`tests/pack_roundtrip_test.py`) | the SDK image | the round trip's own cases on a made-up GGUF and pack: a flipped code, an ignored bit, mxfp4 as q8_0, an f32 stored as bf16, a changed float, a missing tensor, an unchecked head, and `rewrites.toml` entries (none for this pack, another pack's, lossy, a value turned infinite, exact, a value not the same). It must end `all passed` |
| `tests/chain_check.sh PLUGIN.so` (`tests/chain_check.py`) | the SDK image, no GPU | a built plugin's machine code: every chained kernel empties the scalar cache before its first scalar load (exit 1 if not); lists kernels that spill or use all 256 vector registers. About a minute |
| `tests/claims_check.sh PLUGIN.so [--write]` (`tests/claims_check.cpp`) | the SDK image, no GPU | every row the kernel plugin registers with no switch set (op, priority, constraints), against `tests/claims.expected`; exit 1 on any difference. Kernel checksums can't see a claim: 21 Dec step 3 put q5_K and q6_K in the default gemv row, the checksums held, and the served Coder fell from 85.6 to 31.3 tok/s. A meant change: `--write`, committed with its cause and a served A/B. Seconds |
| `tests/build_variants.sh chaintrap` | the SDK image | a debug build (`-DG4R_CHAIN_TRAP_MS=500`) whose chained waits trap after 0.5 s instead of hanging the queue: for the 20-minute decode run with `RADIANCE_AQL_CHAIN_FENCE=1` against the default (NEW-KERNELS section 7), and whenever a chained kernel is suspected of losing a block. Never served |
| `tests/wmma_check.sh TYPE...` | the card, `LLAMA_CPP_DIR` | the matrix-core kernels against llama.cpp's dequantiser, plain and expert-routed |
| `tests/kld_run.sh`, `tests/kld_refs.sh`, `tests/kld.py` | a running server, numpy, `RADIANCE_SRC` | full next-token distributions from a build, and the KL divergence between builds |
| `tests/kld_decode.py`, `tests/llama_score.cpp` | a running server; then the original GGUF, a prebuilt llama.cpp with headers of its version, and a free card | KL of what a build **generates** against llama.cpp reading the same tokens: the only KL here that runs the decode kernels |
| `tests/quality.sh`, `tests/gsm8k_raw.py` | `LM_EVAL_DIR`, `NLTK_DATA` | GSM8K 5-shot and IFEval through lm-eval; GSM8K one question at a time with every reply kept |
| `tests/overnight.sh` | all of the above | KLD, speed and GSM8K in one unattended pass |

## Release checks

`checks.toml` lists the checks a release needs, and `tools/checks.py` runs and records them. Each result is saved with its log in
`BUILD/checks/` and tied to the build's fingerprint: the sha256 of `BUILD/BUILDINFO` (sources, commit, Radiance version, SDK image,
flags) and `BUILD/SHA256SUMS` (every `.so`), which `tools/build.sh` writes. A result from another build doesn't count, and a failed
one stays on record until the check passes. `tools/package.sh` runs `tools/checks.py gate` and packages nothing while a required
check is missing, failed or stale; a missing KL score is a warning, and so are notes that don't say so.

| command | does |
|---|---|
| `tools/checks.py status BUILD` | each check's state for the build: passed, failed, missing, stale |
| `tools/checks.py run NAME BUILD [--pack P --modeldir M [--donor D]]` | runs a check's command and records the result |
| `tools/checks.py record NAME BUILD --log LOG (--passed \| --exit N) [--pack P]` | records a check run another way: the served configs, a KL score, the round trip `tools/pack.sh` ran (`build/pack/roundtrip/summary.txt`) |
| `tools/checks.py adopt BUILD` | `BUILDINFO` and `SHA256SUMS` for a build made before `tools/build.sh` wrote them (its SDK image is recorded as unknown) |
| `python3 tests/checks_test.py` | the gate's own cases on a made-up build: CPU, a second, it must end `all passed` |

A new check starts as `warn` and moves to `required` once it has passed on a release build.

## Speed

**A served A/B** is what accepts a speed change: `tools/ab/ab.sh STEP ARMSFILE`. It boots each arm in turn, three times over after a warm-up,
and prints medians, spreads and whether the text changed. It needs `MODEL` and `G4R_CORPUS`, a folder of text files that stays as it
is, since the prompts are cut from it. The file's header has the format of an arms file and the other settings.

| script | needs | measures |
|---|---|---|
| `tests/moe_bench.sh [i8]`, `tests/moe_bench_ab.sh` | the card | the expert decode kernel outside the server. It passes `G4R_I8`, `G4R_I8_HOLD`, `G4R_I8_TRI` and `G4R_I8_WIDE` through; without `G4R_I8=1` an int8 build still times libr4d's exact expert kernels |
| `SO=PLUGIN.so tests/so_tests.sh TEST ARGS...` (`tests/so_shim.cpp`) | the card, the SDK image | `wmma_check`, `rows_check`, `moe_bench` or `gemv_bench` against a finished plugin, as the engine loads it; no arguments builds them, in half a minute instead of the 40 the kernel files take. `wmma_check` needs `LLAMA_CPP_DIR`. `python3 tests/rerank_ref_test.py --gpu tests/rerank_so_check.sh` does the same for the rescoring rows. The matrix-core cases that call a kernel directly are skipped; the entry-point cases reach the same kernels. **A time from one `.so` is not comparable with a time from another, even for identical kernel code:** a kernel whose code straddles a 64 KiB boundary in the code object ran 3-6 % slower at full clocks (3-11 % on the capped card; 22 Dec, six types across three builds; attempts README, "Step 0 on 2.12.0"), and where it lands depends on everything else in the build. Compare builds served, or compare the kernels' disassembly and addresses first. `BENCH_PAD_MB=N` allocates N MB before `gemv_bench`'s weights (placement check: it moved nothing) |
| `tests/rows_check.sh [-D...] -- TYPE N K [TOP_K] [M...]` (`tests/rows_check.cpp`) | the card, the SDK image | whether a token's expert output depends on how many tokens share the step: a routing like the model's, every row of an M-token launch against the same token alone, bit for bit, at M = 1-16, with the experts touched and the time; exit 1 on a difference. `tests/rows_checks.sh OUT [MAXM]` runs it on every int8 type with the release forms, at 1-4 rows by default (the two-slot build) |
| `tests/conc_bench.py ref OUT` / `conc N OUT REF [--stagger S]` | a running server | N requests at once (or S seconds apart, so prompts prefill beside decode in mixed steps): each one's tok/s and text against the same request alone, the total tok/s, drafts accepted, mixed steps ([tools/archive/concurrency/RUNBOOK.md](../tools/archive/concurrency/RUNBOOK.md)) |
| `tools/profile/kernel_resources.sh OUT BUILD...` | the SDK image, no GPU | each build's gfx1201 kernels: VGPRs, SGPRs, LDS, spills and the waves a SIMD they allow, and whether two builds hold the same instructions |
| `tests/moe_bench_w64.sh`, `tests/moe_bench_w64_ab.sh` | the SDK image; the card for `_ab` | the expert kernels built for wave64 against wave32 |
| `tests/vram_bw.sh [MIN_GBS]` (`tests/vram_bw.cpp`) | the card, about ten seconds | the card's VRAM read rate and its power level, profile and voltage offset; fails under 600 GB/s (the R9700 measures ~639 of 640). Run it before and after every served timing: on 21-22 Dec a bare `manual` written after `profile_standard` left the data-fabric clock at its lowest and VRAM reads at 159 GB/s for a day, and every served time taken then was a quarter-speed card's |
| `tests/gemv_bench.sh` | the card | the dense decode rows the plugin serves (q4_K, iq4_xs, iq4_nl and the rest of its dense types), with a checksum; recompiles the kernel file |
| `tests/gemv_so_bench.cpp` | the card, the SDK image | a built plugin's dense decode row, loaded from its `.so` as the engine does, so no kernel file is recompiled; `SOB_ROW=NAME` times another row, such as Radiance's `gemm_nt_ggml_qk256_gemv` in `libr4d.so`. Prints a checksum and the median µs; `tools/archive/rows/bench/sob.sh` runs it |
| `tests/hc_bench.sh N HC LOWRANK ITERS` (`tests/hc_bench.cpp`) | the card, the SDK image | the plugin's hc forms (HC0, HC1) against libr4d's own `hc_read` and `hc_write_read`, every output byte at 1-8 rows (1-16 on a `-DG4R_HC_MAXM=16` build with `G4R_HC_ROWS=16`), every row against itself alone, and a time a launch; it must end `all identical`. The served shape is `2560 4 320 200` |
| `tests/wmma_peak.cpp` | the card | sustained matrix-core rate (bf16, f16, fp8, int8) |
| `tests/mtp_bench.py`, `tests/mtp_sweep.sh`, `tests/mtp_sweep.py`, `tests/mtp_sweep_report.py` | the card | greedy decode speed and draft acceptance on code, prose, tool-call and long prompts; the MTP depth sweep (the long prompt is `build/sweep/long-context.txt`, a ~32K-token file you supply) |
| `tests/speed_table.sh` | the card, `betterbench` | BetterBench quick runs at depth 0 and 1 |
| `tests/spill_count.py`, `tests/prof_delta.py` | a kernel assembly, a profile log | register spills per kernel; device time per op a step |

A harness that consumes the card window is compile-checked before it runs: three import-time failures of the
21 Dec two-request decode script (an unclosed paren, `os.getsize`, a str token count) each cost a full card
boot, so the A/B driver now `py_compile`s its decode scripts before any boot. And a bash script is not edited
while it runs: bash re-reads a shifted file and re-executes an already-run line in the wrong scope (a
function-local `$tag` at top level — `tag: unbound variable` — killed one A/B). Finish every edit before the
run starts.

## Sitting tools

For anyone repeating the speedup work recorded in [attempts/README.md](attempts/README.md). The run sheets are kept as they
were run: they name the test host (`llama`), its paths and branches that have since been merged or dropped, so read them
as records, not as instructions.

| folder | does | run sheet |
|---|---|---|
| `tools/archive/g9/` | a full A/B sitting on the test host: the reference, every switch alone and all together, kernel benches (`kbench`), register and occupancy counts (`regs`), cache and trace tests, the quantise-cost bench (`quant_cost.sh`) | `tools/archive/g9/RUN.md`, `tools/archive/g9/CACHE.md`, `tools/archive/g9/NEXT.md` (section 0 and 0b: the 14 Dec round) |
| `tools/archive/g7/` | re-encodes the MTP head's routed experts in a copy of the pack (the smaller-drafter test, B11) | `tools/archive/g7/README.md` |
| `tools/archive/drafter/` | the drafter round: `accept/accept_sweep.sh` serves configs in turn against plain depth 1 and reports tok/s, tokens a step, acceptance and whether each text matches (`accept_report.py`); `trace_diff.py` splits kernel traces by depth; `routing_overlap.py` reads expert overlap from a routing log | `tools/archive/drafter/RUNBOOK.md`, `tools/archive/drafter/DRAFT-COST-PLAN.md` |
| `tools/archive/attn/` | the 17-18 Dec round: served A/Bs of one-row verify attention and of Radiance's chained dense rows, and the kernel trace and gap reports | `tools/archive/attn/README.md` |
| `tools/archive/rows/` | the 18 Dec round: dense-row benches at 1-8 token rows, served A/Bs, the sampled-request workload (`serve/w5.py`) that measured draft coupling, and kernel-trace scripts | `tools/archive/rows/README.md` |

All need the card except `regs`, `tools/g7`'s conversion and `tools/drafter`'s report scripts, which run on the CPU.
`tools/archive/g9/dryrun.sh` and `tools/archive/g7/test/g7_test.py` check the scripts without a GPU.

## Support files and dropped paths

| file | what |
|---|---|
| `tests/build_stubs.sh`, `tests/stub_kernels.cpp` | the stub rows a CPU conversion needs (`tools/build.sh` runs it) |
| `tests/make_synthetic.py`, `tests/subset_gguf.py`, `tests/jobs.py`, `tests/tok_corpus.py`, `tests/p1_check.cpp` | inputs and checkers of the correctness scripts above |
| `tests/kbench_gpu.sh` | Radiance's `rad-kbench` over the plugin's ops, with the pack's weights, against `g4r_ref` |
| `tests/start_server.sh`, `tests/serve_i8_five.sh`, `tests/serve_i8.sh` | start a test server on a given build, with all five int8 expert types or four |
| `tools/fetch_mtp_head.py` | the donor for `tools/pack.sh`: the MTP head's byte ranges of StillDeadcode's container, as a sparse file |
| `tools/changed.py` | run by `tools/pack.sh`: the tensors the converter must not copy from the donor |
| `tools/check_pack.py` | run by `tools/pack.sh`: fails if any weight of a pack is all zeros |
| `tests/pack_roundtrip_fake.cpp` | writes the made-up pack's planes for `tests/pack_roundtrip_test.py`, as `ggufimport` would |
| `tools/convert.sh` | the conversion without the MTP head; `tools/pack.sh` replaced it, and `tests/dflash_convert.sh` still builds on it |
| `tests/dflash_convert.sh`, `tools/dflash_gguf.py`, `tools/lm_head_shard.py` | add the dropped DFlash2 drafter to a pack |
| `tools/fill_placeholders.py` | filled the 14 Dec release's numbers into the documents; not used since |
| `tools/package.sh` | the release tarball, its checksum and manifest |
