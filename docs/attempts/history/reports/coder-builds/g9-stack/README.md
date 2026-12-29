# g9-stack: the test branch on GitHub

Branch `g9-stack` on github.com/zzpanic/gguf-on-radiance, from dev `b4fdbf7` (main is the same commit). Only this
branch is pushed; main and dev are untouched. Nothing here has run on a GPU.

**Head: `d076284`** (pushed 13 Dec 2026, about 08:20 UTC; on top of another session's `9593e19` and merge `1fd25d7`). Another session pushed `8dadd62` (B14, `Q4G_GV_ROWS`), `42bb719` (`Q4G_I8_SKIPQ`, bench only), `e334477`, `a2ef08a` and merge `aed6407` at about 07:32; I merged them in (`da5e7d6`) without changing them. Those commits change `q4g_kernels.hip`, so a build of this head is not `6d6a9b2`'s; llama can keep `BRANCH=6d6a9b2` to reuse the old build for the cache tests and regs.

| # | commit | plan item | switch (off by default) | source |
|---|---|---|---|---|
| 1 | `b0d8178` | B2 gate_up load forms | `Q4G_I8_EARLY=1` (B2-1); trials `Q4G_I8_PIPE=1`, `Q4G_I8_WIDE=1` | coder-expert-i8/expert-i8.bundle |
| 2 | `6d5e057` | B1 three down rows a wave | `Q4G_I8_TRI=1` | same bundle |
| 3 | `af1e12b` | B7 n-gram lock (was 3addb70) | `Q4G_NGRAM=lock` (margin `Q4G_NGRAM_LOCK_MARGIN_MIB`, default 3072) | coder-builds/g4-ngram/g4-ngram.bundle |
| 4 | `6643587` | B7 n-gram ahead (was a9e2fa8) | `Q4G_NGRAM=ahead`; `both` for lock and ahead | same bundle |
| 5 | `4d56693` | test tools, first copy, **drop before any merge** | none | coder-builds/g9-host/ at 23:53 UTC |
| 6 | `16bedf9` | B10 iq2_s super-blocks at load | `Q4G_IQ2S_SB2=1` (works with `Q4G_I8_EARLY=1` on too) | coder-builds/g5-placement/g5-placement-g9.bundle, rebased on 4d56693 by the placement thread |
| 7 | `d62de23` | B11 skeleton `--mtp-as-is` (tools/drafter.py, tools/skeleton.py) | the `--mtp-as-is` flag, used only by the converter | coder-builds/g7-drafter/0001-skeleton-mtp-as-is.patch |
| 8 | `93cbfb2` | test tools, second copy (tools/g9 13 Dec version, tools/g7 converter), **drop before any merge** | none | coder-builds/g9-host/ at 00:02 UTC; coder-builds/g7-drafter/ at 00:07 UTC |
| 9 | `e1449f3` | test tools fix: every path to serve.sh and podman made absolute (llama's ref failed on a relative `Q4G_HOME`), **drop before any merge** | none | this session |
| 10 | `3443844` | B6 step 1, dense gemv early loads (was 6123b57) | `Q4G_GV_EARLY=1` | coder-builds/g2-dense/ bundle |
| 11 | `9b84f18` | B6 step 2, dense gemv next-row prefetch (was b52d2d3) | `Q4G_GV_NEXT=1` | same bundle |
| 12 | `a8489a3` | tests/gemv_bench.cpp and .sh, the dense kernel bench (was ce2b8ff) | none | same bundle |
| 13 | `b4cfbd9` | test tools: B6 rows in switches.conf and the dense bench defaults, **drop before any merge** | none | this session |
| 15 | `fee22f4` | test tools: `yolo` mode (every switch on in one served run, byte compare against the reference, stop on the first mismatch) and the maintainer's keep rule (no minimum gain: kernel bench drop beyond its spread, ms a step not slower), **drop before any merge** | none | this session, the maintainer's two asks at 01:19 and 01:24 UTC |
| 16 | `3943529` | B5 regroup read folded into ssm_out (was 9ac45bc) | `Q4G_FOLD_REGROUP=1` | coder-builds/g3-folds/g3-folds-g9.bundle |
| 17 | `a1c4aba` | B4 shared act_mul folded (was f941ab8) | `Q4G_FOLD_SHACT=1` | same bundle |
| 18 | `39ce125` | B3 routed silu_mul folded (was ea2546d) | `Q4G_FOLD_SILU=1` | same bundle |
| 19 | `0828531` | B8 non-temporal weight reads (was ca4aa4f) | `Q4G_NT_MOE=1`, `Q4G_NT_DENSE=1` | same bundle |
| 20 | `5e85b67` | B13 shared gate and up in one launch (was 8059f4c) | `Q4G_FOLD_SHGU=1` | same bundle |
| 21 | `957712e` | fold types (was e891b9b) | `Q4G_FOLD_TYPES=...` (fallback leaves iq4_nl out) | same bundle |
| 22 | `6d6a9b2` | test tools: a throwaway round before the first timed round, model hash with O_DIRECT, fold switch lines with their fallback, **drop before any merge** | none | this session |
| 23 | `3fbfbb5` | test tools: `kbench` mode (kernel benches only, no server), bench names `moe_bench_DQ4GI8` / `gemv_bench_DQ4GI8`, missing benches built on a reused home, **drop before any merge** | none | this session |
| 24 | `e2a3906` | test tools: `SHA_QUICK=1`, one full model hash for a sequence of runs (size, mtime and inode checked in between), **drop before any merge** | none | this session |
| 25 | `b5b61ca` | test tools: `regs` mode, per-kernel VGPRs, SGPRs, spills, LDS, scratch and waves a SIMD for each switch's off and on forms, read from the built plugin with no GPU; `fake_co.py` for the dry run, **drop before any merge** | none | this session |
| 26 | `1db3abc` | test tools: `CACHE.md` (RUN.md 2f, cache and datapath tests T1 to T3) and `trace_steps.py`, **drop before any merge** | none | this session |
| 27 | `6ef777d` | docs: `docs/attempts/README.md`, the record of tried and dropped ideas (the maintainer asked for it), with the never-branched patches in `docs/attempts/patches` | none | this session |
| 28 | `93f0bf4` (merged as `da5e7d6`) | test tools: CACHE.md T2 gains two instruction-counter sets (B17 sizing), **drop before any merge** | none | this session |
| 29 | `53727cc` | test tools: CACHE.md mounts `$H9/radiance_home` as /plugins; trace_steps.py keeps kernel names and cuts at the lm_head GEMM by itself (`list` mode); docs/attempts notes the zero cache counters on gfx1201 | none | this session |
| 30 | `d076284` | test tools: `NEXT.md` (RUN.md 2g then 2h) and `trace_excl.py`, **drop before any merge** | none | this session |
| 14 | `f80d05e` | test tools: untimed warm-up after each server start, one fixed nonce, method stamp on the reference, all-off speed gate against H0's medians, per-step ms, draft acceptance and round spread in the table, **drop before any merge** | none | this session, from llama's reference |

All the B2/B1 switches need `Q4G_I8=1` and an `-DQ4G_I8` build. Commits 3 and 4 were cherry-picked onto 2 with no
conflict. Commits 6, 7 and 10 to 12 applied with no conflict. B6 and B10 share the gemv dispatch in
q4g_kernels.hip: B6's forms run only for q4_K, iq4_xs and iq4_nl with a non-zero prefetch, one row a wave, not
MoE and not f32 out; the MoE call passes prefetch 0, so they don't overlap. The merged file was not compiled here.

## Checks in the cloud

- Commits 1 to 4: `plugins/q4g_kernels/` was byte for byte the expert-i8 branch's, so the expert-i8 compile holds:
  with every switch off, the 10 gg_i8_kernel forms are instruction-for-instruction b4fdbf7's.
- Commit 6: the placement thread compiled 16bedf9 for gfx1201 (compile-summary-g9*.txt in g5-placement/): no new
  spills, the chained sb2 int8 kernel at 105 VGPRs, every other kernel on the branch unchanged. Not recompiled
  in this session (no HIP headers here).
- `tools/g9/dryrun.sh` at `f80d05e` (warm-up and fixed nonce, the method stamp and the refusal of an old
  reference, ms a step and acceptance columns, the dense bench rows; its fake serve.sh and podman now refuse a relative `-v` source, as podman does; it reproduced llama's failure before the fix): all scenarios pass, plus an absolute `REF_HOME` (ref mode, refusal of an existing reference,
  GPU error, hang, memory short, chaining off; nothing left resident).
- `tools/g7/test/g7_test.py` on a worktree of the branch, without `--docker`: 41 checks, all pass.

## The reference has to be recorded once more

Llama recorded `build/ref/g9-d1-ab-i8/` at 00:23 UTC with a new nonce each round and no warm-up. Medians in tok/s
(rounds 1/2/3): code 80.3 (70.1/90.2/80.3), prose 73.0 (62.4/73.0/77.2), tool 84.4 (66.6/84.4/88.8), long 77.2
(71.4/78.8/77.2). Round 1 is the slowest on all four prompts, and the geomean's round-to-round spread is about
10 %. The script at `f80d05e` measures differently (a warm-up, one fixed nonce), so it refuses that reference.
On llama: `mv build/ref/g9-d1-ab-i8 build/ref/g9-d1-ab-i8.nonce-per-round`, then `bash tools/g9/g9_sitting.sh ref`.

Rounds needed for a 0.5 % gain (95 %, power 80 %): about 2 x (2.8 x sd / 0.5)^2 a config. With 3 rounds a config
0.5 % can be told apart only if the per-round spread is at most about 0.22 %; at 0.5 % spread it takes about 16
rounds, at 1 % about 63. At the old reference's 10 % no practical round count does. The new reference prints its
own spread and the rounds it implies.

## Kernel benches only (13 Dec, the maintainer: "Start both")

`BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh kbench` after `git merge --ff-only github/g9-stack`, once the card is free. It reuses `build/g9/home-6d6a9b29c0f7`, builds the two benches in the worktree if missing, and writes `build/g9/run-<time>/kbench.md`. RUN.md section 2c.

## One model hash for the rest of the single-switch runs (13 Dec, the maintainer: "Add the switch")

`BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh check` (full hash, writes `build/g9/model-sha.stamp`), then each run with `SHA_QUICK=1`, then `check` again. RUN.md section 2d.

## Order on llama now

1. Record the reference again (section above).
2. `BRANCH=g9-stack bash tools/g9/g9_sitting.sh yolo`: every switch on at once. Today that is B2-1, B1, B10,
   B6 both and B7 both; the folds and load flags join by themselves once they are on the branch. If the
   output differs it stops, and the sitting finds which switch.
3. The sitting (`run`), with the new keep rule.

## Not stacked yet

- **B9:** no patch (serve settings only), skipped.
- Nothing left to stack: the folds and load flags are commits 16 to 21 (the fold bundle as is; its plugin files
  are identical to the bundle's head). `switches.conf` still marks B3
  to B5 and B8 `TODO`.

Each later patch goes on as its own commit; tool changes go in a new tools commit on top (no history rewrite,
so llama can always fast-forward).

## Llama's steps

From the repo root on llama, once no `g9_sitting.sh` run is going:
```
git status --short                     # must print nothing
git fetch github
git switch g9-stack 2>/dev/null || git switch -c g9-stack --track github/g9-stack
git merge --ff-only github/g9-stack
bash tools/g9/g9_sitting.sh check
```
Then `tools/g9/RUN.md`: the reference (move the old one aside and record it again), the B11 conversion (CPU only), and the sitting with
`DRAFTER_MODEL` set once the maintainer says yes.


**regs (b5b61ca).** `BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh regs` reads `build/g9/home-6d6a9b29c0f7` and `build/ab-i8` and writes `build/g9/run-<time>/regs.md`. Read-only, safe while a served run holds the card. Unchecked: the switch-to-kernel name rules (misses show as none), the RDNA4 register file size (192 KB and 128 KB both shown), and the zstd path through the SDK image (the dry run covers plain and zlib bundles only).
