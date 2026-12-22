# Worklist: the 21 Dec review's patches, for a run on the card

The candidates and fixes from [REVIEW-2026-12-21-coder.md](REVIEW-2026-12-21-coder.md), written as commits on branch
`claude/project-thread-3gb117`, in the order to work through them with the `tune-model` skill. Each step says what it is,
what to profile before and after and on which build, what passes, and where the result goes.

**Nothing here has run on a card.** The patched kernels file was compiled for gfx1201 in the cloud with a stock
clang 20 and public HIP headers (not the SDK image): see "What the cloud checked" at the end.

## Before starting, on the test host

- **Skills:** `.claude/skills/` (with `tune-model`) comes with this branch. Check the branch out in a **separate
  worktree** and run the skill from there; the main tree may hold uncommitted work, and nothing here touches it.
- **Build in a new directory of that worktree.** Never over the saved release kernels.
- **The card is shared.** While llama-swap serves other models, every step that needs the card (benches, served
  A/Bs, traces) waits for a window the maintainer agrees. Don't unload or restart a server you didn't start. Steps
  that need no card: step 1, step 5's first part (disassembly), and the compiler reports of step 0.
- **Performance level:** the host runs at `manual`, where the cache and host-read counters read 0. Setting a
  `profile_*` level for step 2's counters needs the maintainer's OK each time, and times measured at that level
  aren't compared with times at `manual`. Record the level with every result.
- **Results stay local** where the host can't push: commit them to `docs/attempts/` on the worktree's branch, and
  the maintainer pushes.
- **Start with step 1** (CPU only, from the saved `g8-vattn` trace) while the card is busy.

## Rules for every step

- **One build for everything:** `tests/build_variants.sh i8` from this branch into a new directory (never over saved
  release kernels). Every switch below is off by default, so with no switch set this build serves exactly what
  v0.1.4 serves. Steps 6 and 7 need builds of their own (compile flags).
- **Control on both sides:** the same build with the switch off. Three or more interleaved boots each way, the first
  boot after a build thrown away. Below 0.1 ms a step is noise (OPTIMISING.md rule 10).
- **Gates, every served arm:** the 300-token greedy hash and the 600-token hash in a fresh boot, identical to the
  switch-off arm; draft acceptance identical on greedy.
- **A bench can reject, only the server accepts** (rule 5). A switch that loses: a row in `docs/attempts/README.md`,
  then a commit taking it out of the source (rule 8). Three losses in a row end the pass (rule 10).
- **KL:** none of these changes bits by design. If any checksum or text gate moves, stop: that is a bug until a KL
  score against the switch-off build says otherwise (pass 0 has no KL score yet; make one first if that happens).
- **Record:** a new section in `docs/attempts/README.md`, "The 21 Dec review round", one row a step, in the format the
  page's last section describes (idea, switch, reference, result, why, code). A winner also gets its line in
  `serve/coder-default.env` and SERVE.md, which is the maintainer's call.

## 0. Build and correctness gates

**Commits:** all of them (base `f83e942`). This step also checks fix C1 (`dcc7ff1`, a plain commit: the int8
quantiser treats a group with amax under 2^-121 as zeros).

1. `tests/build_variants.sh i8` into a new directory.
2. `tests/chain_check.sh` on the new `g4r_kernels.so`: must pass. Note any new spills it lists (the 16-wave forms).
3. `tests/so_tests.sh` for every type the Coder uses, switches off: checksums identical to v0.1.4's kernels. C1 can
   only move a group whose amax is under 2^-121, so a moved checksum means something else changed.
4. The same `so_tests.sh` with `G4R_GV_W16=1`, `G4R_GV_FENCE=1` and `G4R_MOE_SPLIT=1` each set alone: checksums
   identical again. Any difference fails that switch outright.

**Pass:** all identical. **Record:** one line in the round's section (build, checksums matched).

## 1. Finish pass 1 from traces already taken (CPU only)

No commit. From the 1K depth-1 trace of `g8-vattn` on the test host:

1. `tools/profile/trace_excl.py TRACE 60`: own time for every kernel.
2. `tools/archive/rows/prof/shapes.py`: grouped by kernel name and grid.
3. Bytes a launch from the GGUF tensor list (`tools/gguflib.py`), and a floor at 90 % of 640 GB/s for each.
4. The 13 Dec question (tools/archive/g9/NEXT.md, part 4): which tensors make the 128 exact `iq2_s` `gg_gemv_kernel` calls a
   step. If they are dense rows, they are inside step 3's switch; if the Coder's dense types include any not in
   `gg_gv_pf_type()` (q4_K, iq4_xs, iq4_nl, iq2_s), add them there before step 3.

**Pass:** a table of part, time, floor, launches and most to save, which replaces the review's estimate table.
**Record:** OPTIMISING.md's pass-1 cell for the Coder, and the table in the round's section. If it reorders steps 3-6,
follow the table (rule 2).

## 2. The expert tail at long context (pass 2: measure, then settings)

No commit; settings and traces only. The longest step, and the largest lever (7.75 ms a step at 246K, measured).

1. **Before anything else:** the serve log of the default config must say `expert prefetch on`, and no run here may
   use `--deterministic`.
2. **Trace, unchained:** one boot with `RADIANCE_AQL_HOST_CHAIN=0` at 246K (the frozen document of `g8-vattn`),
   `tools/archive/rows/prof/trace.sh`. Extend `docs/attempts/patches/trace-expert-tail.py` to time every queue's work, not
   just queue 2, and list what overlaps each `gg_i8` launch over 120 µs (copies, prefetch, KV moves). Unchained, a
   launch's duration is its own: is the tail still there, and is it in the kernel or before it?
3. **Counters:** at a `profile_standard` performance level (they read 0 at `manual`), the host-read and fetch
   counters for one step at 1K and at 246K.
4. **Settings A/B,** each against the default, three interleaved boots, at 1K, 128K and 246K:
   - `expert-profile` from measured decode counts, with and without `expert-pin-top 0.6`;
   - `place-shadow-slots: 8` with `place-turnover-floor: 8`.

**Pass:** ms a step lower at 128K and 246K beyond the spread, 1K not slower, text gates identical at long context
(the needle codes of `build/levers/needle.py` come back), and two full-length requests still fit together
(CONCURRENCY.md). **Record:** the round's section, and "Why decode slows with context" with what the trace showed.

## 3. Dense rows in 16-wave blocks: `G4R_GV_W16=1`

**Commit:** `55442ca`. `gg_gemv_kernel` PF bit 2: at 2 or more token rows, 16 waves a block share one staged copy
of the token rows. Dense rows of q4_K, iq4_xs, iq4_nl and iq2_s, bf16 outputs.

1. **Compiler report** for the new kernels (`gg_gemv_kernel<..., 2>` and `<..., 3>`): VGPRs at or under 96 for 16
   waves a SIMD, no spills in the weight loop.
2. **Bench, before and after on the step-0 build:** `SO=... tests/so_tests.sh gemv_bench TYPE N K M` (it passes every
   `G4R_*` setting through; `tools/archive/rows/bench/sob.sh` doesn't) for each of the four types at the Coder's N and K, 1, 2,
   3 and 4 token rows, with `G4R_GV_W16` unset and `=1`. Five rounds, alternating.
3. **Served:** switch off against on, three interleaved boots each, 1K and 128K, one and two requests.

**Pass:** the bench faster at 2 rows beyond its own spread for at least the type with the most bytes; served ms a
step lower at 1K beyond the spread and not higher at 128K. **Fail and what it means:** if the bench is flat,
occupancy above 10 waves is not the dense rows' limit: take M3 (a thread trace) before any other dense-row idea.
**Record:** the round's section; R6's row can then cite it.

## 4. Expert grids with no second round: `G4R_MOE_SPLIT=1`

**Commit:** `b016c04`. Host arithmetic in `gg_moe` only: items an expert at most 256 / L, and whole passes of three
for the `G4R_I8_TRI` downs.

1. **Bench before the switch, to size the problem:** `SO=... tests/so_tests.sh moe_bench TYPE N K TOKENS EXPERTS table`
   at the Coder's gate_up and down shapes, 2 token rows,
   once with 20 live experts and once with 19 (fix the expert ids so the counts are exact; `EXPERT_FIXED` from
   `patches/dec19-moe-bench-decoy.patch` does). Without a tail, 20 takes about 5 % longer than 19; a larger jump is the
   tail. Repeat at 4 token rows with 40 and 36 live.
2. **The same bench with `G4R_MOE_SPLIT=1`.**
3. **Served:** switch off against on, three interleaved boots, 1K, one and two requests.

**Pass:** the bench at 20 (and 40) live experts faster beyond its spread with the switch; served ms a step lower
beyond the spread. **Record:** the round's section.

## 5. Loads before decode in the dense rows: `G4R_GV_FENCE=1`

**Commit:** `dc08c5a`. A `sched_barrier` in `gg_row` between a lane's weight loads and their decode.

1. **First, without the card:** disassemble the served v0.1.4 `g4r_kernels.so` (`tools/archive/rows/prof/gv_isa.py SO DIR`,
   or `llvm-objdump -d`) and count, in the weight loop of `gg_gemv_kernel` for q4_K, iq4_xs and iq4_nl, the global
   or buffer loads issued before the first `s_wait_loadcnt`. If all `UF x RPW` loads already come first (8 for the
   I-quants at one row a wave, 2 for q4_K), **stop here**: the fence can't help. Record "not needed" and take the
   switch out.
2. Otherwise, the step-0 build's compiler report for the fenced kernels (`gg_gemv_kernel<..., 1>`): VGPRs, spills.
3. **Bench** as in step 3, `G4R_GV_FENCE` unset against `=1`, then with `G4R_GV_W16=1` on both sides if step 3 won.
4. **Served** as in step 3.

**Pass and record:** as step 3.

## 6. A shorter chain poll period (builds, not a switch)

**Commit:** `ca48dd9`. `tests/build_variants.sh chslow8 chslow4`: wide chained grids poll every 8 or 4 x 64 clocks
instead of 16 x 64. No source change.

1. **Served only** (a bench doesn't chain): the `i8` build against `chslow8` and against `chslow4`, three interleaved
   boots each, 1K, one and two requests. These are different builds, so the plain-rebuild warning of the 19-20 Dec
   sitting applies: rebuild `i8` alongside, from the same tree, as its control.

**Pass:** lower ms a step beyond the spread. Expect noise. **Record:** the round's section; a winner changes
`R4D_CHAIN_SLOW` in `tools/build.sh`'s flags, not in `r4d_chain.h` (a Radiance copy).

## 7. Debug: bounded chained waits

**Commit:** `e9bb6e9` (fix C4). `tests/build_variants.sh chaintrap`: `-DG4R_CHAIN_TRAP_MS=500`. Never served.

1. Check `hipDeviceGetAttribute(..., hipDeviceAttributeWallClockRate, 0)` is 100,000 kHz on the R9700: the bound
   assumes 100 MHz. If not, scale `G4R_CHAIN_TRAP_MS` in the variant.
2. The 20-minute decode comparison from NEW-KERNELS section 7: `RADIANCE_AQL_CHAIN_FENCE=1` against the default on
   the `chaintrap` build, outputs compared token by token. A trap means a chained kernel lost a block: find which.

**Pass:** no trap, tokens identical. **Record:** TESTS.md already lists the variant; the round's section gets the
run.

## Not written, and why

| Item | Why not here |
|---|---|
| Review candidate 6, an exact screen before the output layer | Needs your ruling on a derived screening copy of the head in VRAM, and a plugin q6_K head row (our copy lost to stock's, K56). Large |
| Candidate 7, a draft head over a shortlist of ids | A new head row and a fallback for ids outside the list; acceptance has to be measured on the card. Worth its own task after steps 1-4 |
| Candidate 8, int8 for the `iq4_xs` expert layer | Changes that layer's bits, and pass 0 has no KL score yet to judge it against. Small gain |
| `s_nlive` moved into the dynamic LDS region | The misalignment mechanism doesn't apply here (the region is `aligned(16)`); no gain expected |
| C2, `q8_pack4`'s NaN for zero values when the scale is infinite | Radiance's own code (`r4d_q8.h` is a copy): an upstream issue with a reproducer, per AGENTS.md. The Coder's bf16 hc path most likely doesn't reach it |

## What the cloud checked

Compiler: stock clang 20.1 for gfx1201 with public HIP headers, not the SDK image's. Radiance 2.11.0's ABI headers
weren't available, so an older public `rad_abi.h` was used, with three chain constants and the device library's
`__ockl_get_num_groups` stood in for the compile only (same stand-ins on both sides of every comparison).

- `g4r_kernels.hip` and `g4r_hc.hip` pass a syntax check with and without `-DG4R_I8`.
- `g4r_kernels.hip` (`-DG4R_I8 -O3 -ffp-contract=off`) compiled and linked for gfx1201 at `f83e942` and at this branch.
  **All 403 kernels of the base are in the new build. 263 have the same code** (only scalar address offsets differ,
  because the file's tables moved). **The other 140 are the int8 expert kernels, and the only change in them is fix
  C1's compare** (`0 < am` became `2^-121 <= am`). Their registers, spills and occupancy are unchanged. So with every
  switch off, the served kernels are the old ones plus C1.
- 48 new kernels: `gg_gemv_kernel` forms 1-3 for q4_K, iq4_xs, iq4_nl and iq2_s, one and two rows a wave, chained and
  not. None spills. Registers are the same as form 0 (this compiler: q4_K 88 and 155, iq4_xs 65 and 122, iq4_nl 58 and
  107, iq2_s 136 and 152, at one and two rows a wave).
- **What that means for step 3:** at one row a wave (two token rows), q4_K, iq4_xs and iq4_nl are register-limited
  at 16 waves a SIMD, so 16-wave blocks can lift them from the LDS cap of 10 to 16. **iq2_s at 136 registers is
  capped at 10 by registers anyway,** so it gains nothing from step 3; check the SDK build's count (the 13 Dec notes had
  q4_K at 64 there, against 88 here).
- **What that means for step 5:** with this compiler the fence leaves q4_K's and iq4_xs's code unchanged at both
  row counts, and changes a few instructions only for iq4_nl and iq2_s at one row a wave. The loads already come
  first. Expect step 5's disassembly check on the SDK build to say the same; if it does, take the switch out.
- Not checked: the SDK compiler, the whole plugin's link, `chain_check`, and anything on a card.
