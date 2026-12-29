# Coder MoE fusion: steps B and A, as patches

Two commits against gguf-on-radiance `b4fdbf7`, made without a GPU. Nothing is pushed.

- `0001-...step-B.patch`: one int8 quantise a token, and the SwiGLU activation in the routed gate_up epilogue.
- `0002-...step-A.patch`: the shared expert folded into the two routed launches.

Apply with `git am` on a branch from `b4fdbf7`:

```
git checkout -b coder-moe-fuse b4fdbf7
git am /mnt/project-files/coder-moe-fuse/patches/000*.patch
```

## What is in them

- **New ops (q4g_kernels, built with `-DQ4G_I8`):**
  - `q4g_quant_i8` writes int8 codes and per-32 scales and sums for each token row.
  - `q4g_moe_i8` is the int8 routed launch over those codes. With `act silu` it is gate_up, and its epilogue writes SwiGLU's int8 codes for down. With `act none` it is down.
  - With `sw1`, the same launch also runs the shared expert as extra work items.
  - Both ops are in `plugins/q4g_kernels/q4g_i8f.h`. Each kernel has its chained form.
- **Bench:** `tests/moe_bench` gets `fuseb` (step B) and `shared` (step A) modes. Both compare against today's launches and time the two chains.
- **Arch:** the qwen4exp_gguf MoE block declares and issues the path only when `Q4G_MOE_FUSE` is set.
- **Untouched:** the stock ops, every build without the switch, and Radiance core. Everything stays in the plugins.

## Switches

| Switch | Where | Effect |
|---|---|---|
| `-DQ4G_I8` | build | Builds the new ops. The served `i8` variant already has it. |
| `Q4G_MOE_FUSE=b` | runtime env, read at model build | Step B on decode steps of at most `Q4G_MOE_FUSE_ROWS` tokens. |
| `Q4G_MOE_FUSE=ab` | same | Step B plus the shared expert (step A). A layer whose shared types are not a fused pair keeps its shared expert apart, and prints a message. |
| `Q4G_MOE_FUSE_ROWS` | same | Row bound, default 2. Must not exceed the kernel's `Q4G_I8_MAXM` (default 2, `i8m4` build 4), or the op won't resolve. |
| `-DQ4G_I8F_WAVES=1` | build | Occupancy hint (16 waves a SIMD routed, 8 shared). Off by default: on gfx1201 with clang 20 it spilled the step B kernels to scratch. Worth one try on the card. |
| `-DQ4G_I8F_PAIRS=...` | build | Replaces the list of instantiated type pairs (see below). |

Pass the runtime switches into the server container the way `Q4G_I8` goes, for example:

```
Q4G_ENV_EXTRA="-e Q4G_MOE_FUSE=b" tests/serve_i8_five.sh
```

The fused path doesn't read `Q4G_I8` or `Q4G_I8_TYPES`. The unfused reference run needs `Q4G_I8=1`, with all five types on, because step B's outputs equal the int8 prototype's, not the exact kernels'.

## Instantiated type pairs

- **Step B (routed gate_up, routed down):**
  - gate_up: iq2_s, iq3_s, iq3_xxs
  - down: iq4_nl, q2_0
- **Step A (shared gate and up, then shared down):**
  - gate and up: q4_K, or iq4_xs
  - down: iq4_nl
  - These are guesses, because I couldn't read the GGUF tensor list from here. A K = 640 down can't be q4_K, since 640 isn't a multiple of 256.
  - Step 0 gives the real types. If they differ, add loaders for them and change `Q4G_I8F_PAIRS`.

## What was checked here (no GPU)

- **Device compile.** `q4g_kernels.hip` with clang 20, `--offload-arch=gfx1201 -nogpulib -O3 -ffp-contract=off -DQ4G_I8`:
  - Step B alone: 63 chained kernels. Both steps: 71. Before the change: 57.
  - `check_chain_order.py` reports 0 failing for each.
  - No VGPR spills and no scratch in any new kernel.
- **Registers per kernel (VGPRs):**

  | Kernel | VGPRs |
  |---|---|
  | quantise | 48 |
  | step B gate_up | 123-126 |
  | step B down | 105-109 |
  | step A gate_up with q4_K shared | 223-234 |
  | step A gate_up with iq4_xs shared | 188-191 |
  | step A down | 153 |

  The existing `gg_i8_kernel` uses 93-107. The step A kernels have about half its occupancy, so the bench has to show whether that costs more than the launches it saves.
- **Host compile.** Syntax checks pass, with and without `-DQ4G_I8`, for `q4g_plugin.cpp`, `q4g_kernels.hip` and `tests/moe_bench.cpp` (host and device).
- **Not compiled.** The arch changes (`rad_block_moe_q.h`, `qwen4exp_gguf.cpp`) need Radiance's `rad_linear.h`, which the fork checkout here doesn't have.

## Local steps, in order

Each step needs the R9700. Stop at the first gate that fails.

1. **Step 0 profile, on the chained build.** Do this before relying on any of the rest:
   - Build `tests/build_variants.sh i8`.
   - Profile 60 decode steps at depth 0: `build/prof/run.sh` with `build/prof/coder-prof.yaml` (profile-ops on, `RADIANCE_PROFILE_EVERY=1`), then `python3 -I tests/prof_delta.py build/serve.log 60`.
   - List one MoE layer's ops with calls a step and time a call.
   - Record each layer's shared expert types (gate, up, down) and the routed types.
   - Use the plan's decision rule: A only if the shared expert costs at least 0.5 ms a step, B only if quantise or SiLU is its own launch.
2. **moe_bench gates.** Run the bench in the SDK image:
   ```
   tests/moe_bench.sh -DQ4G_I8 fuseb iq2_s iq4_nl 640 2560 1 10
   tests/moe_bench.sh -DQ4G_I8 fuseb iq2_s q2_0   640 2560 1 10
   tests/moe_bench.sh -DQ4G_I8 fuseb iq3_s iq4_nl 640 2560 2 20
   tests/moe_bench.sh -DQ4G_I8 fuseb iq3_xxs iq4_nl 640 2560 2 20
   tests/moe_bench.sh -DQ4G_I8 shared iq2_s iq4_nl 640 2560 1 10 q4_K q4_K iq4_nl 640
   tests/moe_bench.sh -DQ4G_I8 shared iq2_s iq4_nl 640 2560 2 20 iq4_xs iq4_xs iq4_nl 640
   ```
   - For step B, `fuseb` must print `PASS (bit-identical)`: max abs error 0 on the SwiGLU product and on the output, routing 1 dropping a slot included.
   - For step A, `shared` must print a shared output relative rms of 0.58 % or less. The plan says 0.57 %, the brief 0.58 %.
   - Use the real shared types from step 0, and note both chains' times.
3. **Greedy byte-compare.** Run the 700-token code, prose and tool prompts at depth 0, on the same `i8` build, with `Q4G_I8=1` both times. Compare without the switch against `Q4G_MOE_FUSE=b`; the output must be identical.
   - Then try `Q4G_MOE_FUSE=ab`. It may differ, since the shared expert becomes int8. If it does, go to step 4.
   - Also confirm depth 1 greedy output equals depth 0 with the switch on.
4. **KLD.** Use the 100 teacher-forced prompts against the current build: `tests/kld_run.sh LABEL build/serve-i8-5/radiance_home serve/coder-mtp.yaml -e Q4G_I8=1 -e Q4G_MOE_FUSE=ab`, then `python3 tests/kld.py compare REF.npy build/kld/LABEL.npy`.
   - Gate: mean 0.083 or less. Report p99. The self-KLD floor stays 0.00000 across restarts.
5. **Speed A/B, depth 0 and depth 1.** Compare with and without the switch, three runs interleaved, as `tests/speed_table.sh` runs (add `-e Q4G_MOE_FUSE=...` to `Q4G_ENV`). Include prefill at 2K to 64K.
6. **Keep rule.** Keep a step only if decode (geomean of code, prose and tool) is up at least 2 %, and prefill is down no more than 1 %. Prefill shouldn't move, since the path is off above `Q4G_MOE_FUSE_ROWS` tokens.

## Not verified here, and the risks to check first

- **The arch code is a draft.** It isn't compiled. In particular, the operand order in the `RAD_ISSUE_N` calls must match the schema in `q4g_schema.h`, and `rad_decl_op` must accept a weight list that is the expert table followed by the shared weights (step A).
- **The shared weights' layout (step A).**
  - `ggufimport` imports the shared expert as Radiance planes, which the stock dense linears read. The fused op asks for llama.cpp block layout through its own layout hook (operands 8 and 9 → `s_type1` and `s_type2`).
  - If Radiance gives one weight a single layout, the same weight can't serve both. Step A then needs its own copy of the shared weights, declared from the same sources.
  - This is the most likely place step A fails to load.
- **Matching the stock activation.** Step B's bit-identity rests on the fused epilogue matching the stock SiLU: `silu(gate) * up` on bf16-rounded gate and up, then `expf` and round to nearest even.
  - I matched libr4d's `silu_mul` in the fork headers, not the 2.9.0 build in the SDK image.
  - I also didn't check whether the MoE block's `gq_exp` uses that op, or that the real build's denormal and fast-math flags agree.
  - The bench compares against its own copy of that formula. The byte-compare in step 3 is the real check.
- **Step A's types** are guesses, as above.
