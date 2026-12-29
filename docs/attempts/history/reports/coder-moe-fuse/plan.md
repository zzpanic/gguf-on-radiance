# Fused MoE expert path for the Coder (plan, 12 Dec 2026)

Target: Qwen3.8 Flash-Next Coder, Radiance 2.9.0 + coder-gguf-plugins, one R9700, serve/coder-mtp.yaml.
Status: plan only, nothing run or changed on the maintainer's machine. Builds on the 8-bit (Q4G_I8) expert
decode kernels (commits d85680a, 8dd473e, 3b92f7a). Start after the int8 KLD runs and in-server check land.
Builds on the patched plugins/q4g_kernels/r4d_chain.h (the audit's chain-record fix, handled as its own
task); every new or changed chained (r4dchain) kernel here must read its chain record only after that fix's
cache flush. Same limits as the kernel session: no Radiance core patches, no host installs, one commit per change,
nothing pushed, keep the fallback build, leave llama-swap alone, serving build changes only with the maintainer's yes.

## 1. Why the "earlier attempt, no gain" doesn't count against fusing

There was no earlier attempt at fewer launches. The "tried, no gain" result (design doc section
"Routed-expert decode kernel: tried, no gain", 11 Dec) was about making each launch faster:
- grid cap 256 -> 1024: no change; 4096: worse (23.1 vs 22.9 ms op time/step).
- software-pipelined row loads (Q4G_PIPE): slower (iq2_s 55.7 -> 81.8 us), likely register pressure.
- It stopped below the peer's 1 ms bar. The int8 work since then did speed up the body (iq2_s 56 -> 37 us).

What its ablation says about launches (iq2_s 1280x2560, M=1, tests/moe_bench.sh):
- empty launch 2.2 us; + prologue 9.0 us at 10 experts (5.7 at 1); + loads 25.0; + decode 54.9; full 55.7.
- fit: ~7 us fixed + 4.2 us per expert. Only ~2.2 us of the 7 is the launch itself. The rest is per-block
  setup (activation staged to LDS, live-expert ballot, now int8 quantisation) and ramp/tail, which a merged
  kernel still pays.
So "92 launches x 7-9 us = 0.7 ms" overstates what merging can win. Merging the routed gate_up and down
(2 -> 1 per layer) saves at most ~48 x 2.2 us = ~0.1 ms, minus the cost of the in-kernel wait.

Outside evidence (read 12 Dec):
- strix-halo-engine-lab PR 275: routed gate/up + down in one launch with ready flags: -2.7% step at 2 rows,
  -1.6% at 4 rows; at 1 row it kept two launches because merged was 0.1 ms/token SLOWER; 5-8 rows lost 15-19%
  to register pressure.
- exllamav3 PR 627, 3x R9700: routed decode 4 -> 2 launches (EXL3_MOE_DEC_FUSE_IN) +1% at 1 token; shared
  expert on a decode path (SH_DEC) +7%; shared expert folded into the two routed launches (SH_FOLD) a further
  +6% (75.5 -> 79.9 it/s). Not bit-identical, deterministic, KLD 0.015.
- mainlobe-rdna has RADIANCE_MOE_FUSED (routed block in 2 launches), MOE_PERSIST (packed work lists,
  persistent), MOE_PROT; no per-flag numbers published. Its MOEDEC.md and MOE2.md design notes could not be
  read (fetch limit), so their findings are unknown.

Conclusion: the win is in what sits around the routed launches (the shared expert, the activation and
quantisation steps, the combine), not in merging the two routed launches at M=1.

## 2. Step 0: measure the MoE block as it runs now (about 30 min, read-mostly)

The plan's gains hinge on numbers nobody has written down yet. With the int8 build (Q4G_I8 on, all landed types):
1. Profile 60 decode steps at depth 0: build/prof/run.sh with build/prof/coder-prof.yaml (profile-ops: true,
   RADIANCE_PROFILE_EVERY=1), then `tests/prof_delta.py build/serve.log 60`.
2. From the dump, list every op in one MoE layer in order, with calls/step and us/call:
   router_gemm_topk_scatter, any moe_scatter, activation quantise, routed gate_up, SiLU*mul (separate or in
   the gate_up epilogue?), routed down, combine/weighted sum, shared expert gate_up, shared act, shared down,
   shared gate sigmoid, shared add, residual add.
3. Record the shared expert's tensor types per layer (rad-info on the .rad, or the GGUF tensor list) and the
   routed gate_up/down type per layer, so the fold kernels only instantiate the pairs that exist.
4. Note which layers' gate_up still runs on stock rows (iq3_xxs, ~16 of 48 layers per the 11 Dec profile).
   A fold can't touch those without a plugin iq3_xxs decode kernel.
Profiled times run ~10 us/op high; use them for shares and counts, and moe_bench for absolute times.

Decision after step 0:
- Shared expert costs >= 0.5 ms/step in total (all its ops): do A.
- Activation or SiLU is a separate launch: do B.
- Otherwise, report that the MoE block has little left to fuse and stop (DFlash2 is the bigger lever).

## 2b. Step S: cut the scalar-register spills in the MoE gemv kernels (before A)

Source: radisa audit of zzpanic/gguf-on-radiance (audits/radisa-gfx1201-audit.md, Issue #2; third-party
claims, not yet checked on the maintainer's build). Every MOE=true gg_gemv_kernel instantiation spills 34-55 scalar
registers into vector lanes (69-134 v_readlane/v_writelane), against 0-17 for MOE=false. It points at
q4g_kernels.hip:388-492, where A.off, A.sorted, A.wtab, A.w_es, A.n_expert, A.top_k, A.a_sorted, A.AR,
A.ipe, cur_e, cur_p, rs, re and livem stay live across the inner gg_row loop. No memory traffic (0 scratch
bytes), but each spill is an extra vector op, and decode ALU was ~30 of 56 us in the iq2_s ablation.
Caveats: the audit used ROCm 10.1 / LLVM 24, not the radiance-sdk:2.9.0 compiler, and it read the public
repo, which may predate the int8 kernels (gg_i8_kernel); check both.
1. Reproduce on the real build: compile q4g_kernels.hip with --save-temps (or -Rpass-analysis=kernel-
   resource-usage) in the radiance-sdk:2.9.0 container; record SGPR spill count and v_readlane/v_writelane
   count per MoE kernel, int8 ones included, and whether those ops sit inside the inner row/k loop or only in
   the per-item setup. If they are outside the inner loop, the cost is small: note it and skip to A.
2. If inside: resolve each work item once, at item start, into a small per-item record (weight row base,
   scale base, token row/output pointer, route weight, live mask), and keep only that live in the row loop.
   Reload the rest (A.off, A.sorted, A.n_expert, A.top_k, A.a_sorted, A.AR, A.ipe) from kernarg or LDS
   when moving to the next item, not across rows. A __noinline__ setup helper is the fallback if the
   compiler still keeps them.
3. Bench with tests/moe_bench.sh, all types, M=1 and M=2, 10 and 20 experts, before/after; output must be
   bit-identical (max abs error 0), since only register use changes.
- Expected: unmeasured. If the spills are in the inner loop, a few us per MoE launch is plausible
  (~0.1-0.3 ms/step); if not, near zero. Cheap to try, and it makes room for A.

How it interacts with A: folding the shared expert in adds a second weight descriptor, its own quant type
and the shared gate vector, which would add to these spills if done naively. So do S first, then build A on
S's per-item record: a block picks routed or shared once, at item start, and runs a separate inlined body
for each, so the row loop never holds both descriptors. Recount spills on every A kernel (gate: no more
than the S kernel it came from). The same applies to B's epilogue (int8 output codes and scales) and to C,
whose ready-flag state also stays outside the row loop.

## 3. The fused path, in order of expected gain

### A. Fold the shared expert into the routed launches (main item)
- gate_up launch: the shared expert becomes extra row-group items after the routed ones (weight 1, its own
  tensor and quant type). Blocks with an item index past the routed items read the shared descriptor.
  Each block has one type, so there is no divergence inside a block; the kernel is templated on the
  (routed type, shared type) pair, instantiated only for pairs step 0 finds.
- down launch: same, plus the shared gate. A block computing shared down rows also computes
  sigmoid(x . w_gate) (2560 MACs) and scales its rows, so the separate gate op goes.
- combine: add the shared row into the token's routed sum in the same pass, so the separate add goes.
  Keep the add order fixed (shared last) so results stay deterministic.
- Needs int8 instantiations for the shared type if it isn't one of iq2_s / iq4_nl / iq3_s / q2_0.
- moe_bench: add a `shared` mode (extra slot of a second type) to time 10+1 experts in one launch vs
  10 experts + a separate dense call.
- Expected: shared marginal cost ~2 x 3-4 us per layer instead of its own launches. If step 0 shows the shared
  path at ~20-25 us/layer (1.0-1.2 ms/step), the fold saves ~0.6-0.9 ms. Range 0.4-0.9 ms, about +2.5-5%
  decode at M=1 (~61 -> 63-64 tok/s post-int8; MTP depth 1 ~75 -> 77-79). Unmeasured; step 0 settles it.

### B. One quantisation per token, and the activation in the gate_up epilogue
- Quantise the MoE input to int8 (group 32, amax/127, round-to-nearest-even, as Q4G_I8 does now) once per
  layer, in the producer (the norm before the MoE) or in one tiny pre-step, and have every gate_up block
  (all 10 experts + shared) read the codes instead of quantising in its own prologue.
- If SiLU*mul is a separate op: do it in the gate_up epilogue (a wave owns matching gate and up rows) and
  write the down input already as int8 codes + scales, so the down prologue skips quantising too.
- Codes must be the same as today's per-block quantiser, so output stays bit-identical; check with the
  byte-compare below.
- Expected: 1-3 us off each launch's prologue (~0.1-0.3 ms/step), plus ~0.15-0.25 ms if a separate
  activation launch goes.

### C. Merged routed gate_up + down at M=2..4 only (MTP verify steps)
- Ready-flag scheme as in strix PR 275: down blocks wait only on the gate_up row groups of their own input,
  per-route epoch word, no grid barrier. Keep M=1 on two launches.
- Expected: ~1.5-2.5% on verify steps if register use stays near today's kernel; the Q4G_PIPE result
  (+46% time from register pressure) is a warning. Do last, and only if MTP stays on.

### Not planned
- Whole-MoE persistent kernel at M=1, or 2 -> 1 routed launches at M=1: outside evidence and the 2.2 us
  launch figure say <= 0.1 ms, likely negative.

## 4. Expected total
A + B: about 0.5-1.2 ms per decode step (S may add ~0.1-0.3 ms, unmeasured), +3 to 7% (post-int8 ~61 -> 63-65 tok/s without MTP, ~75 -> 77-80
with MTP depth 1). C adds ~1-2% with MTP. All of this is an estimate from the ablation and outside PRs;
step 0 can cut it to near zero if the shared expert is already cheap.

## 5. Gates (set before measuring)
- moe_bench: fused kernel's output vs the unfused pair on the same random weights/activations: max abs
  error 0 for B (same codes); for A, relative rms error <= the int8 kernel's 0.57%.
- Greedy byte-compare: 700-token code/prose/tool prompts, depth 0, fused vs unfused build. B should be
  identical. A may differ (summation order); then:
- Teacher-forced KLD on the 100 prompts vs the current build: mean <= 0.083 (1.5x the 0.055 control),
  report p99; self-KLD floor stays 0.00000 across restarts.
- Speculation hard rule unchanged: depth 1 greedy output identical to depth 0 on the same build.
- Speed: keep a change only if decode improves >= 2% (geomean code/prose/tool, 3 runs, interleaved) and
  prefill 2K-64K is not more than 1% lower.

## 6. Order of work
1. Step 0 profile + type table (needs the GPU; the maintainer's workers).
2. Step S (spill count on the real compiler, then the per-item record if the spills are in the loop).
3. moe_bench `shared` mode, then A for the most common (routed, shared) type pair; bench; then the rest.
4. B (shared quantisation, then epilogue activation if separate).
5. KLD + byte-compare + speed on a test build; report; the maintainer decides on serving.
6. C only if MTP depth 1 stays the serving config.
7. Rerun the MTP depth re-sweep (coder-mtp-resweep/plan.md) on the final kernels, since cheaper verify
   steps may move the best depth.
