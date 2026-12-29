# Coder MTP depth re-sweep after 8-bit experts (plan, 12 Dec 2026)

Target: Qwen3.8 Flash-Next Coder, Radiance 2.9.0, one R9700, serve/coder-mtp.yaml.
Status: prepared, not run. Waits for the 8-bit (int8) expert decode work to land in the served build.

## What it waits on
- The kernel session's cumulative output tests (KLD) for int8 on iq2_s+iq4_nl, +iq3_s, and all four types. As of 8:53am Brisbane, 12 Dec, the control run was nearly done and the three int8 runs needed about three more hours.
- Then its in-server speed check and the int8 path being on in the build that serves the Coder.
- iq3_xxs (not started, may be skipped) is not a reason to wait. If it lands later, rerun only the winning depth and its neighbour.
- The GPU is in use by the maintainer's workers until then.

## Numbers to beat (700-token greedy short run, pre-int8 build)
| depth | code | prose | tool |
|---|---|---|---|
| 0 (off) | ~57 | ~57 | ~57 |
| 1 | 70.0 | 66.6 | 71.9 |
| 2 | 67.8 | 60.9 | 69.6 |
| 3 | 64.5 | 56.7 | 68.6 |
Acceptance at depth 1: 70 / 62 / 75 %. Greedy output identical at every depth.
iq2_s int8 alone moved depth 0 from 57.3 to 58.3 tok/s.

## Step 0: two quick checks before the sweep (minutes)
1. Multi-token verify cost. Depth 2 verifies 3 tokens a step (M=3) and depth 3 verifies 4 (M=4). The int8 bench only measured M=1 and M=2. Run tests/moe_bench.sh with and without -DQ4G_I8 at tokens=3 and tokens=4 for iq2_s, iq4_nl, iq3_s and q2_0. If M=3/M=4 gained less than M=2, deeper depths will still lose and the sweep can be cut to depth 1 vs 2.
2. Does stock 2.9.0 accept num-speculative-tokens auto? Radiance PR 818, which recommended auto, was a closed work-in-progress PR. Start the server once with auto and read the log. If it is refused or silently becomes a fixed number, drop config E and say so.

## Configs (only num-speculative-tokens changes)
Base: serve/coder-mtp.yaml as served (tp1, max-model-len 262144, max-num-seqs 1, kv i8, placement expert_tiered, host-pool-mib 4096, ngram-placement disk, prefix-cache-mib 1024, gpu-headroom-mib 96, prefill chunk 2048), int8 on for all landed types.
- A: depth 0 (MTP off)
- B: depth 1
- C: depth 2
- D: depth 3
- E: auto (only if step 0 shows it is real)
- Control: depth 1 with the int8 path forced off (Q4G_I8=0) in the same session, to tie this sweep to the old 70 tok/s figures and catch any drift in the machine.

## Prompts
1. The same code, prose and tool-call prompts as the earlier short run, 700 generated tokens, greedy (temperature 0), fixed seed, EOS ignored so every run decodes the same length.
2. One long-context case: about 32K tokens of a real repo file set, then 512 generated tokens of code. Verify cost grows with context, and other Flash-Next drafters lost their lead past about 32K.
3. BetterBench at the two best depths from 1 and 2, for a fuller mix.
Use prompts that miss the prefix cache (fresh text or cache cleared between configs) so decode is not flattered by cached prefill.

## Method
- One warm-up request per config, then 3 measured runs per prompt.
- Interleave configs (A B C D E Control, then repeat) rather than all runs of one config in a row, so heat and clock drift spread evenly.
- Restart the server per config; record the exact build commit and Q4G_I8 / Q4G_I8_TYPES values in each log.

## What to record per run
- Decode tok/s (generated tokens over decode time, prefill excluded).
- Mean accepted length per step and acceptance by draft position (1, 2, 3).
- Milliseconds per verify step, so a loss can be pinned on step cost rather than acceptance.
- Time to first token.
- Peak VRAM and the smallest headroom seen (headroom is set to 96 MiB; depth 3 uses more scratch).
- Output text, byte-compared with depth 0. Any difference is a fail for that config.

## How to pick
- Score each config by the geometric mean of code, prose and tool tok/s (medians of the 3 runs).
- Keep depth 1 unless another config beats it by at least 3% on that score, is not more than 2% slower on any single prompt (long context included), keeps headroom above zero and matches depth 0 output.
- If auto qualifies and ties a fixed depth, prefer the fixed depth (fewer moving parts).
- Write the winner back to serve/coder-mtp.yaml only with the maintainer's yes.
