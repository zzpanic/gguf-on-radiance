# Run plan for the untried kernel ideas (25 December 2026)

From the cloud catalogue of 25 Dec (Claude Doc "Kernel optimisations for the Coder: tried, ruled out, untried": 180 techniques, 68 untried).
The maintainer said yes to sending it to the PC.

**Order:** after the paired `G4R_GV_TIGHT=2` test already queued. Don't interrupt the long-session run or the injection tests.
One job on the card at a time (`tools/card.sh`), in a worktree, a new build directory. Base every arm on the B-fastest set unless a step says
otherwise. Write each step's expected result before it runs; anything outside it is a bug to find first. Gains are estimates for the Coder
with one request.

## 1. No card time

Listings of the SDK build:

- The 26 spilling expert kernels: which spill inside their weight loop.
- Dynamic register indexing (`s_set_gpr_idx`, `v_movrel`) in the `iq2_xs`, `iq2_xxs`, `iq1_m` expert decode (Strata #11453).
- Lane shuffles, DPP, readlane or permlane inside branches that differ by lane, about 38 sites (Strata #11448).
- Loads under an `if` in the WMMA prompt loops.
- Row pitches that are powers of two (aiter #8924).
- Block counts of `g4r_hc` launches against 64, and launches near multiples of 2,048 waves (boosts #78).

Read only, change nothing (during a run already going):

- Whether the server process holds a second compute queue (`/sys/class/kfd/kfd/proc/*/queues/*/type`), and whether a profiler thread
  spins (`top -H`; `ROCPROFILER_REGISTER_ENABLED`) (ExLlamaV3 #626, `95de0ad`).
- The PCIe ASPM policy, ECC state, power cap and TTM `pages_limit`. Host settings are the maintainer's call: report them, don't change them.

Stop rule: a listing that finds nothing ends that item.

## 2. Benches on `tests/quick.sh` or `tests/form_bench.sh` (about 2 hours)

A form that loses here stops here.

| Item | Expected | Stop or change course if |
|---|---|---|
| Compiler occupancy target (`amdgpu_waves_per_eu`) on the dense and int8 expert kernels at 2-4 token rows, a few values around 9-10 (boosts #636) | same bits by construction; 0-10 % a call at 2-4 rows (theirs -2 to -10 % at 2-8 rows on gfx1100, not smooth in the value) | bits differ: a bug; no value gains: drop |
| A scheduling fence after each step's weight loads in the dense decode loop (ktq) | same bits; 0-15 % at 4 rows (their 4-row decode was 15 % slower without one) | no gain at 2-4 rows: drop |
| More rows a block for expert rows with fewer than 8 K-blocks (boosts #140) | same bits; their Flash-Next q2_0 down at K 320, 4-token verify 43.0 to 29.8 us | no gain on our down shapes: drop |
| Memory speed over 256 MiB, 1 GiB and 4 GiB spans (`tests/vram_bw.sh`; ExLlamaV3 #813) | about 625-639 GB/s to 600 MiB; theirs fell to 539 past it on an R9700 | a drop past 600 MiB: the expert floor uses the wrong speed; recompute SHORTCUTS.md's expert floor |

## 3. Served A/Bs on the final set (about 5 hours)

Paired, with the usual repeats (six an arm where the effect may be about 1 %).

| Item | Expected | Stop or change course if |
|---|---|---|
| Each bench winner from step 2, one switch an arm against off | at most its part's gap; a dense win 0-0.3 ms a step | a gain beyond its part's gap: a bug |
| `G4R_GV_UNI` alone, read against the TIGHT result | 0 with one request; 0-0.5 ms with two | bits differ: a bug |
| `G4R_WM_PREFETCH=0` on prompts | 2-4 % on prompts (bench figure); 0 on decode | no prompt gain: take the switch out |
| One untimed served run with `G4R_NGRAM_LOG=2` on the standard texts plus one long new text, then `tools/profile/ngram_cache_sim.py` on the log | a cache would save about 0.2 ms a step, more on new text | under 0.2 ms at 1 GiB: no cache |

## 4. Lossy (about 2 hours)

| Item | Expected | Stop or change course if |
|---|---|---|
| Fused multiply-add in the dense rows (`-DQ4G_FMA` build) | 1-5 % a call on the 18 Dec bench, about 10 % at 3 rows; about 0.3 ms a step. Never served, because it changes the bits | no served gain: stop before scoring. If it gains, score it against the original as set B was |

## 5. Only if step 3 leaves the dense and expert gaps where they are

Each needs writing first, days each, in this order:

1. The shared expert in the routed launch at its own type (ExLlamaV3 #627; at most 1.9 %).
2. An exact screen for the output layer. It needs the maintainer's ruling on a screening copy first, so ask before writing.
3. Prompt expert tiles left part-full by skewed routing (up to about 2.6 s of a 135K prompt).
4. One launch for matrices that share an input (about 0.1 ms, 0.45 at best).

## Not for the card

The upstream reports for items only Radiance can change. Those wait for the maintainer.

## Report

When each step finishes: its paired gain and range, whether the bits stayed the same, and what was dropped.
