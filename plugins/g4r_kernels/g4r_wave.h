/* g4r_wave.h -- the plugin's wave sum: r4d_wave_sum (r4d_common.h, Radiance's, kept byte for byte) with its result pinned.
 *
 * Every caller sums a value over the wave and then stores it from one lane: `v = sum(acc); if (lane == 0) store(v)`. A compiler
 * may move the sum's last steps into that branch, where only lane 0 runs. A DPP or v_permlanex16 step there reads lanes that are
 * off: DPP with bound_ctrl reads 0 for them, v_permlanex16 without fetch-inactive its own value, and the sum is wrong. ROCm 7.1 did
 * this on gfx1201 (aiter #9613, merged 16 Dec 2026: a block sum came out three quarters of the truth). Our checksums pass on today's
 * compiler, which sinks only the last plain add (tests/wave_sum_sink.sh shows it), but nothing stopped the next one.
 *
 * The empty asm takes the sum as an operand that it may change, so every step before it has to run where it stands, with the whole
 * wave on, and nothing after it can be computed earlier. It emits no instruction, and the value is the same: the same bits.
 * tests/wave_sum_sink.sh checks the guard; tools/profile/isa_rules.py --rule sunk looks for exchanges under a narrowed exec in a
 * whole build. */
#pragma once
#include "r4d_common.h"

__device__ __forceinline__ float g4r_pin(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(v));
#endif
    return v;
}
__device__ __forceinline__ float g4r_wave_sum(float v) { return g4r_pin(r4d_wave_sum(v)); }
