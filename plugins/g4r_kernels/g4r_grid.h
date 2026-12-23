/* g4r_grid.h -- the workgroup's y index, read safely.
 *
 * gfx12 keeps the y and z workgroup ids in the two halves of TTMP7. Where a kernel doesn't read z, the compiler takes the
 * whole register for y and leaves the 16-bit mask out, and an interrupted wave's saved trap state can leave bits in the upper
 * half (Radiance 2.12.1 fixed its own kernels for this, by flattening their grids). The empty asm hides where the value came
 * from, so the mask stays. Every launch with a second dimension keeps it at 65,535 or less. */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
__device__ __forceinline__ uint32_t g4r_block_y() {
    uint32_t y = blockIdx.y;
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
    __asm__("" : "+s"(y));
#endif
    return y & 0xffffu;
}
