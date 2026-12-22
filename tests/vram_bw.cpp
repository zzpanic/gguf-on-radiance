/* vram_bw -- the card's VRAM read rate, as a gate before served timing (tests/vram_bw.sh).
 * 22 Dec: a power-level restore left the data-fabric clock at its lowest for a day and VRAM reads at 159 of the
 * R9700's 640 GB/s; every served time taken then was a quarter-speed card's. Reads a 2 GiB buffer (far past the
 * 64 MB Infinity Cache) with four independent 16-byte loads in flight a thread, after ~2 s of warm-up so the
 * clocks have ramped; prints the median of 30 timed passes in GB/s. */
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>
__global__ void rd4(const uint4* __restrict__ p, size_t n, unsigned* out) {
    const size_t st = (size_t)gridDim.x * blockDim.x;
    unsigned a = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i + 3 * st < n; i += 4 * st) {
        const uint4 v0 = p[i], v1 = p[i + st], v2 = p[i + 2 * st], v3 = p[i + 3 * st];
        a ^= v0.x ^ v1.y ^ v2.z ^ v3.w ^ v0.w ^ v1.x ^ v2.y ^ v3.z;
    }
    if (a == 0x12345678u) out[0] = a;   /* keeps the loads */
}
int main() {
    const size_t B = (size_t)2 << 30;
    void* a; unsigned* o;
    if (hipMalloc(&a, B) || hipMalloc(&o, 4) || hipMemset(a, 1, B)) { std::fprintf(stderr, "vram_bw: allocation failed\n"); return 2; }
    for (int k = 0; k < 200; ++k) rd4<<<8192, 256>>>((const uint4*)a, B / 16, o);
    (void)hipDeviceSynchronize();
    hipEvent_t s, e; (void)hipEventCreate(&s); (void)hipEventCreate(&e);
    std::vector<float> r;
    for (int k = 0; k < 30; ++k) {
        (void)hipEventRecord(s); rd4<<<8192, 256>>>((const uint4*)a, B / 16, o); (void)hipEventRecord(e);
        (void)hipEventSynchronize(e); float ms; (void)hipEventElapsedTime(&ms, s, e); r.push_back((float)(B / ms / 1e6));
    }
    std::sort(r.begin(), r.end());
    std::printf("%.1f\n", r[15]);
    return 0;
}
