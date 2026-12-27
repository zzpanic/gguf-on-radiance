/* A stand-in for HIP on the CPU, for tests/inject_emu.sh and tests/tolerance_test.py: each block's threads run as host threads with a barrier, so
 * g4r_inject.hip's kernel runs unchanged and its result can be checked without a card. Not a model of the card's timing,
 * memory or arithmetic library: only of what a block's threads see. */
#pragma once
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <tuple>
#include <vector>
#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(x)
#define __shared__ static
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct emu_u3 { unsigned x = 0, y = 0, z = 0; };
inline thread_local emu_u3 blockIdx, threadIdx;
inline emu_u3 blockDim, gridDim;
inline std::barrier<>* emu_bar = nullptr;
inline void __syncthreads() { emu_bar->arrive_and_wait(); }
typedef void* hipStream_t;
enum hipError_t { hipSuccess = 0, hipErrorUnknown = 1 };
enum hipMemcpyKind { hipMemcpyHostToDevice, hipMemcpyDeviceToHost };
inline hipError_t hipMalloc(void** p, size_t n) { *p = std::calloc(1, n); return *p ? hipSuccess : hipErrorUnknown; }
enum { hipHostMallocCoherent = 0x40000000 };
inline hipError_t hipHostMalloc(void** p, size_t n, unsigned) { return hipMalloc(p, n); }
inline hipError_t hipFree(void* p) { std::free(p); return hipSuccess; }
inline hipError_t hipMemcpy(void* d, const void* s, size_t n, hipMemcpyKind) { std::memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipGetLastError() { return hipSuccess; }
/* Blocks one after another; a block's threads at once. */
template <class F>
inline void emu_run(dim3 g, dim3 b, F f) {
    gridDim = { g.x, g.y, g.z }; blockDim = { b.x, b.y, b.z };
    for (unsigned bx = 0; bx < g.x; ++bx) {
        std::barrier<> bar((std::ptrdiff_t)b.x);
        emu_bar = &bar;
        std::vector<std::thread> ts;
        for (unsigned tx = 0; tx < b.x; ++tx)
            ts.emplace_back([&, bx, tx] { blockIdx = { bx, 0, 0 }; threadIdx = { tx, 0, 0 }; f(); });
        for (auto& t : ts) t.join();
    }
}
template <class... P, class... A>
inline int emu_emit(void (*k)(P...), dim3 g, dim3 b, const A&... args) {
    std::tuple<P...> vals(static_cast<P>(args)...);
    emu_run(g, b, [&] { std::apply(k, vals); });
    return 0;
}
#define R4D_EMIT(stream, kernel, grid, block, lds, ...) emu_emit((kernel), (grid), (block), __VA_ARGS__)
#define hipLaunchKernelGGL(k, g, b, lds, s, ...) emu_emit((k), (g), (b), __VA_ARGS__)
