# RDNA4 (`gfx1201`) Machine-Code Audit Report — `zzpanic/gguf-on-radiance`

> **Target audience:** Repo author / coding agent (LLM-actionable).  
> **Toolchain audited:** ROCm 10.1 / LLVM 24.0 (`--offload-arch=gfx1201 -O3 -ffp-contract=off -std=c++17`), analyzed with `radisa` + `radmath` (AMD RDNA4 ISA XML v1.1.1 / 707-page manual).  
> **Scope:** **517 compiled kernels** (**2,493,742** RDNA4 instructions, 100% operand-model coverage).

---

## Executive Summary

| Translation Unit | Active in `CMakeLists.txt` | Kernels | Instructions | `radisa` Status | Errors | Warnings | Dual-Pipe `d16` Hazards | `BAD_HOT_SPILL` |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `plugins/q4g_kernels/q4g_kernels.hip` | **Yes** | 133 | 1,157,973 | **FAIL** | **45** (`CHAIN_MISSING_DCACHE_INV`) | 0 | 0 | 0 |
| `plugins/q4g_kernels/q4g_wmma.hip` | **Yes** | 18 | 194,938 | **PASS** | **0** | 0 | 0 | 0 |
| `plugins/q4g_kernels/r4d_ds41_ggml_mr.hip` | No (ref) | 328 | 1,108,784 | **FAIL** | **164** (`CHAIN_MISSING_DCACHE_INV`) | 0 | 0 | 0 |
| `plugins/q4g_kernels/r4d_ggml_wmma.hip` | No (ref) | 38 | 32,047 | **FAIL** | **19** (`CHAIN_MISSING_DCACHE_INV`) | 0 | 0 | 0 |

- **All 228 errors** across the repository (`45` active + `183` in unbuilt reference files) come from **one single root cause** in `plugins/q4g_kernels/r4d_chain.h`.
- **Zero** waitcnt, barrier, SGPR-ALU, WMMA, VOPD-error, or dual-pipe D16 subregister hazards exist anywhere in the 2.49M instructions.
- **Zero** hot-loop VGPR scratch spills (`BAD_HOT_SPILL`) exist anywhere.

---

## Issue #1 [CRITICAL / BUG]: `CHAIN_MISSING_DCACHE_INV` in `plugins/q4g_kernels/r4d_chain.h`

### Diagnosis
In `plugins/q4g_kernels/r4d_chain.h`:
- `r4d_chain_rec()` (lines 42–51) reads `R4dChainRec` (`magic`, `target`, `ctr`, `check`) from `[kernarg + 992]` (`RAD_CHAIN_KARG_OFF = 0x3e0`) using scalar loads (`s_load_b64`).
- `r4d_chain_wait_impl()` (lines 101–124) calls `r4d_chain_rec()` **before** `r4d_chain_acquire(Scalar)` executes `s_dcache_inv` + `s_wait_kmcnt 0x0`.
- On **GFX12 (RDNA4)**, when an AQL kernarg ring slot is reused on a subsequent lap, the CU scalar data cache can return a **stale `R4dChainRec`** from the previous launch that still passes the XOR `check`, causing `r4d_chain_wait_impl()` to wait on or skip with a stale counter/target (upstream Radiance **PR #1104**).

### Exact Fix (Unified Diff)
Apply this patch to `plugins/q4g_kernels/r4d_chain.h` (syncs with upstream Radiance PR #1104):

```diff
--- a/plugins/q4g_kernels/r4d_chain.h
+++ b/plugins/q4g_kernels/r4d_chain.h
@@ -36,6 +36,15 @@ struct R4dChainRec {
     unsigned long long  check;
 };
 
+// Empty the scalar data cache ahead of the deciding record read at kernarg offset 992 (PR #1104):
+// the kernarg ring reuses slots a lap later, and a whole stale record from the previous lap passes
+// the XOR check before the acquire behind the wait runs.
+__device__ __forceinline__ void r4d_chain_flush_scalar() {
+#if defined(__GFX12__)
+    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
+#endif
+}
+
 // The record, or null where it is not the engine's. Read from the argument segment (scalar loads)
 // at both ends of the kernel, so nothing is held across the body: a register-heavy body (the
 // split-KV decode attention) would otherwise pay for the pointer.
@@ -99,6 +108,9 @@ __device__ __forceinline__ void r4d_chain_acquire(bool scalar = true) {
 // The wait itself; `Scalar` false leaves the scalar data cache alone (see r4d_chain_wait_vec).
 template <bool Scalar>
 __device__ __forceinline__ void r4d_chain_wait_impl() {
+#ifndef R4D_CHAIN_SURVEY_NO_SCALAR
+    r4d_chain_flush_scalar();
+#endif
     const R4dChainRec* r = r4d_chain_rec();
     if (!r) return;
     if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
```

### Complete Error List (`plugins/q4g_kernels/q4g_kernels.hip` — all 45 active errors)

| # | PC | Rule | Machine Instruction | Demangled Kernel |
|---:|---|---|---|---|
| 1 | `0x34f00` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[4:5], s[0:1], 0x3e0` | `void gg_gemv_kernel<0, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 2 | `0x43d04` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<0, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 3 | `0x4c604` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[4:5], s[0:1], 0x3e0` | `void gg_gemv_kernel<0, 2, false, float, r4dchain>(GgGemvArgs)` |
| 4 | `0x5a604` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<0, 1, false, float, r4dchain>(GgGemvArgs)` |
| 5 | `0x62304` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[4:5], s[0:1], 0x3e0` | `void gg_gemv_kernel<0, 2, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 6 | `0x70504` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<0, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 7 | `0xba404` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<1, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 8 | `0xc7704` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<1, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 9 | `0xcf500` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<1, 2, false, float, r4dchain>(GgGemvArgs)` |
| 10 | `0xdba00` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<1, 1, false, float, r4dchain>(GgGemvArgs)` |
| 11 | `0xe2c00` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<1, 2, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 12 | `0xef400` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<1, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 13 | `0x131804` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<2, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 14 | `0x14b604` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<2, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 15 | `0x166900` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<2, 2, false, float, r4dchain>(GgGemvArgs)` |
| 16 | `0x17fc00` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<2, 1, false, float, r4dchain>(GgGemvArgs)` |
| 17 | `0x19a400` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<2, 2, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 18 | `0x1b3900` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<2, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 19 | `0x269404` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<3, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 20 | `0x284304` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<3, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 21 | `0x2a0300` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<3, 2, false, float, r4dchain>(GgGemvArgs)` |
| 22 | `0x2ba400` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[4:5], s[0:1], 0x3e0` | `void gg_gemv_kernel<3, 1, false, float, r4dchain>(GgGemvArgs)` |
| 23 | `0x2d5a00` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<3, 2, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 24 | `0x2efe00` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[4:5], s[0:1], 0x3e0` | `void gg_gemv_kernel<3, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 25 | `0x3ac104` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<4, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 26 | `0x3c2e04` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<4, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 27 | `0x3dad04` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<4, 2, false, float, r4dchain>(GgGemvArgs)` |
| 28 | `0x3f0c04` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<4, 1, false, float, r4dchain>(GgGemvArgs)` |
| 29 | `0x407f04` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<4, 2, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 30 | `0x41e104` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<4, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 31 | `0x4bd804` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<5, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 32 | `0x4ca704` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[0:1], s[0:1], 0x3e0` | `void gg_gemv_kernel<5, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 33 | `0x4d2300` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[4:5], s[0:1], 0x3e0` | `void gg_gemv_kernel<5, 2, false, float, r4dchain>(GgGemvArgs)` |
| 34 | `0x4de200` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<5, 1, false, float, r4dchain>(GgGemvArgs)` |
| 35 | `0x4e5200` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[4:5], s[0:1], 0x3e0` | `void gg_gemv_kernel<5, 2, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 36 | `0x4f1400` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_gemv_kernel<5, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 37 | `0x532000` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[4:5], s[0:1], 0x3e0` | `void gg_gemv_kernel<6, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 38 | `0x539004` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[4:5], s[0:1], 0x3e0` | `void gg_gemv_kernel<6, 1, false, float, r4dchain>(GgGemvArgs)` |
| 39 | `0x53f404` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[4:5], s[0:1], 0x3e0` | `void gg_gemv_kernel<6, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 40 | `0x5cb800` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_embed_kernel<0, r4dchain>(int const*, unsigned char const*, long long, unsigned short*, long long, int, int, int, long long, float)` |
| 41 | `0x5cdf00` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_embed_kernel<1, r4dchain>(int const*, unsigned char const*, long long, unsigned short*, long long, int, int, int, long long, float)` |
| 42 | `0x5d0500` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_embed_kernel<2, r4dchain>(int const*, unsigned char const*, long long, unsigned short*, long long, int, int, int, long long, float)` |
| 43 | `0x5d3000` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_embed_kernel<3, r4dchain>(int const*, unsigned char const*, long long, unsigned short*, long long, int, int, int, long long, float)` |
| 44 | `0x5d5d00` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_embed_kernel<4, r4dchain>(int const*, unsigned char const*, long long, unsigned short*, long long, int, int, int, long long, float)` |
| 45 | `0x5d8100` | `CHAIN_MISSING_DCACHE_INV` | `s_load_b64 s[2:3], s[0:1], 0x3e0` | `void gg_embed_kernel<6, r4dchain>(int const*, unsigned char const*, long long, unsigned short*, long long, int, int, int, long long, float)` |

*(The same patch to `r4d_chain.h` simultaneously fixes all 164 errors in `r4d_ds41_ggml_mr.hip` and all 19 errors in `r4d_ggml_wmma.hip`.)*

---

## Issue #2 [INFO / PERF]: SGPR Lane-Spills in `gg_gemv_kernel` (`q4g_kernels.hip`)

52 of 133 kernels in `q4g_kernels.hip` spill SGPRs into VGPR lanes (`OK_SGPR_LANE_SPILL`: 0 scratch bytes, 0 memory traffic, **not a bug**). However, the top 26 — **every single `MOE = true` instantiation** — spill **34–55 SGPRs** (`69–134` `v_readlane`/`v_writelane` ops at loop depth 5), compared to only `0–17` SGPR spills for `MOE = false`.

### Root Cause Hint for Optimization
In `plugins/q4g_kernels/q4g_kernels.hip:388–492`, the `if constexpr (MOE)` path holds `A.off`, `A.sorted`, `A.wtab`, `A.w_es`, `A.n_expert`, `A.top_k`, `A.a_sorted`, `A.AR`, `A.ipe`, `cur_e`, `cur_p`, `rs`, `re`, and `livem` live across the inner `gg_row` loop. Keeping `GgGemvArgs` fields reloaded from kernarg/LDS only outside the inner `rg`/`k` loop (or splitting the expert-setup header into a `__noinline__` or tighter scope) can eliminate most of these 34–55 SGPR spills on `MOE = true`.

### Complete List of All 52 `OK_SGPR_LANE_SPILL` Kernels (sorted by severity)

| # | VGPRs | SGPR Spills | `v_readlane`/`v_writelane` Ops | Max Loop Depth | Demangled Kernel |
|---:|---:|---:|---:|---:|---|
| 1 | 102 | 55 | 134 | 5 | `void gg_gemv_kernel<5, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 2 | 94 | 55 | 133 | 5 | `void gg_gemv_kernel<5, 2, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 3 | 113 | 54 | 109 | 5 | `void gg_gemv_kernel<6, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 4 | 69 | 53 | 106 | 5 | `void gg_gemv_kernel<5, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 5 | 65 | 51 | 101 | 5 | `void gg_gemv_kernel<5, 1, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 6 | 109 | 51 | 101 | 5 | `void gg_gemv_kernel<6, 1, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 7 | 102 | 50 | 101 | 5 | `void gg_gemv_kernel<3, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 8 | 90 | 47 | 93 | 5 | `void gg_gemv_kernel<2, 1, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 9 | 98 | 47 | 93 | 5 | `void gg_gemv_kernel<3, 1, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 10 | 103 | 46 | 110 | 5 | `void gg_gemv_kernel<0, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 11 | 98 | 44 | 107 | 5 | `void gg_gemv_kernel<0, 2, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 12 | 68 | 44 | 90 | 5 | `void gg_gemv_kernel<0, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 13 | 82 | 44 | 88 | 5 | `void gg_gemv_kernel<4, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 14 | 95 | 42 | 86 | 5 | `void gg_gemv_kernel<2, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 15 | 78 | 42 | 83 | 5 | `void gg_gemv_kernel<4, 1, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 16 | 165 | 41 | 95 | 5 | `void gg_gemv_kernel<1, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 17 | 216 | 40 | 93 | 5 | `void gg_gemv_kernel<3, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 18 | 192 | 40 | 92 | 5 | `void gg_gemv_kernel<2, 2, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 19 | 192 | 40 | 90 | 5 | `void gg_gemv_kernel<4, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 20 | 64 | 40 | 81 | 5 | `void gg_gemv_kernel<0, 1, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 21 | 192 | 39 | 92 | 5 | `void gg_gemv_kernel<4, 2, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 22 | 216 | 39 | 90 | 5 | `void gg_gemv_kernel<2, 2, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 23 | 216 | 38 | 90 | 5 | `void gg_gemv_kernel<3, 2, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 24 | 159 | 37 | 86 | 5 | `void gg_gemv_kernel<1, 2, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 25 | 92 | 36 | 72 | 5 | `void gg_gemv_kernel<1, 1, true, unsigned short, r4dchain>(GgGemvArgs)` |
| 26 | 88 | 34 | 69 | 5 | `void gg_gemv_kernel<1, 1, true, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 27 | 99 | 17 | 36 | 5 | `void gg_gemv_kernel<5, 2, false, float, r4dchain>(GgGemvArgs)` |
| 28 | 99 | 17 | 36 | 5 | `void gg_gemv_kernel<5, 2, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 29 | 109 | 14 | 30 | 5 | `void gg_gemv_kernel<6, 1, false, float, r4dchain>(GgGemvArgs)` |
| 30 | 109 | 14 | 30 | 5 | `void gg_gemv_kernel<6, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 31 | 95 | 12 | 23 | 5 | `void gg_gemv_kernel<5, 2, false, float, R4dUnchained>(GgGemvArgs)` |
| 32 | 95 | 12 | 23 | 5 | `void gg_gemv_kernel<5, 2, false, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 33 | 99 | 9 | 21 | 5 | `void gg_gemv_kernel<3, 1, false, float, r4dchain>(GgGemvArgs)` |
| 34 | 99 | 9 | 21 | 5 | `void gg_gemv_kernel<3, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 35 | 64 | 9 | 18 | 5 | `void gg_gemv_kernel<5, 1, false, float, r4dchain>(GgGemvArgs)` |
| 36 | 64 | 9 | 18 | 5 | `void gg_gemv_kernel<5, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 37 | 107 | 9 | 17 | 5 | `void gg_gemv_kernel<6, 1, false, float, R4dUnchained>(GgGemvArgs)` |
| 38 | 107 | 9 | 17 | 5 | `void gg_gemv_kernel<6, 1, false, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 39 | 62 | 8 | 16 | 5 | `void gg_gemv_kernel<5, 1, false, float, R4dUnchained>(GgGemvArgs)` |
| 40 | 62 | 8 | 16 | 5 | `void gg_gemv_kernel<5, 1, false, unsigned short, R4dUnchained>(GgGemvArgs)` |
| 41 | 99 | 6 | 15 | 5 | `void gg_gemv_kernel<0, 2, false, float, r4dchain>(GgGemvArgs)` |
| 42 | 99 | 6 | 15 | 5 | `void gg_gemv_kernel<0, 2, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 43 | 64 | 3 | 6 | 5 | `void gg_gemv_kernel<0, 1, false, float, r4dchain>(GgGemvArgs)` |
| 44 | 64 | 3 | 6 | 5 | `void gg_gemv_kernel<0, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 45 | 92 | 3 | 6 | 5 | `void gg_gemv_kernel<2, 1, false, float, r4dchain>(GgGemvArgs)` |
| 46 | 92 | 3 | 6 | 5 | `void gg_gemv_kernel<2, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 47 | 78 | 3 | 6 | 5 | `void gg_gemv_kernel<4, 1, false, float, r4dchain>(GgGemvArgs)` |
| 48 | 78 | 3 | 6 | 5 | `void gg_gemv_kernel<4, 1, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 49 | 216 | 1 | 2 | 5 | `void gg_gemv_kernel<2, 2, false, float, r4dchain>(GgGemvArgs)` |
| 50 | 216 | 1 | 2 | 5 | `void gg_gemv_kernel<2, 2, false, unsigned short, r4dchain>(GgGemvArgs)` |
| 51 | 216 | 1 | 2 | 5 | `void gg_gemv_kernel<3, 2, false, float, r4dchain>(GgGemvArgs)` |
| 52 | 216 | 1 | 2 | 5 | `void gg_gemv_kernel<3, 2, false, unsigned short, r4dchain>(GgGemvArgs)` |

---

## Issue #3 [INFO / BENIGN]: Cold VGPR Spills at 256-VGPR Cap in `q4g_wmma.hip`

3 of 18 kernels in `plugins/q4g_kernels/q4g_wmma.hip` hit the 256-VGPR hardware limit:

| Kernel | VGPRs | VGPR Spills | Scratch / Lane | Loop Depth of Spills | Verdict |
|---|---:|---:|---:|---:|---|
| `gg_wm_kernel<3, 3, true, unsigned short>` | 256 | 3 | 16 B | 0 (prologue/epilogue only) | `OK_COLD_SPILL` (0% hot tax) |
| `gg_wm_kernel<3, 3, false, float>` | 256 | 1 | 8 B | 0 (prologue/epilogue only) | `OK_COLD_SPILL` (0% hot tax) |
| `gg_wm_kernel<3, 3, false, unsigned short>` | 256 | 1 | 8 B | 0 (prologue/epilogue only) | `OK_COLD_SPILL` (0% hot tax) |

No action required unless further register pressure is added to type `3` (`iq3_s`), as it has zero VGPR headroom left before spilling into the K-loop.

---

## Issue #4 [OPTIONAL ENHANCEMENTS]

1. **Missing `r4dchain` variants in `plugins/q4g_kernels/q4g_wmma.hip`:**
   `q4g_wmma.hip` includes `r4d_chain.h` (line 7), but `gg_wm_kernel` (line 448) only instantiates unchained kernels. After applying Issue #1, adding a `class CH = R4dUnchained` template parameter (matching `gg_gemv_kernel`) enables AQL chaining for prefill launches.
2. **LDS Padding in `q4g_kernels.hip:401` (`XRC = A.KC + A.KC / 8`):**
   12.5% LDS padding overhead can be replaced with a 0%-overhead bijective XOR swizzle if you want to raise `A.XLM` so more activation rows stay resident in LDS without K-chunk restaging (`q4g_kernels.hip:464–473`).
3. **Graph-level fusion for `q4g_regroup_kernel` (`q4g_kernels.hip:1023`):**
   Internally proved `PROVEN_GLOBAL_OPTIMUM` (0% optimality gap, 16 waves/SIMD) by Z3 `lift-loop`; any further speedup requires fusing it into the adjacent GDN/SSM kernel.

---

## Verification Steps After Fixing

Re-compile `q4g_kernels.hip` and `q4g_wmma.hip` for `gfx1201` and verify `radisa` reports **0 errors, 0 warnings**:

```bash
clang++ -x hip --offload-arch=gfx1201 --cuda-device-only -O3 -ffp-contract=off -std=c++17 \
  -I/opt/rocm/include -Iplugins/q4g_kernels -Ivendor/libquant -I$RADIANCE_DIR/abi -I$RADIANCE_DIR/libr4d \
  -c plugins/q4g_kernels/q4g_kernels.hip -o q4g_kernels.o

python3 -m radisa check q4g_kernels.o --llvm-mc /opt/rocm/core-10.1/lib/llvm/bin/llvm-mc
# Expected after fix: 133 kernel(s), 0 error(s), 0 warning(s) -> PASS
```
