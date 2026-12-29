# G11, the last Coder speedup round (plan 0o): branch claude/project-thread-n0ttck, a fast-forward of g9-stack (d076284)

Every switch is off by default; with all of them off every existing kernel is the same code as before (cloud
compile check below). llama's commands are in tools/g9/NEXT.md section 0 on the branch.

| Order | Item | Switch | What it does | Commit |
|---|---|---|---|---|
| 1 | B19 | `Q4G_I8_HOLD=1`, `2` or `3` | int8 gate_up kernel: after the staging barrier each lane loads once a pass the values the row loop re-reads from LDS for every weight row: 1 the activation scales, 2 also the first unit's int8 activations, 3 all three units'. Same LDS values, same order, same bits. Stacks on WIDE; ignored with EARLY, PIPE or Q4G_NT_MOE. | 84fe2cf |
| 2-4 | HC0, HC1, HC2 | `Q4G_HC=1/2/3` (`Q4G_HC_FMAX`, default 7) | `hc_read` / `hc_write_read` rows for bf16 at M <= 8, declared only when `Q4G_HC` is set (`q4g_hc.hip`, copied from 2.9.0's `libr4d/r4d_hc_bf16.hip` via the hc-src branch). HC0: Radiance's kernels and launch decisions as they are. HC1: kernel A loads all of a thread's h and gain (and y) values before the norm, at hc 4, n 2560. HC2: kernel A and the up-mix as one grid at 1..7 rows, up-mix waves loading their W_up rows before the wait. On g9-stack at 6dd89f4 since 14 Dec. | 3c1eae9 (tools 01c37e5) |
| 5 | B18 | `Q4G_GV_W4=1` | dense q4_K, iq4_xs, iq4_nl decode rows at N <= 1024, one row a wave: four-wave blocks (128 threads), so the shared expert's N = 640 gate and up run 160 blocks, not 80. Each row keeps its wave, lanes, unit order and wave sum. Not with B6 on the type, nor B4, B5, B13, B8, B14. | 8e51292 |
| 6 | C1 (CU mode) | `Q4G_I8_CU=1` | `gg_i8_cu_kernel`: the int8 expert kernel's same source (now `q4g_i8_body.inc`) built with `target("cumode")` on the function, the per-function form of `-mcumode`, so no second object or CMake change. Launched for the served forms only: OPT 0, WIDE, TRI and the silu fold. | 84fe2cf (with B19: both edit the int8 kernel's body) |
| 7 | SGB | `Q4G_WMMA_SGB=1` or `2` | `gg_wm_kernel` (matrix-core prompt rows): each step's region gets `sched_group_barrier` groups: 1 = an LDS A-fragment read then that tile's two WMMAs, per row tile; 2 = the same with up to four VALU instructions after each WMMA. The step's existing `sched_barrier(0)` stays. Decode verify at depth 1 runs the int8 rows, not WMMA, so this is judged on prompt time. `r4d_ggml_wmma.hip` (iq2_xxs and q8_0, not Coder's types) is left as it was. | 3278047 |

Tools (switches.conf lines, regs rules, NEXT.md section 0 with llama's commands and step hc-0): d3e1d92.

**Cloud compile** (clang 20, gfx1201, -O3 -ffp-contract=off -DQ4G_I8, against d076284's files):
- q4g_kernels.hip: 797 of 797 existing kernels have the same code; 86 new.
- q4g_wmma.hip: 21 of 21 existing kernels the same; 42 new.
- No new kernel uses scratch or spills VGPRs.
- B18's six kernels: the same VGPRs and SGPR spills (to lanes, not memory) as the eight-wave kernels they replace (q4_K 127, iq4_xs 109, iq4_nl 95).
- C1's 32 kernels: the same VGPRs as their normal twins; CU mode confirmed in the code-object notes (workgroup_processor_mode 0 on exactly those 32).
- B19, VGPRs chained / unchained, against WIDE alone: iq2_s 105/96 -> h1 105/96, h2 108/107, h3 140/139; iq3_s 126/125 -> 126/125, 126/125, 153/151; iq3_xxs 105/96 -> 105/96, 105/103, 137/134; iq2_s sb2 111/110 -> 111/110, 112/111, 144/143.
- SGB: 202-248 VGPRs against the base forms' 204-248.
- HC0-HC2 (q4g_hc.hip, 3c1eae9): 116 kernels, no scratch, no spills. Kernel A 75-77 VGPRs, A with the preload 92-94, A with the write 75-77 and with the write and preload 107-109, the fused grid 92-150. Existing kernels untouched (a file of its own; no shared header changed).
