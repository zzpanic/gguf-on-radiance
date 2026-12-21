# Adding a kernel or a model: what to apply, what to measure again

What the speed work on Flash-Next Coder taught, as a checklist for the next block type, shape or model. The evidence for each line
is in [attempts/README.md](attempts/README.md); its figures are from that model on one R9700 and are a reason to test something
elsewhere, not a promise. Tools are described in [TESTS.md](TESTS.md).

**This page is the reference. [OPTIMISING.md](OPTIMISING.md) has the rules and the order of work,** in passes: sections 1 and 2 here are for its
pass 1, section 5 for passes 2 and 3, sections 3, 4, 6 and 7 for passes 4 and 5, section 8 for all of them.

## 1. Before writing a kernel

- [ ] **List the shapes and types.** For every quantised tensor: block type, inputs (K), outputs (N), how many layers. Read them from
      the GGUF header; a plan (`PACK_PLAN=1`) then shows which have no kernel.
- [ ] **Is there a kernel already?** Radiance's own comes first. A type with no kernel gets one: **never convert the weights to another
      type**, not even where the values would survive. This repository serves blocks as published (an `mxfp4` to `q8_0` conversion
      failed on NemoChonk, whose smallest scales f16 can't hold).
- [ ] **Find the limits that a new shape crosses.** A shape outside a fast kernel's limits still runs, on a slower kernel, without
      a message. Known ones are in section 4.
- [ ] **Work out the ceiling first.** Bytes read a token (dense weights + output layer + the experts used), over the card's 640 GB/s.
      Flash-Next Coder reached about half of that. It shows which part is worth working on: if the new kernel reads a small share of the
      bytes, the best version of it won't show.
- [ ] **Add the PCIe cost** when experts don't all fit on the card: bytes read from system RAM over about 12 GB/s. It can outweigh every kernel.

## 2. The card: what a kernel has to fit

An R9700 is RDNA 4, `gfx1201`, 300 W. Sources: **M** measured here, **R** Radiance 2.11.0's own notes (`libr4d/README.md`,
`libr4d/isa/README.md`), **C** the compiler's occupancy report, **A** AMD's figures or published deep dives.

**Memory**

| Fact | So | |
|---|---|---|
| 640 GB/s, 64 CUs, 64 MB Infinity Cache, 8 MB L2 | A step reads gigabytes, so nothing is still cached at the next step: every step streams its weights. Within a layer, a weight read by two token rows is fetched once | A |
| Most kernels that stream weights are limited by memory; our dense rows past the first token row are limited by arithmetic, +12-16 µs a row on 21 MB | Find out which one limits a kernel before changing it: one that waits for memory gains about 1 % from fewer instructions | R, M |
| The output layer reached 77 % of the bandwidth, the 2-bit draft head 95 %, dense rows 51-64 % | The dense rows have the most room | M |
| System RAM over PCIe 3.0 x16: 11.9 GB/s; a 2 MB expert takes 0.18 ms | About 50 times slower than the card's memory. PCIe 4.0 or 5.0 hosts pay less | M |

**Registers and waves**

| Fact | So | |
|---|---|---|
| 1,536 vector registers a SIMD in wave32, handed out in steps of 24, at most 16 waves | Up to 96 registers: 16 waves. 120: 12. 144: 10. 192: 8. Crossing a step by one register loses a whole wave | C |
| 256 registers is the most one kernel can have | Past it, it spills. Spills in a setup section are harmless, in the weight loop they aren't | C |
| 128 KB of shared fast memory (LDS) a pair of CUs: 16 KB blocks allow 16 waves, 22.5 KB 10, 32 KB 8 | Staged activations compete with waves: `iq4_xs` went from 48 to 76 µs with 32 KB of padding added | C, M |
| A wave has 32 lanes | Rows that fill half a wave waste half of it (three rows a wave: +0.7 %) | M |

**Instructions**

| Fact | So | |
|---|---|---|
| Matrix cores, 300 W: fp8 and int8 330-350 T/s, bf16 and f16 170-180 | 8-bit operands double the prompt ceiling. The power limit sets these, so time with real data: constant inputs read up to 28 % fast | M, R |
| One fp8 matrix instruction costs about 12.9 plain ones, and plain ones don't hide under it | A prompt kernel's ceiling falls with every extra instruction in its loop | R |
| LDS gives 64 bytes a clock a CU | 256 bytes a matrix instruction in fp8, 512 in bf16; staging more makes LDS the limit | R |
| No packed float-to-bf16 conversion; no 32-deep dense fp8 matrix instruction | bf16 packing is software; don't look for the wider one | R |
| `-ffp-contract=off` keeps llama.cpp's rounding, so no fused multiply-add | Fused is 1-5 % faster a call at 1-2 rows and changes the output. Not used | M |

**Launches**

| Fact | So | |
|---|---|---|
| A kernel has a fixed cost: about 4.5 µs unchained; 2.9 µs for tiny dependent chained ones | Small kernels are mostly fixed cost. Only fewer launches helps them, and chaining takes most of that already | R, M |
| Exactly 1,280 or 1,536 blocks cost 9 µs extra in a small test | Hidden by chaining when served. Padding the grid gained nothing | M |
| Fewer than about 64 blocks can't fill the card | Check the block count of narrow shapes | R |
| The host's 256 MB PCIe window (no resizable BAR) keeps kernel arguments in system RAM | Radiance then leaves chaining off; `RADIANCE_AQL_HOST_CHAIN=1` forces it on | M |
| Argument slots are reused, and the scalar cache isn't emptied by itself | A chained kernel must empty it before its first scalar load (section 8, step 0) | M |

**Measuring**

| Fact | So | |
|---|---|---|
| Long prompts run at the 300 W limit; over about 3 minutes the card went from 67 to 92 °C and lost 3-4 % | Interleave; don't compare a cold card's first run with a warm one's fifth | M |
| The COMPUTE power profile beat stock by 1-2 %; pinning the level to `high` cost 7 % of decode (measured with vLLM) | Record the power profile with every result | M |
| Cache and instruction counters read 0 when the performance level is `manual` | **Set a `profile_*` level first, such as `profile_standard`.** Our counter tests read zeros, and the test host runs at `manual`. Clocks differ at that level, so use it for counts, not times | R |
| Kernel times in a trace are real; the gaps include tracing cost | Trust busy time; treat idle time as an upper bound | R |

## 3. What to apply from the start

These won, and are in the shared kernel source or the default settings. Check that the new shape or type really takes each one.

| Lesson | Gain on the Coder | Applies when | Switch |
|---|---|---|---|
| Expert decode in int8: the weights exact, only the activations rounded | experts about 3 times faster a step than the exact kernels, at 6 token rows | the type has an int8 dot (`q4g_i8_has`), up to 4 token rows a step | `Q4G_I8=1` |
| Hold the activations in registers across weight rows | +5.0 % | the wide ("gate_up") types | `Q4G_I8_HOLD=3` |
| Fill idle lanes: three rows a wave when a row needs only one pass of 32 lanes | +0.7 % | K up to 1,024, `q2_0` and `iq4_nl` **only**, so far | `Q4G_I8_TRI=1` |
| Issue a row's loads together | +0.3 % | the wide types | `Q4G_I8_WIDE=1` |
| Keep row addresses in scalar registers | -0.1 ms a step, 0.3-0.5 % | int8 kernels with no hold, or hold 3 | `Q4G_I8_UNI`, on by default |
| Load what a kernel will need before its first wait (hyper-connection rows) | +1.5 % | models with Flash-Next's hyper-connections | `Q4G_HC=2` |
| Chain launches | part of every figure here | the kernel has a chained form and the engine asks for it | `RADIANCE_AQL_HOST_CHAIN=1` |
| Matrix cores for prompts | prompts only | the type is in `q4g_wm_ok`, or Radiance has its own | `Q4G_NO_WMMA` turns it off |
| Draft coupling, with the draft head's top 8 rescored by the real head | acceptance 66 to 76-79 % on sampled text | the model has a 2-bit draft head; needs a rescoring kernel for the output layer's type | `draft-coupling: on`, `Q4G_DRAFT_RERANK=1` |

**The pattern behind them:** fitting a kernel to its shape won. Removing work from registers won. Prefetching, double-buffering and
merging steps mostly lost, because each adds registers, and more registers mean fewer waves running at once.

## 4. Limits that fail quietly

| Limit | Past it |
|---|---|
| 4 token rows a step (`Q4G_I8_MAXM`; requests x (draft depth + 1)) | the exact expert kernels: slower, and slightly different output |
| K above 3,072 | needs the four-unit form (`kI8K4`, up to 4,096), built for `iq2_xxs`, `iq2_xs` and `iq3_xxs` only |
| K not a multiple of the type's block (256, 64 or 32) | no kernel |
| 1,024 experts a layer | no kernel |
| Kernels that spill registers | slower with nothing in the log; `tools/concurrency/kernel_resources.sh` counts spills |

## 5. What to measure again for every model

Never carry these settings over on trust: each depends on the shapes, or on how often the drafts are right.

- [ ] **The hold form** (`Q4G_I8_HOLD` 1 or 3) for the model's own K. Register cost grows with K and with the rows in a pass.
- [ ] **Passes of 4 rows** in the int8 expert kernel. Taken out on 21 Dec (`Q4G_I8_QUAD`, docs/attempts): it helped the Coder at draft
      depth 2 and 3, which lost to depth 1 anyway. A model drafting deeper should bring it back from history and test it again.
- [ ] **Draft depth,** from 0 up, on greedy and sampled text. Depth 1 was best for the Coder. With experts in system RAM, drafts can cost
      more than they save: each wrong one may pull experts over PCIe.
- [ ] **Where one kernel takes over from another,** by token rows.
- [ ] **Prompt batch size.** 3,072 was slower than 2,048 on the Coder, and 4,096 ran out of memory.
- [ ] **Acceptance at each draft depth**, with the time a step beside it. More accepted drafts can still be slower.
- [ ] **How draft checking does attention.** It should run as decode does, not through the prompt kernel. Already true for Flash-Next
      (tried as one-row queries, no gain); check a model with different attention.
- [ ] **Host pool size, and speed at full context.** The Coder slowed from 18.8 to 29.6 ms a step at 246K, most likely from experts
      pushed off the card.

## 6. What lost: don't start here

| Idea | Result on the Coder |
|---|---|
| Loading the next row while the current one decodes | dense rows -3.3 %; slower in the expert bench |
| Merging the activation or a regroup into a neighbouring kernel | -0.3 to -0.8 % |
| Non-temporal weight reads | -0.3 to -0.4 %: at two or more token rows they throw away reuse |
| Wave64, compute-unit mode on top of hold 3, pinned wave counts | nothing |
| Paired instructions (VOPD), by patching or compiler flag | inside the noise: the dense rows aren't short of issue slots |
| Smaller staging to fit more waves | slower |

Merging is worth another look only where it removes a whole read of the weights, not just a launch. With chaining on, a launch saved
is worth about 0.04 ms.

## 7. From other RDNA 4 kernel work: worth testing here

From [radiance-ktq](https://codeberg.org/keptn42/radiance-ktq) (Apache-2.0; keptn42, Hero422, rkcth, Nunze and others; read at `d745a2b`,
11 Dec 2026: `docs/PERFORMANCE.md`, `CHANGELOG.md` and comments in `plugins/ktqi`). All measured there, mostly on an R9700 held to 210 W, with
its own weight format. **None of it has been tested on this repository's kernels.**

| Finding there | Size there | Here |
|---|---|---|
| A fixed-size LDS variable (`__shared__`) declared beside a run-time-sized one slowed a kernel's main loop, with the same instructions | 690 against 201 µs | **Ours do this too:** the expert decode kernels, int8 and exact, through one counter (`s_nlive`, 16 bytes as compiled), and the matrix-core prompt kernel through 5 counters and a row list (208 bytes). Whether it costs anything here is unknown. Move them into the run-time region and bench: same bits |
| Reading weights with or without the non-temporal hint depends on format, rows and whether the weights are cold | 4-12 % either way | Decode: tested, the hint lost. Prompt kernels: not tested |
| Letting a kernel with a few spills run one wave fewer, or trimming it until one more fits with none | 2-11 % either way | The `iq3_s` prompt kernel spills 1-4 registers outside its loop; little to gain |
| A scheduling fence after each step's weight loads, so the compiler can't sink them to their first use | 4-row decode 15 % slower without it, with their load-sharing change | Our dense decode has none; section 6's load changes lost, but this one wasn't among them |
| Three or four weight loads in flight instead of two | 1-8 % for some rates, 4-18 % worse for others | Tested as `Q4G_GV_NEXT`: lost |
| Narrow weights split into more slices along K | 4-7 % in a bench, nothing when served | A warning, not a lead |
| An expert's weights decoded once for 4 tiles of rows, not 2 | 15-23 % on one prompt kernel, prompts +5-6 % | Tested at 2, 3 and 4 tiles: 3 is best |
| Staged activations placed by `chunk ^ (row & 15)` to avoid LDS bank conflicts | part of a 14-30 % gain on sparse expert decode, with other changes | Not tried on the int8 expert kernels |
| The last layer computed only for rows whose output is used | about 1.5 % of prompts, estimated | Check whether the model plugin does it |

From [saber-engine](https://github.com/GGZ14/saber-engine) (Apache-2.0; GGZ14; read at `a95de6d`, 17 Dec 2026: `docs/QWEN4-HC.md`, and the
comments in `crates/saber-kernels` and `crates/saber-mem`). An engine written for the R9700 that serves Flash-Next on two cards. Measured
there, mostly at 210 W. **Not tested here** unless it says so.

| Finding there | Size there | Here |
|---|---|---|
| **Experts in system RAM.** Recently used ones are moved onto the card, per layer. For prompts, a layer's experts are copied over while the layers before it compute. Guessing the next step's experts and copying them early was studied | no figures in the source | Aimed at our largest flag, decode at long context. Radiance's `expert_tiered` already moves busy experts onto the card; whether it copies any ahead of use is still to be read in `core/place/mover.cpp`. Its own settings come first: `expert-profile` with `expert-pin-top`, at long context |
| Hyper-connection pair as one launch, sum kept in LDS, idle blocks loading the second matrix early, weights read non-temporally | 27.9 to 22.0 µs a mixer at 1 row, 30.4 to 22.2 at 8, on a smaller model | We have a one-launch form (`Q4G_HC=3`, +0.4 %), without the last two parts. Flash-Next has about 96 mixers a step |
| An ordinary `__syncthreads()` waits for every load in flight, so it cancels a prefetch. A barrier for LDS only doesn't | expert decode 12 % faster at 1 row, 22 % at 4, with prefetch | Our expert, dense and prompt loops already use `lds_barrier()`. Some stages of the hyper-connection kernels don't |
| Advancing a 64-bit weight address in vector registers costs carries and stalls; a scalar base plus a 32-bit offset doesn't | 33 to 31 instructions a loop, two stalls fewer | Ours: base tested in scalar registers (`Q4G_I8_UNIP`, nothing); look at the prompt kernels |
| A row stride of 128 bytes in LDS puts all 16 rows of a read on two banks | one kernel 2.2 times faster without conflicts | Check strides of staged tiles; ours are padded by an eighth |
| One pass over the weights for 33-64 rows, not one for every 16 or 32 | output layer 35-38 % faster at 35-40 rows | Only for many requests at once |
| Merging launches | 392 to 312 launches a step, 5 % **slower** | The same lesson as section 6 |

From [qwen4-35b-a3b-tensorfold](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold) (MIT, engine patches Apache-2.0; Jay Leaton; read at
`d2c71fa`, 17 Dec 2026: `r9700/README.md` and the messages and comments of `r9700/patches/hip`). Qwen4-35B-A3B on one R9700 at 300 W.
**Not tested here.**

| Finding there | Size there | Here |
|---|---|---|
| **An exact screen for the output layer.** A small copy of the layer (4 bits, then 2 more) scores every token, with the length of each row's leftover error as a strict upper limit (Cauchy-Schwarz). Only tokens that could still win are computed in full, so the result is the same. Idea credited to powderluv/plasm | no separate figure | **Reopens an idea we dropped** for want of an exact limit (`attempts/`, 19 Dec: at most 0.65 ms of an 18.3 ms step). Costs VRAM for the copy. Better suited to NemoChonk, whose int8 output layer is 17 % of the bytes a token reads |
| Dense matrix-core weights stored at load in the order the instruction wants, read in 512-byte runs | hyper-connection kernels 38 % less time, in int8 | Needs the pack or a layout hook to reorder them; no extra VRAM if the original is dropped. See R4 in `attempts/` |
| Each token's result is the same whatever else shares the step, by using one split and one adding order at every row count | their tests pass at 1 to 63 requests | Ours does this for int8 experts up to 4 rows. Past that the kernel changes |
| The router as many small blocks with no LDS | no separate figure | Radiance's kernel; not ours |

The same author has since published NemoChonk-Nano itself on **two** R9700s
([mistral5-nano-r9700-tensorfold](https://github.com/jayleaton/mistral5-nano-r9700-tensorfold), Apache-2.0, read at `0792d75`, 20 Dec 2026).
**Their figures, not ours**, and every one has twice our memory and bandwidth:

| Finding there | What it means for one card |
|---|---|
| 234.5 tok/s with 3 drafts a step; Radiance, as they report it from another user, 247.3 | Both hold all or most experts on the cards. One card has half the bandwidth and holds fewer |
| An earlier build without drafts: 102.7 tok/s, 35 % of their ceiling; Radiance 71.1 | A first run at a third of the ceiling is normal: for us about 45 tok/s without drafts |
| Radiance went from 71.1 without drafts to 150.2 with them | Drafts are worth about 2x: the first setting to get right |
| Radiance's faster run used the 2-bit draft head and an adaptive draft length of up to 7 | Both settings are in 2.11.0. Try `draft-window: adaptive` after fixed 1-3; it makes greedy output vary |
| They draft 6 a step when the model is sure, and 3 otherwise, and say it beats a fixed 3 on code and JSON | The same idea |
| Weights of 3 and 3.5 bits for experts, **6 bits for the dense layers**: mean KL 0.0072, top-1 95.3 % | The best sign yet that smaller dense layers can be cheap. Dense layers are 72 % of what our token reads |
| A 2.05-bit pack that fits one card: mean KL 0.132, top-1 82.1 %, which they call too lossy | Our IQ2_XS experts are in this range. **Measure KL before calling it usable** |
| Vision in FP16 overflows in the deep layers | Keep the vision tower in bf16 |

Their memory-clock test is a warning: 1,340 MHz passed, but 1,385 gave **wrong tokens with no error in the log**. Compare output hashes after
any change to clocks or voltage.

From [redgum-inference](https://github.com/posidon16/redgum-inference) (MIT; posidon16; read at `3314648`, 20 Dec 2026: `README.md`,
`docs/native-precision.md`, source comments). DeepSeek V4.1 Flash on two R9700s and a 48-core EPYC with 256 GB of RAM. **Not tested here.**

| Finding there | Size there | Here |
|---|---|---|
| **v0.2.0 went back to the model's own weights:** MXFP4 experts, MXFP8 dense layers, bf16 head, where v0.1.0 had converted them. Proved by rebuilding the original files from the converted ones and matching every published SHA-256 | 44 shards, all matched; 56.4 tok/s before the speed work | The same rule as ours, and a test we lack: **rebuild each GGUF tensor from our pack and compare it with the GGUF's bytes** |
| They separated the precision change from speed tuning, one at a time | as rule 4 | Already a rule |
| Experts in RAM are computed by the CPU, not copied to the card. Placement changes only inside the layer just finished, using spare slots, and weights a conversation's last 16 tokens four times | 2,384 experts on the cards, 12,976 in RAM; 15 cores busy on average | A third option for our long-context problem, beside Radiance's `expert_tiered` and its CPU tail (`docs/CPU-TAIL.md`). Our host has far fewer cores |
| Rows of the lookup table packed 15 to a 4 KiB page, so each lookup is one read | about twice the rows a second of the split layout | Our n-gram table is read at random from disk the same way. A layout change only, so within our rules |
| The bf16 output layer stored without loss in fewer bytes (sign and fraction kept, exponent in 4 bits with an escape), checked by a full round trip before upload | head 1,061 to 808 µs, 154 MiB a card freed | Our output layers are GGUF blocks, not bf16: not applicable as is |
| A small benchmark caught a speed-up that the first integration had lost | - | As section 8: bench the kernel, then serve it |

Re-mined 21 Dec 2026 (`mined.toml` has the commits). Comments and gotchas only; **none tested here unless marked**.

| Source | Gotcha | Here |
|---|---|---|
| radiance-ktq `aa26e62`, `tools/chain_scalar_audit_oot.py` | **Chained kernels, rule 2:** after the chain's acquire (`global_inv`), a scalar load of data that a previous kernel wrote can hit a stale scalar-cache line unless `s_dcache_inv` follows the acquire. `r4d_chain_wait_vec()` leaves that flush out | **Now in `tests/chain_check.py`.** It found one family, `q4g_hc_read_fused_kernel`; its one late load is the chain record's counter address, read from the argument segment the entry flush already covered (`s_add_nc_u64 s[34:35], s[0:1], 0x3e0`), so it is safe. The check follows addresses computed from the argument pointer |
| radiance-ktq | Every release gate also checks **zero spills, zero scratch, zero waterfall loops** (`v_cmpx_eq_u64` loops, from a value the compiler can't prove uniform) and runs an ISA hazard audit (`radisa`, not public) | Our check reports spills; waterfalls not yet. Add the `v_cmpx_eq_u64` count |
| radiance-ktq | Per-dispatch device counters replaced by a mapped pinned-host seqlock: MoE prefill 7 % faster | Our expert grids keep device counters: a candidate |
| radiance-ktq | Writes over 24 MiB use non-temporal stores | Our prefill outputs at long prompts qualify: a candidate |
| radiance-ktq | Radiance 2.11.0's flat (`ngroup = 1`) draft-head norm was ported as an **accuracy** fix (Qwen 4 MTP) | Confirms the open item in ABI-REBASE.md: our Flash-Next draft head has the grouped form |
| radiance-ktq, issue #404 | Stock-op launchers refused valid 3D folded operands (`bf16[64, 24, 128]`) on Flash-Next | Check our launchers accept folded 3D shapes |
| libr4d | **Deprecated since 4 Oct 2026**: the maintained libr4d is inside Radiance | Mine Radiance's `libr4d/` instead |
| hipfire `c1061ff`, `.agent-memory/notes/gfx1201-gate-up-buffer-rt.md` | MoE gate/up spilled with per-row buffer descriptors. Fix: **one descriptor for the whole expert**, row bases in scalar registers, lane offset in `voffset`, and use all gate headers before loading up headers (shorter lifetimes): 0 scratch, cold expert grid 2.7 % faster on an R9700 | For our kernels that report scratch (the iq3_s prompt kernels) |
| hipfire, `ds4-g4-batched-e8-gemv-window-collapse.md` | WMMA tiles the token axis at 16, so at draft-verify widths (2-8 tokens) the tile is mostly padding and the time is flat from 1 to 16 tokens | Matches our rows kernels' reason to exist |
| hipfire, `mtp-lmhead-not-the-lever.md` | On a 27B with 5 drafts, the draft's output layer is 3.4 % of the bytes; verifying is 84 % | Don't spend a pass on the draft head's output layer |
| project-maya `53cb580`, `docs/AMD_EXPERT_KERNELS.md` | **IQ2/IQ3 signs by arithmetic, not a table:** a multiply spreads 4 sign bits into the top bit of 4 bytes, then masks and shifts give the XOR masks and corrections; codebook bytes are positive so word adds don't carry. Down with 2 rows a block instead of 4 cut registers. 9-35 % on gfx1100, **gfx1201 not tuned there**. IQ3_XXS down regressed on gfx1151, so kept per arch | Same idea as Radiance 2.11.0's iq2_xxs sign bits. Measure per kernel and per arch; keep the old path where it loses |
| project-maya | Timing rotates five weight pools, each larger than the card's cache, so a microbench can't run from cache | Check `moe_bench` rotates enough bytes past the R9700's 64 MiB cache |
| project-maya, `docs/AMD_RDNA4.md` | `dsa_score` 3.84x faster on gfx1201 at 130K with a `v_permlanex16` + row-xmask butterfly reduction | For any cross-lane reduction we write |
| Strata `498e834`, R9700 report 2026-12-06 | ISTA's Qwen4 GSQ-RCO files need IQ2_XXS, IQ2_XS and IQ2_S down experts; their split tool turns IQ1_S into IQ1_M | We serve the blocks as published: no such step |
| Strata, `docs/AMD_HIP_PERFORMANCE.md` | Microkernel wins alone didn't pick a configuration: bigger chunks, more tuning rows and a bigger ring gave no consistent end-to-end win | As our rule 5: the server decides |
| radiance-rdna4-isa-suite `ec779d8` (Code000; the `radisa` radiance-ktq gates on) | A linter for gfx1201 machine code over every path: a register read while its load may be outstanding (`MISSING_WAIT`), an SGPR read before its write commits (`MISSING_ALU_WAIT`), an LDS write still running at a barrier, a WMMA reading the previous one's result too early, `v_permlane` right after `v_cmpx`, a VGPR above the kernel's allocation (the hardware doesn't trap). Three confirmed on an R9700 with broken kernels (wrong results 137-200 of 200 runs). No false errors over 6,448 Radiance kernels. Needs LLVM 20+. A PASS is not a proof | **Not run here yet.** Most rules matter for inline asm, where the compiler repairs nothing: our `r4d_chain.h` and any asm we write. A fork running it found 36 missing chain flushes in Radiance's `r4d_hc_bf16.hip`, the source of our `q4g_hc.hip` (ours pass `chain_check`) |
| nib `55a8e29` | Releases gate on a spill audit (0 spills, 0 scratch) on every card | As radiance-ktq |

Rules these sources add:

- **Keep a floor for each kernel:** there, about 9.5 µs fixed plus its bytes at about 540 GB/s (210 W; 635 at best). A kernel within a few
  per cent of that is finished. Ours haven't been compared this way yet.
- **Long pauses just after start-up** (80-300 ms, once 600) were the driver suspending the queue while Linux moved memory pages, not kernels.
  All 13 slow steps in 15,120 came within a second of the first one. Leave a few seconds before timing.
- **Bench with cold weights.** A win of 4-11 % on weights read over and over vanished on cold ones. `moe_bench` draws its experts at random
  and the dense benches rotate copies past 256 MB; with small experts, check the total is well past the 64 MB cache.
- **Warm up first.** The first 100 or so launches of a process ran 5-6 % differently from the rest.
- **Host time is usually hidden.** Adding up to 5.5 ms of waiting a step on the host side changed nothing there: look at kernels and the gaps
  between them, not launch code.
- **A buffer load with a negative offset returns 0** on this card, with no error.

## 8. Proving it

0. **Audit the code, no GPU needed.** Radiance's `tests/gpu_kernel_audit.py` on the source (it looks in folders named as Radiance's, so
   link `plugins/q4g_kernels` as `libr4d` in an empty folder), then `tests/chain_check.sh PLUGIN.so` on the build: every chained kernel
   must empty the scalar cache before its first scalar load. An outside audit of 12 Dec 2026 found 45 kernels here that didn't, which could
   have let one read an earlier launch's record. It also lists kernels that spill.
1. **Right first.** The decoder against llama.cpp (`decoder_check`), then each output against the same token alone (`rows_check`), then
   the text against a reference. Forms meant to give the same bits must give the same checksum.
2. **Bench the kernel on its own** (`so_tests.sh moe_bench`), at the model's real N, K and token rows. A form that loses here isn't served.
3. **Then serve it.** Several 0.1-0.3 ms wins in the bench vanished in the server. Both forms from **one build**, at least three boots each,
   interleaved, a control on each side of the candidate; the first boot after a build often runs slow. Below about 0.1 ms a step is noise.
   Count tokens from the server's usage figures, not streamed chunks: a step with drafts sends several in one.
4. **At long context too.** Codes hidden at about half and full context must come back exactly. A short prompt hides experts in system RAM.
5. **Write it down either way** in `attempts/`: the idea, switch, reference, result and reason.

## The Flash-Next kernels against this list (21 Dec 2026, read from the source and the v0.1.3 + `all-quants` build, nothing timed)

| Item | Result |
|---|---|
| Scalar cache emptied before the first scalar load | passes, all 1,492 chained kernels |
| Radiance's source audit | passes, 31 files |
| Int8 decode for every expert type | all but **`iq4_xs`**: one layer's gate and up in Flash-Next Coder and in Flash-Next IQ3_S runs the exact kernel. The Q2_0, IQ2_XS and IQ3_XXS builds have none |
| Idle lanes (three rows a wave) | covered: every build's downs are `q2_0` or `iq4_nl` |
| Shapes inside the fast kernels' limits | yes, up to 4 token rows a step: two requests at draft depth 1 |
| **Fixed LDS variable beside the run-time region** | **flagged**: int8 and exact expert decode, and the matrix-core prompt kernels. Dense decode compiles without it |
| Fence after the weight loads | not in the dense decode rows; not tested |
| Non-temporal reads in the prompt kernels | plain loads; the other way is not tested |
| Spills | only the `iq3_s` prompt kernel, outside its loop |
| **Experts in system RAM at long context** | **flagged**: 18.8 ms a step at 1K, 29.6 at 246K. Expert placement was only tested on short prompts |

## First use: NemoChonk-Nano, IQ2_XS

**Ceiling, worked out from the pack plan, nothing measured.** One token reads about 4.86 GB on the card:

| Part | GB a token | Share |
|---|---|---|
| Dense layers (int8, from Mistral's release) | 3.50 | 72 % |
| Output layer (int8) | 0.82 | 17 % |
| Experts (10 of 512 a layer) | 0.54 | 11 % |

- At 640 GB/s that is **132 tok/s** without drafting, so about 66 at the half of peak the Coder reached. The one published single-card
  figure, for a different pack, is 64.9.
- **The expert kernels aren't the main lever** while experts are on the card: they read 11 % of the bytes.
- **Experts in system RAM may be.** If a fifth of expert reads came over PCIe, that alone would add about 9 ms to a token whose card
  reads take about 15.
- **So the first things to test are settings:** KV type, what else leaves the card, and draft depth. Smaller dense layers would cut the
  largest share and free about 1.7 GB for experts, but cost quality, so they need a KL comparison first.

Kernels:

**Measured, 21 Dec** (`moe_bench`, 10 random experts of 256, so colder than served; floor = 9.5 us + bytes / 540 GB/s):

| Kernel, int8, hold 3 | 1 token | floor | exact kernel | 4 tokens |
|---|---|---|---|---|
| down `iq2_xxs` | 28.5 us | 24.5 | 44.4 | 77 |
| down `iq2_xs` | 30.4 us | 26.4 | 47.6 | 82 |
| up `iq3_xxs` | 39.3 us | 31.8 | 65.2 | 134 |
| up `iq2_xxs` | 36.9 us | 24.5 | 63.2 | - |
| up `iq2_xs` | 40.0 us | 26.4 | 64.0 | - |

All 56 expert launches of a token come to about **1.9 ms**, and reaching the floor everywhere would save under 0.4 ms. The up kernels hold most
of that, as the idle lanes suggest. Experts in VRAM aren't where NemoChonk's time goes.

Expert shapes: up K 768, N 4,096; down K 4,096, N 768. Types: `iq2_xxs`, `iq2_xs`, `iq3_xxs`, and `q8_0` for two layers' up.

| Item | State |
|---|---|
| Int8, loads together, chaining, scalar addresses | in; the down kernel's scalar addresses only with hold 3 |
| Right answers | all three types match llama.cpp at both shapes, 1 to 40 tokens (int8 error 0.41-0.42 %, as on the Coder); rows don't change with the number of tokens sharing a step, 1 to 4 (checked for three of the five shapes) |
| K 4,096 | new form works |
| Hold 1 or 3 | **hold 3**: 3-14 % faster, level for `iq2_xs` up |
| **Idle lanes in the up kernel** | **not covered.** K 768 is 24 units, so a wave uses 24 lanes of one pass out of three. The three-rows-a-wave form does this for `q2_0` and `iq4_nl` only. First kernel change to try |
| Passes of 4 rows | built, off; the draft head is made for depth 3, so a step has 4 rows. To be tested |
| `q8_0` up in two layers | Radiance's exact kernel, no int8 form; 2 of 56 tensors |
| Prompts | matrix cores for all its types, ours or Radiance's; not timed |
| Hyper-connections | not applicable: Radiance's own wide-residual kernels |
| Merging relu2 into the expert kernels | not tried; last, see section 6 |
| Draft depth 0 to 3 | to be measured |
