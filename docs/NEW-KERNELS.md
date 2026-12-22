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
| The W16 dense-row forms sit at 95–216 VGPR at RPW=2 (q6_K 112, q5_K 143), with zero weight-loop spills, and win at 2 rows; the count is invariant across the PF bit | The ≤96 / 16-wave gate is not the dense rows' limit: what the staged copy of the token rows moves is the activation reads, not the occupancy | M, 21 Dec step 3 |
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
| Expert decode in int8: the weights exact, only the activations rounded | experts about 3 times faster a step than the exact kernels, at 6 token rows | the type has an int8 dot (`g4r_i8_has`), up to 4 token rows a step | `G4R_I8=1` |
| Hold the activations in registers across weight rows | +5.0 % | the wide ("gate_up") types | `G4R_I8_HOLD=3` |
| Fill idle lanes: three rows a wave when a row needs only one pass of 32 lanes | +0.7 % | K up to 1,024, `q2_0` and `iq4_nl` **only**, so far | `G4R_I8_TRI=1` |
| Issue a row's loads together | +0.3 % | the wide types | `G4R_I8_WIDE=1` |
| Keep row addresses in scalar registers | -0.1 ms a step, 0.3-0.5 % | int8 kernels with no hold, or hold 3 | `G4R_I8_UNI`, on by default |
| Load what a kernel will need before its first wait (hyper-connection rows) | +1.5 % | models with Flash-Next's hyper-connections | `G4R_HC=2` |
| Chain launches | part of every figure here | the kernel has a chained form and the engine asks for it | `RADIANCE_AQL_HOST_CHAIN=1` |
| Matrix cores for prompts | prompts only | the type is in `g4r_wm_ok`, or Radiance has its own | `G4R_NO_WMMA` turns it off |
| Draft coupling, with the draft head's top 8 rescored by the real head | acceptance 66 to 76-79 % on sampled text | the model has a 2-bit draft head; needs a rescoring kernel for the output layer's type | `draft-coupling: on`, `G4R_DRAFT_RERANK=1` |

**The pattern behind them:** fitting a kernel to its shape won. Removing work from registers won. Prefetching, double-buffering and
merging steps mostly lost, because each adds registers, and more registers mean fewer waves running at once.

## 4. Limits that fail quietly

| Limit | Past it |
|---|---|
| 4 token rows a step (`G4R_I8_MAXM`; requests x (draft depth + 1)) | the exact expert kernels: slower, and slightly different output |
| K above 3,072 | needs the four-unit form (`kI8K4`, up to 4,096), built for `iq2_xxs`, `iq2_xs` and `iq3_xxs` only |
| K not a multiple of the type's block (256, 64 or 32) | no kernel |
| 1,024 experts a layer | no kernel |
| Kernels that spill registers | slower with nothing in the log; `tools/concurrency/kernel_resources.sh` counts spills |
| A type added to a row misses one of its five registration surfaces: `kGgTypes` (`gg_type`'s table), `gg_tab_bytes`, the dispatch switches (`gg_launch_gemv`, `gg_launch_gemv_pf`, and `gg_launch_tiled` if the row uses it), the row's constraint in `g4r_plugin.cpp`, and the test's `block_scales.h` | `RAD_E_DTYPE` at runtime: `launch refused` in that type's `so_tests` gate; on a served model it is invisible, the engine falls back to its own kernel |

## 5. What to measure again for every model

Never carry these settings over on trust: each depends on the shapes, or on how often the drafts are right.

- [ ] **The hold form** (`G4R_I8_HOLD` 1 or 3) for the model's own K. Register cost grows with K and with the rows in a pass.
- [ ] **Passes of 4 rows** in the int8 expert kernel. Taken out on 21 Dec (`G4R_I8_QUAD`, docs/attempts): it helped the Coder at draft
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

Gotchas from other projects' comments and docs, one row a lesson. A row lists every source that reported it, with the commit read
(`mined.toml` has all of them). **Their figures, not ours:** most were measured on R9700s held to 210 W, often on two or more cards,
and some on other chips, as marked. **None has been tested on this repository's kernels unless the row says so.** The Here column says
what it means for us: **apply** (a trap to check or a fix to make), **candidate** (an idea to bench), **covered** (we already have it),
**checked** (looked at our source on 21 Dec), or **not applicable**.

Sources, by the short names the rows use:

| Name | Project | Licence | Read at |
|---|---|---|---|
| ktq | [radiance-ktq](https://codeberg.org/keptn42/radiance-ktq) (keptn42, Hero422, rkcth, Nunze and others) | Apache-2.0 | `d745a2b` (11 Dec), `aa26e62` (21 Dec) |
| saber | [saber-engine](https://github.com/GGZ14/saber-engine) (GGZ14) | Apache-2.0 | `a95de6d` (17 Dec; still its head on 21 Dec, when its open pull requests #16, #18 and #19 were read too) |
| qtf, mtf | [qwen4-35b-a3b-tensorfold](https://github.com/jayleaton/qwen4-35b-a3b-tensorfold), [mistral5-nano-r9700-tensorfold](https://github.com/jayleaton/mistral5-nano-r9700-tensorfold) (Jay Leaton) | MIT, engine patches Apache-2.0; Apache-2.0 | `d2c71fa`, `0792d75` |
| redgum | [redgum-inference](https://github.com/posidon16/redgum-inference) (posidon16) | MIT | `3314648` |
| hipfire, maya, strata, nib | [hipfire](https://github.com/warpfront/hipfire), [project-maya](https://github.com/mw00/project-maya), [Strata](https://github.com/Niko1221/Strata), [nib](https://github.com/Chromadera/nib) | not recorded | `c1061ff`, `53cb580`, `498e834`, `55a8e29` |
| radisa | [radiance-rdna4-isa-suite](https://github.com/Code000-211/radiance-rdna4-isa-suite) (Code000) | not recorded | `ec779d8` |
| nemoarch | [NemoArch](https://github.com/Code000-211/NemoArch) (Code000): NemoChonk-Nano on Radiance 2.10.1, CPU reference, two cards | Apache-2.0 | `8dadefb` |
| r97t | [R9700Training](https://github.com/Code000-211/R9700Training) (Code000): LoRA training over a pinned Radiance | **none found** | `24b2bf8` |
| fitq | [fitq](https://github.com/Morrowmake/fitq) (Morrowmake): saber's weight format | Apache-2.0; FORMAT.md CC BY 4.0 | `231bc88` |
| boosts | [llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) (stew675): RDNA patches for llama.cpp, mostly gfx1201 | MIT | `f31236c` |
| gguf-pack | [radiance-gguf-pack](https://github.com/ErikBAndersen/radiance-gguf-pack) (ErikBAndersen): GGUF blocks as published on stock Radiance 2.10.1 | Apache-2.0 | `53412ee` |
| c0, swap, memory, qwen4, ernie, dartree, hy4 | Code000's Radiance forks: [Radiance](https://github.com/Code000-211/Radiance), [RadianceSwap](https://github.com/Code000-211/RadianceSwap), [RadianceMemory](https://github.com/Code000-211/RadianceMemory), [RadianceQwen4](https://github.com/Code000-211/RadianceQwen4), [RadianceErnie55](https://github.com/Code000-211/RadianceErnie55), [RadianceDARTree](https://github.com/Code000-211/RadianceDARTree), [RadianceHy4Flash](https://github.com/Code000-211/RadianceHy4Flash) | Apache-2.0 | `ceff2ae`, `9dfcc70`, `4189546`, `7ccd5c4`, `872fcba`, `f10c218`, `f570def` |
| ds41 | [RadianceDeepSeek41](https://github.com/Pearcenator/RadianceDeepSeek41) (Pearcenator; archived, work moved to RadianceTP4-Lab). Its GEMMs read GGUF blocks, IQ types included: the closest kernels to ours | Apache-2.0 | `e220003` |
| libr4d | [libr4d](https://codeberg.org/StillDeadcode/libr4d): **deprecated since 4 Oct 2026**, the maintained one is inside Radiance, so mine Radiance's `libr4d/` instead | Apache-2.0 | `755db41` |

The forks are older than Radiance 2.11.0 (1.10 to 2.10.1), so what they say of stock Radiance may have changed since.

### Chained kernels and waits

| Lesson | Sources | Here |
|---|---|---|
| **After the chain's acquire, flush the scalar cache, then wait for the flush.** Argument slots are reused a lap later, and a stale but whole record passes the XOR check; with no flush one launch in 1,800 (1,024 reader blocks) read a stale value. `r4d_chain_wait_vec()` leaves the flush out, and the compiler doesn't count an inline-asm `s_dcache_inv` as a scalar-memory op, so it adds no `s_wait_kmcnt 0` before later scalar loads. Swap's early wait reads the record twice with no flush at all | ktq `aa26e62` (`tools/chain_scalar_audit_oot.py`); ds41 `e220003`, ernie `872fcba`, hy4 `f570def` (`libr4d/r4d_chain.h`); swap `9dfcc70`; dartree's 2.5.0 copy lacks the wait | **Covered.** Our `r4d_chain.h` emits `s_dcache_inv` + `s_wait_kmcnt 0x0` (checked), and `tests/chain_check.py` checks both, following addresses computed from the argument pointer. Its one late load, in `g4r_hc_read_fused_kernel`, is safe. See section 8, step 0 |
| **Radiance's own kernels carry radisa findings that upstream never fixed.** Strict radisa on 2.10.1: `r4d_gemm_iqr.hip` 65 spills of 8-476 bytes and 2 `MISSING_ALU_WAIT`, `r4d_hc_bf16.hip` 36 `CHAIN_MISSING_DCACHE_INV`, `r4d_gemm_i8a8.hip` 10 spills, `r4d_mla_sink.hip` 9, `r4d_gemm_bf16_nt_m64.hip` 3 missing flushes. The forks waive them against the stock baseline (402 entries), and Radiance's own scalar audit passed all 3,874 chained kernels at the same time: it skips loads from the argument segment by design. radisa's other rules: a register read while its load may be outstanding, an SGPR read before its write commits, an LDS write still running at a barrier, a WMMA reading the previous one's result too early, `v_permlane` right after `v_cmpx`, a VGPR above the allocation (no trap), `VALU_TRANS_USE_HAZARD`. Three were confirmed on an R9700 with broken kernels (wrong results in 137-200 of 200 runs). Needs LLVM 20+; a PASS is not a proof. qwen4's "-383 stock ISA errors" and "23/23 Z3 proofs" can't be checked: the lists are in an outside suite | radisa `ec779d8`; ds41 `e220003` (README, gate status); qwen4 `7ccd5c4` (`scripts/ci/`) | **Apply when we copy a stock kernel**: our `g4r_hc.hip` comes from `r4d_hc_bf16.hip` and passes `chain_check`; check `r4d_gemm_bf16_nt_m64` and the iqr kernels before copying either. **radisa not run here yet**; most of its rules matter for inline asm, where the compiler repairs nothing |
| **An in-kernel handshake needs its own flush, in every wave.** In the one-launch hyper-connection form, every wave (not only thread 0's) must invalidate the scalar cache after the handshake: at RG 1 a load that is the same for every lane compiles to `s_load_b32` and reads an earlier layer's scratch, with no error. The poll is relaxed with one acquire after it (an acquire per poll keeps emptying the vector caches), and traps after 0.5 s | qwen4 `7ccd5c4`, ds41 `e220003` (`libr4d/r4d_hc_bf16.hip`, `hc_role_wait`) | **Not applicable now:** our one-launch form (HC2, `G4R_HC=3`) lost and is gone (`g4r_hc.hip`: 3 reads as 2). Apply if a one-launch hc form comes back; `chain_check` doesn't look inside a kernel |
| **A last-block reduction needs the flush too.** After the counter's `acq_rel` add and an agent-scope fence, the last block still runs `s_dcache_inv` before reading the other blocks' partials: the fence empties only the vector caches | ds41 `e220003` (`libr4d/r4d_mla_sink.hip`) | **Apply** to any split-K or last-block reduction we write, chained or not |
| **Bound every device wait, and back off.** An unbounded spin-wait makes the compute queue impossible to remove on RDNA 4 (MES `REMOVE_QUEUE` fails, then a full reset or a frozen machine). Swap's chain wait backs off with `s_sleep` so hundreds of blocks don't hammer one L2 channel | boosts `f31236c` (all-reduce patch comment); swap `9dfcc70` (`libr4d/r4d_chain.h`); qwen4/ds41 trap after 0.5 s (row above) | **Apply**: check our chain wait backs off and is bounded, at least in debug builds |
| **Every block must reach `r4d_chain_done` exactly once**, so an early return is a bug, and an argument slot must stay held until its kernel's blocks have counted. A stale scalar read shows only as a rare flipped token: their test is 20 minutes of decode with `RADIANCE_AQL_CHAIN_FENCE=1` against the default, compared token by token | hy4 `f570def` (`notes/perf.md`) | **Apply**: look for early returns before the done call in our chained kernels; take the 20-minute comparison into TESTS.md |
| **Chaining stops above 32 token rows**: waiting blocks take room a wide predecessor needs. A 32-row cap was 0-2 % faster than 64. The AQL barrier bit cost about 1.3 ms of a 14 ms step (4 cards) | ds41 `e220003`, swap `9dfcc70` (`libr4d/r4d_chain.h`) | Prompts past 32 rows run unchained: expected, not a bug |
| **Chain the draft's kernels too.** The drafter's launches weren't chained; chained forms took a draft step from 996 to 772 µs | qwen4 `7ccd5c4` (README item 4) | **Candidate**: check that every launch of our 2-bit draft head and its rescoring is chained |
| **Per-launch device counters replaced by a mapped pinned-host seqlock:** MoE prefill 7 % faster | ktq `aa26e62` | Our expert grids keep device counters: a **candidate** |
| **Holding values across a chain wait costs registers.** Keeping the preloaded activation pair across the wait spilled one more VGPR, so that kernel preloads only for fewer than 4 columns; a chain bracket around another tail body spilled SGPRs, so it has no chained tail | ds41 `e220003` (`libr4d/r4d_gemm_i8a8.hip`, `r4d_ar_mhc_pcn.hip`) | Check spills of our hold forms in their chained builds |

### Registers, LDS and block counts

| Lesson | Sources | Here |
|---|---|---|
| **A fixed-size `__shared__` variable beside the run-time LDS region slowed a kernel's loop with the same instructions** (690 against 201 µs). The likely mechanism: when the fixed variables aren't a multiple of 16 bytes, the dynamic region starts unaligned; a fused hc form ran **3x slower at four rows** until the region was declared `aligned(16)` | ktq `d745a2b`; qwen4 `7ccd5c4`, ds41 `e220003` (`r4d_hc_bf16.hip`, `hc_read_a_body`) | **Checked:** all our dynamic regions are `extern __shared__ __attribute__((aligned(16)))`, and our fixed parts are 16 and 208 bytes. Section "Flash-Next kernels" still flags the fixed variables: move them into the run-time region and bench, same bits |
| **Gate releases on zero spills, zero scratch and zero waterfall loops** (`v_cmpx_eq_u64` loops from a value the compiler can't prove uniform; also `movrel`, a divergent register index, followed by a back-edge) | ktq `aa26e62`; nib `55a8e29`; memory `4189546` (`libr4d/isa/waterfall.awk`) | Our check reports spills; **add the waterfall and `movrel` counts**, since our hold forms keep activations in register arrays |
| **A spilling kernel can win by running one wave fewer**, or by trimming until one more fits with none | ktq `d745a2b` | The `iq3_s` prompt kernel spills 1-4 registers outside its loop; little to gain |
| **One descriptor for a whole expert** instead of one per row: row bases in scalar registers, lane offset in `voffset`, gate headers used before up headers are loaded. MoE gate/up went to 0 scratch, cold expert grid 2.7 % faster (R9700) | hipfire `c1061ff` (`.agent-memory/notes/gfx1201-gate-up-buffer-rt.md`) | **Candidate** for our kernels that report scratch (the `iq3_s` prompt kernels) |
| **LDS bank conflicts:** a 128-byte row stride puts all 16 rows of a read on two banks (one kernel 2.2x faster without); staged activations placed by `chunk ^ (row & 15)` were part of a 14-30 % gain on sparse expert decode | saber `a95de6d`; ktq `d745a2b` | Our staged tiles are padded by an eighth. The swizzle is **not tried** on the int8 expert kernels |
| **An ordinary `__syncthreads()` waits for every load in flight, so it cancels a prefetch**; a barrier for LDS only doesn't. Expert decode 12 % faster at 1 row, 22 % at 4 (with prefetch); `lds_barrier` +1 % in an int8 WMMA prefill | saber `a95de6d`; memory `4189546` (`libr4d/r4d_gemm_8a8_prefill.h`) | Our expert, dense and prompt loops use `lds_barrier()`. **Some stages of the hyper-connection kernels don't** |
| **A conditional prefetch makes the compiler wait for every load:** two paths with different load counts join, so it waits for all. An unconditional one gained 1 %; prefetching two tiles ahead took 240 VGPRs and lost 25-38 % | memory `4189546` (`r4d_gemm_8a8_prefill.h`, gfx1201, 300 W) | **Candidate** for our WMMA prompt kernels: look for prefetches under an `if` |
| **A 64-bit weight address advanced in vector registers costs carries and stalls;** a scalar base plus a 32-bit offset saved 2 instructions a loop. But raw buffer loads with 32-bit offsets were 20 % slower in another kernel | saber `a95de6d`; memory `4189546` | Base in scalar registers tested here (`G4R_I8_UNIP`): nothing. Prompt kernels not looked at |
| **Speed is not smooth in the block count.** `hc_read`, our `g4r_hc.hip`'s ancestor, was 50 % slower at 65 blocks than at 81; qwen4 folded a 4-row projection into tile 0 so `hc_read_g_down` runs 64 blocks on 64 CUs, not 68. A launch whose wave count falls in the last 32 before a multiple of 2,048 ran about 5x slower; empty early-exit blocks cost about 5.5 ns each. In the routed decode grid at 1 token, 1 block a CU beat 2 (1.25 and 1.5 were slower) | ernie `872fcba`; qwen4 `7ccd5c4` (README item 1); ds41 `e220003` (`r4d_ds41_ggml.hip`) | **Candidate**: count the blocks of `g4r_hc` launches against 64. The wave-count rule may explain section 2's "1,280 or 1,536 blocks cost 9 µs"; not checked |
| **A tail round wastes the card:** one wave a tile over all of K left a partial last round (102 VGPRs is 15 waves a SIMD, and 2,176 tiles never divide evenly). Short blocks over 1/KW of K fixed it | memory `4189546` (`libr4d/r4d_gemm_iqr.hip`) | **Candidate** for our dense rows |
| **A `__device__` global variable** registered by the runtime cost about 8 % of a draft step; cause not found | memory `4189546` (`libr4d/r4d_prefetch.hip`, 4 cards) | **Checked:** ours have none |
| **HIP's `multiProcessorCount` counts WGPs on RDNA 4** (32), not CUs | r97t `24b2bf8`; boosts `f31236c` | **Covered** in `r4d_common.h` and `g4r_hc.hip`; `tests/wmma_peak.cpp` still prints the number as CUs |
| **gfx1201 refuses a `grid.y` above 65,535.** A first version capped it and silently left every row past 65,536 unwritten; an output filled with a sentinel first caught it | r97t `24b2bf8` (`docs/kernels/iqr_decode.md`) | **Apply**: check y and z grid sizes that grow with vocabulary (our heads have 131-262K rows); fill outputs with a sentinel in `rows_check` |

### Weight reads, caches and decode shapes

| Lesson | Sources | Here |
|---|---|---|
| **A cold dense matvec can reach 96-98 % of peak:** 617 (Q4_K), 621 (IQ4_XS), 630 (Q8_0) GB/s for one 88,064 x 5,120 matrix at 1 token, 92-96 % at 4 tokens (R9700, power not stated) | boosts `f31236c` (INVARIANTS r312) | **The largest lead in this list.** Our dense rows reach 51-64 %, and NemoChonk's dense layers are 72 % of its bytes. Study their K-split `mmvq` on our int8 shapes; theirs is one huge tensor |
| **K-quant decode rows are limited by arithmetic, not memory.** Stock's kernel rebuilds every weight as a float (`d1 * q - m1`; `d * sc * (q - 32)`) before multiplying: about nine vector operations a value, "more than an R9700 issues at its memory rate"; Q4_K read 320-463 GB/s. Applying each sub-block's scale once to its sum, `d1 * sum(x*q) - m1 * sum(x)`, with one FMA a value: Mistral-7B Q4_K_M 84 to 114 tok/s, Llama-3.2-1B 369 to 442, one token row only. KL against llama.cpp 0.00029 to 0.00027 and 0.00033 to 0.00032 | gguf-pack `53412ee` (`vendor/libr4d/r4d_ggml_k1.hip`) | **The best lead for our dense rows,** which decode the same way. Not the same bits: needs the maintainer's word, as FMA did on 18 Dec (1-5 % a call, refused for the bits). Theirs is one token row; an MTP step has two, so ours must be written and measured |
| **Read and decode each block once for all token rows.** The stock GGUF kernel re-reads weights every 8 rows; the once-for-all form was 4 % faster at 1 row and 36 % at 8 (Q8_0, N 1,024, K 5,120, 15.2 µs). With one lane per 32-value unit, K 768 keeps 75 % of lanes busy and K 512 50 %; putting H rows side by side in a wave fixes it | ds41 `e220003` (`libr4d/r4d_ds41_ggml_mr.hip`) | **Candidate**, and the same lane problem as NemoChonk's up kernel (section "First use": 24 lanes of 32 at K 768) |
| **Non-temporal weight reads depend on format, rows and coldness:** 4-12 % either way; on gfx1151 int8 weights -4 to -15 % at N up to 2,560 and +37 % at N 16,384 | ktq `d745a2b`; memory `4189546` (`STRIX_HALOD_RADIANCE.md`) | Decode: **tested, lost.** Prompt kernels and the output layer (wide N): not tested |
| **Non-temporal stores move the cost to later kernels.** A hinted 12 MB write was 44 % slower on its own, yet 64 layers ran 110 µs faster, because the next GEMM no longer paid the write-back: +3 % of a step at 6.3 MB a layer, -2 % at 50 MB. ktq uses them for writes over 24 MiB | ktq `aa26e62`; c0 `ceff2ae` (`candidates/gdn-query-reload`, never run on a card there) | **Candidate** for our prefill outputs at long prompts. Judge by whole-step time only |
| **Three or four weight loads in flight** instead of two: 1-8 % for some rates, 4-18 % worse for others | ktq `d745a2b` | **Tested** as `G4R_GV_NEXT`: lost |
| **A scheduling fence after each step's weight loads** keeps the compiler from sinking them to their first use: 4-row decode 15 % slower without it | ktq `d745a2b` | Our dense decode has none; not among section 6's lost load changes. **Candidate** |
| **Splitting K into more slices** for narrow weights: 4-7 % in a bench, nothing served; split-K for an int8 decode projection at 1 row went from 5.4 to 7.8 µs | ktq `d745a2b`; ds41 `e220003` | Don't split K for narrow int8 decode |
| **Weight prefetch costs launches when everything fits:** with the whole model in VRAM, Radiance still issued 80 `r4dchain_prefetch` launches a pass; `weight-prefetch: off` saved 514 µs, 6.9 % of trunk time | qwen4 `7ccd5c4` (README) | **Candidate** for any model that fits on the card; NemoChonk with experts in RAM probably needs it on |
| **IQ2/IQ3 signs by arithmetic, not a table:** a multiply spreads 4 sign bits into the top bit of 4 bytes, then masks and shifts. 9-35 % on gfx1100, gfx1201 not tuned; IQ3_XXS down regressed on gfx1151, so kept per arch | maya `53cb580` (`docs/AMD_EXPERT_KERNELS.md`) | Radiance 2.11.0's `iq2_xxs` sign bits do the same. Measure per kernel and arch |
| **A buffer load with a negative offset returns 0** on this card, with no error | ktq `d745a2b` | Keep in mind when indexing back from a base |

### Matrix cores (prompts)

| Lesson | Sources | Here |
|---|---|---|
| **Store dense matrix-core weights at load in the order the instruction wants:** hyper-connection kernels 38 % less time in int8 (512-byte runs); reading the weight as the A operand straight from such a plane, staging only activations in LDS, +12 % (staging both capped the loop at 73 % of the WMMA rate) | qtf `d2c71fa`; memory `4189546` (`r4d_gemm_8a8_prefill.h`, gfx1201, 300 W) | Needs the pack or a layout hook (a layout change, within our rules). See R4 in `attempts/` |
| **The IQ2_XXS WMMA kernel was limited by LDS:** two selector-table reads plus the A operand need about 600 bytes a WMMA against 512 supplied. `s_prefetch_data` made it 2-5 % slower | ds41 `e220003` (`libr4d/r4d_ds41_ggml.hip`) | **Candidate** for our IQ2 prompt kernels: count LDS bytes a WMMA |
| **An int8 WMMA accumulator seeded with `0x4B400000`** reads as a float with no `v_cvt_f32_i32`: exact after up to 32 int8 products (boosts, bit-identical). Used over longer sums it drifts (6.8e-4 relative RMS) | boosts `f31236c` (INVARIANTS r553); memory `4189546` | **Candidate** for our int8 prompt kernels, only within the exact range |
| **Decode an expert's weights once for 4 tiles of rows,** not 2: 15-23 % on one prompt kernel | ktq `d745a2b` | **Tested** at 2, 3 and 4 tiles here: 3 is best |
| **WMMA tiles the token axis at 16**, so at draft-verify widths (2-8 tokens) the tile is mostly padding: time is flat from 1 to 16 tokens, and crossing a 16, 32, 48 or 64-row tile costs 1.0-2.3 ms once (Flash-Next, two cards) | hipfire `c1061ff`; dartree `f10c218` (`draft_depth.h`) | Matches our rows kernels' reason to exist. Count verify rows against tile edges when choosing draft depth |
| **One pass over the weights for 33-64 rows**, not one per 16 or 32: output layer 35-38 % faster at 35-40 rows | saber `a95de6d` | Only for many requests at once |

### Correct output, and tests that pass when they shouldn't

| Lesson | Sources | Here |
|---|---|---|
| **Int8 activations and a big router amplify tiny reorderings.** Fusing two projections changed the float order, and the int8 quantiser amplified it: greedy text diverged after 29-42 tokens, logprobs up to 0.40 apart. An f16 expert path on Flash-Next IQ3_S read mean KL 0.023 (96.2 % same top token) **with equal perplexity**, put down to a 512-expert router | ds41 `e220003` (README, `RADIANCE_DS41_QKV_MULTI`); boosts `f31236c` (INVARIANTS r505-r516) | **Apply**: judge any change to output bits by KL, never perplexity, above all on NemoChonk (512 experts) |
| **The int8 activation quantiser's `127/amax` is infinite below amax of about 3.7e-37,** and converting `x * inf` to int8 is undefined. Their fix makes such a block q 0, scale 0 | boosts `f31236c` (INVARIANTS r549) | **Apply:** ours guards only amax 0 (`g4r_i8_body.inc`, `am > 0.0f ? 127.0f / am`), not a denormal amax |
| **Prefill and decode don't give the same bits.** WMMA prefill forms are 1 ulp off the decode kernels though the docs say "0 bit-diffs"; prompt chunks of 32 and 8,192 rows diverged at token 15 | ernie `872fcba`; ds41 `e220003` (`docs/DEAD-ENDS.md`) | Compare prefill against prefill, decode against decode; don't expect a chunk size change to keep greedy text |
| **A reference that shares the bug, or easy inputs, hide it.** A check against a host build of the same parts cancels a factor both share (a missing activation scale passed every test); an f64 host reference hid an f32 bottleneck; a rounding mismatch in a fused norm was hidden by power-of-two denominators; kernels took a band's M as their row count, missed because tests passed M equal to the row count | r97t `24b2bf8` (`docs/reports/`); ds41 `e220003` (DEAD-ENDS rules 5-6); memory `4189546` (STRIX log) | **Apply**: keep `decoder_check` independent of our kernels (it is), and use shapes that aren't powers of two and fewer rows than the band in `rows_check` |
| **A check that saw nothing must fail.** Two compare tools printed "IDENTICAL" after comparing zero cases, or cases on one side only; a waterfall parser skipped objects it couldn't open, so empty output looked clean; `llvm-readelf --notes` prints keys alphabetically, so a parser that emits a row at `.symbol` reports the previous kernel's VGPR count | ds41 `e220003`; memory `4189546` (`libr4d/isa/rows.awk`, `waterfall.sh`) | **Apply**: make our compare tools, `kernel_resources.sh` and `chain_check` fail on empty or one-sided input, and check the readelf parsing |
| **Reading a buffer nobody wrote this launch.** An unwritten expert slot map (0xff, read as -1) reads the expert below the table: a silent wrong result on gfx1201 (NMSE 4.0e-3), a fault on gfx1151. A draft layer's int8 input was never written, so its GEMM read address 0 and the server died on the first drafted request. Radiance makes no first-use-zero promise for launch scratch, so counters left there stall a last-arriver protocol | boosts `f31236c` (patches 0006-0007); saber pull request #16 (not merged); c0 `ceff2ae` (`candidates/gdn-query-reload/README.md`) | **Apply**: test `expert_tiered` and our int8 kernels with an unwritten or -1 expert id, and check that our expert grids' counters (`s_nlive`) are cleared every launch |
| **A pinned host buffer reused while an async copy still reads it.** A ring of one: each batch gathered through one index buffer the copy stream read late, so a batch could gather the previous batch's blocks; a table buffer refilled for the next piece before its copy finished | memory `4189546` (README §8, fixed with 64 buffers); saber pull request #18 (not merged) | **Apply** as a review rule for every pinned host buffer an async copy reads |
| **A VRAM address mapped twice keeps its old page.** `hsa_amd_vmem_map` on an address mapped and unmapped before still points at the old physical page, so two addresses share one (8,385 wrong granules in 45 s), and reading an unmapped address returns other data with no fault. It showed as non-finite logits, set off by `rocm-smi` or opening render nodes every 2 s (ROCr, HIP 7.x, kernel 7.0.2) | swap `9dfcc70` (`docs/swap/elastic-slab.md`) | **Apply** to any resizable expert pool: never map an address twice. Don't poll `rocm-smi` during correctness runs |
| **Each token's result is the same whatever shares the step**, by one split and one adding order at every row count | qtf `d2c71fa` | Ours does this for int8 experts up to 4 rows; past that the kernel changes |
| **Memory clock 1,385 MHz gave wrong tokens with no error in the log**; 1,340 passed | mtf `0792d75` | Compare output hashes after any change to clocks or voltage |
| **Vision in FP16 overflows in the deep layers** | mtf `0792d75` | Keep the vision tower in bf16 |
| **Radiance 2.11.0's flat (`ngroup = 1`) draft-head norm is an accuracy fix** (Qwen 4 MTP) | ktq `aa26e62` | Confirms the open item in ABI-REBASE.md: our Flash-Next draft head has the grouped form |
| **Stock-op launchers refused valid folded 3D operands** (`bf16[64, 24, 128]`) on Flash-Next | ktq `aa26e62` (issue #404) | Check our launchers accept folded 3D shapes |

### Experts and memory in system RAM

| Lesson | Sources | Here |
|---|---|---|
| **What Radiance already does.** Decode (up to 16 rows): the next layer's router runs early and the second DMA engine copies its 2 likeliest pool-only experts onto the card (Flash-Next TP1: 29.0 to 28.0 ms a step at 1 sequence, 101.3 to 95.3 at 4). It rests when under 30 % of its copies are used, and is **off under `--deterministic`** (Swap: 73-91 tok/s deterministic against 120-187 without). Prompts: a stager ring copies later layers' experts ahead (13 % pooled and read in place took a 2,048-token gate_up from 1.53 to 4.34 ms). saber does the same per layer | c0, swap, memory (`core/runtime/xprefetch.h`, `core/place/stager.h`, `docs/GUIDE.md`); saber `a95de6d` (`crates/saber-mem`) | **Apply:** check that 2.11.0 still has it and the serve log says `expert prefetch on`; never time `expert_tiered` under `--deterministic`. `kXpSlots = 2` assumes PCIe 4.0; ours carries about half |
| **Residency is the lever, and each point is worth milliseconds.** A resident expert call takes 10.6 µs, a miss over PCIe 200-1,150 µs: one point of hit rate is 0.7-1.0 ms a step at 1 row (4 cards). At 99.5 % of routed experts resident a decode ran 186.8 tok/s, at 95.4 % 169.6 (-9.2 %, PCIe 4.0). A miss of 1.8 MB cost 66 µs against 1 µs resident (PCIe 4.0) | ds41 `e220003` (`docs/DEAD-ENDS.md`); swap `9dfcc70` (`gpu-acceptance.md` §15); hy4 `f570def` (`notes/`) | **Apply** as a calibration: expect worse on our PCIe 3.0. Section 1's PCIe cost line already says it can outweigh every kernel |
| **Guessing ahead mostly lost.** Starting a missed expert's copy when the router decides: +11.6 % a step; a separate prefetch stream: -4.1 % decode; predicting the next layer caught 79 % of misses but only 10 % of guesses were right; copying an expert first and then computing from VRAM gained nothing; copies overlapping the routed GEMMs added 2.2 ms a pass | ds41 `e220003`; hy4 `f570def` | **Weakens saber's lead** (guessing the next step's experts): measured losses on two forks |
| **Placement settings.** `place-shadow-slots: 8` and `place-turnover-floor: 8`: 1.1 % shorter step, 0.3 points more hits, same output. 81-90 % of promotions are experts demoted earlier (87.7 % on ds41), first read 3-4 steps after the miss. `expert-pin-top` and `expert-profile` showed no change twice on hy4; `expert-pin-top 0.20` cost 11 % at 16 requests on ds41. `weights-disk-tier: false` makes a pool that doesn't fit refuse to boot instead of silently using NVMe | ds41 `e220003`; hy4 `f570def`; saber `a95de6d` | **Candidate** on single-card NemoChonk: the two place settings first, then `expert-profile`/`expert-pin-top`, at long context. Set `weights-disk-tier: false` |
| **Reading host memory in place.** A zero-copy GEMV with 16-byte loads reached 21.9-28.4 GB/s (host-to-card copies peak at 28.4, PCIe 4.0 x16), but GEMMs reading host memory in place were 8-64x slower, re-reading blocks across the link. Each transaction costs about 1 µs, so keep 4 loads in flight before any store. Copies under about 1 MiB are latency-bound (64 KiB at 5.6-7.2 GB/s), pageable memory about 2 GB/s, and Radiance copies pageable memory through an 8 MiB bounce buffer, waiting after each chunk | swap `9dfcc70` (`docs/swap/measure-static-streaming.md`); memory `4189546` (`r4d_kv_resolve.hip`); boosts `f31236c` (INVARIANTS r381); r97t `24b2bf8` (`src/replay.cpp`) | **Candidate:** where our int8 expert kernels read pooled experts in place, measure their GB/s against our 11.9 GB/s copy; prompt kernels must never read host memory in place; check the pool is pinned in 2.11.0 |
| **Experts in RAM computed by the CPU** instead of copied: redgum runs 12,976 experts in RAM on 15 EPYC cores; hy4 measured a CPU path for cold experts and rejected it | redgum `3314648`; hy4 `f570def` | A third option beside `expert_tiered` and Radiance's CPU tail (`docs/CPU-TAIL.md`); our host has far fewer cores |
| **Tile order and routing that a bench gets wrong.** Putting each tile's 256-row chunks together wins the all-VRAM bench but costs about 1.5x when served with tiered experts; 4 tiles were 1.15x faster with uniform routing, but real routing is skewed and splits heavy experts into extra tiles, each re-reading the weights | ds41 `e220003` (`libr4d/r4d_ds41_ggml.hip`) | **Apply:** `moe_bench` draws experts uniformly. Judge prompt-kernel tiling with `expert_tiered` on and routing from a real trace |
| **Pinned host pools and the rest of RAM.** A pinned pool that wasn't mlocked got swapped under pressure, and the driver stopped all cards together (5 s, then 44 s of eviction; visible in `/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms`); raising the memlock limit fixed it. A large pinned pool pushed the page cache out, so a 47.7 GiB n-gram table was read from disk again (39 s) | hy4 `f570def`; swap `9dfcc70` (`gpu-acceptance.md` §1b, §6) | **Apply** to section 5's host-pool item: check the memlock limit, and that a larger `--host-pool-mib` doesn't slow n-gram lookups |
| **Page-packed table rows:** 15 rows to a 4 KiB page so each lookup is one read, about twice the rows a second | redgum `3314648` | Our n-gram table is read at random the same way; a layout change only |
| **KV window residency:** sink and tail on the card, the middle in pinned host memory, byte-identical. 90-97 % of a long sequence's KV VRAM saved for 3-15 % of decode (fp8 at 128K: 85 to 72 tok/s) | memory `4189546` (README §4, §11) | **Candidate** for our long-context slowdown, where experts are pushed off the card. Needs Flash-Next's sparse attention; check what 2.11.0 has (`--kv-resident`) |
| **Reading the next GEMM's weights into the Infinity Cache on a second queue during an all-reduce:** 84.0 to 70.1 µs a layer; on the same stream nothing | memory `4189546` (`libr4d/r4d_prefetch.hip`, 4 cards) | Not applicable on one card: no all-reduce to hide it behind |

### Drafting

| Lesson | Sources | Here |
|---|---|---|
| **Drafts are worth about 2x, and first runs reach a third of the ceiling.** NemoChonk-Nano on two cards: Radiance 71.1 tok/s without drafts, 150.2 with them; 234.5 with 3 drafts on the tensorfold engine against 247.3 for Radiance; an earlier build 102.7 tok/s without drafts, 35 % of their ceiling | mtf `0792d75` | Both runs hold most experts on two cards. For us about 45 tok/s without drafts is a normal first run; get drafting right first |
| **Adaptive draft length:** Radiance's faster run used the 2-bit draft head and up to 7 drafts; tensorfold drafts 6 when the model is sure and 3 otherwise, and says it beats a fixed 3 on code and JSON. On Flash-Next MTP acceptance per position was 0.70-0.81, depth 2 lost about 11 % to depth 3, and depth 4 was within noise | mtf `0792d75`; c0 `ceff2ae` (`docs/ADAPTIVE-MTP-E4B-DECISION.md`, two cards) | Both in 2.11.0. Try `draft-window: adaptive` after fixed 1-3; it makes greedy output vary |
| **Whether a draft is verified must not depend on its own probability** when sampling, or the output distribution goes wrong with nothing in the logs | dartree `f10c218` (`draft_depth.h`) | **Apply**: check our draft coupling and rescoring against this rule |
| **Draft trees rarely pay.** An extra branch at depth 1 added 0.085-0.089 tokens a step, -4.4 % at 1 ms a verify row; it would need verify rows under 0.38 ms. A verify row cost 1.16 ms and a head round 0.47 ms (Flash-Next, two cards, temperature 1.0) | dartree `f10c218` | Don't start draft trees for Flash-Next |
| **Host time is usually hidden, but not in serial drafting.** Adding up to 5.5 ms of host waiting a step changed nothing (ktq), yet host issue was about 674 µs a draft pass, 19 % of a 13.9 ms step, when drafting is serial | ktq `d745a2b`; c0 `ceff2ae` | Look at kernels and gaps first, then time host issue per draft pass |
| **The draft output layer is not the lever:** 3.4 % of the bytes on a 27B with 5 drafts; verifying is 84 % | hipfire `c1061ff` (`mtp-lmhead-not-the-lever.md`) | Don't spend a pass on the draft head's output layer |
| **Choose a split that fills the card, not the largest legal one:** that took the 2-bit MTP draft head (248,320 x 2,560) from 2.05 to 1.09 ms (gfx1151) | memory `4189546` (`STRIX_HALOD_RADIANCE.md`) | **Candidate:** check how our draft head's split is chosen |
| **Draft state is shared across steps and requests.** Never resume the drafter after running without it (its KV prefix is incomplete); batched prefill clobbered the one buffer the draft's first step reads, so saber's fix runs prefill one request at a time with drafting on | nemoarch `8dadefb` (`speculative.h`); saber pull request #19 (not merged) | **Apply** when NemoChonk drafting goes in, and when two requests prefill together |
| **An exact screen for the output layer:** a small 4-bit copy (then 2 more bits) scores every token, with each row's leftover-error length as a strict upper limit (Cauchy-Schwarz); only tokens that could still win are computed in full. Idea credited to powderluv/plasm | qtf `d2c71fa` | **Reopens an idea we dropped** (`attempts/`, 19 Dec). Costs VRAM for the copy; better for NemoChonk, whose int8 output layer is 17 % of a token's bytes |
| **The last layer computed only for rows whose output is used,** storing KV only on prompt chunks nobody reads: about 1.5 % of prompts (ktq, estimated); +2.5-2.9 % at 64K, bit-exact over 10K greedy tokens (qwen4) | ktq `d745a2b`; qwen4 `7ccd5c4` (`arch/qwen4exp_fp8`) | **Candidate:** check whether our model plugins do it |

### NemoChonk-Nano and quant formats

| Lesson | Sources | Here |
|---|---|---|
| **NemoChonk's graph:** the expert activation is a clamped relu² (`16·tanh(v/16)`, then squared), with `w1` and `w2` only; sigmoid router with biases used for selection only, mix weights `3.16 · s / Σ s`, ties to the lower index (fitq's spec says the same of ties); experts run in a 768-wide latent with its own norm; the routed path reads the pre-mixer streams, the shared FFN the post-mixer ones | nemoarch `8dadefb` (`arch/nemochonk/ffn.h`, `model.h`); fitq `231bc88` (FORMAT.md §9) | **Checked:** our `rad_block_latent_moe.h` has the clamped relu². Diff the router and stream reads against the GGUF graph |
| **NemoChonk's draft head is a whole extra layer** (index 72) with its own sparse-attention KV, a shared expert and a routed MoE over 512 experts, top 10. The prompt's last token is left to the first decode step | nemoarch `8dadefb` (`draft.inc`, `graph.h`) | **Apply:** each draft step reads 10 more experts, which matters with experts in RAM; prompt catch-up must fill the draft's KV |
| **NemoChonk's sparse attention starts past 2,048 tokens** (top-2,048 selection over 8 layers); the graph caps a batch at 4 rows from there | nemoarch `8dadefb` (`dsa.h`) | **Candidate:** time a step on each side of 2K |
| **E8M0 scales: 0 is 2⁻¹²⁷ (a float subnormal), 255 is NaN;** a fast `exponent << 23` decode is safe only after refusing both. A config's scale block shape can disagree with the stored scales (64 of 64 rows distinct on one layer): trust the stored shape | nemoarch `8dadefb` (`gpu_moe.h`); fitq `231bc88` (`fitq/format/blockfp.py`) | **Candidate** if a tensor keeps MXFP4: keep the general decode, don't flush denormals. The same scales sank our mxfp4 to q8_0 attempt (section 1) |
| **A row whose f16 scale underflows decodes to exact zeros** in fitq's converter (stored with scale 2⁻¹⁴ and codes 128) | fitq `231bc88` (FORMAT.md §5.3) | **Apply** before calling a mismatch a kernel bug: scan published `q8_0` tensors for zero-scale blocks |
| **Read KL beside a BF16 noise floor:** the BF16 model against itself at batch 1 and batch N is about 0.001-0.002 on dense transformers and **0.006-0.023 on recurrent models with multi-stream hyper-connections**. One document a row, a fixed batch size, assistant turns only, and KL with int8 activations (a8) reported beside a16 | fitq `231bc88` (`docs/CONVERTING.md`, FORMAT.md §9.2) | **Apply** to NemoChonk's KL (32 recurrent layers, wide residual) and to Flash-Next's: report our int8 path both ways |
| **Mixed widths:** 3 and 3.5-bit experts with 6-bit dense layers read mean KL 0.0072, top-1 95.3 %; a 2.05-bit pack that fits one card read KL 0.132, top-1 82.1 %, which they call too lossy | mtf `0792d75` | Dense layers are 72 % of what our token reads, so smaller ones would pay; our IQ2_XS experts are in the lossy range. **Measure KL before calling it usable** |
| **Rebuild the original files from what you serve:** redgum went back to the model's own MXFP4/MXFP8/bf16 weights and proved it by rebuilding all 44 shards and matching every SHA-256. Its bf16 output layer is stored losslessly in fewer bytes (exponent in 4 bits with an escape), checked by a round trip | redgum `3314648` (`docs/native-precision.md`) | **Covered:** the pack round trip rebuilds each GGUF tensor. Our output layers are GGUF blocks, so the bf16 trick doesn't apply |
| **ISTA's Qwen4 GSQ-RCO files need IQ2_XXS, IQ2_XS and IQ2_S down experts;** Strata's split tool turns IQ1_S into IQ1_M | strata `498e834` (R9700 report, 6 Dec) | We serve blocks as published: no such step |

### Measuring

| Lesson | Sources | Here |
|---|---|---|
| **Keep a floor for each kernel:** about 9.5 µs fixed plus its bytes at about 540 GB/s (210 W; 635 at best); a kernel within a few per cent of it is finished. A 256 MiB copy ran at 514-562 GB/s | ktq `d745a2b`; r97t `24b2bf8` (`docs/kernels/head.md`) | **Covered:** used for NemoChonk's expert kernels (section "First use") |
| **Bench with cold weights and real routing:** a 4-11 % win on weights read over and over vanished on cold ones; maya rotates five pools each larger than the cache; ds41 accepts a form only if it gives the same bytes and is 3 % faster with no losing run, on rotated copies and cold runs (256 MiB flushed first, median of 30) | ktq `d745a2b`; maya `53cb580`; ds41 `e220003` (`r4d_ds41_ggml_mr.hip`) | `moe_bench` draws experts at random and dense benches rotate past 256 MB; with small experts check the total is past 64 MB. For routing, see "Tile order" above |
| **Bench wins that served nothing:** microkernel wins (bigger chunks, more tuning rows, a bigger ring) that picked no configuration end to end; an integration that lost the speed-up its bench showed; and the K slices above | strata `498e834` (`docs/AMD_HIP_PERFORMANCE.md`); redgum `3314648`; ktq `d745a2b` | **Covered** by section 8 and rule 5: bench, then serve |
| **Warm up, and wait after start-up:** the first 100 or so launches ran 5-6 % differently; pauses of 80-300 ms (once 600) just after start were the driver suspending the queue while Linux moved pages: all 13 slow steps in 15,120 came within a second of the first | ktq `d745a2b` | Leave a few seconds and 100 launches before timing |
| **Merging launches can be slower:** 392 to 312 launches a step, 5 % slower | saber `a95de6d` | The same lesson as section 6 |
| **Hyper-connection pair as one launch,** sum kept in LDS, idle blocks loading the second matrix early, weights read non-temporally: 27.9 to 22.0 µs a mixer at 1 row, 30.4 to 22.2 at 8, on a smaller model | saber `a95de6d` (`docs/QWEN4-HC.md`) | Our one-launch form (HC2, `G4R_HC=3`, +0.4 %) had neither of the last two parts and lost to HC1; it is gone. A new one would need both; Flash-Next has about 96 mixers a step |
| **A cross-lane reduction with `v_permlanex16` and a row-xmask butterfly:** `dsa_score` 3.84x faster on gfx1201 at 130K | maya `53cb580` (`docs/AMD_RDNA4.md`) | For any cross-lane reduction we write |
| **The router as many small blocks with no LDS** | qtf `d2c71fa` | Radiance's kernel, not ours |

### Maintenance

| Lesson | Sources | Here |
|---|---|---|
| **Patch sets over a pinned upstream with a size budget.** The pinned Radiance is never edited: the build copies it and applies numbered patches in order. Each patch opens with `Concern:` and `Upstream:` lines and has a ledger row with its added and removed lines and a budget (size at last review plus about a tenth); CI fails a patch over budget, a header that disagrees with the ledger, or a serving patch touching a file a training patch adds. Skipping one patch by number proves it optional | r97t `24b2bf8` (`patches/README.md`, `docs/UPSTREAM.md`, `ci/patch_audit.sh`) | **Candidate** for any Radiance patches we carry; our copied files already keep MODIFIED lines in `sources.toml` |
| **radiance-ktq's tools** (`bump_radiance_version`, `upstream_watch`, `check_release_ready`, `auto_release_gate`, audits) | ktq `aa26e62` | To study before our release gate (`mined.toml` next) |

## 8. Proving it

0. **Audit the code, no GPU needed.** Radiance's `tests/gpu_kernel_audit.py` on the source (it looks in folders named as Radiance's, so
   link `plugins/g4r_kernels` as `libr4d` in an empty folder), then `tests/chain_check.sh PLUGIN.so` on the build: every chained kernel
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
