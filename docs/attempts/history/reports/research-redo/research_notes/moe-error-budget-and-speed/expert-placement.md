# Expert placement, caching, prefetching and CPU execution of experts for MoE decode on one consumer GPU with a slow host link

Scope: decode at 1-2 token rows (one request, MTP depth 1) on one R9700 (32 GB, ~640 GB/s), PCIe 3.0 at 11.9 GB/s measured, a VM with few host cores, 40 GB RAM. Worked example: Flash-Next Coder (48 layers, 256 experts a layer, top-10 + 1 shared, ~2.09 MB an expert in the served pack, 27.2 GiB of weights). Every rule below names the traits it depends on and how to re-measure it.

How each source was read. "Full" = I read the primary text myself (raw file). "Summary" = read through a fetch tool that returns a model-written summary of the page; numbers are as the summary gave them and figures/plots were not visible. Several arXiv pages were truncated at 100K characters, so their later sections (often results) may be missing.

- Full: this repo's `docs/attempts/2026-12-19-levers.md`, `docs/NEW-KERNELS.md` section "Experts and memory in system RAM"; Strata `docs/HOW_IT_WORKS.md`, the "Speed (measured)", "Speed settings", "Route tail skip" and "CPU workers" sections of Strata `docs/DETAILS.md`, and Strata `docs/COMMUNITY_BENCHMARKS.md` (index lines only); RadianceMemory README sections 1-12; RadianceTP4-Lab `docs/branches/ds41-place-sched-wave.md`.
- Summary only: Fiddler, HOBBIT, Eliseev & Mazur, KTransformers SOSP'25 PDF, AdapMoE (truncated before results), SpecMD, HybriMoE, MoE-Lightning, MoE-Infinity, Ban&Pick, "Not All Models Suit Expert Offloading" (2505.16056), "Cacheable by Design?" (2608.18261), llama.cpp PR #29887 and the developersdigest write-up of it, llama.cpp issue #19480, ik_llama.cpp discussion #164, Doctor-Shotgun's offload guide.
- Not readable: RadianceDARTree README (the raw path returned 14 bytes, i.e. not found; the repo's `mined.toml` says that work moved to RadianceTP4-Lab). GitHub's HTML view of RadianceTP4-Lab was blocked by robots; the raw file was read instead.
- Not reached in this round (named in the brief): Pre-gated MoE, ExpertFlow, MoE-Lightning's roofline plots, AdapMoE's results section, ik_llama.cpp's `-fmoe` source.

## 1. Which placement policies win for decode at 1-2 token rows

### Takeaway
At batch 1, a dynamic VRAM expert cache fed by measured traffic beats static layer placement by 1.3-2.5x in llama.cpp. Static "pin the hottest" adds little or loses, unless the cache is a large share of all experts and the model's routing is skewed. Eviction should follow the layer-sequential access pattern (frequency- or staleness-based, not plain LRU). On a slow link, promotion traffic competes with demand misses, so a cache that swaps busily can be slower than one that swaps rarely.

### Cited Findings
- **llama.cpp's dynamic expert cache (PR #29887, `--moe-cache-mib N`).** It keeps an LRU cache of host-resident experts on the GPU for batches of 32 tokens or fewer and uploads only the misses. The author found about 10 % of total expert size works well. On Qwen3.8-Flash-Next Q4_0 (65.4 GiB of experts) with an EPYC 7742 and PCIe 4.0 x16: RTX 4090 decode went from 25.0 t/s (`--fit`) to 39.4 (6.5 GB cache, 72 % hits) and 40.7 (`-cmoe`, 11 GB, 77 %); RTX 5090 from 30.8 to 54.5 (77 %) and 67.8 (19 GB, 89 %). Summary only. — [llama.cpp PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887)
- **The same PR on an R9700, on the pack type we serve.** One user ran Windows HIP with Qwen3.8-Flash-Next IQ1_M (24 GB of experts) on a 32 GB R9700. Warm decode was 11.0 t/s at baseline, 14.5 with an 8,000 MiB cache (33 % of experts cached, 85.0 % decode hits) and 27.6 with 16,000 MiB (67 % cached, 94.6 % hits). Prompt speed did not drop. Caveats: the baseline used 4 slots and the cached runs 1. The model was mmapped from a 55 GB buffer on a 32 GB machine, so misses also paid page faults. The reporter suspected that uploads from pageable memory are slow on HIP and suggested a pinned staging buffer, but did not measure it. — [llama.cpp PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887)
- **The two sources on #29887 disagree about its state.** The PR page (stored copy of 6 Oct 2026) says open and unmerged. A secondary write-up says it was merged on 7 Oct 2026, with multi-GPU support added in #30112. That write-up also reports a low-hit-rate regression: GLM 5.3 Flash went from about 33 to 16 t/s at a 43.54 % hit rate. On an RTX 3090 the cache was only 1-5 % faster than a tuned `--n-cpu-moe 44`. — [developersdigest](https://www.developersdigest.tech/blog/llama-cpp-moe-offload-n-cpu-moe-vs-moe-cache-2026); contradicted on merge state by [PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887)
- **On the eviction policy, the PR's commenters said:** plain LRU "churns experts over PCIe" (a Least-Stale policy was proposed), and a fork author saw about 60 % hits with frequency-based admission and called plain LRU poor. — [PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887)
- **SpecMD:** LRU and LFU fit MoE poorly because access is layer-sequential, not recency-driven. Their Least-Stale eviction cut collision misses at 5 % capacity to 1.6-1.9 %, against 4.5-12.6 % for LRU, and reached 88-92 % hits at 1 % capacity on OLMoE (64 experts, top-8, 12 MB experts). As a drop-in for four other systems' eviction it cut time to first token by -4.3 % to 44.1 %. The paper's own summaries ("up to 85x", "average 17 %") do not match its tables. The transfer rate was a throttled 5 GB/s on an A100. Summary only. — [SpecMD 2602.03921](https://arxiv.org/html/2602.03921)
- **HybriMoE's score-aware cache (MRS) against LRU at 25 % cache:** Mixtral 30.2 against 36.2 % hits, DeepSeek-V2-Lite 47.7 against 52.7 %, Qwen2-57B 45.0 against 52.8 %. The gap narrows at 75 % (80.6 against 83.3 % on Mixtral). Caching alone gave 1.38x decode in their ablation (RTX A6000, Xeon limited to 10 cores). Summary only. — [HybriMoE 2504.05897](https://arxiv.org/html/2504.05897)
- **HOBBIT's mixed policy** (LRU + LFU + least-high-precision-used + farthest-layer-distance, weights tuned on calibration data and not reported) cut the miss penalty by 4.69-8.68 % against LRU and 2.13-4.19 % against LFU. Sequence-level LFU raised the hit ratio by 4.5 %. Summary only. — [HOBBIT 2411.01433](https://arxiv.org/html/2411.01433)
- **Static popularity placement is weak when routing is balanced.** Fiddler profiled Mixtral's 256 experts (32 layers x 8): popularity normalised to the top expert had mean 0.71, s.d. 0.08, minimum 0.22. Popularity placement gave only about 3 points over random (25.2 against 21.9 % hits). Summary only. — [Fiddler 2402.07033](https://arxiv.org/html/2402.07033)
- **On Qwen3-30B-A3B traces (128 experts, top-8) at a 13.4 % budget:** LRU 65.9 %, LFU 60.1 %, static pin 59.2 %, Belady oracle 79.1 %. Hardware: RTX 3070, i9-12900, DDR4, llama.cpp. Summary only. — [2608.18261](https://arxiv.org/pdf/2608.18261)
- **Strata's adaptive tier is on by default, but its busy settings lose on AMD.** A busier swap curve (`--adapt-every 2 --adapt-swaps 192 --adapt-decay 0.92`) at 15-65 % coverage raised the hit rate. On an RX 7900 XT, decode went from -8 % to +3 % depending on the prompt (slower in 10 of 13 cells, worst at 15-25 % coverage), so it is off by default on HIP. On CUDA it gained 6-9 % (RTX A4000, 30 % coverage). For caches below 15 % of experts, a rule that pinned the top quarter of the profile and swapped 16 instead of 96 cost 13-22 % decode on an RTX 5080 (12 % cache) and was turned off. Full. — [Strata DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)
- **Our own placement tests, all at short context.** `expert-profile` and `expert-profile + expert-pin-top 0.6` gave 18.22 and 18.22 against 18.21 ms a step. Lifting Radiance's two-card gate on weight prefetch gave 18.48 against 18.21 ms (slower). Full. — local `docs/attempts/2026-12-19-levers.md`
- **Other Radiance forks' placement notes, from this repo's digest.** `place-shadow-slots: 8` with `place-turnover-floor: 8` gave a 1.1 % shorter step and 0.3 points more hits with the same output. 81-90 % of promotions were experts demoted earlier (87.7 % on ds41), first read 3-4 steps after the miss. `expert-pin-top 0.20` cost 11 % at 16 requests on ds41, and pin-top/profile showed no change twice on hy4. Full (repo digest of the forks; fork commits named there). — local `docs/NEW-KERNELS.md` section 7, "Experts and memory in system RAM"
- **The RadianceTP4-Lab placement branch has no measurements.** The branch doc `ds41-place-sched-wave.md` is a port log: it carries `--place-shadow-slots`, `--place-turnover-floor`, `--expert-fast-adapt` and `--expert-early-promote` (`core/place/early_tiering.h`) onto Radiance v2.11.0, with host-only checks. Its preset performance figures are "upstream ds41-gh measurements", not local results, and nothing was built or served. Full. — [RadianceTP4-Lab ds41-place-sched-wave.md](https://github.com/Pearcenator/RadianceTP4-Lab/blob/main/docs/branches/ds41-place-sched-wave.md)
- **What to keep on the card first.** KTransformers keeps attention, shared experts, gating and dense linears on the GPU, and routed experts on the CPU. Llama.cpp guides give the same order: attention, dense FFN and shared experts on the GPU, routed experts on the CPU, then whole expert layers back onto the GPU while VRAM lasts. — [KTransformers SOSP'25](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf); [Doctor-Shotgun guide](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide)
- **A static layer split can fail by spilling into shared memory.** Qwen3-Coder-Next on an RTX 5060 Ti: 45 GPU layers spilled into shared GPU memory over PCIe and ran 4.85 t/s, while 48 layers with 34 expert layers forced to CPU ran 36 t/s. An RX 9070 XT went from ~10 to ~25 t/s with 39 expert layers on CPU. Summary only. — [llama.cpp issue #19480](https://github.com/ggml-org/llama.cpp/issues/19480)

### Inferences
- **Rule P1 (dynamic over static).** When VRAM holds well under all experts, a traffic-driven cache wins over static layer placement. Expect 1.3-2.5x at 33-67 % coverage, judging by the R9700 IQ1_M report. It depends on routing skew within a request (section 4) and on the link: the gain shrinks as the link gets faster relative to the CPU path, and where the alternative is a well-tuned CPU split (RTX 3090: 1-5 %). Re-measure by logging hit rate (VRAM share of routed experts looked up) and tok/s at 3-4 cache sizes on the model's own text.
- **Rule P2 (pinning).** Pin only when (a) traffic is skewed across requests, not just within one, and (b) the pinned set leaves enough adaptive slots. With balanced routers (Mixtral, Qwen3-style with global load balancing) a static pin is about LFU or worse. On our Coder it changed nothing at short context because about 100 % of experts were resident. At long context it is untested. It can only help if the slots KV takes back are the ones the pin protects. Re-measure with `expert-profile` / `expert-pin-top` at 128K and 246K, against off, interleaved.
- **Rule P3 (eviction).** Prefer frequency- or staleness-aware eviction over LRU, because a layer's experts are touched once per step in layer order, so recency is the same for every layer. On a slow link, cap promotions (turnover floor), since 81-90 % of promotions undo earlier demotions and each costs a full expert copy (0.18 ms here). Depends on: link speed (slower link means a larger penalty for churn) and expert size.
- **Rule P4 (AMD/HIP-specific).** Two independent sources, Strata's HIP default and the R9700 llama.cpp report, suggest that HIP copies from pageable memory are slow and that busy swapping loses on AMD. Check that the host pool is pinned (our 19 Dec test said the cap had no effect) before tuning the policy.

### Gaps
- No source gives hit rate against cache size for Flash-Next's 256- or 512-expert layers with top-10 at long context. The R9700 report gives two points (33 % gives 85 %, 67 % gives 94.6 %), confounded by page faults.
- No source compares eviction policies on a PCIe 3.0 single consumer card at batch 1 with timings. SpecMD throttled an A100 to 5 GB/s.
- Strata's swap-policy replay tool (`terminal/tools/replay_cache_policy.py`, which replays a `--dump-routing` trace) exists but I found no published results from it.

## 2. When computing a missing expert on the CPU beats copying it over PCIe

### Takeaway
For a decode step, copying a missed expert costs B/L (bytes over link bandwidth) whatever the number of tokens using it. Computing it on the CPU costs a sync overhead plus about n x B/R, where n is the tokens using it this step and R is the CPU pool's effective rate in GB/s of expert bytes. The CPU wins roughly when R/L > n plus sync overhead. With 11.9 GB/s and 2.09 MB experts, the copy costs 0.18 ms, so the CPU must reach about 12 GB/s of expert bytes for 1 token, or 24 GB/s for 2 rows. Big-core servers do this. A VM with few cores probably does not: measure it.

### Cited Findings
- **Fiddler's rule.** In decode, each expert gets at most one token, so running it on the CPU is always faster than copying its weights. Their experts are about 300 MB in 16-bit and take about 50 ms to copy over PCIe Gen3/Gen4 (RTX 6000 / L4). Copying weights takes about 10x the GPU compute time, and activation copies are under 1 % of single-batch latency. Hosts had 48 and 32 Xeon cores. Prefill solves a per-layer split: CPU time is linear in tokens and GPU time constant. Result: 8.2-10.1x over Eliseev & Mazur and 19.4-22.5x over DeepSpeed-MII. Summary only. — [Fiddler 2402.07033](https://arxiv.org/html/2402.07033)
- **Ostinato** (first pass, from the brief): copying a cold expert over PCIe paid only when 11 or more tokens in the pass selected it. Short turns of 3.3-5.5 tokens ran on the CPU (64 cores), with a static frequency-ranked pool. — [Ostinato 2611.11533](https://arxiv.org/abs/2611.11533) (from `00-first-pass-and-brief.md`)
- **Strata's live rule for the split.** With page-locked RAM, the share of missed experts copied instead of computed is set from measurements as `L / (L + k R)`, rounded to 0.05, kept between 0.10 and 0.95, and changed at most three times. L is the probed link and R the CPU pool's rate in GB/s of expert bytes. k is 1.85 at a pool rate of 30 GB/s and falls linearly to 0.8 at 12 GB/s, because "a weak pool is compute-bound". This is the default on HIP for gfx1200/gfx1201. Measured (RTX PRO 6000, 12 GB free): 4 pool workers 56 to 79 tok/s, 2 workers 31 to 63, 32 workers unchanged. Output changes in the last bits (first-window KL 0.03 on their decode-window yardstick). Full. — [Strata DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)
- **Strata's measured CPU time per missed expert (Flash-Next packs).** RTX 3060 host, IQ3_XXS: 32-37 µs. Tesla P100 host: 84-97 µs. RTX A4000 host, Q2_0: 97-115 µs. Ryzen 9 5950X (16 cores, DDR4), UD-Q4_K_XL: 74 µs, then 60 µs with an L3 prefetch switch, which gave +5.8 % decode on chat and +6.0 % on a 142-174K-token agent session. When the share rule moved from 0.55 to 0.20 on the RTX 3060, decode rose 1.30x. On 2x R9700 with `STRATA_PCIE_AUTO_SPLIT=1`: Q2_0 +4.5 to +9.9 %, IQ3_S -2.1 % to +23.3 % by prompt. Full. — [Strata DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)
- **Strata's CPU pool design.** One worker per physical core (never an SMT sibling), minus the host thread's core. Workers spin, so "a worker without a core of its own takes time from the others". Kernels are AVX-512/AVX2 (ggml's for i-quants). The CPU computes in place, at the same time as the GPU computes cached experts. Note on determinism: "the CPU rounds one-token expert groups and multi-token groups differently", so a greedy answer can change with drafting or cache state. On two NUMA nodes, each node gets half of every CPU expert's rows. An IOMMU in translate mode (`DMA-FQ`) slowed pinned copies compared with `iommu=pt`. Full. — [Strata DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md); [Strata HOW_IT_WORKS.md](https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md)
- **Strata's scaling claim.** "More VRAM matters more than a faster GPU": every extra GB holds about 700 more experts, each one the CPU no longer computes. Measured on an RTX 5070 12 GB + Ryzen 5 7600 (6 cores), DDR5-5200: Coder decode 58.9 tok/s at 1K, 43.0 at 128K and 42.8 at 262K; Q2_0 87.3 at 1K and 60.3 at 262K. Full. — [Strata DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)
- **KTransformers' CPU kernels** (dual Xeon 8452Y, 36 cores a socket, MLC 220 GB/s in a socket). Decode is bandwidth-bound. AVX-512 beats AMX at 4 or fewer tokens an expert, and adaptive AVX-512/AMX switching gives up to 1.20x decode over pure AMX. Llama.cpp issues about 3,000 launches a token at about 5 µs each (21 % of GPU time). KTransformers captures the whole decode in one CUDA graph using `cudaLaunchHostFunc` for CPU submit and sync. A NUMA-aware split of every expert across sockets gave up to 1.63x decode. AVX2 was not evaluated. Summary only. — [KTransformers SOSP'25](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf)
- **CPU decode speed for IQ formats on few threads.** Llama-3.1-8B, Ryzen 7950X (Zen4), token generation at 2 threads, ik_llama.cpp against llama.cpp, t/s: IQ2_XXS 8.74 / 5.47, IQ2_XS 6.87 / 5.87, IQ3_XXS 6.23 / 4.18, IQ3_S 4.47 / 3.71, Q2_K_S 17.10 / 11.33, Q4_0 12.92 / 11.23. The page gives no thread-scaling curve and no GB/s. Summary only. — [ik_llama.cpp discussion #164](https://github.com/ikawrakow/ik_llama.cpp/discussions/164)
- **Thread scaling on a laptop chip:** Qwen3-Coder-Next CPU-only on a Ryzen AI 9 HX PRO 370 was best at 12 physical cores, and 24 threads ran slower (2.84 against 3.54 t/s on a dense 32B). Summary only. — [llama.cpp issue #19480](https://github.com/ggml-org/llama.cpp/issues/19480)
- **HybriMoE's warm-up probe.** It measures CPU speed, GPU speed and transfer latency during warm-up (values not reported). CPU time is modelled as proportional to expert load, GPU time as constant, transfer as fixed. Its dynamic intra-layer scheduling gave 1.46x decode in ablation (10 Xeon cores, A6000). Summary only. — [HybriMoE 2504.05897](https://arxiv.org/html/2504.05897)
- **Repo context.** One 2.09 MB expert takes about 0.18 ms over our link. hy4 measured a CPU path for cold experts and rejected it. redgum runs 12,976 experts in RAM on 15 EPYC cores. Radiance has a CPU tail (`docs/CPU-TAIL.md`). Full. — local `docs/NEW-KERNELS.md` sections 2 and 7
- **First pass:** 2606.10493 ran routed experts on the CPU at about 50 % of DDR5 bandwidth. DALI's greedy CPU/GPU assignment reached 3.97x over llama.cpp decode on 16 cores. — `00-first-pass-and-brief.md`; [2606.10493](https://arxiv.org/html/2606.10493)

### Inferences
- **Rule C1 (break-even).** For one missed expert in one step, per layer:
  - copy: `t_copy = B / L + t_dma`, where t_dma is the per-transfer cost; copies under about 1 MiB are latency-bound (repo digest).
  - CPU: `t_cpu(n) = t_sync + n x B / R1`, with R1 the pool's rate on that pack's types at one token. At small n with weights reused from cache, `t_cpu(n) ~ t_sync + B/R_mem + (n-1) x B/R_alu`.
  - CPU wins when `t_cpu(n) < t_copy`. The break-even is `n* ~ R1/L` when t_sync is small. That is Ostinato's 11 tokens on 64 cores, and Fiddler's "always CPU at decode" for 300 MB experts.
  - It depends on: expert bytes B (cancels out of n* but not out of t_sync), link L, cores x per-core IQ unpack speed, DRAM bandwidth (caps R1), the tokens an expert gets in a step (draft depth x requests), and host-GPU sync cost (VM, interrupts).
- **For this host.** B = 2.09 MB, L = 11.9 GB/s, so t_copy ~ 0.18 ms. One token row needs R1 above about 12 GB/s plus whatever covers t_sync. Two rows (MTP depth 1) need about 24 GB/s if the pool is compute-bound.
  - Strata calls 12 GB/s a weak pool and 30 GB/s a strong one. ik_llama's 2-thread Zen4 IQ numbers imply a few GB/s a core on IQ2/IQ3 types: 4.47 t/s x ~3.5 GB for an 8B IQ3_S is ~16 GB/s on 2 threads. That figure assumes model sizes that I did not check.
  - So 4-8 modern cores might reach the break-even for one token. A VM's vCPUs, shared with the engine's host thread and the n-gram reader, probably sit below it.
  - Two things in the CPU path's favour: it runs in parallel with the GPU and the copy engine, so a split (Strata's `L/(L+kR)`) beats either path alone even for a weak pool, as in Strata's 2- and 4-worker gains above. It also uses no link bandwidth, which is the scarce resource.
- **Rule C2 (the sync tax).** Each layer with a CPU expert adds a GPU-to-host activation copy, a CPU wait and a result copy back, and breaks Radiance's chained launches. With 48 layers and an assumed 20-50 µs of round trip a layer in a VM, that is 1-2.4 ms a step. That is as much as the misses it saves at 128K (12.7 slow launches, 4.11 ms). This estimate is mine, not measured. Measure the round trip before building anything.
- **How to re-measure for a new model or host:**
  - (1) `tests/vram_bw.sh` and a pinned host-to-device copy at the expert size, giving L and t_dma.
  - (2) A CPU micro-bench of one expert's gate_up and down in the pack's GGUF types (ggml/ik_llama CPU kernels) at n = 1, 2, 4 tokens, with 1..N pinned workers, giving R1(n, cores). Also run STREAM in the VM for DRAM bandwidth.
  - (3) A GPU-to-host-to-GPU round trip with an event wait, giving t_sync.
  - (4) n* = R1/L. Only build a CPU path if n* > 1 at the served draft depth and t_sync x layers-with-misses is less than the misses' copy time.

### Gaps
- No published CPU-expert timing exists for a VM with 4-8 vCPUs on IQ1_M/IQ2/IQ3 experts. The Strata per-expert figures come from desktops and servers with 6-32 workers, and their exact core counts are not given for each line.
- KTransformers reports neither achieved GB/s nor AVX2 numbers. Ik_llama's table has neither GB/s nor thread scaling.
- No source measures t_sync for HIP in a VM.

## 3. Prediction and prefetch accuracy, and what it really pays

### Takeaway
Predicting next-layer experts is easy: 79-96 % top-1 recall from the current hidden state. Turning that into speed is hard, because wrong guesses spend the link that demand misses need. Published end-to-end gains from prefetch are 1-15 % on top of a cache. Two Radiance forks measured net losses (+11.6 % step time, -4.1 % decode). Radiance's own 2-slot next-layer prefetch helped Flash-Next by 3.4 % at 1 sequence. On a PCIe 3.0 link, prefetch pays only at high precision and a small fan-out.

### Cited Findings
- **HOBBIT:** next-layer top-1 prediction averages 96 %, and the next 2-3 layers about 90 %. Prefetching added only about 1.01x (Mixtral fp16) to 1.05x (with Int4 mixing) end to end. Dynamic loading alone gave 1.19-1.57x. Summary only. — [HOBBIT 2411.01433](https://arxiv.org/html/2411.01433)
- **Eliseev & Mazur:** applying the next layer's gate to the current hidden state works because of the residual stream. Mixtral 2-bit decode on an RTX 3060: 2.278 t/s full against 2.051 without pre-loading (+11 %) against 1.547 without LRU and pre-loading. On a T4: 2.092 / 1.567 / 1.168. Recall values appear only in a figure. RTX 3060 and 3080 Mobile ran nearly equal, which they put down to the host-to-device PCIe limit. Summary only. — [Eliseev & Mazur 2312.17238](https://arxiv.org/html/2312.17238)
- **HybriMoE's 3-layer-ahead prefetch:** 1.15x decode and 1.06x prefill in ablation. No accuracy figure. Summary only. — [HybriMoE 2504.05897](https://arxiv.org/html/2504.05897)
- **SpecMD:** "prediction accuracy != cache performance". Score-based (80th percentile) prefetch usually beat top-k prefetch, except on Mixtral. Summary only. — [SpecMD 2602.03921](https://arxiv.org/html/2602.03921)
- **MoE-Infinity:** inaccurate prefetching "can block the PCIe link and perform worse than on-demand fetching". Transitions between activation groups are hard to predict. At 131K tokens of context the expert buffer shrank to about 1 GB and on-demand fetching added 137 ms. Summary only. — [MoE-Infinity 2401.14361](https://arxiv.org/html/2401.14361)
- **ProMoE** (first pass): a learned predictor reached 84.7 % and gave 1.09x (llama.cpp) to 1.31x decode against LRU. — [ProMoE 2410.22134](https://arxiv.org/abs/2410.22134)
- **Radiance forks (repo digest).**
  - Radiance already runs the next layer's router early and copies its 2 likeliest pool-only experts on the second DMA engine: Flash-Next TP1 29.0 to 28.0 ms a step at 1 sequence. It rests when under 30 % of its copies are used, and is off under `--deterministic`. `kXpSlots = 2` assumes PCIe 4.0.
  - Losses on ds41 and hy4: starting a missed expert's copy when the router decides cost +11.6 % a step; a separate prefetch stream lost 4.1 % decode; next-layer prediction caught 79 % of misses but only 10 % of guesses were right; copies overlapping the routed GEMMs added 2.2 ms a pass.
  - Full (repo digest). — local `docs/NEW-KERNELS.md` section 7
- **Strata's own read-ahead gate.** Strata's I/O prefetch of router-predicted next-layer experts (file tier) has a gate that judges it every 16 decode windows. It runs only while it pays (`STRATA_IO_PF_GATE_USEFUL`) and while the page cache has room. Domain-primed prefetching showed "no measurable benefit" in 2608.18261. — [Strata DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md); [2608.18261](https://arxiv.org/pdf/2608.18261)

### Inferences
- **Rule F1 (link budget).** A step of ~16-18 ms over 48 layers leaves about 0.35 ms a layer, so the link moves about 4 MB, or about 2 experts of 2.09 MB, a layer-time. Radiance's 2-slot prefetch already uses about all of it. Any extra guess displaces a demand miss, so wrong guesses cost their full copy time.
  - Prefetch pays only when `precision x t_copy > (1 - precision) x t_copy x P(link busy at a demand miss)`. In practice that means precision above about 50 % when misses are frequent. The forks' 10 % precision was a clear loss.
  - Depends on: step time per layer, link speed, expert size, the share of misses, and whether a second copy engine is free.
  - Re-measure: Radiance's `expert prefetch` use counter (it rests under 30 %), and the step time with it on and off at 1K, 128K and 246K.
- **Rule F2 (fan-out).** Next-layer prediction from the current hidden state is about 80-96 % top-1 on the published models, but our layer picks 10 of 256. Two guesses can cover at most 20 % of a layer's picks. Only the ones that are both likely and not resident matter, so the payoff is bounded by misses a layer, not by accuracy.
- **Rule F3 (at long context).** As KV grows the cache shrinks, misses rise, and the link saturates with demand misses. Prefetch then has the least free link to use, so it is not the long-context fix.

### Gaps
- No published prefetch precision for Flash-Next's top-10 of 256/512 routing.
- No measurement of Radiance's prefetch at 128K and 246K on one card over PCIe 3.0.
- Pre-gated MoE (which retrains the gate a layer ahead) and ExpertFlow were not read in this round.

## 4. Routing statistics: locality, skew, cache size against hit rate

### Takeaway
Routing reuse across neighbouring tokens is about 2x chance, and a per-request working set is much smaller than the whole model. Across many requests the skew largely disappears. So hit rates come from following the conversation (an adaptive cache), not from a global profile. Models with shared experts and fine-grained experts show less local consistency. The one Flash-Next measurement (R9700, IQ1_M) shows strong within-run skew: a third of the experts cached gave 85 % hits.

### Cited Findings
- **Qwen3-30B-A3B** (48 layers, 128 experts, top-8, 8K tokens x 4 domains): adjacent-token expert reuse 0.444 against 0.223 by chance (2.0x). 52.5 % of experts carry 95 % of traffic. Cross-domain expert-set similarity is low: code against general 0.16, against math 0.14, against medical 0.11. Reaching about 95 % single-stream hits needed about 52 % of experts resident (read from a figure). Summary only. — [2608.18261](https://arxiv.org/pdf/2608.18261)
- **Local routing consistency (2505.16056)**, segment routing best performance at m = 16 tokens: Qwen3 54.14, OLMoE 50.91, Mixtral 49.36, DeepSeek-V2-Lite 37.92, DeepSeekMoE 36.94, Qwen1.5-MoE 30.71, Switch 19.3.
  - Shared experts and fewer expert combinations lower the consistency.
  - Toy-model hit rates (cache size as a multiple ρ of active experts), LRU / LFU / oracle: ρ = 1: 56.5 / 61.9 / 81.0 %; ρ = 2: 67.0 / 70.9 / 90.6 %; ρ = 3: 75.3 / 78.4 / 96.2 %.
  - They suggest a cache of about 2x the active experts for high-consistency models. Qwen3 has good global balance (load s.d. 3.19) but high local consistency.
  - Summary only (truncated at 100K characters). — [2505.16056](https://arxiv.org/html/2505.16056v3)
- **MoE-Infinity:** for models with about 100 experts, fewer than 5 % of experts are repeatedly activated in one request's decode (about 25 % for Mixtral). Across more than 1,000 sequences "the skew disappears". Recovery after a workload shift took about 30-50 requests. Summary only. — [MoE-Infinity 2401.14361](https://arxiv.org/html/2401.14361)
- **Eliseev & Mazur:** some experts recur in short runs of 2-4 tokens, others after gaps. Summary only. — [2312.17238](https://arxiv.org/html/2312.17238)
- **Fiddler** (Mixtral, balanced router): popularity s.d. 0.08 about a mean of 0.71, so a global profile is nearly flat. Summary only. — [Fiddler 2402.07033](https://arxiv.org/html/2402.07033)
- **Flash-Next, R9700:** 33 % of experts cached gave 85.0 % decode hits, 67 % gave 94.6 % (llama.cpp LRU cache, IQ1_M). On Flash-Next Q4_0 on NVIDIA: 72-89 % hits for caches of 6.5-19 GB out of 65.4 GiB of experts. Summary only. — [PR #29887](https://github.com/ggml-org/llama.cpp/pull/29887)
- **Training a router for locality has a price.** It cut misses 15-60 % at +0.3 % to +3.1 % perplexity. Training-free rerouting on a baseline model gave about 30 % fewer misses at +0.8 % to +2.0 % PPL, and 50 % fewer at +4.0 % to +5.8 %. Elision of the second expert at a renormalised gate below 0.02 removed about 12 % of loads at 0.05 % PPL or less (preliminary). All on a 137M-340M toy MoE. Summary only. — [2608.18261](https://arxiv.org/pdf/2608.18261)

### Inferences
- **Rule R1.** Hit rate against cache size is concave and depends on the model. Measure it for each model from its own routing trace: dump (layer, token, expert, rank, weight) for representative prompts at the served draft depth, then replay LRU, LFU and frequency-with-decay offline at 5-90 % capacity.
  - For Flash-Next, a near-full card (about 95 % or more of experts resident) should give well above 95 % hits, because the evicted experts are the cold tail. That holds only if the eviction picks the coldest.
  - Depends on: expert count a layer, top-k, shared experts (they lower locality), domain (code is narrow), and context length (it shrinks the cache).
  - The repo already says host reads are not counted (`radiance_fleet_host_read_bytes` reads 0). That counter, or a trace, must exist before any policy is tuned.
- **Rule R2.** Because skew is per conversation, a learned profile (`expert-profile`) helps only when the served text resembles the profiled text, for example code profiled on code. A short-context test where everything fits will always show "no gain".

### Gaps
- No published routing-locality measurement for Flash-Next (256 or 512 experts, top-10, hyper-connections). Its expert-count-to-active ratio (25.6:1 or 51:1) is finer than any model measured above.
- No source measures how MTP verify rows (2 tokens a step) change the per-step union of experts. Our trace says the extra at 246K is in the `gg_i8` expert kernels: +6.2 ms a step at depth 1 against depth 0.

## 5. Shortcuts that trade error for speed: skipping, deferring, a lower-bit copy, fewer experts

### Takeaway
The cheapest shortcut that stays exact in the weights is to change how a missed low-rank expert is handled. Dropping it (Strata's tail skip) gave 1.24-1.29x decode for about 0.013 KL. Deferring it a layer (KTransformers) cost about 0.5 % on benchmarks against 13.3 % for skipping. A lower-bit copy of a missed expert (HOBBIT) cost at most 1 %, but it is a requantisation that this repo forbids without the maintainer's entry in `rewrites.toml`. A fixed top-k cut is the worst of these, while adaptive per-token k (Ban&Pick) holds accuracy to about 1 point at roughly 40 % fewer experts.

### Cited Findings
- **Strata's route tail skip (`STRATA_ROUTE_TAIL_SKIP=7`).** A missed expert that every token of the verify window routes at rank 7 or lower (of 10) is neither copied nor computed. It does not apply at 90 % or more of experts cached.
  - UD-Q4_K_XL on an RTX 5090, 48 prompts, 12,288 forced positions: KL against exact routing 0.01260 [0.00981, 0.01612], top-1 equal 97.30 %. With `--resident-budget-gib 40`: 0.01331 against 0.00712 with skip off at the same budget.
  - Decode: 94.5 against 73.4 tok/s (x1.29, x1.16-1.40 by prompt kind) with all experts in RAM; 72.3 against 58.5 (x1.24, x0.95-1.54) at 40 GiB.
  - Earlier 2-3-bit packs: KL 0.0058/0.0056 (RTX 3060), 0.0032/0.0030 (A4000).
  - It is off by default since 0.2.17, and "answers differ slightly".
  - Full. — [Strata DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)
- **KTransformers Expert Deferral.** The top experts feed the next layer immediately. The rest are added through the residual at layer k+2. Not used in the last layer or in prefill.
  - Benchmarks: DS-3 2+6 against 8+0: HumanEval 83.0 against 83.0, MBPP 70.2 against 71.2, GSM8K 95.2 against 94.8. QW-2 4+4 against 8+0: HumanEval 67.4 against 65.7, GSM8K 83.4 against 84.7.
  - LiveBench (DS-3) dropped 0.5 % on average with 6 experts deferred, against 13.3 % for skipping the same experts.
  - It adds up to 45 % decode by filling the CPU (utilisation 74 % to 100 %).
  - Summary only. — [KTransformers SOSP'25](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf)
- **HOBBIT's lower-bit copy of a missed expert.** Each missed expert is scored by the sum of normalised gate weights of higher-ranked experts. Score ≤ 0.6 loads high precision, ≤ 0.9 loads low precision, otherwise the expert is skipped. On Mixtral that came to 67 / 30 / 3 %. The top-1 expert is always high precision.
  - Pairs: fp16 with int4, int8 with int2. GSM8K 0.52 to 0.51 for Mixtral, and TruthfulQA within about 0.01-0.02.
  - Skipping 10 % of experts raised perplexity by more than 1 %. Replacing fewer than 20 % with low precision kept the loss within 1 %. Int4 loads up to 4x faster.
  - Summary only. — [HOBBIT 2411.01433](https://arxiv.org/html/2411.01433)
- **Ban&Pick on Qwen3-30B-A3B (k = 8).**
  - Fixed k, AIME24 / MATH-500: 7 gives 80.00 / 95.0; 6 gives 76.67 / 93.2; 5 gives 76.67 / 88.2; 4 gives 63.33 / 78.4; the baseline is 80.67 / 95.2.
  - Adaptive Ban (average k 4.82): 80.00 / 94.6 at 1.25x in vLLM. Qwen3-235B: k 8 to 4.77, 1.27x, losses of 0.6-2.4 points, the largest on HumanEval+.
  - DES/ODP baselines at k about 4.9 lose more than 5 % on some sets.
  - Summary only. — [Ban&Pick 2509.06346](https://arxiv.org/html/2509.06346v2)
- **AdapMoE** cut activated experts by 25 % against top-2 (Mixtral) with a Fisher-based per-token threshold, and gave 1.35x over other expert-management methods. Its "without accuracy degradation" claim could not be checked: the page was truncated before the results. Summary only. — [AdapMoE 2408.10284](https://arxiv.org/html/2408.10284)
- **Prior results from the first pass that bear on this.**
  - Experts are substitutable: on OLMoE, INT4 changes 0.53 of 8 experts a token, and FP16 with INT4's routes costs only 2.7 % of INT4's NLL loss (2608.26612).
  - Routing flips under INT4 are 37.7-59 % at k ≥ 6, mostly benign, with damage a tail event (2612.13752).
  - An f16 expert path on Flash-Next IQ3_S read KL 0.023 with equal perplexity (boosts, via repo), so judge any such change by KL, not perplexity.
  - — `00-first-pass-and-brief.md`; local `docs/NEW-KERNELS.md` section 7

### Inferences
- **Rule E1 (put them on the budget ledger).** On this repo's ledger (KL served against llama.cpp 0.0110 ± 0.0019), a rank-7+ tail skip of missed experts would add a term about the size of the whole engine difference: 0.013 KL on a 4-bit pack, 0.003-0.006 on 2-3-bit packs. That is far below the pack's own weight error (Unsloth Flash-Next IQ1_M against BF16: KLD 0.315).
  - Under the "silent zone" result (task scores uncorrelated with KLD below 0.03-0.06), it is plausibly invisible on tasks. It is not proven for agentic multi-step work.
  - It only touches steps with misses, so its cost and gain both grow with context. At short context, with nothing missed, it does nothing.
  - Depends on: top-k and how much weight ranks 7-10 carry, the pack's bits (a coarser pack gives a smaller relative cost), and the miss rate.
  - Re-measure: KL against exact routing on forced positions at 128K and 246K. Score only the positions where a skip fired as well as all positions, since a mean over all positions dilutes it.
- **Rule E2 (deferral).** Deferral keeps every expert's contribution, only one layer late. It needs a second path that is idle anyway: the CPU in KTransformers, or here the copy engine. A missed expert could be computed after its copy lands and added at layer k+2, so the step does not wait for the link.
  - That would hide the 0.18 ms copy behind two layers' work (about 0.7 ms) instead of stalling. It is untested anywhere on GPU-only offload; I found no source. It changes the output (an algorithm change), so it needs a KL score and a served A/B.
- **Rule E3 (lower-bit copy).** A low-bit copy needs a second copy of each expert in host RAM. More importantly, it is a type conversion, which AGENTS.md forbids unless a `lossy` entry in `rewrites.toml` approves it. It is listed here only as evidence, not as a candidate.
- **Rule E4 (fixed top-k cut).** Naive top-k reduction is a cliff: k 8 to 6 cost 4 points on AIME and k 8 to 4 cost 17. If k is cut, cut it adaptively and only for missed experts (as in E1). Never cut it globally.

### Gaps
- No source measures tail skip or deferral on Flash-Next IQ1_M/IQ2 packs at long context with KL and task scores together.
- No source measures "compute a missed expert late from VRAM after the copy" (GPU-only deferral).

## 6. What engines and Radiance forks do (source-level notes)

### Takeaway
Every engine that runs this model class well on one consumer card combines four things: a traffic-driven VRAM expert cache, all experts in pinned RAM, a CPU or copy split chosen from measured rates, and KV that can leave the card at long context. Llama.cpp is moving from static (`-ot`, `--n-cpu-moe`) to dynamic (`--moe-cache-mib`). Radiance's forks found that residency is the lever and that guessing ahead mostly loses.

### Cited Findings
- **llama.cpp static placement.** `-ot "exps=CPU"` / `--cpu-moe` / `--n-cpu-moe N` (counts from the highest layers). For prompt batches at or above `GGML_OP_OFFLOAD_MIN_BATCH` (default 32), llama.cpp copies CPU-resident weights to the GPU and runs the batch there. On a slow link the guide suggests several hundred. ik_llama.cpp's threshold is `32 x total_experts / active_experts`. Summary only. — [Doctor-Shotgun guide](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide)
- **Strata (Flash-Next on 12-24 GB cards).**
  - The GPU holds the mixers, routers, shared experts, head, MTP layer, KV (from 64K only its most-read part) and an expert cache that fills the rest. All experts sit pinned in RAM.
  - The CPU computes missed experts in place, in parallel with the GPU. A CPU prompt share computes experts that few tokens of a chunk route to.
  - KV streaming (`--kv-resident 32768`, about 13.7 KB of RAM a context token, 1.7 GB at 128K) is on from 64K so more experts fit. `--kv-grow` lends unused KV cells to the expert cache and takes them back as context grows. It pays on cards of about 24 GB or less at 128K and more.
  - A pageable-RAM R9700 run (swapped under a tight limit) decoded 77.7 against 83.3 tok/s.
  - Full. — [Strata DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md); [HOW_IT_WORKS.md](https://github.com/Niko1221/Strata/blob/main/docs/HOW_IT_WORKS.md)
- **Strata on an R9700 + Ryzen 9 5950X:** Qwen4-35B-A3B with all 10,240 experts in VRAM, 86.8 / 83.4 tok/s. With `--expert-cache 1024` (1.29 GiB of experts), 67.4 / 63.6. Index line, full. — [Strata COMMUNITY_BENCHMARKS.md](https://github.com/Niko1221/Strata/blob/main/docs/COMMUNITY_BENCHMARKS.md)
- **RadianceMemory window residency.** KV sink and tail stay on the card and the middle is demoted to pinned host memory, with output byte-identical. Only the sparse-attention-selected cold blocks are paged back each step. 62 % (32K) and 56 % (128K) of page-ins were served by its own page cache.
  - On Flash-Next `--tp 2`, two R9700s (210 W): residency cost 3-15 % of decode. With fp8, no speculation, cold/warm: 85/89 to 72/79 tok/s at 128K. With MTP and 3 drafts, default recipe: 159/142 to 136/141 at 128K and 119/131 to 112/131 at 250K. Drafter acceptance was unchanged.
  - A 256K sequence's KV on the card goes from 4.80 GiB to about 51 MiB. It is exclusive with Radiance's KV streaming (`--kv-resident`, ring floor 32,768 tokens).
  - Full. — [RadianceMemory README](https://github.com/Code000-211/RadianceMemory)
- **MoE-Lightning** targets offline batch throughput and says latency cases with one or two prompts "gain little from weight swapping and are better served by static weight placement". So its CPU-attention policy does not transfer to batch-1 decode. Summary only. — [MoE-Lightning 2411.11217](https://arxiv.org/html/2411.11217)

### Inferences
- **Rule K1 (move what is cheapest per byte freed).** On a pack that nearly fits, move KV before experts.
  - With sparse block-selected attention, a step reads only the selected KV blocks, while an evicted expert is read in full whenever routed.
  - Freeing 2.8 GB by demoting the KV middle costs page-ins of the selected cold blocks: 3-15 % decode on RadianceMemory over PCIe 4.0, likely more over our PCIe 3.0. The same 2.8 GB of experts costs our measured +4.1 to +7.75 ms a step (+20-40 %).
  - Depends on: an attention type that selects a few KV blocks (Flash-Next's 12 sparse layers; linear-attention layers have no KV to demote), KV bytes a token, and expert bytes.

### Gaps
- RadianceDARTree README not reachable. The RadianceTP4-Lab doc holds no measurements.
- I did not read ik_llama.cpp's `-fmoe` CPU kernels or KTransformers' AVX2 path in source.

## 7. What this means for a pack that nearly fits at short context but spills experts as KV grows

### Takeaway
Our Coder holds about 100 % of experts at short context, 95.2 % at 128K and 89 % at 246K. Its step grows from 18.8 to 25.5 and 29.6 ms, almost all in a tail of slow expert launches that wait on the link. Ranked by cost against payoff, the levers are: (1) keep experts and move KV (window residency or KV streaming), since the attention is sparse; (2) make the lent-slot eviction pick the coldest experts, with a turnover cap; (3) a tail-skip or defer of missed low-rank experts as a measured error trade; (4) a CPU path only if the VM's cores beat the link (section 2). Prefetch and pinning are last.

### Cited Findings
- **Repo trace:**

  | Context | Experts off the card | Slow `gg_i8` launches a step (over 120 µs) | Time in them | Step |
  |---|---|---|---|---|
  | 1K | 0 % | 0.3 | 0.06 ms | 18.81 ms |
  | 32K | 0 % | 4.0 | 0.97 ms | 22.22 ms |
  | 128K | 4.8 % | 12.7 | 4.11 ms | 25.54 ms |
  | 246K | 11.0 % | 21.8 | 7.75 ms | 29.55 ms |

  - The KV pool lends up to 3,564 expert slots and takes them back.
  - The ceiling if the tail vanished: about 35 % more tok/s at 246K and 19 % at 128K.
  - Placement (`expert-profile`, `expert-pin-top`) is untested at long context. Host reads are uncounted (`radiance_fleet_host_read_bytes` reads 0). The 32K tail is unexplained, since no experts should be off the card there.
  - Full. — local `docs/attempts/2026-12-19-levers.md`
- **Calibration from other forks:** a resident expert call takes 10.6 µs against a miss over PCIe of 200-1,150 µs. 99.5 % resident ran 186.8 tok/s against 169.6 at 95.4 % (PCIe 4.0). — local `docs/NEW-KERNELS.md` section 7
- **Strata keeps long-context decode up by moving KV off the card** (KV streaming from 64K, `--kv-grow` lending): Coder 58.9 tok/s at 1K, 43.0 at 128K and 42.8 at 262K on a 12 GB card. Full. — [Strata DETAILS.md](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md)
- **MoE-Infinity:** at 131K the expert buffer shrank to about 1 GB and on-demand fetches added 137 ms a token (A5000, PCIe 4.0). Summary only. — [MoE-Infinity 2401.14361](https://arxiv.org/html/2401.14361)

### Inferences
- **Arithmetic check.** 12,288 experts (48 x 256) x 11 % is about 1,350 off the card, about 2.8 GB at 2.09 MB. 21.8 slow launches x about 0.36 ms gives 7.75 ms, about 2 expert copies a slow launch. That fits a near-full card where a layer's 10 picks include 0-2 cold experts. It is my arithmetic from the repo's figures, not a measurement.
- **The levers in order. Each says what it depends on and how to test it.**
  1. **Keep experts, move KV** (biggest and exact). Depends on sparse block-selected attention (Flash-Next has 12 such layers, and the other 36 are linear attention with fixed-size state). Test: Radiance `--kv-resident` (KV streaming) or a RadianceMemory-style window residency at 128K and 246K. Compare experts-off-card and ms a step with today's lending. Expected cost from RadianceMemory: 3-15 % on PCIe 4.0 against our measured +36-57 %. Re-check on any model whose attention is dense, where every KV byte is read every step and this lever weakens.
  2. **Eviction of lent slots** (exact). Depends on routing skew in the served text. Test: dump the routing trace and replay it offline for LRU, LFU-with-decay and Least-Stale at 89-95 % capacity. Then try the `place-shadow-slots` and `place-turnover-floor` settings and `expert-profile` built from long code sessions at 128K and 246K, interleaved against off.
  3. **Count host reads first.** Without `radiance_fleet_host_read_bytes` (or a trace) no policy can be judged. Fix the counter or trace the copy engine before levers 2-5.
  4. **Tail skip of missed rank 7-10 experts** (error trade). Gain is bounded by the misses' time: at most 4.1 / 7.75 ms a step. Expected cost from Strata: about 0.003-0.013 KL. Needs KL on forced positions at long context and a served A/B, kept separate from other changes (OPTIMISING.md rule 4).
  5. **CPU compute of misses** (exact up to the CPU's rounding). Only if section 2's micro-bench gives n* > 2 on the VM's cores at depth 1 and the per-layer round trip is small. Otherwise drop it (hy4 rejected it on its host).
  6. **Prefetch and pin-top.** Lowest priority. On a link already full of demand misses they mostly displace useful copies (section 3).
- **Rule N1 (generalises to any model).** For a pack that fits at short context, the spill share is `max(0, W + KV(ctx) + R - VRAM) / expert bytes`, where W is the weights and R the reserves. The cost a step is about misses a step x B/L, and misses a step is about the layers x top-k x (1 - hit rate).
  - Rank levers by bytes freed against bytes read a step. KV that attention reads sparsely is cheap to move. Experts are expensive because a routed miss reads all of them. Dense attention's KV is expensive because every byte is read every step.
  - Re-measure for each new model: off-card share by context from the boot log's slot counts, a host-read counter, the slow-launch tail in a trace at 1K/32K/128K/full, and a routing trace for offline cache replay.

### Gaps
- No direct measurement exists of Radiance's `--kv-resident` on one R9700 over PCIe 3.0 with Flash-Next at 128K and 246K.
- The 32K slow-launch tail (4 a step with 0 % off the card) is unexplained.
- Whether MTP verify rows double the union of experts in a missed step (and so double the misses) is unmeasured for this model.
