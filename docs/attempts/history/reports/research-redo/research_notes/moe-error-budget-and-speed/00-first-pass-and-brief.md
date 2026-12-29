# First pass (read in full where marked) and the brief for this research

## Who it is for and what it must answer

The maintainer runs gguf-on-radiance: plugins that let the Radiance engine serve low-bit GGUF packs of large MoE models on one AMD Radeon AI PRO R9700 (RDNA4, gfx1201, 32 GB GDDR6, ~640 GB/s measured, 64 CUs, 64 MB Infinity Cache), in a VM with PCIe 3.0 to host (11.9 GB/s measured), 40 GB RAM. The worked example is Qwen3.8 Flash-Next Coder (GSQ-RCO IQ1_M pack, 27.2 GiB of weights; 48 layers, 36 Gated DeltaNet linear-attention + 12 sparse-attention, hyper-connections; experts 640 wide, 10 routed + 1 shared active of 256 in the pruned Coder / 512 in the base; MTP draft head; 26.8 GiB n-gram (Engram) table on SSD). He is not a programmer.

His framing: packs are already compressed to fit, so a further minor loss should only slightly change the output; the real problem is speed, because of the experts needed on the card. Experts read over PCIe when KV pushes them off the card at long context.

Goal: the research feeds a future *skill* (not written yet) that says (a) where to focus optimisation effort and (b) which shortcuts give absolute speed, applying to ANY future model, with Flash-Next/R9700/Radiance only the worked example. Every rule must name the model/hardware traits it depends on (dense or MoE, expert count and size, attention type linear/hybrid, pack bit width, bandwidth vs VRAM) and how to re-measure it.

Frame of the error budget (the maintainer's classes): (1) model weights (the pack's quantisation), (2) the engine's calculation method (kernels, accumulation, reduction order, int8 activations, bf16 intermediates), (3) a theoretical 100%-accurate implementation as the reference, (4) the KV cache (he runs int8 KV where he can). For each: how to measure it separately, how classes combine (independent? additive?), how to attribute the total back to classes and to individual kernels.

Where it is heading: perplexity, and an acceptable calculation-error budget to trade for speed, set relative to the pack's own weight error, with reasoning and uncertainty, plus evidence on speed-for-accuracy trade rates. Error injection is used to validate a theoretical model of algorithm error.

Repo context numbers: Coder 118.4 tok/s single, 156.2 at two requests; step ~15.5 ms vs ~9.7 ms byte floor. Budget ledger (movement vs a harmless change = 1.0): 8-bit KV 3.8, int8 experts 1.2, paired dense 1.07, all served 3.9. KL of our server vs llama.cpp on the same GGUF: Coder 0.0110 +- 0.0019 (plain kernels 0.0114); median 0.0003; top-1 96.75 %. 27B IQ4R pack 0.0044 KL vs BF16; 8-bit KV added nothing measurable there. Int8 expert decode kernels add ~0.4 % relative error per expert output. A note from another fork (fitq): BF16 vs itself at batch 1 vs N gives KL 0.001-0.002 on dense transformers but 0.006-0.023 on recurrent models with multi-stream hyper-connections. Long context: 1K 18.8 ms/step, 128K 25.5 ms (4.8 % experts off card), 246K 29.6 ms (11 % off card); a 2.09 MB expert costs ~0.18 ms over the link. Pinning hottest experts (expert-pin-top) gave no gain at short context; untested at long. Other forks: resident expert call 10.6 us vs a miss over PCIe 200-1,150 us; 99.5 % resident 186.8 tok/s vs 95.4 % 169.6; guessing next experts mostly lost (+11.6 % step; a prefetch stream -4.1 %; next-layer prediction caught 79 % of misses but 10 % of guesses right). Radiance already prefetches 2 likeliest pool-only experts of the next layer (off under deterministic). Draft trees -4.4 % on Flash-Next; verify row 1.16 ms on two cards vs our ~4 ms a row.

## Findings so far (first pass, this session)

A1 KL tolerance
- Displacement Is Not Direction (arXiv 2606.19558, ByteShape/U Toronto; read via full-PDF summary): 28 GGUF quants of Qwen3.6-35B-A3B (MoE) + 41 of Devstral-24B. "Silent zone": below KLD 0.064 (Qwen MoE) / 0.027 (Devstral) task-score correlation with KLD is not significant (rho ~0, n 16-17); whole-cohort rho -0.72 / -0.86. Quality-defined zone >=99 % of BF16 composite. Significant only at a 2-2.5 % quality bar. KLD tracks displacement (volume of leapfrogs+drops, rho +0.94), not direction. Per-prompt picker by lower KLD below chance. Not tested on agentic multi-step tasks. Recommend fidelity metrics filter damaged candidates, not rank near-baseline ones. Thresholds are cohort-specific.
- Unsloth Flash-Next page (unsloth.ai/docs/models/qwen3.8-flash-next): UD-IQ1_S KLD 0.396 top-1 77.3 %; UD-IQ1_M 0.315 / 79.7 %; UD-Q2_K_XL 0.225 / 82.7; UD-IQ3_XXS 0.165 / 85.4; Q3_K_XL 0.107; IQ4_XS 0.084; Q4_K_XL 0.047; Q5_K_XL 0.030; Q6_K_XL 0.027; Q8_0 0.0266 (99.9 % KLD 0.81). Note Q8_0 floor 0.027 — likely engine/reference noise not weight loss. Engram tables kept >=4-bit. MTP "no accuracy degradation".
- StillDeadcode's Radiance packs of Flash-Next: iqr-v4 0.0224 (model-written tokens), fp8-iq4r-moe 0.0250; all-positions score of the same pack 0.0680. So scores depend on mask and text.
- Saturation Makes Quantization Error Additive (arXiv 2607.12266, Hill, Baseten; read in html): coverage model f(S)=c(1-prod(1-a_i)); loss is additive in log-headroom; combined loss is LESS than sum of isolated (isolate-and-sum overstates 71-376 %); marginal damage of one more quantized layer falls as more are already quantized (Table 8: Qwen3-30B-A3B per-block .060 at |S|=0 then ~.022; Qwen3-8B .023 then .006). Order-1 (additive) share 85-99 %; gpt-oss-120B MoE 90.7 %. BUT a cliff: above ~0.45 nats calibration KL (30B grid) generations stop terminating (0.449 collapsed on AIME, 0.415 kept scoring). Per-tensor activation scales break additivity (order>=2 share 0.67). Direct evidence FOR the maintainer's framing (in loss terms), with a cliff caveat.
- Price of Precision (2610.15629, AMD; full PDF summary): latency cost model; per-unit KL summed overestimates joint KL (Spearman 0.93-0.98 ranking); 375 of 1,242 config pairs ran slower with fewer bytes; MoE decode prediction error 3.5 % vs 8.7 % for bytes.
- Accuracy is Not All You Need (2407.09141 html): flips correlate with KL (Spearman 0.981 MMLU); accuracy flat while flips 3-16 %; MT-Bench turn 2 degrades more; Gaussian noise kept PPL at 5.70 while KL rose 0.00->5.67 and correct tokens fell 61->21 % (perplexity blind spot).
- Polish agentic tool use (2609.32042): cliff between 3-bit and 2-bit on three dense models (pass 0.716 -> 0.045); plateau above; sampling seeds at T=0.7 vary hugely (8, 49, 48 of 67).
- Two failure modes (2604.19884): 4-bit = signal degradation (recoverable), 2-bit = computation collapse in early layers.

A3 MoE routing
- 2611.12634 (Lu, Ni; html read): second-order Fisher KL ~ 1/2 d'Fd predicts relative KL well on dense models; on Qwen3-30B-A3B int8 KL scales as alpha^0.63 not alpha^2; routing flips on (layer,token) pairs grow as alpha^0.41: 6.6 % at alpha=1/4, 11.7 % at alpha=1; fp32 vs bf16 references disagree on 12 % of routing decisions. Don't trust the expansion for MoE at small perturbations. Reduction-order floor 0.17-0.22 nats per sequence; batch-invariant kernels 0.55x throughput. Heavy tails: top 5 % of sequences carry up to 24 %; tail index 1.7-2.4; use trimmed means. Cross-tensor terms negligible (block/diagonal 1.00-1.05) except coherent error inside one tensor (last-layer down_proj, 32x).
- Router protection across nine MoE families (2612.13752; full PDF summary): INT4 experts with exact gate still flip 37.7-59 % of top-k selections at k>=6; flips are mostly benign (median dNLL 0.0000); damage is a tail event; replaying FP routing recovers only 8-17 % of damage; flip rate does not predict damage. Spend precision uniformly on experts.
- Launch-bound and substitutable (2608.26612): OLMoE INT4 changes 0.53 of 8 experts/token; FP16 with INT4's routes costs only 2.7 % of INT4's NLL loss; experts are substitutable.
- RouteLens (alphaxiv 2612.routelens): bf16 downstream compute creates a ~1e-4 nat KL floor that hides pairwise interactions; in fp32 14/28 expert pairs super-additive, measured/predicted 0.80-1.52x.
- Beyond Routing Flips (2612.02954) and HDA-MoE (2609.08682): not relevant (RL training; NMP hardware).

D / A4 measurement science
- Higham & Mary 2019 probabilistic rounding error: independent mean-zero errors give ~lambda sqrt(n) u instead of n u; fails with bias (stagnation in long sums) and dependence (repeated values).
- Bias- and variance-aware analysis (2404.12556): bias term n|mu| grows linearly; small-into-large accumulation gives negative bias, worse in low precision.
- Beyond atol/rtol (2610.38983): shadow-fp64 per-element bounds per kernel, quadrature combination of zero-mean errors; tuned tolerances false-alarm 29-41 %.
- GUM Supplement 1 (JCGM 101): MCM when model nonlinear / output non-Gaussian / dominant non-Gaussian input; validate GUM framework against MCM.
- Verificarlo (1509.01347): Monte Carlo arithmetic; significant digits from sigma/mu over ~100-1000 runs; MCA is a model of rounding, not real rounding.
- Widrow statistical theory of quantization: additive uniform noise model valid when step q fine relative to signal spread (Gaussian sigma > q), fails for coarse quantization; float relative noise variance ~0.180 * 2^-2p * E[x^2].
- Jacobian noise injection (2608.20988): no test that Gaussian noise predicts real rounding damage.
- ReaLM (2503.24053): abstract only; code at PKU-SEC-Lab/ReaLM_DAC25.
- Not read (rate-limited): "Quantization Error Is Spectrally Flat: one random probe" arXiv 2609.33923 — READ THIS.

B8 placement
- Strata DETAILS.md (read): CPU computes missing experts, --pcie-frac sets share copied vs computed; R9700 entry: unpinned RAM copy decode 77.7 vs 83.3 tok/s; adaptive tier mixed on HIP.
- Ostinato (2611.11533): copying a cold expert over PCIe pays only when >=11 tokens in the pass select it; short turns 3.3-5.5 tokens -> run on CPU (64 cores). Static frequency-ranked pool, no runtime prediction.
- ProMoE (2410.22134v3): learned predictor 84.7 %; decode vs LRU 1.09x (llama.cpp) to 1.31x.
- SpecMD (2602.03921): LRU/LFU poor for MoE because access is layer-sequential; Least-Stale eviction; "prediction accuracy != cache performance".
- DALI (2602.03495): greedy CPU/GPU assignment; cache hit 52 %; 3.97x vs llama.cpp decode (16 cores).
- 2606.10493: routed experts on CPU at ~50 % of DDR5 bandwidth.

## Gaps already known
Engine source (llama.cpp, ik_llama.cpp, vLLM, SGLang, ExLlamaV3, KTransformers, MLC); RDNA4/ROCm docs; forum/issue numbers; KV formats for hybrid linear attention (2611.38968 to read in full); drafting with MoE; power/clocks; per-pack-size tolerance; one-sided vs random error; linear-attention chunk solve in bf16; prompt speed vs limit on consumer cards; why engines differ in speed on the same pack.
