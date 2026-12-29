# Research topics to redo in depth (from the opencode session, 24 Dec 2026)

Quoted from the session's own list. Its earlier research used a cheap model, few searches, and mostly read papers as search summaries.

Frame (the maintainer's words): the packs are already compressed to fit, so a further minor loss should only slightly change the output. Speed is the problem, because of the experts needed on the card. These models are usually MoE.

Session's priority if only three: 1, 8, 3.

## A. Accuracy
1. How much KL can a model lose before quality drops? Read before: Displacement Is Not Direction (arXiv 2606.19558), Price of Precision (2610.15629), Unsloth's Flash-Next guide; Fireworks and Accuracy Is Not All You Need (2407.09141) as summaries only. Found: no universal limit; on 28 quants of a 35B MoE, scores had no relation to KL below 0.064; Unsloth low-bit Flash-Next packs sit at 0.165-0.225. Warning: a small one-sided error (Strata) passed single tasks but did worse on agent tasks. Open: is extra loss on an already compressed pack really minor? (main assumption, no direct test found).
2. Error budget for a whole model. Read: GUM, INT v.s. FP (2510.25602), LAMP (2601.21623), HAWQ-V3 partly. Open: no paper combining engine, weights, KV and kernels; Izycheva, Darulova and Seidl (ATVA 2019) couldn't be opened.
3. How errors spread through MoE. Read: expert part of 2611.12634; Beyond Routing Flips (2612.02954), HDA-MoE (2609.08682) as summaries. Found: tiny errors can swap experts. Open: how often; any formula for error through gating.
4. Error injection. ReaLM (2503.24053) summary only; own tests: experts tolerate most, dense about half, output layer almost none. Open: does noise stand in for real rounding; transfer to other models.
5. KL and divergence tests. Open: sample sizes; which score predicts long agent work.
6. KV formats. Summaries only: KVarN, KVTuner, SQuat, MixKVQ, AnTKV, NVIDIA NVFP4 cache. Open: hybrid attention + linear attention models (read 2611.38968 in full); long replies beyond 28K.
## B. Speed
7. Rounding and bit tricks in kernels (llama.cpp CPU kernels, T-MAC, NVFP4 training paper, Quake). Open: cheap compute then redo doubtful results (LAMP simulates; no GPU version found).
8. Expert placement and on-card speed (Strata, RDNA boosts, KTQ, TP4-Lab, RadianceMemory, RadianceDARTree; no papers in full). Found: pinning hottest experts was slower; Strata gained running missing experts on CPU. Open: predicting next experts, cache policy, CPU experts on four cores. Thinnest and most important area.
9. Speed vs hardware limit (2605.30571 partly): L4 ~81% of memory limit, H100 ~27%, we're ~63%. Open: MoE and this AMD generation (RDNA4 R9700).
10. Drafting ahead (2601.11580 partly, Strata, RadianceDARTree). Open: drafting with MoE where each extra token needs more experts.
11. Power (2605.11999, 2501.08219 summaries): does less arithmetic buy clock speed on a card at its power limit?
## C. Never researched
- Tolerance of small extra losses by pack size, 1-bit to 8-bit.
- Error in Radiance's linear-attention prompt shortcut (64-token chunk solve, inverse stored in bf16).
- Whether a small one-sided error harms more than a larger random one.
- Measured prompt speed against limit on consumer cards.
- Why the same pack size runs at different speeds on different engines.

## Context numbers
Coder (qwen3.8 Flash-Next, IQ1_M pack) on one R9700: 118.4 tok/s, 156.2 at two requests; step ~15.5 ms vs ~9.7 ms byte floor. Budget ledger (movement vs a harmless change = 1.0): 8-bit KV 3.8, int8 experts 1.2, paired dense 1.07, all served 3.9. 27B IQ4R pack 0.0044 KL from original; 8-bit KV added nothing measurable there.

## D. Added by the maintainer (24 Dec, 12:33)
"I also researched science error and some statistics and hence what an individual kernel contributes to overall error."
- Measurement science (metrology, GUM uncertainty budgets, propagation of error, sensitivity coefficients) and statistics applied to: what one kernel's rounding contributes to the whole model's output error (KL / divergence), how contributions combine (root-sum-square vs linear, correlated vs independent, biased vs random), and how to attribute total error back to each kernel. Ties topics 2, 3, 4 and C (one-sided vs random error).
