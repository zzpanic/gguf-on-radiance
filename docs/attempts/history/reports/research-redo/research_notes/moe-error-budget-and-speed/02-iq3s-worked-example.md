# Worked example the maintainer asked for (24 Dec, 03:04 UTC)

The maintainer's words: "Like with this specific flash next model, I would like to run iq3-s, but may need to drop to iq3-xxs to fit context, or lower for acceptable speed. That is the user's choice after our kernel work. Maybe we can prevent them having to drop for speed reasons."

So the pack choice should be the user's, made for context; kernel work should aim to stop anyone dropping a pack for speed. The report's worked example and shortcut ranking must answer: what closes the speed gap between IQ3_S and the lower packs; where IQ3_S's extra time goes (expert bytes vs VRAM, dequant cost of iq3_s, experts spilling off the card); and how much calculation error the shortcuts may spend, against the difference in weight error between IQ3_S and the packs below it.

## Measured (repo, v0.1.5, commit f92870f, one R9700, PCIe 3.0 x16, 4-vCPU VM on an i5-7600, DDR4-2400 dual channel, no resizable BAR, 300 W cap)

| pack | VRAM for all weights GiB | decode tok/s (1 req, weighted, MTP depth 1) | conc 1 / 2 total | prefill 32K tok/s | 217K-token needle prompt | KL vs llama.cpp same GGUF |
|---|---|---|---|---|---|---|
| Coder IQ1_M (256 experts) | 27.2 | 118.4 | 114.0 / 156.2 | 3,262 | 131 s | 0.0110 |
| Q2_0 | 34.8 | 120.0 | 102.0 / 145.4 | 2,293 | 160 s | 0.0066 |
| IQ2_XS | 36.2 | 127.3 | 102.6 / 139.6 | 2,068 | 173 s | 0.0109 |
| IQ3_XXS | 43.5 | 98.9 | 72.5 / 89.0 | 1,129 | 251 s | 0.0107 |
| IQ3_S | 50.7 | 76.6 | 52.8 / 60.8 | 798 | 330 s | 0.0128 |

- The card has 31.86 GiB VRAM. Every base Flash-Next pack (512 experts) is larger than the card; the rest of the experts live in a pinned host pool read over PCIe 3.0 (~11.9 GB/s measured). The KV cache (3.91 GiB at i8 for 262K tokens) lends unused blocks (up to ~3.2-3.5 GiB) to experts and takes them back as context grows. Token embedding and vision tower are placed in host RAM.
- MiB read a step, one token row of experts (docs/OPTIMISING.md table): experts Coder 979, IQ3_S 979 (512 experts, same types layer for layer as the Coder), IQ3_XXS 846, IQ2_XS 725, Q2_0 657. Byte floors at 639 GB/s: IQ3_S 8.3-9.9 ms, IQ3_XXS 7.5-8.9, IQ2_XS 6.7-7.9, Q2_0 6.6-7.6, Coder 8.2-9.8. IQ3_S's floor is the same as the Coder's, yet it runs at 76.6 against 118.4: the gap is not kernel bytes or dequant, it is the experts that don't fit (inference from these figures; host reads are not counted by Radiance — `radiance_fleet_host_read_bytes` reads 0).
- iq3_s kernels: int8 expert gate/up form 36.8 us vs iq3_xxs 34.6 us at 1280x2560, 2 rows, 10 experts (moe_bench) — ~6 % dequant cost difference per expert call. Dense iq3_s has no pair form (decode rows 52-67 us at 10240x2560). The iq3_s prompt (WMMA) kernel spills 1-3 registers.
- Back-of-envelope (inference, to be labelled so): IQ3_S experts in total ≈ 979 MiB x 512/10 ≈ 47 GiB; with ~22-24 GiB of experts on the card about half are resident. Routing concentration (SGLang Paged Experts: Qwen3-Next with 99 of 512 resident misses 12.4 %; llama.cpp PR #27861 simulated curves) suggests maybe 90-97 % hits at half residency, i.e. 30-100 MiB a step over the link = 2.5-8 ms a step — about the size of the IQ3_S vs Q2_0 gap. Must be measured.
- Weight error: no KL vs BF16 exists for these GSQ-RCO packs (no public BF16 Flash-Next recording). Unsloth's analogous Flash-Next UD packs: IQ1_M 0.315, Q2_K_XL 0.225, IQ3_XXS 0.165, Q3_K_XL 0.107 — so between ~3-bit packs the weight-error difference is ~0.05-0.06 KL and between 3-bit and 2-bit ~0.06-0.1 (other packs, other engine; analogous only).
