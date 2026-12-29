# State of the maintainer's own measurements (relayed 24 Dec 2026, 02:50 UTC, from his PC session via the coordinator)

These are his measurements, not literature. Treat as his figures.

- Movement against a harmless change (= 1.0): 8-bit KV 3.8; int8 expert inputs 1.2; paired dense forms 1.07; everything served 3.9; int8 dense rows (switched off) 1.16.
- Reference check against Radiance's op oracle: the worst per-step difference is the linear-attention prompt solve (the 64-token chunk solve, inverse in bf16), about 0.6 %.
- Qwen3.8-27B: 8-bit KV added nothing measurable; 6-bit KV 0.0001 KL; 4-bit KV about 0.002 KL; the pack itself is 0.0044 KL from its original.
- Next on the PC: WikiText perplexity on the real kernels.
- A private repo with the 2.13.0 branch and raw notes exists but is not readable from this session.
- The PC session does no literature research now; this research is the literature side.
