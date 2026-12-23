# 17-18 December 2026: chaining, waves and token rows

## The 17 Dec round (G10; branch g10-stack, built on the release 2.10.1 plugins)

Outcome: Pinned waves, scalar base pointer, wave64: level

Served three boots a form, interleaved, on the default Flash-Next Coder config (MTP depth 1, int8 KV, two slots);
every one of the 15 boots gave the same text as the 2.10.1 `Q4G_HC=2` reference (8 of 8 requests). Control:
`Q4G_I8_UNI=1`, now the default, at 18.61 ms a step (18.57, 18.61, 18.61); UNI off was 18.66 (the first boot, 21.38,
was a warm-up outlier). Gaps under 0.1 ms are inside the boot-to-boot spread. Results are in `build/g10/run2/`
(`ref-r*-*.json`, `wavebench.txt`).

| Idea | Switch (env) | Result against UNI at 18.61 ms a step | Why dropped | Code |
|---|---|---|---|---|
| G10.unip, expert weight base pointer held in scalar registers (Radiance's `uniform()`) | `Q4G_I8_UNI=1 Q4G_I8_UNIP=1` | 18.56 ms (18.57, 18.56, 18.56), 0.3 % faster, inside the spread; VGPRs 1-2 lower, SGPRs about 2 higher, no spills | Too small to measure; stays off. Safe to turn on, but not a win to claim | `82866d8` |
| G10.waves10, gate_up int8 kernels pinned to 10 waves a SIMD | `Q4G_I8_UNI=1 Q4G_I8_WAVES=10` | 18.56 ms (18.56, 18.56, 18.49), level; the big form (162 to 144 VGPRs) spills 13 slots, small forms unchanged | No gain, and it spills on the big form | `82866d8` |
| G10.waves12, the same pinned to 12 waves | `Q4G_I8_UNI=1 Q4G_I8_WAVES=12` | 18.62 ms (18.62, 18.63, 18.57), level; big form 120 VGPRs with 57-61 spill slots | No gain, and heavy spills; 14 (96 VGPRs, 105-111 spills) was compiled but not served | `82866d8` |
| G10.w64, expert kernels built for wave64 (whole file, `-mwavefrontsize64 -DQ4G_W64_BENCH`) | bench only: `tests/moe_bench_w64.sh`, `tests/moe_bench_w64_ab.sh` | Kernel bench, 5 types by 5 shapes, 3 rounds: outputs byte-identical to wave32, geomean 0.9975 of wave32, single shapes 0.88-1.10; not served | Flat overall, mixed per shape, and it needs a wave64 build of the whole plugin: a per-function wave64 kernel fails because the always-inline helpers require wavefrontsize32 (`build/g10/run/w64-attempt.patch`) | `82866d8` |

## The 17-18 Dec attention, gap and chaining round (on the 2.10.1 plugins)

Outcome: One-row verify attention and chaining stock's q5_K/q6_K rows: no gain

Served on the default Flash-Next Coder config of the day (MTP depth 1, int8 KV, two slots, `Q4G_HC=2`), greedy, three
interleaved boots a form; text compared byte for byte on 10 requests (four short prompts twice, a long prompt twice)
and on 7 prompts of 744 to 3,351 tokens. Control: 18.77 ms a step at depth 1 (median of 3 boots), 133.1 tok/s total
with 2 requests. Scripts: `tools/archive/attn/`.

What the kernel trace measured (`rocprofv3 --kernel-trace`, depth 1, about 2 % tracing cost): 18.5 ms a step with
about 1.0 ms idle between kernels, of which about 790 µs is 3.5 µs gaps beside Radiance's own unchained q6_K and q5_K
dense rows and about 550 µs the hand-off between steps. Against the card's 640 GB/s, a step moves its bytes at about
46-49 % of peak (a floor of about 9.5-10.4 ms at 85-90 %); the logits head runs at about 77 %, the draft head at
about 95 % and the dense rows at 51-64 %.

| Idea | Switch (env) | Result | Why dropped | Code |
|---|---|---|---|---|
| Verify rows below the sparse-attention bound issued as one-row queries, so each row's sums depend only on its own position (meant to make depth 2 give depth 1's text) | `Q4G_ATTN_ROWS=1` | Depth 1: 18.79 ms a step, level; the 10 requests unchanged, but 3 of the 7 length prompts (744-1,799 tokens) changed. Depth 2 with it matched depth 1 on 5 of 10 and 1 of 7 | It does not make depth 2 match depth 1 (the text still differs below 1,024 tokens and past 2,051), and at depth 1 it changes short-context text | `patches/attn-rows-switch.patch` |
| Radiance's own q6_K and q5_K dense decode rows chained | `RADIANCE_DS41_CHAIN=1` (a Radiance switch) | Text identical (10 of 10, 7 of 7); 18.50 against 18.52 ms a step, 2 requests 132.0 against 133.3 tok/s (medians of 3 boots). The trace showed the gaps gone, but the chained calls ran 6-9 % slower | No gain | settings only; `tools/archive/attn/run6` |

## The 18 Dec round (row scaling and drafting; v0.1.1's build fd5831c)

Outcome: **Draft coupling kept** (sampled 91.6 to 97.3 tok/s). Row-per-wave rules, depth 2-3 and 16-row experts lost

Built on main `78696ef` with the 2.10.1 plugins; served on the default config of the day (MTP depth 1, two slots,
the i8m4 build), the card to itself. Control: 18.38 ms a step greedy at depth 1 (one boot), 23.96 ms at depth 2;
sampled requests (temperature 1.0, top_p 0.95, top_k 20, fixed seeds) 91.6 tok/s at one request and 123-127 tok/s
total at two, 66 % of drafts accepted. Kernel benches with `tests/gemv_so_bench.cpp`, which times a built plugin's
dense row (or Radiance's) without recompiling the kernels. Every same-bits form kept its checksums or text. Scripts:
`tools/archive/rows/`; results in `build/rows/run/` on the test host.

What the round measured: the dense decode rows are compute-bound per token row, not bound by memory. Each extra token
row adds about 12-16 µs on a 21 MB weight (the step from 2 to 3 rows about +25 %), because every weight value takes a
separate multiply and add per row (`-ffp-contract=off`, which keeps llama.cpp's rounding) and the compiler pairs none
of them (no `v_dual` or packed ops in the dense kernel). MTP depth 2 costs 5.1 ms a step more than depth 1: dense rows
+2.3 ms for the same bytes, the int8 expert rows +1.9 ms, the second draft +0.5 ms. Two requests at depth 2 make 6 token
rows, over the i8m4 build's int8 cap of 4, so the experts fall to the exact kernels (about 22 ms a step against 6.9 ms).

Kept: draft coupling (`draft-coupling: on`, `fd5831c`). The architecture plugin had refused Radiance's coupling over a
GGUF output layer; with `Q4G_DRAFT_RERANK=1` the head's reranked top 8 is what the coupled proposal reads. Sampled:
acceptance 66 % to 76-79 %, one request 91.6 to 97.3 tok/s, two 123-127 to 130-136 tok/s, the same time a step; greedy
text identical (10 of 10, 7 of 7).

| Idea | Switch (env) or setting | Result | Why dropped | Code |
|---|---|---|---|---|
| One weight row a wave at 3+ token rows | `Q4G_GV_RPW=1` | Kernel bench 3-35 % slower, same bits | Slower | `fd5831c` |
| Rows a wave chosen by token rows: 2 at 2 rows, 4 at 3+ | `Q4G_GV_RPW_M2=2`, `Q4G_GV_RPW_M3=4` | Kernel bench slower at 2 rows for every type but iq4_xs (+8 %); 4 a wave slower at 3-4 rows, about 5 % faster at 6; same bits | The built-in rule is best overall | `fd5831c` |
| The plugin serves the q5_K and q6_K dense decode rows (a copy of Radiance's, chained) | `Q4G_GV_K56=1` | Text identical (10 of 10, 7 of 7); 18.75 against 18.38 ms a step at depth 1, 24.45 against 23.96 at depth 2 (one boot each). Kernel bench, q6_K 10240x2560: 44.2 against Radiance's 42.9 µs at 1 row, 56.3 against 55.0 at 2 | Slower: the copy uses 80 VGPRs against 72, and chained calls run 6-9 % slower | `fd5831c` |
| Fused multiply-add in the dense rows (sizing only) | `-DQ4G_FMA` build (`tests/build_variants.sh fma`) | Kernel bench 1-5 % faster a call at 1-2 token rows, about 10 % at 3; about 0.3 ms a step | Changes the bits (out under the no-accuracy-loss rule), and small | `fd5831c` |
| MTP depth 2, sampled | `num-speculative-tokens: 2` | 87.0 tok/s at one request (52 % of drafts accepted), 92-94 total at two | Slower than depth 1, and the text differs from depth 1 | settings only |
| MTP depth 2 with draft coupling, adaptive depth, or coupling with block verify | `draft-coupling: on`, `draft-depth: adaptive`, `draft-verify: block` | 94-96.5 tok/s at one request (62-63 %), 94-99 total at two | Below coupled depth 1 (97.3 and 130-136) | settings only |
| MTP depth 3, adaptive depth | `num-speculative-tokens: 3`, `draft-depth: adaptive` | 97.6 tok/s at one request (59 %), 92-93 total at two | Level with coupled depth 1 at one request, far below at two | settings only |
| Int8 experts up to 16 token rows, for two requests at depth 2 | i8m16 build (`-DQ4G_I8_MAXM=16 -DQ4G_HC_MAXM=16`), `Q4G_I8_ROWS=16` | Two requests at depth 2: 44 to 33.9 ms a step; coupled, 124-128 tok/s sampled and 133-136 greedy, against coupled depth 1's 130-136 and 134-137 | Only ties depth 1 greedy and loses sampled; depth 2 changes the text | settings and build only |
