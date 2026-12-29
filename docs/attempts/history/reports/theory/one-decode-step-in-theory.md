# Flash-Next Coder: one decode step, in theory

26 December 2026, the maintainer

## Summary

One decode step (two token rows: the committed token and one draft, plus the draft head’s own pass) has a byte floor of **about 9.8 ms with set A and 8.6 ms with set B** at 639 GB/s. At 1.81 tokens a step that is **5.4 and 4.8 ms a token**, a ceiling of about 185 and 210 tok/s. About 1,000 dependent kernels a step add a fixed 0.7-0.9 ms that no byte count shows, so a realistic floor is about 10.6 ms (A) and 9.4 ms (B), against the PC’s measured 13.74 ms for B.

Where this theory and the PC’s floors part:

- **Hyper-connections:** 1.0 ms holds only if the mixing matrices are read at 8 bits (6.4 MB a connection). Read as published in bf16 they are 1.27 GB a step, a floor of 1.99 ms, and the measured 1.07 ms would be below it. So set B appears to read weights converted to 8 bits, yet `rewrites.toml` names no such entry.
- **Linear attention:** with a 16-bit state the floor is 0.18 ms, not 0.35. The 0.35 is the f32 state’s floor, so B’s gap there is 0.34 ms, not 0.17.
- **Experts:** 2.5 ms needs about 4 of each layer’s 10 experts shared by the two rows. With routing as independent as chance, the floor is 3.0 ms. Other MoE models share 35-43 % between neighbouring tokens, which gives 2.5-2.6.
- **Router and glue:** the byte floor is 0.10 ms, but the launch cost alone is 0.7-0.9 ms, so most of the 1.18 ms gap is not there to take.
- **Left out of the PC’s list:** small bf16 tensors (the linear attention’s alpha and beta, the sparse-attention index, the n-gram layer’s projections), about 0.19 ms.

## Model facts used

“Read” means taken from a file or config as written; “derived” means worked out here from read facts.

| Fact | Value | Source |
| --- | --- | --- |
| Width, layers | 2,560 wide, 48 layers: 36 linear-attention (gated delta rule), 12 full attention, every fourth | read: NeMo Automodel config, quoted in the 12 Dec task notes |
| Residual stream | 4 streams of 2,560 (10,240 wide), mixing rank 320; 97 trunk connections a step (two a layer and the final mixer), 3 more in the draft head | read: hc plan, `rad_block_mtp_hc.h` |
| Mixing weights | bf16, two 10,240 x 320 matrices a connection, 13.1 MB | read: hc plan (12 Dec) |
| Attention | 24 query heads x 256, 2 KV heads x 256, query and gate in one 12,288-row matrix | read: config; derived: the 12,288 shape matches the padding switch’s list |
| Sparse index | 4 heads x 128 plus one key head (640 x 2,560 bf16), top 512 blocks past 2,051 tokens | read: `rad_qsa.h`, injection design |
| Linear attention | 16 key heads x 128, 48 value heads x 128: qkv 10,240 rows, gate 6,144, out K 6,144; state 48 x 128 x 128 a layer | read: config; derived: state size |
| Experts | 256 (pruned from 512), top 10, width 640: gate and up 1,280 x 2,560, down 2,560 x 640 | read: moe\_bench shapes, OPTIMISING |
| Expert types by layer | gate and up: iq2\_s 20, iq3\_xxs 17, iq3\_s 10, iq4\_xs 1; down: iq4\_nl 39, q2\_0 9 | read: OPTIMISING table |
| Shared expert | 640 wide, gate and up iq4\_xs, down iq4\_nl | read: shapes; types derived from the `IQ4DOT` group |
| Dense types | q4\_K, q5\_K, q6\_K, 1,814 MiB; iq4\_xs and iq4\_nl 203 MiB; 2 MiB other | read: OPTIMISING; derived: 5.76 bits a weight on average for the large matrices |
| n-gram layer | one layer, 320 million rows of 160, 16 rows a token by a hash of 3 tokens, projections 2,560 to 10,240 and 2,560 to 2,560 | read: `rad_block_ple.h` |
| Output layer | q6\_K, 248,320 x 2,560, 521 MB | read: speedup plan |
| Draft head | one MTP layer in the wide stream (attention, MoE, two connections, its own mixer), two 2,560 x 2,560 entry matrices, a 2-bit vocabulary head | read: `rad_block_mtp_hc.h`, speedup plan |
| Card | 639 GB/s measured, 128 SIMDs at about 3.2 GHz while decoding | read: OPTIMISING, shortcuts inventory |

## One trunk step, in running order

The trunk runs both token rows together: every weight except the experts is read once a step, and each row reads its own ten experts a layer. Floors are bytes at 639 GB/s. GFLOP are for one token row (two per weight used). The KV cache is int8 with one f16 scale a 256 in both sets, and set A’s int8 inputs are in both sets too.

| # | Operation | Runs a step | Shape (rows x K), type | MB a step | GFLOP a token | Floor, ms | Set A rounds | Set B also |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Token embedding | 1 row a token | 2,560 | under 0.1 | 0 | 0 | row to bf16, 0.17 % |  |
| 2 | n-gram rows gathered | layer 0, 16 rows a token | 16 x 160, from host RAM or the drive | under 0.1 on the card | 0 | 0 on the card |  |  |
| 3 | n-gram projections, gate, conv, add | layer 0 | 10,240 x 2,560 and 2,560 x 2,560, bf16 | 65.5 | 0.07 | 0.10 | bf16 after each part, about 0.2 % |  |
| 4 | Hyper-connection reads and writes | 97 connections | two 10,240 x 320 bf16 a connection | 1,271 | 1.27 | 1.99 | residual to bf16 at each of 96 writes, 1.2 % in all; five values to bf16 at a read | 8-bit mixing: 636 MB, floor 1.00 |
| 5 | Linear attention: qkv | 36 | 10,240 x 2,560, q4\_K-q6\_K | 679 | 1.89 | 1.06 | f32 sums, bf16 out; int8 inputs, 0.5-0.8 % |  |
| 6 | Linear attention: output gate | 36 | 6,144 x 2,560, q4\_K-q6\_K | 408 | 1.13 | 0.64 | as 5 |  |
| 7 | Linear attention: alpha, beta | 36 | 96 x 2,560, bf16 | 17.7 | 0.02 | 0.03 | bf16 |  |
| 8 | Convolution (width 4), silu | 36 | 10,240 channels, f32 weights | 5.9 | under 0.01 | 0.01 | bf16 |  |
| 9 | Delta-rule state update | 36 | state 48 x 128 x 128, read and written | 226 | 0.20 | 0.35 | state f32, output bf16; the state is kept for later tokens | state in f16: 113 MB, floor 0.18; 2^-11 a store, kept |
| 10 | Gated norm, head regroup | 36 | 6,144 | 0 | under 0.01 | 0 | bf16 |  |
| 11 | Linear attention: out | 36 | 2,560 x 6,144, q4\_K-q6\_K | 408 | 1.13 | 0.64 | as 5 |  |
| 12 | Attention: query and gate | 12 | 12,288 x 2,560, q4\_K-q6\_K | 272 | 0.75 | 0.43 | as 5 |  |
| 13 | Attention: k, v | 12 | 2 x 512 x 2,560, iq4 | 16.7 | 0.06 | 0.03 | f32 sums, bf16 out |  |
| 14 | Norms, rotation, KV store | 12 | 1,024 bytes a token a layer | 0 | 0 | 0 | KV int8, 0.7 %, kept |  |
| 15 | Sparse index | 12 | 640 x 2,560, bf16; picks 512 blocks past 2,051 tokens | 39.3 | 0.04 | 0.06 | bf16 scores; ties go to the older block |  |
| 16 | Attention over the cache | 12 | 24 heads x 256 over the context | 13.7 at 1K | 0.30 at 1K | 0.02 at 1K, 0.04 at the index’s cap | three cuts to f16 toward zero, -0.04 % |  |
| 17 | Attention: out | 12 | 2,560 x 6,144, q4\_K-q6\_K | 136 | 0.38 | 0.21 | as 5 |  |
| 18 | Router, top 10 | 48 | 256 x 2,560, bf16 | 62.9 | 0.06 | 0.10 | scores to bf16 before the choice; the 10th and 11th tie at 8-14 % of steps (calculated) |  |
| 19 | Shared expert: gate and up | 48 | 2 x 640 x 2,560, iq4\_xs | 83.6 | 0.31 | 0.13 | f32 sums, bf16 out |  |
| 20 | Shared expert: down | 48 | 2,560 x 640, iq4\_nl | 44.2 | 0.16 | 0.07 | as 19 |  |
| 21 | Experts: gate and up | 480 a row | 1,280 x 2,560; iq2\_s, iq3\_xxs, iq3\_s, iq4\_xs | 581 a row | 3.15 | 0.91 a row | int8 inputs, one scale a 32, 0.5-0.9 % |  |
| 22 | silu times up | 528 a row | 640 | 0 | under 0.01 | 0 | bf16 |  |
| 23 | Experts: down | 480 a row | 2,560 x 640; iq4\_nl, q2\_0 | 406 a row | 1.57 | 0.63 a row | as 21 |  |
| 24 | Weighted sum of ten, shared added | 48 | 2,560 | 0 | under 0.01 | 0 | bf16 |  |
| 25 | Experts for both rows |  | the two rows’ union | 1,580-1,940 |  | 2.47-3.03 |  |  |
| 26 | Other dense, place not found |  | iq4 and 2 MiB of other types | 70 | about 0.06 | 0.11 |  |  |
| 27 | Output norm and output layer | 1 | 248,320 x 2,560, q6\_K | 522 | 1.27 | 0.82 | f32 scores, no shortcut |  |
| 28 | Sampling and the accept check | 1 | 248,320 scores a row | 2 | 0 | 0 |  |  |

Per token the trunk does about 13.8 GFLOP, 27.5 a step. At the card’s int8 dot rate (about 100 TOPS, derived: 128 SIMDs x 32 lanes x 8 operations x 3.2 GHz) that is about 0.3 ms, so no step is bound by arithmetic as such. What does cost is decoding the codebook types: 2.2-4.3 clocks of issue for 32 expert weights against 4.5-11.5 clocks of memory time (the shortcuts inventory), hidden only while enough waves fit.

## The draft head (one row, after the trunk)

The head’s layer comes from the donor model, not the Coder’s GGUF, and its weight types are not in any file I could read. The rows below assume 8-bit dense matrices and 4-bit experts; that is the main reason this part is a range. Its rounding never reaches the text: a draft only changes how often a step is accepted.

| # | Operation | Shape, type | MB | Floor, ms |
| --- | --- | --- | --- | --- |
| D1 | Entry: hidden and embedding matrices, broadcast into the wide stream | two 2,560 x 2,560 | 13 (8-bit) | 0.02 |
| D2 | Two connections and the head’s own mixer | as the trunk’s | 39 bf16, 19 at 8 bits | 0.06 (B 0.03) |
| D3 | Attention layer (query and gate, k, v, out, its 13th KV layer) | as a trunk layer | about 50 (8-bit) | 0.08 |
| D4 | MoE: router, ten experts, shared expert | as a trunk layer | 25-40 | 0.04-0.06 |
| D5 | 2-bit vocabulary head | 248,320 x 2,560 | 164 | 0.26 |
| D6 | Rescoring the head’s best candidates (`G4R_DRAFT_RERANK`) | a few q6\_K output rows | under 1 | 0 |
|  | **Draft head** |  | **290-320** | **0.45 (0.40-0.50)** |

## Totals beside the PC’s figures

Set B’s theoretical step is 8.6 ms of bytes and about 9.4 ms with the launches, so 4.3 ms of the measured 13.74 is there to win; most of it is in the experts and the dense rows. Theory parts are grouped as the PC groups them; the PC’s columns are its own figures for B fastest.

| Part | Rows above | Theory A, ms | Theory B, ms | PC floor, ms | PC measured, ms | Gap to theory B, ms |
| --- | --- | --- | --- | --- | --- | --- |
| Experts, both rows | 21-25 | 2.55 (2.47-3.03) | 2.55 (2.47-3.03) | 2.5 | 3.99 | 1.0-1.5 |
| Dense | 5, 6, 11-13, 17, 19, 20, 26 | 3.31 | 3.31 | 3.32 | 4.47 | 1.16 |
| Hyper-connections | 4 | 1.99 | 1.00 | 1.0 | 1.07 | 0.07 |
| Linear attention | 8-10 | 0.36 | 0.19 | 0.35 | 0.52 | 0.33 |
| Output layer | 27 | 0.82 | 0.82 | 0.82 | 0.84 | 0.02 |
| Draft head | D1-D6 | 0.45 (0.40-0.50) | 0.42 (0.37-0.47) | 0.40 | 0.43 | about 0 |
| Router and glue: bytes | 18 | 0.10 | 0.10 | 0.10 | 1.28 | 0.4 after launches |
| Router and glue: about 1,000 launches | all | 0.7-0.9 | 0.7-0.9 | not counted | in the 1.28 |  |
| Small bf16 tensors | 3, 7, 15 | 0.19 | 0.19 | not listed | not listed |  |
| Attention over the cache, at 1K | 16 | 0.02 | 0.02 | not listed | not listed |  |
| **Step, bytes only** |  | **9.8 (9.7-10.4)** | **8.6 (8.5-9.2)** | **about 8.7** | **13.74** |  |
| **Step, with launches** |  | **10.6** | **9.4** |  |  | **4.3** |
| **A token, at 1.81 a step (bytes only)** |  | **5.4 ms, 185 tok/s** | **4.8 ms, 210 tok/s** |  | **7.6 ms, 132 tok/s** |  |

- **The hyper-connection floor depends on what “8-bit” means.** Measured 1.07 ms is below the 1.99 ms it takes to read the mixing matrices in bf16, so set B must read about half the bytes: weights converted to 8 bits. The weights rule allows that only with an entry in `rewrites.toml`, which is empty in both repositories. If B’s 8 bits are only the inputs, the 1.07 needs another explanation.
- **Linear attention in B:** the 16-bit state halves its bytes, so the floor falls to 0.18 ms. The PC’s 0.35 is set A’s floor. If Radiance keeps a second state for the draft row, so that a rejected draft can be undone, the floor is 1.5 times this.
- **Experts:** the PC’s 2.5 ms is the low end of the range and assumes about 40 % of experts shared between the two rows. The Coder’s own sharing has never been measured; `G4R_ROUTE_LOG` would settle it. With no sharing the floor is 3.0 ms and the gap only 1.0.
- **Router and glue:** the PC counts 1.18 ms to give back; the launches alone take 0.7-0.9 ms (measured 0.7-0.9 us a chained launch), so about 0.4 ms is left there.
- **Expert bytes:** the per-type sum is 987 MB a row, 4 % below the 979 MiB (1,027 MB) in OPTIMISING. The difference is 0.06 ms a row; I couldn’t find what the table counts beyond the experts.
- **Context:** these floors are at 1K. Attention’s reads grow with the context until the sparse index caps them near 2K tokens, and the index’s own scan grows with it. At 128K about 5 % of experts are read from system RAM at 0.18 ms each (PC’s figure), which no card floor shows.

## Each step’s share of an error budget of 0.05

With the same small error put into each step alone, **the router, the output layer and the residual stream’s writes take about three quarters of the budget; the 300 trunk dense matrices together take under 5 %, and the experts about 3 %.** So the steps that tolerate error are the matrices, and the ones that don’t are the choices, the last layer and what is kept or chained.

How it was worked, from theory and existing measurements only:

- **Error size:** 0.001, 0.002 and 0.004 read as a relative rms error of 0.1, 0.2 and 0.4 % in each step’s output (sigma in the injection design’s units).
- **Effect:** each place’s law r = A x sigma^beta from `injection/design.md`, with the PC’s calibrated figures where it has them (dense outputs A 0.34, beta 1.6; expert outputs 0.16, 1.6; expert inputs 0.06, 1.8; dense inputs 0.42, 1.6; the router three times its first guess, A 1.5, beta 1.0; the stream at its guess, 1.0, 1.8). Mean KL = 0.0007 x r (`model.toml`’s best conversion).
- **A place’s law is split among its steps** by how many launches each step has (the 300 trunk dense launches share the dense law; gate-and-up and down share the experts’ law half each). That split is an assumption; the PC can test it, since `G4R_INJ` takes a type and a shape.
- **Scaling:** each step’s predicted KL divided by the sum over all steps, times 0.05. The KV cache is left out, as the project’s rule keeps data apart from the calculation; its line is under the table.

| Step | Kernel | A, beta | Basis | KL at 0.1 / 0.2 / 0.4 %, millionths | Share of 0.05 at 0.1 / 0.2 / 0.4 % | Alone, error for KL 0.001 |
| --- | --- | --- | --- | --- | --- | --- |
| Router: scores and top 10 | stock | 1.5, 1.0 | calibrated (PC) | 105 / 210 / 420 | 0.033 / 0.026 / 0.018 | 0.95 % |
| Output layer | ours, float form | 3.7, 2.43 | measured 24 Dec, two doses | 10 / 52 / 279 | 0.003 / 0.006 / 0.012 | 0.68 % |
| Stream writes (96) | stock hc | 1.0, 1.8 | calibrated: near its guess | 11 / 39 / 135 | 0.004 / 0.005 / 0.006 | 1.2 % |
| Linear-attention state | stock | 0.8, 1.8 | guessed | 9 / 31 / 108 | 0.003 / 0.004 / 0.005 | 1.4 % |
| Hyper-connection reads (97) | stock hc | 0.47, 1.66 | guessed (run plan) | 7 / 23 / 72 | 0.002 / 0.003 / 0.003 | 2.0 % |
| Weighted sum of ten | stock | 0.25, 1.63 | guessed (run plan) | 4 / 13 / 39 | 0.001 / 0.002 / 0.002 | 2.9 % |
| Shared expert: gate, up | ours, dense rows | 0.34, 1.6 x 96/300 | calibrated place, split | 1.9 / 5.8 / 18 | under 0.001 | 5.0 % |
| Experts: gate, up | ours, int8 | 0.16, 1.6 x 1/2 | calibrated place, split | 1.4 / 4.3 / 13 | under 0.001 | 6.1 % |
| Experts: down | ours, int8 | 0.16, 1.6 x 1/2 | calibrated place, split | 1.4 / 4.3 / 13 | under 0.001 | 6.1 % |
| Shared expert: down | ours, dense rows | 0.34, 1.6 x 48/300 | calibrated place, split | 1.0 / 2.9 / 8.8 | under 0.001 | 7.7 % |
| Linear attention: qkv, gate, out, each | ours, dense rows | 0.34, 1.6 x 36/300 | calibrated place, split | 0.7 / 2.2 / 6.6 | under 0.001 | 9.2 % |
| Linear attention: alpha and beta, conv, gated norm, each | stock | as the dense rows | borrowed | 0.7 / 2.2 / 6.6 | under 0.001 | 9.2 % |
| silu x up (the down’s input) | stock | 0.06, 1.8 x 1/2 | calibrated place, split | 0.3 / 1.2 / 4.0 | under 0.001 | 8.6 % |
| Attention over the cache | stock | 0.42, 1.6 x 12/300 | borrowed (dense inputs) | 0.3 / 0.9 / 2.7 | under 0.001 | 16 % |
| Attention: query and gate, k, v, out, each | ours, dense rows | 0.34, 1.6 x 12/300 | calibrated place, split | 0.2 / 0.7 / 2.2 | under 0.001 | 18 % |
| Token embedding, n-gram layer, each | ours, stock | as one stream write | borrowed | 0.1 / 0.4 / 1.4 | under 0.001 | 15 % |
| **All steps** |  |  |  | **158 / 403 / 1,163** | **0.05** |  |

The KV cache, if it were counted: 33 / 116 / 404 millionths (A 3.0, beta 1.8, back-calculated from the int8 cache’s measured cost), which would make it second after the router. Errors above about 5 % in the last column are beyond any dose measured so far, so read them as “large”, not as figures.

### What the ranking says

- **The ranking moves with the error’s size.** The router’s cost grows in proportion to the error (beta 1) while the output layer’s grows faster than its square (2.43), so the router holds 66 % of the budget at 0.1 % and 36 % at 0.4 %, and the output layer goes from 6 % to 24 %. A shortcut’s place in the ranking has to be read at its own size.
- **Most tolerant:** every matrix of the trunk, ours or stock’s, the experts most of all (the expert inputs’ A is 0.06). These are where a speed form should spend accuracy.
- **Least tolerant:** the router’s choice, the output layer, and what is chained or kept: the stream writes, the linear-attention state, the KV cache. These want exact forms, or more precision than now.
- **Too small to see one at a time.** All steps together at 0.1-0.4 % come to 0.0002-0.0012 of KL, below what a run of the 132 standard texts can tell (about 0.002). The PC will need the design’s amplification: inject at about 4 times the size and scale back by the place’s beta, which is only as good as that beta.

### Kernels used at several steps

| Kernel | Where it runs | What theory says | Two variants pay? |
| --- | --- | --- | --- |
| Our dense rows (`gg_gemv`, exact form) | linear-attention qkv, gate, out; attention query and gate, k, v, out; shared expert gate, up, down: 300 launches a step | together 18 millionths at 0.2 %, against the output layer’s 52 alone; int8 inputs on all 300 cost about 0.00015 | **Yes:** the speed form (int8 inputs) on the 300 trunk launches, and the exact form (`G4R_CR`) on the output layer, which already has its own float form |
| The same dense rows, in-projections against out-projections | in: qkv, gate, query, k, v, shared gate and up; out: linear-attention out, attention out, shared down | no measured difference; out-projections add straight into the stream, in-projections feed gates and norms | Maybe: measure in and out apart before splitting the kernel |
| Our int8 expert kernels (`gg_i8`), one per type | gate and up, and down, in all 48 layers | the most tolerant place in the model | No accuracy variant needed; the room is for faster forms |
| Stock hyper-connection kernels | the read before attention and before the MoE, the 96 writes, the final mixer | writes are chained (A 1.0), reads less so (0.47, a guess) | **Yes, if the PC confirms reads are cheaper:** 8-bit reads with exact writes |
| Stock bf16 GEMM | linear-attention alpha and beta, the sparse index, the router, the n-gram projections | the router sits before a choice and is the costliest step; the others are small matrices | **Yes:** keep the router’s scores in f32 (an accuracy form), leave the rest |

### A check against the PC’s own figures

The PC measured 0.0039 KL against the original with 8-bit hyper-connections and 0.0014 without, so they add about 0.0025. Rounding a weight to E4M3 (three mantissa bits) gives about 2.7 % rms error in a mixing output, and the reads’ guessed law gives +0.0017 there. That is within a factor of 1.5, so the reads’ guess is about right or a little low (A nearer 0.7). The 16-bit linear-attention state (0.0014 against 0.0012) adds +0.0002, against a predicted +0.00001: that difference is below what such a run can tell, so it neither confirms nor refutes the state’s law.

### What the PC’s runs would change most

1. **The router’s beta** (0.6-1.8 in `model.toml`): it alone decides whether the router takes half the budget or a fifth.
2. **The linear-attention state and the stream:** kept and chained places with guessed laws, in the top four.
3. **The output layer’s beta:** measured at two doses only, and its share quadruples between 0.1 and 0.4 %.
4. **The split of the dense law among its steps:** a run per type and shape shows whether in-projections and out-projections, or the shared expert, differ.
5. **The weighted sum and the hyper-connection reads:** guessed from the run plan’s expected values.

## Open facts and where I looked

Seven facts would tighten the ranges above; none of them needs the card to find except the expert sharing.

- [ ] The pack’s tensor list with each tensor’s type. Without it, the large dense matrices use the 5.76-bit average of the q4\_K-q6\_K group, so their per-row split is derived while their 3.31 ms total is read.
- [ ] What set B’s “8-bit hyper-connections” switch reads: converted weights or 8-bit inputs.
- [ ] Whether the linear attention keeps a second state for the draft row.
- [ ] How many experts the two rows share, per layer (`G4R_ROUTE_LOG`).
- [ ] The draft head’s weight types and the 2-bit head’s exact bits a weight (assumed 2.06).
- [ ] Where the other 70 MB of iq4 dense weights sit, and what OPTIMISING’s 1,027 MB of experts counts beyond the per-type sum.
- [ ] The router’s stored type (assumed bf16, since no Flash-Next GGUF has f32 router weights by NEW-KERNELS).

Read for this: the project files `injection/design.md`, `kernel-push/` (inventory, allocations), `research-redo/reports/`, `coder-speedup-plan/plan.md`, `coder-hc-plan/hc-plan.md`, `coder-builds/g7-drafter/`, `final-config/` (no set definitions there) and the 12 Dec task notes; the private repository’s OPTIMISING, NEW-KERNELS, STATUS and `rewrites.toml`, and the card branch’s `rad_block_ple.h`, `rad_block_mtp_hc.h`, `rad_qsa.h` and `g4r_float_types.h`. I did not open the published model config myself: its values come from the 12 Dec notes that quote it. The PC’s figures for sets A and B, and their KL, are its own.
