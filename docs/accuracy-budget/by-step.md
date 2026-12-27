# Where Flash-Next Coder's accuracy budget is spent, step by step

> **Theory, unchecked.** Worked out with no card (27 Dec). The accuracy track's injections ([OPTIMISING.md](../OPTIMISING.md#two-tracks-accuracy-first-then-speed)) are to check it; until then its ranking and
> sizes are predictions, not results. What is already known against it, from the runs of 26 and 27 Dec: the router costs more than the stream at the same error (mean KL above the floor 0.0028 at 0.3 %, against 0.0017 for the
> stream at 0.33 %), where the table puts it at a fifth; measured over predicted is 0.11 to 0.19 for the dense layers, 0.3 to 0.5 for the experts, 1.8 to 2.0 for the router and 0.03 for the output layer
> (`tools/tolerance.py chart` corrects each group by it); and the pack's token embedding is `iq4_xs`, not `iq4_nl`.

A theoretical accuracy budget for the Coder, with speed left out. Written 27 December 2026 (Brisbane), from the model's published
architecture, the project's records and a model of how an error travels to the output. Nothing here was run on the card or sent to the PC.

**The answer in short.** Three things decide where accuracy matters, in this order:

1. **Anything that feeds the experts' choice.** Each of the 48 layers picks 10 of 256 experts, and the 10th and 11th are often nearly tied.
   A small error anywhere upstream swaps one of them now and then, and the cost of that grows with the error's size, not its square. So below
   about 1 % error, almost every step's cost is set by how many routers lie downstream of it, which makes **early layers cost far more than
   late ones**: about 78 % of each kind of step's share is in layers 0 to 15, 18 % in 16 to 31 and 4 % in 32 to 47.
2. **Errors that are kept and pile up:** the residual stream (rounded 96 times and read by everything after) and the linear-attention state
   (an error put in at every token builds up over its memory span). Per place these are 9 and 20 times as costly as the same error at the
   output layer's input, and together they are 41 % of the budget.
3. **The logits themselves:** a relative error there scales with the logits' size, offset included, so it costs 31 times as much as the same
   error just before the output layer. Nothing follows them, so no expert swap softens or adds to it.

**Where accuracy matters least:** the experts' interiors in the middle and late layers, the gates (decay, write strength, output gates,
the shared expert's gate), the attention layers past the first few, the final read, and the drafter (none at all).

**The weights against our calculation.** The pack's weights are predicted to cost about 0.084 in KL against full precision: 63 % of it in the routed
experts, nearly half in their gate and up rows alone. The engine's and our kernels' calculation, put on top of those weights, adds about 0.0012: 1.4 % of
what the weights cost. Measured on the IQ3_S pack (the same weight types layer for layer, all 512 experts): 0.17, so the hand model reads low by
about two. Run alone against full precision, the same calculation would cost 0.003; on top of the weights it costs less, because the weights
have already used most of the experts' near-ties (an error can only swap a tie once).

## How the budget is worked out

**Second order.** At small errors the KL between the reference's next-token distribution and the perturbed one is
KL ≈ ½ δᵀFδ, with δ the error and F the Fisher information of the output with respect to it. Independent errors at different steps then add,
and each step's share is fixed by its Fisher weight: how strongly that step's output steers the final distribution, times its error's variance.

**What can be derived by hand:** the structure (which step feeds which), how cost scales with the dose (its square, for smooth steps), that
independent errors add, and brackets for each step from norms, averaging and gates. **What can't:** the model's actual Jacobians on real
text. A trained 48-layer network has no closed form for them, so every number below rests on guesses that are named in the table and moved
through a range. The ranking is what to trust first, the absolute numbers last.

**Where the small-error picture breaks**, and what the model does about each:

- **The router's hard top-10.** A near-tie flips with a probability proportional to the error's size: KL grows as dose^1, not dose^2. The model
  carries this as a second channel (below). The gradient route can't see it at all (top-k has no gradient through the choice).
- **Errors carried forward:** the linear-attention state keeps an error and adds to it every token; the KV cache keeps each key and value for
  every later query. The model treats the state as a pile-up over its memory span, and the cache as kept but not piling up.
- **Measured exponents of 1.6 to 1.8, not 2.** Two channels with exponents 1 and 2 give exactly such mixtures. The PC's exponents were measured on
  the typical step, which hardly sees rare large swaps; the mean KL should show an exponent nearer 1 (test 1 below).

### The model in one paragraph

The residual stream is 97 additions (the embedding and 96 block outputs) into four streams of 2,560, each block reading a normalised mix of
them. An error at block k's output, of relative size ε, is ε times that block's share of the stream at that point; every later block reads it
(normalised) and adds a response of its own, so it grows on the way (a block gain γ of 0.9), while the stream itself grows (its squared size as
(k+1)^1.3). What reaches the output layer's input is a relative perturbation ρ, which costs KL = κρ² with κ = 1.6 (½ × the logits' spread² ×
how unsure the model is). That is the **smooth channel**. The **choice channel**: at every later router the perturbation shifts the 10th and 11th
experts' scores apart by a random amount; with 256 experts the gap is near zero often enough that each router swaps one expert in about 24.5 ×
ρ_router tokens, and each swap changes that block's output by about 0.15 % of its square (the 10th expert's weight, 0.04, with the 11th expert half
like the 10th). Inside each block, a step's error reaches the block output with a factor g² that follows the block's arithmetic (the "rests on"
column). The script is `model.py`; `report.py`, `main_table.py` and `predictions.py` make the tables here.

**The model analysed:** the Coder's own architecture in full precision, 48 layers (12 × three Gated DeltaNet layers then one QSA layer), hidden
2,560, four streams with a rank-320 read gate, **256 routed experts (the pack prunes the original 512)** of 640, top 10 plus a gated shared
expert, 24 query and 2 KV heads at 256 with 64 rotary dimensions, 16 QK and 48 V heads of 128 in the delta net with a sigmoid output gate, an
n-gram layer at the second layer (16 hashed rows of 160), vocabulary 248,320, and one MTP layer. Sources: Qwen's model card and the plugin
(`plugins/qwen4exp_gguf/qwen4exp_gguf.cpp`, `g4r_hc.hip`). With 512 experts the near-tie density rises by 15 % (21.7 to 25), and the choice
channel with it; nothing else changes. Context below 2,051 tokens, where QSA's block choice is exact.

**What 0.001 to 0.004 means against the number formats** (relative rms of one rounding, simulated): fp32 0.000002 %, f16 0.021 %, **bf16 0.166 %**,
int8 with one scale a 32 0.5-0.9 % (crest-factor dependent), E4M3 2.7 %. So the three doses are 0.6, 1.2 and 2.4 times one bf16 rounding, and
**below bf16 storage they can't be represented**: put 0.1 % noise on values already in bf16 and store them in bf16 again, and only 1.2 % of them
change, for a realised 0.05 %, half the dose. At 0.2 % the realised error is 0.218 % (17.5 % of values change), at 0.4 % it is 0.433 %. Any injection
at these doses has to be added in f32 before the store, or its realised size measured.

## 1. Each step alone, against full precision

Each row is one kind of step at all of its places, alone, with every other step exact. "Per place" is the KL of one place at 0.002, divided by
the KL of 0.002 at the output layer's input: how many times as much the text minds an error there. Rank and range of ranks are at 0.002.
Shares are scaled so the 37 kinds of step sum to 0.05 at each dose.

| # | Step | Places | KL at 0.001 | 0.002 | 0.004 | Share of 0.05 (at 0.001 / 0.004) | Grows as dose^ | Per place, x the output layer's input | Early / middle / late | Rank (1 = needs accuracy most) | Rests on | Confidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | token embedding | 1 | 7.1e-05 | 1.4e-04 | 2.9e-04 | 0.0003 / 0.0003 | 1.0 | 22 | 100 / 0 / 0 % | 33 | its error reaches every later router; embedding as large as one write | low |
| 2 | n-gram layer output | 1 | 4.3e-05 | 8.7e-05 | 1.8e-04 | 0.0002 / 0.0002 | 1.0 | 14 | 100 / 0 / 0 % | 34 | its addition as large as one write (size unknown) | low |
| 3 | hc read: normed streams N | 96 | 4.5e-04 | 9.0e-04 | 1.8e-03 | 0.0019 / 0.0017 | 1.0 | 1 | 78 / 18 / 4 % | 7 | four streams half-averaged by the read (mix 0.5) | medium |
| 4 | hc read: low-rank d | 96 | 1.8e-04 | 3.6e-04 | 7.2e-04 | 0.0007 / 0.0007 | 1.0 | 1 | 78 / 18 / 4 % | 17 | a sigmoid passes 0.4 of a relative error in its input | medium |
| 5 | hc read: element gates u | 96 | 4.5e-04 | 9.0e-04 | 1.8e-03 | 0.0019 / 0.0017 | 1.0 | 1 | 78 / 18 / 4 % | 8 | as N | medium |
| 6 | hc write: gains a | 96 | 5.0e-04 | 1.0e-03 | 2.0e-03 | 0.0021 / 0.0019 | 1.0 | 2 | 78 / 18 / 4 % | 4 | a gain's error acts like an error in the block output, half-averaged | medium |
| 7 | stream store after the write | 96 | 2.7e-03 | 5.6e-03 | 1.2e-02 | 0.0110 / 0.0116 | 1.1 | 9 | 59 / 30 / 11 % | 1 | an error relative to the whole stream at each of 96 writes, grown by the later layers | medium |
| 8 | delta net: qkv projection | 36 | 4.8e-04 | 9.8e-04 | 2.0e-03 | 0.0020 / 0.0019 | 1.0 | 4 | 79 / 17 / 4 % | 5 | q, k and v errors add at the output (2.5x one) | medium |
| 9 | delta net: conv and silu | 36 | 4.8e-04 | 9.8e-04 | 2.0e-03 | 0.0020 / 0.0019 | 1.0 | 4 | 79 / 17 / 4 % | 6 | as the qkv projection | medium |
| 10 | delta net: z (output gate) projection | 36 | 1.4e-04 | 2.7e-04 | 5.5e-04 | 0.0006 / 0.0005 | 1.0 | 1 | 79 / 16 / 4 % | 21 | a sigmoid gate passes about half | medium |
| 11 | delta net: decay input a | 36 | 9.6e-05 | 1.9e-04 | 3.9e-04 | 0.0004 / 0.0004 | 1.0 | 1 | 79 / 16 / 4 % | 28 | random decay errors average out over the memory span | medium |
| 12 | delta net: write strength b | 36 | 1.4e-04 | 2.7e-04 | 5.5e-04 | 0.0006 / 0.0005 | 1.0 | 1 | 79 / 16 / 4 % | 22 | a write's error stays in the state, about 0.45 of it | low |
| 13 | delta net: state, kept each token | 36 | 2.2e-03 | 4.7e-03 | 1.0e-02 | 0.0093 / 0.0099 | 1.1 | 20 | 78 / 17 / 5 % | 2 | an error put into the state at every token piles up over about 50 tokens (T_eff 100) | low |
| 14 | delta net: output o | 36 | 3.0e-04 | 6.1e-04 | 1.2e-03 | 0.0013 / 0.0012 | 1.0 | 3 | 79 / 17 / 4 % | 10 | passes whole to the block output | high |
| 15 | delta net: gated norm | 36 | 3.0e-04 | 6.1e-04 | 1.2e-03 | 0.0013 / 0.0012 | 1.0 | 3 | 79 / 17 / 4 % | 11 | passes whole | high |
| 16 | delta net: out projection | 36 | 3.0e-04 | 6.1e-04 | 1.2e-03 | 0.0013 / 0.0012 | 1.0 | 3 | 79 / 17 / 4 % | 12 | is the block output | high |
| 17 | router scores | 48 | 5.0e-04 | 1.0e-03 | 2.0e-03 | 0.0021 / 0.0020 | 1.0 | 3 | 72 / 20 / 8 % | 3 | the 10th and 11th scores are near-tied often enough to swap one expert per 0.5 tokens at 1 % | low |
| 18 | experts: their shared input (one copy for all ten) | 48 | 2.3e-04 | 4.6e-04 | 9.3e-04 | 0.0009 / 0.0009 | 1.0 | 1 | 78 / 18 / 4 % | 16 | the same input error reaches all ten experts, so it doesn't average | medium |
| 19 | routing weights | 48 | 1.7e-04 | 3.4e-04 | 6.8e-04 | 0.0007 / 0.0006 | 1.0 | 1 | 78 / 18 / 4 % | 18 | ten weights' errors average as the experts' outputs do | medium |
| 20 | experts: gate and up | 48 | 2.4e-04 | 4.8e-04 | 9.7e-04 | 0.0010 / 0.0009 | 1.0 | 2 | 78 / 18 / 4 % | 15 | ten experts' independent errors average (cE2 0.43); gate and up both count | medium |
| 21 | experts: silu(gate) x up | 48 | 1.7e-04 | 3.4e-04 | 6.8e-04 | 0.0007 / 0.0006 | 1.0 | 1 | 78 / 18 / 4 % | 19 | as above, once | medium |
| 22 | experts: down | 48 | 1.7e-04 | 3.4e-04 | 6.8e-04 | 0.0007 / 0.0006 | 1.0 | 1 | 78 / 18 / 4 % | 20 | as above, once | medium |
| 23 | shared expert: gate and up | 48 | 3.0e-04 | 6.0e-04 | 1.2e-03 | 0.0012 / 0.0012 | 1.0 | 2 | 78 / 18 / 4 % | 13 | the shared expert carries 0.4 of the block output | medium |
| 24 | shared expert: act and down | 48 | 3.0e-04 | 6.0e-04 | 1.2e-03 | 0.0012 / 0.0012 | 1.0 | 2 | 78 / 18 / 4 % | 14 | as above | medium |
| 25 | shared expert's gate | 48 | 1.0e-04 | 2.1e-04 | 4.2e-04 | 0.0004 / 0.0004 | 1.0 | 1 | 78 / 18 / 4 % | 26 | a sigmoid gate passes about half | medium |
| 26 | MoE sum (routed + shared) | 48 | 3.3e-04 | 6.7e-04 | 1.4e-03 | 0.0014 / 0.0013 | 1.0 | 2 | 78 / 18 / 4 % | 9 | is the block output | high |
| 27 | attention: q projection | 12 | 1.0e-04 | 2.1e-04 | 4.3e-04 | 0.0004 / 0.0004 | 1.0 | 3 | 76 / 20 / 4 % | 24 | a query error moves the scores by its size times their spread (sig_s^2 2) | low |
| 28 | attention: gate projection | 12 | 3.6e-05 | 7.3e-05 | 1.5e-04 | 0.0002 / 0.0001 | 1.0 | 1 | 76 / 20 / 4 % | 35 | a sigmoid gate passes about half | medium |
| 29 | attention: k (kept in cache) | 12 | 1.0e-04 | 2.1e-04 | 4.3e-04 | 0.0004 / 0.0004 | 1.0 | 3 | 76 / 20 / 4 % | 25 | as q: kept is no worse than fresh for iid errors (outliers aside) | low |
| 30 | attention: v (kept in cache) | 12 | 7.3e-05 | 1.5e-04 | 3.0e-04 | 0.0003 / 0.0003 | 1.0 | 2 | 76 / 20 / 4 % | 29 | passes at its size | medium |
| 31 | attention: scores | 12 | 1.3e-04 | 2.6e-04 | 5.3e-04 | 0.0005 / 0.0005 | 1.0 | 3 | 76 / 20 / 5 % | 23 | a relative error scales with each score's size, offset included | low |
| 32 | attention: softmax weights | 12 | 7.3e-05 | 1.5e-04 | 3.0e-04 | 0.0003 / 0.0003 | 1.0 | 2 | 76 / 20 / 4 % | 30 | passes at its size | medium |
| 33 | attention: output before o | 12 | 7.3e-05 | 1.5e-04 | 3.0e-04 | 0.0003 / 0.0003 | 1.0 | 2 | 76 / 20 / 4 % | 31 | passes whole | high |
| 34 | attention: o projection | 12 | 7.3e-05 | 1.5e-04 | 3.0e-04 | 0.0003 / 0.0003 | 1.0 | 2 | 76 / 20 / 4 % | 32 | is the block output | high |
| 35 | final read (to the output layer) | 1 | 1.6e-06 | 6.4e-06 | 2.6e-05 | 0.0000 / 0.0000 | 2.0 | 1 | 0 / 0 / 100 % | 36 | KL = 1.6 x relative^2; nothing after it chooses | medium |
| 36 | logits | 1 | 5.0e-05 | 2.0e-04 | 8.0e-04 | 0.0002 / 0.0008 | 2.0 | 31 | 0 / 0 / 100 % | 27 | a relative error scales with the logits' size, offset included: 1/2 E[sum p(1-p) z^2] = 50 | low |
| 37 | MTP draft head | 1 | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0000 / 0.0000 | - | 0 | - | 37 | a wrong draft is rejected; the trunk alone decides the text | high |

Totals at 0.001 / 0.002 / 0.004: 0.0121 / 0.0248 / 0.0523; scale to 0.05: x4.1 / x2.0 / x1.0

- **Shares hardly move with the dose,** because nearly every step upstream of a router is in the choice channel (exponent near 1). Only the steps
  after the last router (final read, logits) grow as the square, so their share doubles with each doubling of the dose.
- **Without the choice channel** (if near-tied experts were interchangeable), the smooth channel alone totals 0.0013 at 0.002, and its shares are:
  stream store 0.019, linear-attention state 0.017, logits 0.0075, everything else 0.0008 or less. The same three lead either way.
- **Sensitivity of the ranking** (each input moved alone to the end of its range):

  | Step | Rank | Range of ranks | Inputs that move it 3 places or more |
  |---|---|---|---|
  | stream store after the write | 1 | 1-2 | - |
  | delta net: state, kept each token | 2 | 1-2 | - |
  | router scores | 3 | 3-8 | cE2, f_r, gamma, mix4, p, zr |
  | hc write: gains a | 4 | 3-8 | gamma |
  | delta net: qkv projection | 5 | 4-7 | - |
  | delta net: conv and silu | 6 | 5-8 | - |
  | hc read: normed streams N | 7 | 3-10 | gamma, mix4 |
  | hc read: element gates u | 8 | 4-11 | gamma, mix4 |
  | MoE sum (routed + shared) | 9 | 7-12 | gamma |
  | delta net: output o | 10 | 9-12 | - |
  | delta net: gated norm | 11 | 10-13 | - |
  | delta net: out projection | 12 | 11-14 | - |
  | shared expert: gate and up | 13 | 8-15 | emb_w, f_r, gamma, p |
  | shared expert: act and down | 14 | 9-16 | emb_w, f_r, gamma, p |
  | experts: gate and up | 15 | 9-16 | cE2 |
  | experts: their shared input (one copy for all ten) | 16 | 14-19 | cE2 |
  | hc read: low-rank d | 17 | 15-24 | cE2, f_r, gamma, mix4, sig_s2 |
  | routing weights | 18 | 16-21 | cE2, gamma, sig_s2 |
  | experts: silu(gate) x up | 19 | 17-22 | cE2, gamma, sig_s2 |
  | experts: down | 20 | 18-23 | cE2, gamma, sig_s2 |
  | delta net: z (output gate) projection | 21 | 18-24 | cE2, sig_s2 |
  | delta net: write strength b | 22 | 19-25 | cE2, sig_s2 |
  | attention: scores | 23 | 15-31 | cE2, sig_s2 |
  | attention: q projection | 24 | 18-32 | gamma, sig_s2 |
  | attention: k (kept in cache) | 25 | 19-33 | gamma, sig_s2 |
  | shared expert's gate | 26 | 23-28 | sig_s2 |
  | logits | 27 | 13-35 | dswap, gamma, kappa, kappa_logit, p, sig_s2 |
  | delta net: decay input a | 28 | 24-28 | gamma, sig_s2 |
  | attention: v (kept in cache) | 29 | 26-30 | sig_s2 |
  | attention: softmax weights | 30 | 27-31 | sig_s2 |
  | attention: output before o | 31 | 28-32 | sig_s2 |
  | attention: o projection | 32 | 29-33 | sig_s2 |
  | token embedding | 33 | 18-34 | gamma, p, sig_s2 |
  | n-gram layer output | 34 | 27-35 | gamma, ngram_w |
  | attention: gate projection | 35 | 33-35 | - |
  | final read (to the output layer) | 36 | 36-36 | - |
  | MTP draft head | 37 | 37-37 | - |

  The top two are settled. The router and the hyper-connection steps are in the top eight in every case. The logits and the embedding move
  the most: the logits on the logits' size and κ, the embedding on how fast the stream grows.

### Same kind of kernel, several places: one variant or two?

The same matrix-vector kernel serves places whose per-place sensitivity differs by up to 20 times, so **yes, an accurate and a cheap
variant would each have a place**:

| Kernel | Places, per-place sensitivity (x the output layer's input) | Accurate variant for | Cheap variant for |
|---|---|---|---|
| dense matrix rows (q4_K-q6_K, iq4) | qkv 4, attention q and k 3, out projections 3, shared expert 2, z gate 1, attention gate 1 | the first 8-16 layers' qkv and out projections | the gates; every dense row past layer 32 (4 % of each step's share) |
| expert rows | gate and up 2, down 1, shared input 1 | the first 8 layers | layers 16-47 |
| bf16 store between steps | stream 9, state 20 (if it were bf16), everything else 1-4 | the stream and the state: keep them wider than bf16 | block interiors |
| sigmoid and silu gates | 1 or less | - | everywhere |
| output layer | its input 1, the logits 31 | the logits (keep them f32, as now) | its input's rounding is cheap |

Depth matters more than the kind of kernel: the same step costs about 10 times as much in layer 1 as in layer 24, and 10 times more again than
in layer 46 (predictions below), because an early error passes through more routers.

## 2. The pack's weights on top

Weight error by type, relative rms, simulated on heavy-tailed values with ggml's own grids and a best-scale search per block
(`weight_error_sim.py`; no importance weighting, so real quantisers do somewhat better, and the model takes 0.75 of it as the output error):

| Type | Bits a weight | Error | Where in the Coder (from project records) |
|---|---|---|---|
| bf16 | 16 | 0 (the reference itself) | router, hyper-connection matrices, norms, conv, decay and write-strength inputs |
| q6_K | 6.56 | 2.0 % | output layer; most dense rows (qkv in 22 of 36 delta-net layers, out projection in 29, attention) |
| q5_K | 5.5 | 4.0 % | the rest of the dense rows (assumed spread evenly) |
| iq4_nl, iq4_xs | 4.5, 4.25 | 8.7 % | token embedding (iq4_nl); expert down in 39 layers; the shared expert (assumed); one layer's expert gate and up |
| iq3_s | 3.44 | 12.3 % | expert gate and up, 10 layers |
| iq3_xxs | 3.06 | 18.4 % | expert gate and up, 17 layers |
| iq2_s | 2.56 | 26.1 % | expert gate and up, 20 layers |
| q2_0 | 2.25 | 39.5 % | expert down, 9 layers |
| n-gram table | ? | 8.7 % assumed | its type isn't in the records |

Which layers carry which expert type isn't in the records either; the model spreads each type evenly over the depth. If the pack gives the
first layers more bits, as most recipes do, the weights' total falls (early layers count most).

**Weights, then our calculation, step by step** (KL against full precision; the calculation is the served setup as the repo has it: bf16
between steps and in the stream, int8 inputs to the expert and dense rows, i8 KV, f16 attention cut-offs, an f32 linear-attention state, f32 sums,
bf16 router scores; the cumulative column adds the two in the step's order):

| Step | Weights | Calculation on top of the weights | Calculation alone | Cumulative (weights + calculation, in this order) |
|---|---|---|---|---|
| token embedding | 3.91e-03 | 1.81e-06 | 1.05e-05 | 0.0039 |
| n-gram layer output | 1.65e-03 | 8.06e-07 | 4.01e-06 | 0.0056 |
| hc read: normed streams N | 0.00e+00 | 6.13e-06 | 1.79e-05 | 0.0056 |
| hc read: low-rank d | 0.00e+00 | 9.81e-07 | 2.87e-06 | 0.0056 |
| hc read: element gates u | 0.00e+00 | 6.13e-06 | 1.79e-05 | 0.0056 |
| hc write: gains a | 0.00e+00 | 7.57e-06 | 2.21e-05 | 0.0056 |
| stream store after the write | 0.00e+00 | 3.49e-04 | 6.26e-04 | 0.0059 |
| delta net: qkv projection | 3.02e-03 | 2.21e-04 | 7.30e-04 | 0.0092 |
| delta net: conv and silu | 0.00e+00 | 1.59e-05 | 5.25e-05 | 0.0092 |
| delta net: z (output gate) projection | 3.47e-04 | 1.77e-05 | 5.84e-05 | 0.0095 |
| delta net: decay input a | 0.00e+00 | 6.35e-07 | 2.10e-06 | 0.0096 |
| delta net: write strength b | 0.00e+00 | 1.27e-06 | 4.20e-06 | 0.0096 |
| delta net: state, kept each token | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0096 |
| delta net: output o | 0.00e+00 | 6.35e-06 | 2.10e-05 | 0.0096 |
| delta net: gated norm | 0.00e+00 | 8.83e-05 | 2.92e-04 | 0.0096 |
| delta net: out projection | 8.93e-04 | 6.35e-06 | 2.10e-05 | 0.0105 |
| router scores | 0.00e+00 | 7.32e-06 | 7.52e-05 | 0.0106 |
| experts: their shared input (one copy for all ten) | 0.00e+00 | 4.81e-05 | 1.30e-04 | 0.0106 |
| routing weights | 0.00e+00 | 1.86e-06 | 5.02e-06 | 0.0106 |
| experts: gate and up | 3.85e-02 | 3.72e-06 | 1.00e-05 | 0.0491 |
| experts: silu(gate) x up | 0.00e+00 | 2.59e-05 | 6.99e-05 | 0.0491 |
| experts: down | 1.43e-02 | 1.86e-06 | 5.02e-06 | 0.0634 |
| shared expert: gate and up | 1.01e-02 | 8.02e-05 | 2.17e-04 | 0.0735 |
| shared expert: act and down | 1.01e-02 | 8.02e-05 | 2.17e-04 | 0.0836 |
| shared expert's gate | 0.00e+00 | 7.21e-07 | 1.95e-06 | 0.0836 |
| MoE sum (routed + shared) | 0.00e+00 | 7.21e-06 | 1.95e-05 | 0.0836 |
| attention: q projection | 2.74e-04 | 4.42e-05 | 1.06e-04 | 0.0840 |
| attention: gate projection | 3.43e-05 | 5.52e-06 | 1.33e-05 | 0.0840 |
| attention: k (kept in cache) | 2.74e-04 | 5.90e-05 | 1.42e-04 | 0.0843 |
| attention: v (kept in cache) | 1.37e-04 | 2.95e-05 | 7.09e-05 | 0.0845 |
| attention: scores | 0.00e+00 | 7.53e-08 | 1.81e-07 | 0.0845 |
| attention: softmax weights | 0.00e+00 | 2.51e-08 | 6.04e-08 | 0.0845 |
| attention: output before o | 0.00e+00 | 2.21e-05 | 5.31e-05 | 0.0845 |
| attention: o projection | 1.37e-04 | 1.59e-06 | 3.82e-06 | 0.0847 |
| final read (to the output layer) | 3.49e-04 | 4.46e-06 | 4.46e-06 | 0.0850 |
| logits | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0850 |
| MTP draft head | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0850 |

- **Weights: 0.084,** of which experts' gate and up 0.039, experts' down 0.014, the shared expert 0.020, the embedding 0.004, the delta net's qkv
  0.003. The choice channel is 0.011 of it. The IQ3_S pack measured 0.17 against BF16 with the same types, so read the weights' row as a
  lower bracket within a factor of about two. The Coder's 0.91 against the original Flash-Next is mostly the pruning and the fine-tune, which aren't
  rounding errors and aren't in this model.
- **Our calculation on top: 0.0012.** The largest parts: the bf16 stream (0.00035), int8 inputs to the delta net's qkv (0.00022) and to the
  out projections (0.00009), the shared expert (0.00016), the i8 KV cache (0.00009), int8 inputs to attention (0.00007) and the experts' shared
  input (0.00005). Dense int8 rows alone come to about 0.0006; the project measured +0.0008 for turning them on.
- **The calculation alone against full precision: 0.003,** of which 0.0019 is expert swaps. On top of the weights only 0.00001 of swaps is left:
  a tie already flipped by the weights can't be flipped again, and the marginal swap count grows with the calculation's error squared over
  the weights'. This is the theory behind the project's observation that "the floor is paid once".
- **Set B and B fastest add two more,** which the release config doesn't have: E4M3 hyper-connection matrices (`RADIANCE_HC_QUANT_E4M3`, 2.7 %
  weight error on every read and write gain) and a 16-bit linear-attention state (`G4R_GDN_F16`). Section 5 prices both. Two things no set does, and
  shouldn't: a bf16 linear-attention state (about 0.004 alone, more than all of set A's calculation) and bf16 logits (0.00014).

## 3. Where calculation accuracy is best spent

1. **The residual stream's storage** (rank 1). bf16 there is nearly a third of set A's calculation cost on top of the weights, for almost no speed (section 5).
2. **The linear-attention state** (rank 2): keep it f32, as now; never bf16.
3. **The router's scores and everything just upstream of the first routers:** the router at every layer, and the first 8 to 16 layers'
   hyper-connection reads and writes, qkv and out projections. bf16 router scores alone cost 0.00008 against full precision.
4. **The logits:** f32, as now.
5. **The KV cache:** in this model, a key kept in the cache costs no more than a fresh query of the same error. The i8 cache's measured cost
   (typical step 3.8 times a harmless change) is far above what its 0.7 % rms predicts, so the cost must come from its shape (outliers, the one
   scale per 256), not from being kept. Test 5 checks this.

Where it can be spared: every expert interior past layer 16, all gates, attention past the first few layers, the final read, the drafter.

## 4. Calibration plan for the PC

Accuracy only. Reference: the pack run exactly, with a **bf16 KV cache**, so the cache is an arm, not a part of the reference. Metric: the
**mean KL** on one forced text of 8,000 tokens (KL.md, "Force one text"), with its noise floor from three harmless changes, and the
**typical step** beside it. Doses are chosen so the predicted mean KL is 0.001 to 0.03, above what the forced text resolves (about 0.001), then
scaled back with the law that fits. Inject in f32, before the bf16 store (see above), and log each arm's realised error. Also log, for every token
and layer, the 10 experts chosen: a swap count against the reference costs no extra run and settles the choice channel directly.

Predictions (central; range with each input moved alone to the end of its range; "swaps" is the choice channel's part):

```
delta net: out projection        layers all    1.00 %: mean KL 3.25e-03 (smooth 2.2e-04, swaps 3.0e-03); range 1.2e-03 to 1.5e-02
delta net: out projection        layers all    2.00 %: mean KL 6.94e-03 (smooth 8.9e-04, swaps 6.0e-03); range 2.6e-03 to 3.3e-02
delta net: out projection        layers all    4.00 %: mean KL 1.57e-02 (smooth 3.6e-03, swaps 1.2e-02); range 5.9e-03 to 7.8e-02
delta net: out projection        layers 0-7    1.00 %: mean KL 1.92e-03 (smooth 1.1e-04, swaps 1.8e-03); range 5.7e-04 to 1.2e-02
delta net: out projection        layers 0-7    4.00 %: mean KL 9.01e-03 (smooth 1.8e-03, swaps 7.2e-03); range 2.5e-03 to 6.5e-02
delta net: out projection        layers 40-47  1.00 %: mean KL 4.39e-05 (smooth 1.4e-05, swaps 3.0e-05); range 1.6e-05 to 1.1e-04
delta net: out projection        layers 40-47  4.00 %: mean KL 3.42e-04 (smooth 2.2e-04, swaps 1.2e-04); range 1.3e-04 to 8.5e-04
delta net: qkv projection        layers all    1.00 %: mean KL 5.34e-03 (smooth 5.6e-04, swaps 4.8e-03); range 2.0e-03 to 2.5e-02
delta net: qkv projection        layers all    4.00 %: mean KL 2.80e-02 (smooth 8.9e-03, swaps 1.9e-02); range 1.1e-02 to 1.5e-01
router scores                    layers all    0.30 %: mean KL 1.52e-03 (smooth 2.1e-05, swaps 1.5e-03); range 5.7e-04 to 6.2e-03, swaps a token at that router 0.15
router scores                    layers all    1.00 %: mean KL 5.24e-03 (smooth 2.3e-04, swaps 5.0e-03); range 2.0e-03 to 2.1e-02, swaps a token at that router 0.49
router scores                    layers all    3.00 %: mean KL 1.71e-02 (smooth 2.1e-03, swaps 1.5e-02); range 6.4e-03 to 7.1e-02, swaps a token at that router 1.47
experts: down                    layers all    1.00 %: mean KL 1.74e-03 (smooth 6.7e-05, swaps 1.7e-03); range 6.5e-04 to 6.2e-03
experts: down                    layers all    2.00 %: mean KL 3.61e-03 (smooth 2.7e-04, swaps 3.3e-03); range 1.4e-03 to 1.3e-02
experts: down                    layers all    4.00 %: mean KL 7.75e-03 (smooth 1.1e-03, swaps 6.7e-03); range 2.9e-03 to 2.9e-02
experts: their shared input (one copy for all ten) layers all    0.60 %: mean KL 1.41e-03 (smooth 4.5e-05, swaps 1.4e-03); range 5.3e-04 to 5.0e-03
experts: their shared input (one copy for all ten) layers all    1.20 %: mean KL 2.91e-03 (smooth 1.8e-04, swaps 2.7e-03); range 1.1e-03 to 1.0e-02
experts: their shared input (one copy for all ten) layers all    2.40 %: mean KL 6.18e-03 (smooth 7.1e-04, swaps 5.5e-03); range 2.3e-03 to 2.3e-02
attention: q projection          layers all    1.00 %: mean KL 1.14e-03 (smooth 1.1e-04, swaps 1.0e-03); range 4.3e-04 to 3.5e-03
attention: q projection          layers all    4.00 %: mean KL 5.93e-03 (smooth 1.8e-03, swaps 4.1e-03); range 2.2e-03 to 1.8e-02
attention: k (kept in cache)     layers all    1.00 %: mean KL 1.14e-03 (smooth 1.1e-04, swaps 1.0e-03); range 4.3e-04 to 3.5e-03
attention: k (kept in cache)     layers all    4.00 %: mean KL 5.93e-03 (smooth 1.8e-03, swaps 4.1e-03); range 2.2e-03 to 1.8e-02
attention: v (kept in cache)     layers all    1.00 %: mean KL 7.83e-04 (smooth 5.7e-05, swaps 7.3e-04); range 2.9e-04 to 2.5e-03
attention: v (kept in cache)     layers all    4.00 %: mean KL 3.81e-03 (smooth 9.1e-04, swaps 2.9e-03); range 1.4e-03 to 1.2e-02
delta net: out projection        layers 1      1.00 %: mean KL 4.10e-04 (smooth 2.3e-05, swaps 3.9e-04); range 1.1e-04 to 2.7e-03
delta net: out projection        layers 1      2.00 %: mean KL 8.67e-04 (smooth 9.4e-05, swaps 7.7e-04); range 2.2e-04 to 6.0e-03
delta net: out projection        layers 1      4.00 %: mean KL 1.92e-03 (smooth 3.7e-04, swaps 1.5e-03); range 4.8e-04 to 1.4e-02
delta net: out projection        layers 24     1.00 %: mean KL 4.02e-05 (smooth 3.5e-06, swaps 3.7e-05); range 1.5e-05 to 1.3e-04
delta net: out projection        layers 24     2.00 %: mean KL 8.75e-05 (smooth 1.4e-05, swaps 7.3e-05); range 3.3e-05 to 2.6e-04
delta net: out projection        layers 24     4.00 %: mean KL 2.03e-04 (smooth 5.6e-05, swaps 1.5e-04); range 7.6e-05 to 5.5e-04
delta net: out projection        layers 46     1.00 %: mean KL 4.06e-06 (smooth 2.2e-06, swaps 1.9e-06); range 1.5e-06 to 1.0e-05
delta net: out projection        layers 46     2.00 %: mean KL 1.25e-05 (smooth 8.8e-06, swaps 3.7e-06); range 4.7e-06 to 3.1e-05
delta net: out projection        layers 46     4.00 %: mean KL 4.25e-05 (smooth 3.5e-05, swaps 7.5e-06); range 1.6e-05 to 1.1e-04
router scores                    layers 24     0.30 %: mean KL 1.77e-05 (smooth 2.8e-07, swaps 1.7e-05); range 6.6e-06 to 5.8e-05, swaps a token at that router 0.15
router scores                    layers 24     1.00 %: mean KL 6.11e-05 (smooth 3.1e-06, swaps 5.8e-05); range 2.3e-05 to 2.0e-04, swaps a token at that router 0.49
router scores                    layers 24     3.00 %: mean KL 2.02e-04 (smooth 2.8e-05, swaps 1.7e-04); range 7.6e-05 to 6.1e-04, swaps a token at that router 1.47
attention: q projection          layers 23     1.00 %: mean KL 6.30e-05 (smooth 7.3e-06, swaps 5.6e-05); range 2.4e-05 to 1.9e-04
attention: q projection          layers 23     4.00 %: mean KL 3.39e-04 (smooth 1.2e-04, swaps 2.2e-04); range 1.3e-04 to 9.1e-04
attention: k (kept in cache)     layers 23     1.00 %: mean KL 6.30e-05 (smooth 7.3e-06, swaps 5.6e-05); range 2.4e-05 to 1.9e-04
attention: k (kept in cache)     layers 23     4.00 %: mean KL 3.39e-04 (smooth 1.2e-04, swaps 2.2e-04); range 1.3e-04 to 9.1e-04
stream store after the write     layers None   0.33 %: mean KL 9.72e-03 (smooth 1.4e-03, swaps 8.4e-03); range 3.6e-03 to 2.9e-02
stream store after the write     layers None   0.67 %: mean KL 2.26e-02 (smooth 5.6e-03, swaps 1.7e-02); range 8.5e-03 to 6.2e-02
stream store after the write     layers None   1.34 %: mean KL 5.64e-02 (smooth 2.2e-02, swaps 3.4e-02); range 2.1e-02 to 1.5e-01
experts: down                    layers 24     1.00 %: mean KL 1.84e-05 (smooth 9.0e-07, swaps 1.7e-05); range 6.9e-06 to 5.9e-05
experts: down                    layers 24     4.00 %: mean KL 8.42e-05 (smooth 1.4e-05, swaps 7.0e-05); range 3.2e-05 to 2.5e-04
logits                           layers None   0.50 %: mean KL 1.25e-03 (smooth 1.3e-03, swaps 0.0e+00); range 3.8e-04 to 3.7e-03
logits                           layers None   1.00 %: mean KL 5.00e-03 (smooth 5.0e-03, swaps 0.0e+00); range 1.5e-03 to 1.5e-02
logits                           layers None   2.00 %: mean KL 2.00e-02 (smooth 2.0e-02, swaps 0.0e+00); range 6.0e-03 to 6.0e-02
```

| # | Test | Confirms the model | Breaks it, and which assumption |
|---|---|---|---|
| 1 | Delta net's out projection at all 36 places, 1, 2 and 4 % | mean KL 0.0033, 0.0069, 0.016 (each within 3x), **exponent 1.0-1.3 in the mean** while the typical step's is 1.6-1.8 | a mean-KL exponent near 2: the choice channel is much weaker (`dswap`); use the smooth-only shares |
| 2 | Router scores at all 48 layers, 0.3, 1 and 3 % | mean KL 0.0015, 0.0052, 0.017; **swaps per token per router 0.15, 0.49, 1.5** (the log, no KL needed) | swap counts off by more than 2x: the near-tie density (`Nphi`, `zr`); KL per swap off: the swap's effect (`dswap`) |
| 3 | The same out projection at layers 0-7 against 40-47, 1 and 4 % | early 0.0019 and 0.009, late 0.00004 and 0.0003: **40x at 1 %, 25x at 4 %** | under 5x: errors don't grow on the way down (`gamma`) or the stream grows faster than assumed (`p`) |
| 4 | Stream stored at 6, 5 and 4 mantissa bits (0.33, 0.67, 1.34 %) | 0.0097, 0.023, 0.056 | far lower: the stream's errors don't grow by the later layers as modelled |
| 5 | k against q at all 12 attention layers, same dose, 1 and 4 %; then the i8 cache as an arm | **k equal to q within 1.5x** (0.0011 and 0.0059); the i8 cache far above k at 0.7 % | k far above q: being kept costs extra, which the model leaves out |
| 6 | Experts' down at all 48, 1, 2, 4 %, beside their shared input at 0.6, 1.2, 2.4 % | 0.0017, 0.0036, 0.0078; 0.0014, 0.0029, 0.0062 | the shared input not above the down at the same dose: the ten experts' outputs aren't averaging (`cE2`) |
| 7 | Logits, relative noise, 0.5, 1, 2 % | 0.0013, 0.005, 0.02, **exponent exactly 2** | another exponent: something after the logits; another level: `kappa_logit`, which test 8 computes |
| 8 | No injection: from one pass's full logits and the output layer's input, compute κ = ½E[spread of W·δh under p] and κ_logit = ½E[Σp(1−p)z²] | κ 0.6-4, κ_logit 15-150 | outside: rescale every row by the measured κ |
| 9 | The served setup against the exact pack, bf16 KV in both | **0.0012** (calculation on top of the weights) | above 0.003: the calculation isn't adding as squares; the choice channel isn't spent by the weights |
| 10 | The same doses on the IQ3_S pack (512 experts) | the choice channel up 15 %, nothing else | more: the tie density isn't what sets it |

Order: 8 first (no injection, fixes the absolute scale), then 2 and 1 (the choice channel, which carries most of the budget), 3, 5, 4, the
rest. A row of the main table is confirmed when its test lands within the range printed; each broken test names the input of `model.py` to
change, and the tables are regenerated (`python3 -I report.py`).

### The gradient route: every step's Fisher weight from one backward pass

One backward pass on sample text gives every step's smooth-channel sensitivity at once:

- **What to compute:** for each step's output tensor v (every place, every token), F_v = E_text E_{y∼p} [ Σᵢ (vᵢ · ∂ log p(y) / ∂vᵢ)² ],
  where y is a token **sampled from the model's own distribution** at each position (the true Fisher; the text's own next token gives the
  "empirical Fisher", which is biased). Predicted KL for relative noise ε at that step: ½ ε² F_v. Summing the loss over all positions in one
  backward is fine: the positions' cross terms vanish in expectation, and the gradient through the state and the cache already counts what a kept
  error does to every later token. Two or four samples of y per text, a few tens of texts.
- **What it misses:** the choice channel. Top-k passes no gradient through which experts are chosen. Measure that separately, without any
  injection: record the 10th and 11th router scores on the same texts (their gap's density near zero is `Nphi`/`zr` measured), and run the 11th
  expert too, so the change a swap would make (`dswap`) is measured, not guessed. Then the whole model's two channels rest on measurements.
- **Tooling:** Radiance has no backward pass, so this needs a PyTorch reference of the architecture. Transformers has the classes
  (`Qwen4ExpTextModel`, a subclass of `Qwen3_5MoeTextModel`); the delta net needs a chunked form with a backward (flash-linear-attention's
  gated delta rule has one, written in Triton, which may or may not run on ROCm; the plain recurrent loop is slow but exact). Weights: the pack
  dequantised to bf16 one layer at a time (gguf-py dequantises the standard types; ISTA's q2_0 and added grids need the tables in
  `vendor/libquant/lq_ggml_tables.cpp`). That gives the pack's Fisher, a stand-in for the full-precision model's; the original bf16 Flash-Next (360
  GB) would give the true one but doesn't fit.
- **Memory and time:** the model in bf16 is about 250 GB, so it can't sit on the 32 GB card; stream it a layer at a time (the largest, a layer's 256
  experts, is 2.5 GB in bf16) with gradient checkpointing: keep each block's input stream (4 × 2,560 floats a token; 8 GB in f32 for 2,048 tokens
  over 97 blocks, in host RAM) and recompute each block in the backward. Each pass reads the pack twice; the arithmetic is small (about 60 TFLOP
  for 2,048 tokens forward, backward and recompute), so moving and dequantising 57 GB twice dominates: minutes a pass on the card, roughly an
  hour on the CPU. Hooks on each step's output accumulate Σ (v·g)² by step and layer; the n-gram table needs only the rows the text uses.
- **Where to check it with injections:** a dense out projection (tests 1 and 3: the smooth part should match ½ε²F within its spread once the
  swap part is taken off by the swap counts), the router (test 2: the gradient sees only the weights, so it will read low; the gap is the choice
  channel), the KV cache (test 5) and the linear-attention state: an injection hook inside Radiance's recurrence, which `G4R_INJ` doesn't reach
  today, should match ½ε²F for the state at f32; the state's memory spans can also be read straight from the checkpoint (`ssm_a`, `dt_bias`).

## 5. Against the speed plan: where error is spent for little speed

Set beside the PC's measured step table for B fastest (13.74 ms a step, one request, warm text, 21 rows posted 26 December) and the cloud's
theoretical floors (9.8 ms set A, 8.6 ms set B, about 9.4 ms with launches). Accuracy here is the model's KL **on top of the pack's weights**, which is
what serving adds. The model reproduces the measured totals: set A's calculation 0.00115 predicted against 0.0012 measured beyond a harmless change,
B fastest's 0.0033 against 0.0039; and the shares: 8-bit hyper-connections 65 % of B's (measured 59-70 %), int8 dense rows 16 % (measured about 20 %).
It reads low on the int8 experts (2 % of B's, measured about 10 %).

### Every served rounding, by accuracy spent per ms saved

ms saved: the PC's measurements where they exist; the int8 dense rows' 0.47 ms is split over its five call sites by their time (an assumption).
"Of set A" is the share of set A's whole calculation cost (0.00115).

| Shortcut | Sets | KL it adds on top of the weights | Of set A | ms saved a step | KL per ms saved | In layers 0-15 | Verdict |
|---|---|---|---|---|---|---|---|
| bf16 residual stream (Radiance's) | all | 0.00035 | 30 % | about 0.02 (f32 would add about 8 MB a step) | **0.017** | 26 % | **Spends the most for nothing.** f32 storage is an upstream change (an issue to Radiance, with this estimate) |
| i8 KV cache | all (fixed) | 0.00008 predicted; measured typical step 3.8 times a harmless change, the largest single item | 7 % (model), larger measured | 0 at these lengths: it buys context room, not speed | no speed | 59 % | Spends for memory. The maintainer fixed it at i8; worth reopening only for the first 4 attention layers, or at short context |
| 16-bit linear-attention state | B fastest | 0.000005 on short text; measured 16 % of B fastest's drift on long sessions (about 0.002) | 0.4 % (short), much more long | about 0.4 at one request (133 to 137 tok/s); **slower at two** (185 to 182) | 0.005 on long sessions | 67 % | **Little speed for a cost that grows with the session.** Revert |
| 8-bit hyper-connection weights | B, B fastest | 0.0021 | 183 % (B's largest item) | 0.4-0.9 (125 to 133 tok/s: 0.48 ms a token) | 0.0023-0.005 | 64 % | **Large share for moderate speed.** Keep bf16 in layers 0-15: 64 % of its cost back for about a third of its gain |
| int8 dense: shared expert | A, B | 0.00015 | 13 % | about 0.05 | **0.0029** | 62 % | The worst-priced dense site. Revert to exact |
| int8 dense: delta-net qkv | A, B | 0.00021 | 18 % | about 0.14 | 0.0015 | 67 % | Exact in layers 0-15: two thirds of its cost back for about 0.05 ms |
| int8 dense: attention q, gate, k, v | A, B | 0.00005 | 4 % | about 0.04 | 0.0011 | 59 % | As qkv, or revert: 12 launches |
| int8 dense: output projections | A, B | 0.00010 | 9 % | about 0.17 | 0.0006 | 65 % | Keep; exact in the first layers if one variant per depth is cheap |
| int8 dense: delta-net gate | A, B | 0.00002 | 1 % | about 0.07 | 0.0002 | 67 % | Keep: cheap and tolerant |
| int8 expert inputs | A, B | 0.00007 (measured about 4 times more) | 6 % | several ms (int8 experts about 3 times as fast as the exact kernels) | under 0.0001 | 62 % | **The best bargain.** Keep |
| bf16 router scores (Radiance's) | all | 0.00001 (0.00004 alone) | 1 % | about 0 | no speed | 67 % | Free to fix: f32 scores |
| sums in another order (pair forms, prompt experts) | all | about 0 (f32 sums) | 0 | yes | 0 | - | Keep |
| n-gram scales in RAM, HC=4 | A, B | 0 (exact) | 0 | 0.37, 0.18 | 0 | - | Keep |

**Spent recklessly, with no proportionate speed:** the bf16 stream (30 % of set A's calculation cost for about 0.02 ms), the 16-bit state (a cost that
grows with the session for 0.4 ms at one request and a loss at two), the shared expert's int8 inputs, and the router's bf16 scores (small, but free to
fix). The i8 KV cache spends for memory, not speed, by the maintainer's choice. **Priced high but buying real speed:** the 8-bit hyper-connections;
the fix there is per depth, not all or nothing. **Good bargains:** the int8 experts, the delta-net gate and the output projections.

What reverting would give, in the model: the shared expert exact, f32 router scores, the 16-bit state reverted and bf16 hyper-connections in layers 0-15
take B fastest's calculation from 0.0033 to about 0.0018. The speed given back is about 0.2-0.35 ms a step (mostly the hyper-connections' early
layers), plus the 16-bit state's 0.4 ms at one request, which at two requests is a gain instead.

### The step table, side by side

ms now and floor from the PC's B fastest table; ms left is now minus floor (the cloud's floor where it differs: hyper-connections 1.99 in bf16, state 0.18
with 16 bits, experts 2.5-3.0 by how much the two rows share, router launches 0.7-0.9 of their own). Share and rank from section 1, at a dose of 0.002.

| Row | Step | ms now | Floor | ms left | Share of 0.05 | Best rank | Where it falls |
|---|---|---|---|---|---|---|---|
| 14, 16 | Experts: gate and up; activation and down | 2.21 + 1.88 | 2.5 (to 3.0) | 1.1-1.6 | 0.0033 | 15 | **Aligned**: time left, tolerant (most of it past layer 16) |
| 12 | Output projections, both kinds | 1.61 | 0.93 | 0.68 | 0.0015 | 12 | **Aligned past layer 16**, conflicting before it |
| 4 | N-gram memory | 0.80 | 0.10 | 0.70 | 0.0002 | 34 | Time left, tolerant, but the time is waiting on the drive: exact placement work, not rounding |
| 15 | Shared expert | 0.49 | 0.23 | 0.26 | 0.0028 | 13 | Middling: exact or exact-early |
| 8 | Linear attention: update state | 0.57 | 0.35 (0.18 at 16 bits) | 0.22-0.39 | 0.0148 (conv, gates, state, norm) | 2 | **Conflict**: exact speedups only |
| 1 | Hand-over between processor and card | 0.22 | 0 | 0.22 | 0 | - | Time left, no arithmetic: exact work |
| 17 | Add up the experts | 0.21 | 0 | 0.21 | 0.0013 | 9 | **Conflict**: fold it into a neighbour, exactly |
| 6 | Linear attention: q, k, v | 1.30 | 1.11 | 0.19 | 0.0020 | 5 | **Conflict**: exact only, or int8 past layer 16 |
| 13 | Router | 0.29 | 0.10 | 0.19 (about 0.1 after launches) | 0.0027 | 3 | **Conflict**: exact only |
| 2 | Draft head | 0.57 | 0.40 | 0.17 | 0 | 37 | **Aligned**: any rounding costs only draft acceptance, never the text |
| 9 | Full attention: choose past tokens | 0.17 | 0.06 | 0.11 | 0 below 2,051 tokens | - | Aligned at short context; a choice of its own past it |
| 7 | Linear attention: gate | 0.70 | 0.60 | 0.10 | 0.0005 | 21 | Aligned, little time |
| 3 | Look up the token | 0.01 | 0 | 0.01 | 0.0003 | 33 | Neither |
| 5 | Hyper-connections: read | 0.76 | 1.0 (1.99 in bf16) | none (only because of 8-bit) | 0.0043 | 7 | **Conflict, already spent**: at its floor only by rounding; bf16 in layers 0-15 |
| 18 | Write back to the four streams | 0.24 | in row 5 | small | 0.0132 (with the stream) | 1 | **Conflict**: the most sensitive step; never round it further |
| 10 | Full attention: q, gate, k, v | 0.40 | 0.45 | none | 0.0012 | 24 | Neither |
| 11 | Attend to the KV cache | 0.27 | not worked out | ? | 0.0011 | 23 | Tolerant; time unknown |
| 19 | Final mix of the four streams | 0.02 | in row 5 | none | 0 | 36 | Neither |
| 20 | Output layer | 0.84 | 0.82 | 0.02 | 0.0004 (the logits) | 27 | Neither: at its floor; keep the logits f32 |
| 21 | Choose the token | in row 1 | 0 | - | 0 | - | Neither |

**The three-way split:**

- **Speed and tolerance line up** (candidates for fast variants): the experts (1.1-1.6 ms left, 7 % of the budget over four steps, most of it in the first
  16 layers, so fast variants past layer 16 cost least), the output projections past layer 16 (part of 0.68 ms), the draft head (0.17 ms, free for the text),
  the linear-attention gate and, at short context, QSA's block choice.
- **Time left but sensitive** (exact speedups only: fusing, fewer launches, overlap, placement): the linear-attention state update (0.2-0.4 ms, rank 2),
  the router and the expert sum (about 0.3 ms between them, ranks 3 and 9), the delta-net qkv in the first layers, the n-gram wait (0.7 ms, which is
  placement anyway) and the hand-over (0.22 ms).
- **Neither:** the token lookup, the attention projections, the final mix, the output layer and token choice: no time left, whatever their tolerance.
  The hyper-connection read and write and the stream have no time left either, but they are the most sensitive: they are where accuracy should be won
  back, not spent.

## What this doesn't cover

Prompts (the 64-token chunked solve in bf16), context past 2,051 tokens (QSA's block choice, a second choice channel), images, sampled text
beyond the per-position KL, the drafter's effect on speed, leans (a rounding that always errs one way: free just before a norm, costly where it
piles up, which this model doesn't carry), and outliers in activations (every error here is spread evenly over its tensor). Every figure is a
prediction from stated guesses; none is a measurement of this model except the weight-type errors (simulated on stand-in values) and the
cross-checks named.

**Cross-checks used** (measured on the quantised pack, not inputs to the model): IQ3_S against BF16 0.17 (weights predicted 0.084); int8 dense rows
+0.0008 (predicted 0.0006); the router at 1 % about 4 times all dense outputs at 1 % on the typical step, where the model predicts a quarter
in the mean KL (the two statistics weigh swaps differently: tests 1 and 2 settle it, and this is the cross-check the model fits worst); measured exponents
1.6-1.8 on the typical step (explained, not fitted); the floor paid once (reproduced).

Files: `model.py` (the model), `shortcuts.py` (section 5's shortcut prices), `weight_error_sim.py` (weight types), `report.py` (tables), `main_table.py`, `predictions.py` (test predictions),
`tables.md`, `predictions.txt` (their output).
