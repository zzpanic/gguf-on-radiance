Total KL, every step alone summed, at 0.001 / 0.002 / 0.004: 0.0121 / 0.0248 / 0.0523

| # | Step | Places | KL at 0.001 | 0.002 | 0.004 | Share of 0.05 at 0.001 | 0.002 | 0.004 | Exponent | Per place, x the output layer's input | Early / middle / late layers |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | token embedding | 1 | 7.13e-05 | 1.44e-04 | 2.92e-04 | 0.0003 | 0.0003 | 0.0003 | 1.02 | 22 | 100 / 0 / 0 % |
| 2 | n-gram layer output | 1 | 4.33e-05 | 8.71e-05 | 1.77e-04 | 0.0002 | 0.0002 | 0.0002 | 1.01 | 14 | 100 / 0 / 0 % |
| 3 | hc read: normed streams N | 96 | 4.50e-04 | 9.04e-04 | 1.83e-03 | 0.0019 | 0.0018 | 0.0017 | 1.01 | 1 | 78 / 18 / 4 % |
| 4 | hc read: low-rank d | 96 | 1.79e-04 | 3.60e-04 | 7.22e-04 | 0.0007 | 0.0007 | 0.0007 | 1.00 | 1 | 78 / 18 / 4 % |
| 5 | hc read: element gates u | 96 | 4.50e-04 | 9.04e-04 | 1.83e-03 | 0.0019 | 0.0018 | 0.0017 | 1.01 | 1 | 78 / 18 / 4 % |
| 6 | hc write: gains a | 96 | 5.00e-04 | 1.01e-03 | 2.03e-03 | 0.0021 | 0.0020 | 0.0019 | 1.01 | 2 | 78 / 18 / 4 % |
| 7 | stream store after the write | 96 | 2.66e-03 | 5.56e-03 | 1.21e-02 | 0.0110 | 0.0112 | 0.0116 | 1.10 | 9 | 59 / 30 / 11 % |
| 8 | delta net: qkv projection | 36 | 4.84e-04 | 9.78e-04 | 2.00e-03 | 0.0020 | 0.0020 | 0.0019 | 1.02 | 4 | 79 / 17 / 4 % |
| 9 | delta net: conv and silu | 36 | 4.84e-04 | 9.78e-04 | 2.00e-03 | 0.0020 | 0.0020 | 0.0019 | 1.02 | 4 | 79 / 17 / 4 % |
| 10 | delta net: z (output gate) projection | 36 | 1.36e-04 | 2.72e-04 | 5.48e-04 | 0.0006 | 0.0005 | 0.0005 | 1.01 | 1 | 79 / 16 / 4 % |
| 11 | delta net: decay input a | 36 | 9.58e-05 | 1.92e-04 | 3.86e-04 | 0.0004 | 0.0004 | 0.0004 | 1.01 | 1 | 79 / 16 / 4 % |
| 12 | delta net: write strength b | 36 | 1.36e-04 | 2.72e-04 | 5.48e-04 | 0.0006 | 0.0005 | 0.0005 | 1.01 | 1 | 79 / 16 / 4 % |
| 13 | delta net: state, kept each token | 36 | 2.25e-03 | 4.72e-03 | 1.03e-02 | 0.0093 | 0.0095 | 0.0099 | 1.10 | 20 | 78 / 17 / 5 % |
| 14 | delta net: output o | 36 | 3.05e-04 | 6.14e-04 | 1.24e-03 | 0.0013 | 0.0012 | 0.0012 | 1.02 | 3 | 79 / 17 / 4 % |
| 15 | delta net: gated norm | 36 | 3.05e-04 | 6.14e-04 | 1.24e-03 | 0.0013 | 0.0012 | 0.0012 | 1.02 | 3 | 79 / 17 / 4 % |
| 16 | delta net: out projection | 36 | 3.05e-04 | 6.14e-04 | 1.24e-03 | 0.0013 | 0.0012 | 0.0012 | 1.02 | 3 | 79 / 17 / 4 % |
| 17 | router scores | 48 | 5.03e-04 | 1.01e-03 | 2.04e-03 | 0.0021 | 0.0020 | 0.0020 | 1.01 | 3 | 72 / 20 / 8 % |
| 18 | experts: their shared input (one copy for all ten) | 48 | 2.29e-04 | 4.61e-04 | 9.31e-04 | 0.0009 | 0.0009 | 0.0009 | 1.01 | 1 | 78 / 18 / 4 % |
| 19 | routing weights | 48 | 1.68e-04 | 3.37e-04 | 6.79e-04 | 0.0007 | 0.0007 | 0.0006 | 1.01 | 1 | 78 / 18 / 4 % |
| 20 | experts: gate and up | 48 | 2.38e-04 | 4.78e-04 | 9.66e-04 | 0.0010 | 0.0010 | 0.0009 | 1.01 | 2 | 78 / 18 / 4 % |
| 21 | experts: silu(gate) x up | 48 | 1.68e-04 | 3.37e-04 | 6.79e-04 | 0.0007 | 0.0007 | 0.0006 | 1.01 | 1 | 78 / 18 / 4 % |
| 22 | experts: down | 48 | 1.68e-04 | 3.37e-04 | 6.79e-04 | 0.0007 | 0.0007 | 0.0006 | 1.01 | 1 | 78 / 18 / 4 % |
| 23 | shared expert: gate and up | 48 | 2.96e-04 | 5.96e-04 | 1.21e-03 | 0.0012 | 0.0012 | 0.0012 | 1.01 | 2 | 78 / 18 / 4 % |
| 24 | shared expert: act and down | 48 | 2.96e-04 | 5.96e-04 | 1.21e-03 | 0.0012 | 0.0012 | 0.0012 | 1.01 | 2 | 78 / 18 / 4 % |
| 25 | shared expert's gate | 48 | 1.04e-04 | 2.09e-04 | 4.20e-04 | 0.0004 | 0.0004 | 0.0004 | 1.01 | 1 | 78 / 18 / 4 % |
| 26 | MoE sum (routed + shared) | 48 | 3.31e-04 | 6.68e-04 | 1.36e-03 | 0.0014 | 0.0013 | 0.0013 | 1.02 | 2 | 78 / 18 / 4 % |
| 27 | attention: q projection | 12 | 1.04e-04 | 2.10e-04 | 4.29e-04 | 0.0004 | 0.0004 | 0.0004 | 1.02 | 3 | 76 / 20 / 4 % |
| 28 | attention: gate projection | 12 | 3.64e-05 | 7.32e-05 | 1.47e-04 | 0.0002 | 0.0001 | 0.0001 | 1.01 | 1 | 76 / 20 / 4 % |
| 29 | attention: k (kept in cache) | 12 | 1.04e-04 | 2.10e-04 | 4.29e-04 | 0.0004 | 0.0004 | 0.0004 | 1.02 | 3 | 76 / 20 / 4 % |
| 30 | attention: v (kept in cache) | 12 | 7.32e-05 | 1.47e-04 | 2.99e-04 | 0.0003 | 0.0003 | 0.0003 | 1.02 | 2 | 76 / 20 / 4 % |
| 31 | attention: scores | 12 | 1.27e-04 | 2.58e-04 | 5.30e-04 | 0.0005 | 0.0005 | 0.0005 | 1.03 | 3 | 76 / 20 / 5 % |
| 32 | attention: softmax weights | 12 | 7.32e-05 | 1.47e-04 | 2.99e-04 | 0.0003 | 0.0003 | 0.0003 | 1.02 | 2 | 76 / 20 / 4 % |
| 33 | attention: output before o | 12 | 7.32e-05 | 1.47e-04 | 2.99e-04 | 0.0003 | 0.0003 | 0.0003 | 1.02 | 2 | 76 / 20 / 4 % |
| 34 | attention: o projection | 12 | 7.32e-05 | 1.47e-04 | 2.99e-04 | 0.0003 | 0.0003 | 0.0003 | 1.02 | 2 | 76 / 20 / 4 % |
| 35 | final read (to the output layer) | 1 | 1.60e-06 | 6.40e-06 | 2.56e-05 | 0.0000 | 0.0000 | 0.0000 | 2.00 | 1 | 0 / 0 / 100 % |
| 36 | logits | 1 | 5.00e-05 | 2.00e-04 | 8.00e-04 | 0.0002 | 0.0004 | 0.0008 | 2.00 | 31 | 0 / 0 / 100 % |
| 37 | MTP draft head | 1 | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0000 | 0.0000 | 0.0000 | nan | 0 | - |

Stack (central): weights' KL, then the calculation's on top, and the calculation alone against full precision
weights 0.08387; calculation on top 0.001153; calculation alone 0.003026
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

Robustness: rank at dose 0.002 (1 = needs accuracy most), central and each input at its low and high end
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
dswap 6e-05: alone-total 0.000805/0.00228/0.00724, weights 0.0733, calc alone 0.00122, calc on weights 0.00114
dswap 0.0006: alone-total 0.00503/0.0107/0.0241, weights 0.0772, calc alone 0.0019, calc on weights 0.00115
dswap 0.005: alone-total 0.0394/0.0795/0.162, weights 0.11, calc alone 0.00742, calc on weights 0.00117
