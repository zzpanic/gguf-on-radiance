# 27 December 2026: the accuracy method tried on the Coder, from the exact kernels up

The maintainer's request: apply the `inference-accuracy` method to Flash-Next Coder as if nothing had been chosen yet, starting from the exact kernels, and compare what it picks with the set we ship. It is the method's first trial on a real job.
It isn't blind: whoever runs it knows the shipped set. So the predictions below were written and committed before the first run.

## Predictions, before any run

Outcome: Written first; compared with the results in the next section

**Terms.** Fixed: the pack's weights, `i8` KV. Reference: the exact kernels, no drafting, one request. Text: WikiText-2, 32,000 forced steps, and the long sessions. Budget: not set by the maintainer; tried at KL 0.002, 0.004 and 0.006.
Harmless changes spread over 0.0013, so nothing smaller is told apart.

**Speed.** The exact kernels' step has never been traced. Predicted from the switches' single results: about 19 ms with one request, against 13.8 for B fastest.

| Lever, on top of the exact kernels | Where | Error | Predicted KL | From | Predicted time saved, ms |
|---|---|---|---|---|---|
| sums on pairs of values (`FACT`, `IQ4DOT`, `LOGITS`) | dense rows, output layer | last bits | none told apart | a change of order | 1.0 to 1.5 |
| int8 inputs, experts | experts | 0.5 to 0.9 % | 0.0005 | the experts' law | 2 to 3 |
| int8 inputs, dense rows | nine places | 0.5 to 0.7 % | 0.0010 | the dense law | 0.5 |
| 8-bit weights, hyper-connections | reading the stream | 2.7 % | 0.0060 | the hyper-connections' law, past its largest dose | 0.6 |
| f16 state, linear attention | state update | 0.02 % | 0.0007 | theory only | 0.3 |
| int8 inputs, router | router | 0.6 % | 0.0058 | the router's law | under 0.2 |
| n-gram scales in RAM | n-gram wait | none | 0 | same bits | 0.4 |

**What the method should pick, by these:** the same-bits scales, the pair sums and the int8 experts at any budget; the int8 dense rows and the f16 state from 0.004; the 8-bit hyper-connections at none of the three; the router never.
**Where that would differ from what we ship:** the 8-bit hyper-connections, which we ship at a measured 0.0027. The law says twice that. If the real rounding is cheaper than noise of its size, the method's step 4 (score the real rounding, not the law) is what has to catch it.

## What the traces said

Outcome: From the exact kernels the method reaches the set we ship, once it prices real options instead of steps. 20.1 ms of kernel time a step comes down to 12.6

One request, 1,000 tokens of context, one build, 60 steps a trace; the exact kernels first and last. Kernel time leaves out the time with no kernel running, which moved by up to 0.7 ms between traces for no reason of the kernels'.

| Set | Kernel time a step, ms | Nothing running, ms |
|---|---|---|
| exact kernels, first and last | 20.07, 20.09 | 0.31, 0.46 |
| sums on pairs of values | 18.12 | 1.01 |
| everything we ship | 12.58 | 0.87 |

| Option, over the best no-cost form | ms saved | KL, WikiText-2 | KL a ms | Predicted ms, KL |
|---|---|---|---|---|
| sums on pairs of values | 1.95 | not told apart | | 1.0 to 1.5, none |
| write folded into the read (`G4R_HC=4`) | 0.19 | the same bits | | not predicted |
| 8-bit inputs, experts | 4.42 | 0.0004 | 0.0001 | 2 to 3, 0.0005 |
| 8-bit inputs, dense rows | 0.47 | 0.0008 | 0.0017 | 0.5, 0.0010 |
| f16 state, linear attention | 0.16 | about nothing; 0.0020 in long sessions | 0.013 in long sessions | 0.3, 0.0007 |
| 8-bit weights, hyper-connections | 0.61 | 0.0027 | 0.0044 | 0.6, 0.0060 |
| 8-bit inputs, router | 0.19 at most | 0.0058, from its law, not scored | 0.03 | under 0.2, 0.0058 |

- **What it picks:** at a budget of KL 0.002, everything but the 8-bit hyper-connections and the router. From just above 0.004, exactly the shipped set. The router stays exact at any of them.
- The options' times add up to 7.8 ms, against 7.5 measured with all of them on.
- **Two wrong turns, both now fixed in the method.** It called the hyper-connections finished, since they were already under their floor: fewer bytes lower the floor. And it rejected the linear attention's state at an 8-bit price, where the option was f16.
- The theory's price for the 8-bit hyper-connections was twice the measured one. Scoring the real rounding is what catches that.
- **Not blind:** the shipped set was known. The experts' and dense rows' times come from the 26 December traces of the same kernels, the KL figures from stored runs. The order of sums is inside the experts' 0.0004.

## Each kernel at each step, first time on the card

Outcome: The exact and pair-sum forms add no error anywhere. The 8-bit form's error is 0.2 to 1.9 % by step, and the steps' prices add up to the whole model's score. At the two output steps 8 bits cost most and save nothing seen

`tools/tolerance.sh`: 396 places recorded from the served model, 64 weight rows each, against a sum in double precision. A planted 3 % error was read back at all 12 steps.

| Step | 8-bit form's error | Price, KL | Time 8 bits save, one request, ms |
|---|---|---|---|
| linear attention: qkv | 0.31 % | 0.00009 | 0.22 |
| linear attention: gate | 0.18 % | 0.00001 | 0.08 |
| **linear attention: output** | **0.93 %** | **0.00032** | **0.01** |
| attention: q and gate | 0.22 % | 0.00002 | 0.11 |
| attention: k, v | 0.21, 0.39 % | 0.00003 | 0 |
| **attention: output** | **1.92 %** | **0.00023** | **-0.01** |
| shared expert: gate and up | 0.31 % | 0.00006 | 0 |
| experts: gate and up | 0.41 % | 0.00015 | 3.4 |
| experts: down | 0.85 % | 0.00032 | 1.0 |

- **The prices add up to 0.0012;** the whole model scored 0.0012 for the same shortcuts. Two separate routes, though the second is no better known than the harmless spread, 0.0013.
- **A candidate for the next build: 8-bit dense inputs only at qkv, gate and q.** With one request no time was saved at the other five steps, and they are 84 % of the dense rows' price, the two outputs alone 72 %. Exact there would win back about 0.0006 KL, too little for a score
  to show. First check two requests at once: the times above compare traces of two builds. It needs a switch by step.
- The down step's inputs are the product of two others, so they have outliers, and one outlier sets the scale for its 32 neighbours. That may be why it and the outputs are worst. Not tested.
- **Not measured here:** the hyper-connections, the router and the linear attention's state (Radiance's kernels).
- **It took three goes, each a fault of the tool:** it waited for a close call a server never makes, took a row's values for its bytes, and took the down step's 20 input rows for a prompt. The CPU test had passed all three, because its made-up model did what the tool
  expected and not what the engine does. The test now uses the engine's shapes, and the bench stops when its exact answer is no number.

## 8-bit dense inputs only where they pay (27 Dec)

Outcome: Five dense steps exact at no time lost: level with one request, 0.12 ms a step faster with two. Their error is gone at each step; the whole model's score is still to come

The maintainer's decision: the five dense steps where 8 bits bought nothing seen go back to the exact form. **The switch:** `G4R_GV_I8_WIDE=1`, 8-bit inputs only at layers with more outputs than inputs: qkv, gate and q. By shape, as one kernel choice; no new kernel.

**A correction first.** "No time saved" at the five held for one request only. Benched on the finished build, us a launch, exact pairs then 8 bits:

| | 1 row | 2 rows | 3 rows | 4 rows |
|---|---|---|---|---|
| outputs, 2560 x 6144, `q6_K` | 26.7, 25.6 | 27.6, 26.6 | 41.3, 29.0 | 43.9, 32.7 |
| outputs, `q4_K` | 20.4, 18.7 | 24.6, 21.0 | 34.9, 22.1 | 39.7, 29.1 |
| shared expert, 640 x 2560, `q6_K` | 7.8, 6.7 | 9.0, 7.1 | 9.9, 7.6 | 10.7, 9.7 |
| K and V, 512 x 2560, `q6_K` | 6.9, 6.2 | 8.5, 6.5 | 9.1, 6.8 | 10.1, 8.1 |

Two requests with a draft each make steps of three and four rows. There the exact form was the general one, not one built for the row count.
**`G4R_GV_TIGHT=2 G4R_GV_TIGHT_RPW=1` is that form, and it wins** ([25 December's bench](2026-12-24-kernel-push.md#the-run-25-dec) saw nothing on the K-quants, because the 8-bit form was taking their rows)**:** the same bits in all 20 cases, us a launch:

| Exact pairs | 3 rows: general, built for it | 4 rows: general, built for it |
|---|---|---|
| `q6_K` 2560 x 6144 | 41.7, 33.4 | 44.3, 36.1 |
| `q5_K` 2560 x 6144 | 37.4, 28.9 | 40.9, 32.8 |
| `q4_K` 2560 x 6144 | 35.3, 27.4 | 40.4, 30.7 |
| `iq4_xs` 6144 x 2560 | 27.7, 23.7 | 33.8, 28.0 |
| `q6_K` 10240 x 2560 | 50.5, 47.4 | 55.8, 50.6 |
| `iq4_nl` 2560 x 640 | 7.7, 6.7 | 8.3, 7.1 |
| 640 and 512 x 2560 | 9.3 to 10.2, 7.9 to 9.4 | 9.9 to 11.1, 8.7 to 10.7 |

One weight row a wave (`TIGHT=2` alone) loses to two at `iq4_nl` and `iq4_xs`, and wins by 4 % only at `q6_K` 10240 x 2560 at three rows.

**Predicted, before the served run:** one request 0 to 0.15 ms a step slower (0 to 1 %); two requests 0.1 to 0.3 ms faster than now, the built-for-it form paying for the exact steps and more; KL 0.0033 against 0.0039, which the run can't tell apart.

**Measured, served,** 27 December, three boots an arm, 1,000 tokens, ms a step:

| Arm | One request | Two requests |
|---|---|---|
| as served now | 12.82 | 17.85 |
| `TIGHT=2`, `TIGHT_RPW=1` | 12.83, the same text | 17.63, the same text |
| those and `I8_WIDE=1` | 12.76 | 17.73 |

- As predicted with two requests, better than predicted with one. The new kernels alone save 0.22 ms with two; making the five steps exact gives back 0.10 of it.
- With the switches off the new build's bits are the finished build's in 30 of 30 cases.
- **By step** (the kernel check, 12 places, a planted 3 % error read back at all of them): no error beyond the last rounding at the five steps, the other three as before. The prices add up to KL 0.0006, against 0.0012.
- Tokens a second with one request read 147 against 149: the text differs and fewer of its drafts were accepted (232 of 267, against 237 of 262). One text says nothing about acceptance.
