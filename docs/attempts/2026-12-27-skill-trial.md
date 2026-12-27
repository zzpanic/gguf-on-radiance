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
