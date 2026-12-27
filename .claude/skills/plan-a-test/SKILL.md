---
name: plan-a-test
description: Decide before a bench, served A/B or accuracy run whether it is worth running, how many samples it needs, and when to stop. Use before queueing anything on the card, when a result is close to the noise, or when tempted to repeat a run until it is certain.
---

# Plan a test

Certainty is not for sale. Match the evidence to what a wrong answer would cost.

0. **Is the answer on disk?** Look through the stored runs first. An arm with the same settings repeats bit for bit, so running it again is no new evidence: change the text or the kind of control.
1. **What would change?** Write down the decision and the result that would flip it. If every likely result leads to the same action, don't run it.
2. **How big is the effect, at most?** Work it out for each pack first. Under 0.1 ms a step: don't chase it alone (`docs/OPTIMISING.md`, rule 10).
3. **Can this test see it?** Take the spread between repeats from the last run of the same kind. For two arms, the runs an arm needs are about
   16 x (standard deviation / effect)^2, and never fewer than three. Too many: find a steadier measure, a pack where the effect is larger, or drop the question.

   | Test | Sees, as measured on 24 December |
   |---|---|
   | `tests/form_bench.sh` | about 1 % of one kernel, in a minute |
   | served, one request, three boots | 0.1 ms a step |
   | served, two requests, three boots | about 1 ms; 0.4 ms takes some 30 boots |
   | one forced text of 32,000 steps, against harmless changes of different kinds (corrected 27 Dec) | mean KL 0.0013; a typical step about 40 % further |
   | `tools/ab/accuracy.sh`, 132 texts, typical step | a fifth more than a harmless change |
   | the same, mean KL | 0.002; 0.001 takes 500 to 1,000 texts |

4. **Pick the evidence:**

   | Decision | Enough |
   |---|---|
   | worth a closer look | the quick bench |
   | same bits, faster | equal checksums, and three served boots with a gain beyond the spread |
   | rounds a little, easy to undo | one accuracy run |
   | a default in a release | all of these, long texts, and some real tasks |

5. **Fix the number of runs before starting.** Adding runs until the answer looks right finds effects that aren't there.
6. **Small exact gains go together:** several forms with the same bits can be served as one arm. Forms that round are tested one at a time.
7. **Stop** when the decision is made, when the effect is below what the test can see, or after three misses in a row. A form that didn't win when served comes out of the code.
8. **Report** the difference, its spread, the number of runs, and the smallest difference the run could have shown. "No difference seen" means no more than that.
