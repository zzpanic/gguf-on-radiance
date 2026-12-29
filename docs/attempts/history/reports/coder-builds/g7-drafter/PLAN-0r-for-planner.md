# Proposed plan.md section 0r, for the planner to merge (the drafter thread does not edit plan.md)

## 0r. Cheaper drafting per accepted token (drafter thread, 14 Dec ~15:30 Brisbane)

The maintainer, 14 Dec: a drafter "with less expensive acceptance - so it is actually faster overall". Plan only; full
table, estimates and checks in `coder-builds/g7-drafter/DRAFT-COST-PLAN.md`. Against B19.h3 + HC1 (18.7 ms code):
drafting costs about 4.4 ms a step [e] for 0.65-0.82 accepted tokens; 1 ms off that cost is +5.6 %.

Where it goes [e, from 0b and 0e]: the second verify row's experts ~2.1 ms; the MTP block's own pass 1.5-2.0 ms,
never split out (it sits in 0e's unrelayed "rest"); the second logits row 0.3; the 2-bit draft head 0.29.

| # | Option | Gain [g] | Effort | Output |
|---|---|---|---|---|
| D0 | Depth-0 and depth-1 profiles on the new base, MTP rows tagged, plus a router dump | Ranks the rest | S | n/a |
| D1 | Fewer experts (4-6 of 10) in the draft pass only | 0.2-0.6 ms | S | Same |
| D2 | MTP block on the plugin's int8 + hold rows (re-encoded drafter), small ops folded | 0.5-1.2 ms | M-L | Same |
| D3 | Second logits row nearly free (with QA1 / Q6.2) | 0.2-0.3 ms | M | Same if order kept |
| D4 | Experts both verify rows pick, read once | 0-0.8 ms | M | Same if order kept |
| D5 | Draft head over a ~32K-token shortlist, rescored | 0.2 ms | M | Same |
| D6 | History lookup capped at one draft (`draft-suffix-max: 1`) | Copy turns only; up to 1.5 ms there | S | Same (2 rows) |
| D7 | h2c / h2s / hx and `Q4G_DRAFT_RERANK=1` (built) | +0-3 points | Done | Same |
| D8 | Retrain the MTP layer on the Coder | +3-8 points | L | Same |

Out: depth 2+, trees and several candidates (3+ rows change the output, G8); a per-step confidence gate (needs a
Radiance change; depth-0 steps also change the long output).

Order: D0 first; D7 and D6 in today's last round on the new base; then D1, D3 (with QA1), D2 if D0 shows the MTP
block at 1 ms or more; D4 by overlap; D5; D8 only on the maintainer's word. Together D1-D5 could cut 1-2.5 ms (+5-13 %).
This supersedes 0q's QB1-QB4 rows for the drafter; QB5 is D8.
