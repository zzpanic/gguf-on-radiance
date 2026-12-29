# Kernel push (24 Dec 2026): what is here

From the private repository's branch `claude/project-thread-w5umff` (Radiance 2.13 branch, with the shortcut and injection branches merged in).

| File | What |
|---|---|
| `plan-and-ranked-list.md` | the record: every candidate ranked against its part's gap, where to spend the loss, the PC run plan with expected results (a copy of `docs/attempts/2026-12-24-kernel-push.md`) |
| `inventory.md` | `docs/SHORTCUTS.md` with the statuses this push changed (also copied over `../shortcuts/inventory.md`) |
| `allocation-one-request.md`, `allocation-two-requests.md` | `tools/inject/budget.py allocate`: ms saved per 0.001 KL, and the two budgets filled. Calculated |
| `swmmac_bench.cpp` | the SWMMAC card bench: layout probe, bits (bf16 and int8) and speed at 1-8 token rows. Standalone, for the drafting task to reuse; build line at its top |

Nothing here has run on a card. The kernels compiled in the cloud with `tools/devcc.sh` (clang 20, stand-in Radiance headers); `qwen4exp_gguf.cpp`'s one change and `g4r_ngram.h` did not compile here.

For the drafting task: SWMMAC can't keep today's dense bits (another order of sums); the int8 form is exact against an int8 dot form. By the bench kernels' instruction counts it
breaks even near 4 token rows and wins at 8 (0.42 of the dot path's instructions), so it is for depth 3 with two requests. `G4R_GV_UNI` (same bits) cuts q6_K's loop at 3+ token rows
from 1,131 instructions to 270, which is also verify-row cost.
