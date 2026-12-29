# The drafting push: deeper drafts for the Coder

Branch `claude/project-thread-566cw8` of the private repository (from `radiance-2.13-20261223`, five commits on top of 75a7c79).
PLAN.md is a copy of the branch's `docs/attempts/2026-12-24-drafting-push.md`: the analysis, every fix, the ideas left out and the
seven runs with their expected figures. The branch's copy is the one kept up to date.

## What is on the branch

| Change | Switch | Loss | Checked |
|---|---|---|---|
| Dense and output rows built for 3 and 4 token rows | `G4R_GV_TIGHT=2` | zero (same bits) | CPU: tests/emu_check.sh, all dense types, against the served kernel and each row alone; catches a planted 0.1 % error |
| Two weight rows a wave in those forms | `G4R_GV_TIGHT_RPW=2` | zero | the same |
| Wave sums pinned against aiter #9613's compiler fault | always on | zero (no instruction) | not compiled for the card |
| DFlash2 tap on the drafter's training input | `RADIANCE_DF2_TAP=mean` | text unaffected (drafter only) | patch applies; not compiled (no Radiance headers in the cloud) |
| DFlash2 converter back from git | | | Python and shell parse; not run |
| tools/profile/depth_table.py, sunk_sums.py, tests/row_sweep.sh | | | tests/profile_test.py (made-up data); row_sweep's report on made-up data |

Compiled here: the kernels' source on the CPU (clang 18, through tests/emu_check.py), including the new launch functions. Not compiled: the
plugin with hipcc, and the qwen4exp_gguf plugin. tools/check.sh passes.

## Expected (calculated, before any run)

Depth 1 today 119 tok/s. With all fixes: depth 1 about 125, depth 2 129-133 (a2 0.61-0.70), depth 3 about 127. Depth 2 needs a2 above 0.53
with the fixes. DFlash2 needs about 2.55-2.75 tokens a step to pay. Depth 2's text differs from depth 1's in Radiance's attention: lossy, KL in run 6.
