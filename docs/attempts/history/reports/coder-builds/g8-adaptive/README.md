# G8 / B12: adaptive MTP depth in Radiance 2.9.0 (read only)

Written 13 Dec 2026 (Brisbane) in the cloud. Nothing here ran on the GPU, and no serve config was changed.

## Answer

**Yes, Radiance 2.9.0 has adaptive depth as plain settings, with no patch. But neither form can be
byte-identical to the depth-1 reference in a way that is worth anything, so B12 is close to a no.**

There are two forms, both settings in the serve yaml:

| Setting | What it chooses | At temperature 0 (every reference run) | Verdict |
|---|---|---|---|
| `draft-depth: adaptive` (with `draft-depth-stop`, `-min`, `-max`, `-lag`, `-stat`) | Inside each step, stops the MTP chain when the head's own confidence falls below 0.85 | **Does nothing adaptive.** A greedy row has no sampling law, so it is "lawless" and always drafts min(3, max) | Out. At max 1 it is plain depth 1; at max 2-3 it is fixed depth 3 (77.6 code in the 13 Dec sweep), and not byte-identical |
| `draft-window: adaptive` (+ `draft-depth0: on`) | Across steps, per sequence, from measured acceptance by position and measured step times; with `draft-depth0` it may also choose depth 0 | Works at temperature 0 | Only depth 0 or 1 can keep today's kernels' sums (see below), and depth 0 differs from depth 1 on the long prompt. One optional test below |

`num-speculative-tokens: auto` is neither: it is the plugin's fixed default depth, 3
(`plugins/qwen4exp_gguf/qwen4exp_gguf.cpp`, `probe()`), which is why auto ran exactly like depth 3.

## Why byte-identity rules most of it out

- In the 13 Dec sweep, depth 2 and 3 (without the int8 cap, which is out) differ from depth 0 even on the short prompts,
  and depth 1 matches depth 0 there. So any step at depth 2 or 3 can change the text against the depth-1
  reference. Any adaptive form whose ceiling is above 1 is out under the maintainer's rule.
- That leaves a ceiling of 1, where the only choice is depth 0 or 1. Depth 0 and depth 1 match on the three
  short prompts but differ on the long prompt from character 279. A run that mixes them computes some tokens
  at one row where the reference had two, so it may differ there too. Only the host can tell; it is more likely
  to fail than pass on the long prompt.
- Radiance says the same in `core/sched/draft.h`: at temperature 0 the text matches "as far as the logits do,
  and a verify row's logits are computed at an M that moves with the window".
- `draft-depth: adaptive` also forces `draft-coupling: on`. Greedy tokens are unchanged by coupling
  (PR 271's author reports identical greedy traces), but sampled requests with a fixed seed no longer
  reproduce, so it could never be checked byte for byte on sampled text either.

## How much it could be worth [g]

Depth 0 pays only where the first draft's acceptance is below about 30 %: a depth-1 step is 20.2 ms against 15.3 ms
for depth 0, so depth 1 wins whenever (1 + a) / 20.2 > 1 / 15.3, i.e. a > 0.32 (less 2 % for Radiance's hysteresis).
Acceptance at depth 1 averages 63 % (prose) to 81 % (tool). So the gain is likely about 0 on code and tool and
0-3 % on prose, less the depth-1 probe steps it runs while at depth 0. That is below the plan's 0-0.8 ms guess.

## Optional host test (one switch line in the G9 sitting, ~10 min)

Only if the sitting has time at the end. No build, no Radiance patch, and the served `serve/coder-mtp.yaml` stays
as it is: the test serves a copy under `build/g9/`.

1. Make the config copy, from the repo root on llama:
   ```
   cp serve/coder-mtp.yaml build/g9/coder-mtp-g8-window.yaml
   printf '    draft-window: adaptive\n    draft-depth0: on\n' >> build/g9/coder-mtp-g8-window.yaml
   tail -4 build/g9/coder-mtp-g8-window.yaml   # the two keys sit under the Coder's model entry, 4 spaces in
   ```
   (`num-speculative-tokens: 1` stays, so the window can only be 0 or 1.)
2. Add this line at the end of `g9-host/switches.conf`. The env is a dummy (the sitting needs `-e NAME=VALUE`, and
   nothing reads `G8_WINDOW`); the config copy is what changes:
   ```
   B12          | -e G8_WINDOW=1          | none                                         | G8    | build/g9/coder-mtp-g8-window.yaml | adaptive window, may choose depth 0
   ```
   The stacked run (step 6) uses the main config, so B12 is never really stacked; read it from its own row.
3. In `build/g9/<out>/B12/serve.log`, check that these two startup lines appear, or the settings were not read:
   `draft depth 0: a step drafts nothing ...` and `--draft-depth0 on: the adaptive window may choose depth 0 ...`.

**Keep it only if** all outputs match H0 byte for byte (the sitting's normal gate) and it is at least 0.5 % faster
on some prompt and not slower on any. I expect it to fail the long prompt or show no gain; if so, B12 is closed.

## Not worth a test

- `draft-depth: adaptive` at any ceiling: at temperature 0 it is a fixed depth (above).
- `draft-window: adaptive` with `num-speculative-tokens` 2 or 3: it mixes in depths that change the output.
- `draft-depth-load`, `draft-depth-lawless`, `draft-verify block/traversal`: for several sequences or block drafters,
  or need coupling at temperature above 0.

## Sources

- Radiance 2.9.0 source, read from a GitHub fork whose first commit is a copy of upstream `acd90986` (the tag
  `v2.9.0` there). Codeberg's git and file pages could not be reached from the cloud. The plugin's own copy of
  `arch/qwen4exp_fp8/rad_block_mtp_hc.h` matches that tree apart from the plugin's marked changes.
  - `core/sched/draft_depth.h`: the in-step rule; a greedy row is lawless and drafts `lawless` = min(3, max).
  - `core/engine_draft.cpp` (lines ~145-240): `depth_cfg_.lawless = std::min(3, depth_cfg_.max)`; needs a coupled serial head.
  - `core/config.cpp` (lines ~1152-1291, ~2063-2100): the flags, and that adaptive depth turns coupling on and refuses `draft-window adaptive`.
  - `core/sched/draft.h`, `core/sched/scheduler.cpp` (~455-495): the adaptive window and depth 0, both off by default.
  - `docs/GUIDE.md`: `draft-window` default `fixed`.
- Codeberg PR 501, "spec: --draft-depth adaptive" (merged 17 Nov 2026): "Greedy requests have no law and draft
  min(3, N)"; measured +3-4.6 % on sampled requests, 2x R9700, TP2, the author's fork.
- Codeberg PR 271 (`--draft-coupling on`): greedy tokens unchanged; fixed-seed sampled text changes.
- Docker Hub: the `radiance:2.9.0` image was pushed 10 Dec 2026, after PR 501's merge.
