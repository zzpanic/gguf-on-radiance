# What has been tried

Every speed idea that was tested, wins and losses alike, so nobody repeats one by accident. Search before you try something:

```bash
tools/attempts.py find "prefetch"      # every line that mentions it, with its section and outcome
```

Reopen a lost idea only for a new fact, and say which. Figures compare only within a section: the build, the Radiance version and
the settings changed between rounds. **Bold** outcomes are in the product today.

<!-- index: tools/attempts.py index -->
### [13-14 December 2026: the first kernel switches](2026-12-13-kernel-switches.md)

| Section | Outcome |
|---|---|
| [The 13 Dec sitting (build 6d6a9b2, each switch served alone against H0)](2026-12-13-kernel-switches.md#the-13-dec-sitting-build-6d6a9b2-each-switch-served-alone-against-h0) | 14 switches served alone: none kept. Folds and prefetch that add registers lost |
| [The 13 Dec second round (kernel benches, then the winners served)](2026-12-13-kernel-switches.md#the-13-dec-second-round-kernel-benches-then-the-winners-served) | iq4 early and next loads, three rows a wave, one quantise a layer: none kept |
| [The 14 Dec round (G11; built on g9-stack 3278047 and 6dd89f4)](2026-12-13-kernel-switches.md#the-14-dec-round-g11-built-on-g9-stack-3278047-and-6dd89f4) | Holding gate_up activations in registers won (`HOLD=3`, +5 %); the other forms of it, CU mode and hc grids dropped |
| [The 14 Dec drafter round (on the release 37133fd; builds 6f32943 and earlier on the drafter branch)](2026-12-13-kernel-switches.md#the-14-dec-drafter-round-on-the-release-37133fd-builds-6f32943-and-earlier-on-the-drafter-branch) | Rescoring the draft won (G7). Fewer draft experts, depth 2-3 and history lookup lost |

### [17-18 December 2026: chaining, waves and token rows](2026-12-17-chaining-and-rows.md)

| Section | Outcome |
|---|---|
| [The 17 Dec round (G10; branch g10-stack, built on the release 2.10.1 plugins)](2026-12-17-chaining-and-rows.md#the-17-dec-round-g10-branch-g10-stack-built-on-the-release-2101-plugins) | Pinned waves, scalar base pointer, wave64: level |
| [The 17-18 Dec attention, gap and chaining round (on the 2.10.1 plugins)](2026-12-17-chaining-and-rows.md#the-17-18-dec-attention-gap-and-chaining-round-on-the-2101-plugins) | One-row verify attention and chaining stock's q5_K/q6_K rows: no gain |
| [The 18 Dec round (row scaling and drafting; v0.1.1's build fd5831c)](2026-12-17-chaining-and-rows.md#the-18-dec-round-row-scaling-and-drafting-v011s-build-fd5831c) | **Draft coupling kept** (sampled 91.6 to 97.3 tok/s). Row-per-wave rules, depth 2-3 and 16-row experts lost |

### [19-20 December 2026: settings, launch tricks and long context](2026-12-19-levers.md)

| Section | Outcome |
|---|---|
| [The 19-20 Dec lever sitting (Radiance 2.10.1, plugins `fd5831c`, `-DQ4G_I8 -DQ4G_I8_MAXM=4`)](2026-12-19-levers.md#the-19-20-dec-lever-sitting-radiance-2101-plugins-fd5831c--dq4g_i8--dq4g_i8_maxm4) | **Scheduler keys removed, larger prefix cache kept.** Launch, compiler and dense-form tricks: noise |
| [Why decode slows with context](2026-12-19-levers.md#why-decode-slows-with-context) | Experts read from host RAM over the link, not slower kernels |

### [21 December 2026: the review round on Radiance 2.11.0](2026-12-21-radiance-2.11.md)

| Section | Outcome |
|---|---|
| [The 21 Dec review round (branch `claude/project-thread-3gb117`, built on Radiance 2.11.0)](2026-12-21-radiance-2.11.md#the-21-dec-review-round-branch-claudeproject-thread-3gb117-built-on-radiance-2110) | Steps 0-2 of the worklist. **Served results of steps 3-4 are void** (capped card; see the review in the next file) |
| [Step 1's table](2026-12-21-radiance-2.11.md#step-1s-table) | Superseded: rows 1 and 5 are wrong. Use the corrected table in the next file |
| [Step 2's trace (unchained, 21 Dec night)](2026-12-21-radiance-2.11.md#step-2s-trace-unchained-21-dec-night) | Where a long-context step goes, unchained |
| [Step 2.4's A/B (settings, interleaved, 21 Dec night)](2026-12-21-radiance-2.11.md#step-24s-ab-settings-interleaved-21-dec-night) | `expert-profile` won at every depth on 2.11.0; draft experts in host RAM lost badly |
| [Step 2.3 counters (21 Dec night)](2026-12-21-radiance-2.11.md#step-23-counters-21-dec-night) | No expert is read in place from the host; the PMC route deadlocks a served device |
| [Step 3: dense rows in 16-wave blocks, `G4R_GV_W16=1` (21 Dec night)](2026-12-21-radiance-2.11.md#step-3-dense-rows-in-16-wave-blocks-g4r_gv_w161-21-dec-night) | Bench wins; its served result is void (capped card). Redone on 2.12.0 |

### [22 December 2026: Radiance 2.12.0](2026-12-22-radiance-2.12.md)

| Section | Outcome |
|---|---|
| [Review of the 2.11.0 run, steps 0-5 (22 Dec), before the move to 2.12.0](2026-12-22-radiance-2.12.md#review-of-the-2110-run-steps-0-5-22-dec-before-the-move-to-2120) | The card had been capped at a quarter of its bandwidth since 21 Dec, 22:07 |
| [Step 0 on 2.12.0 (22 Dec)](2026-12-22-radiance-2.12.md#step-0-on-2120-22-dec) | **Pass:** same text and speed as v0.1.4 |
| [Step 1's table, corrected (22 Dec)](2026-12-22-radiance-2.12.md#step-1s-table-corrected-22-dec) | Where a step goes and its floor; the largest gap was stock's q5_K/q6_K dense rows |
| [Step 3 on 2.12.0: the dense rows' switches (22 Dec)](2026-12-22-radiance-2.12.md#step-3-on-2120-the-dense-rows-switches-22-dec) | `K56` with `W16`: 1.4 % a step together, neither alone |
| [Wide dense rows staged whole: lost (22 Dec)](2026-12-22-radiance-2.12.md#wide-dense-rows-staged-whole-lost-22-dec) | Lost |
| [K-quant dense rows with the scale applied once: `G4R_GV_FACT` (22 Dec)](2026-12-22-radiance-2.12.md#k-quant-dense-rows-with-the-scale-applied-once-g4r_gv_fact-22-dec) | **`FACT=2` kept:** about 1 ms a step, no measurable KL loss |
| [`hc` research before any code (22 Dec)](2026-12-22-radiance-2.12.md#hc-research-before-any-code-22-dec) | Reading only; it found that stock 2.12.0 already had better kernels |
| [iq4 dot rows, expert profile, and both with 16 waves, served (22 Dec)](2026-12-22-radiance-2.12.md#iq4-dot-rows-expert-profile-and-both-with-16-waves-served-22-dec) | **`IQ4DOT` kept** (default); the profile and `W16` are not decided |
| [`hc`: Radiance 2.12.0's own kernels replace ours (22 Dec)](2026-12-22-radiance-2.12.md#hc-radiance-2120s-own-kernels-replace-ours-22-dec) | **Stock's hc kept:** 0.5 ms at 1K, 1.0 at 128K |
| [Registers and waves across every kernel (22 Dec, static)](2026-12-22-radiance-2.12.md#registers-and-waves-across-every-kernel-22-dec-static) | Which kernels are near a wave step; leads only |
| [KL of stock's hc and of the iq4 dot rows (22 Dec)](2026-12-22-radiance-2.12.md#kl-of-stocks-hc-and-of-the-iq4-dot-rows-22-dec) | No measurable loss from either |
| [Headroom, stock's hc and every accepted dense form plus `W16` and an expert profile (22 Dec, traced)](2026-12-22-radiance-2.12.md#headroom-stocks-hc-and-every-accepted-dense-form-plus-w16-and-an-expert-profile-22-dec-traced) | The current ceiling table; two waits a median hides (n-gram rows, slow first steps after a long prompt) |
| [radisa over the whole plugin (22 Dec)](2026-12-22-radiance-2.12.md#radisa-over-the-whole-plugin-22-dec) | No errors; every warning explained |
| [Hardware counters: the kernels wait for memory, not arithmetic (22 Dec)](2026-12-22-radiance-2.12.md#hardware-counters-the-kernels-wait-for-memory-not-arithmetic-22-dec) | Memory units 71-89 % busy, arithmetic 23-36 % |
| [Every dense launch costs about 5-6 us before it moves a byte (22 Dec, unchained trace)](2026-12-22-radiance-2.12.md#every-dense-launch-costs-about-5-6-us-before-it-moves-a-byte-22-dec-unchained-trace) | Fixed 5-6 us a launch, about 1.5 ms a step; two untried ideas |
| [IQ3_XXS experts: ours against Radiance's int8 kernel (22 Dec)](2026-12-22-radiance-2.12.md#iq3_xxs-experts-ours-against-radiances-int8-kernel-22-dec) | **Ours kept:** about 0.9 ms a step faster at 128K and with two requests, level at 1K |

### [Earlier write-offs, and tests that could not measure](earlier-write-offs.md)

| Section | Outcome |
|---|---|
| [Earlier write-offs](earlier-write-offs.md#earlier-write-offs) | Drafters, fused MoE, spill fixes, host pool sizes: dropped |
| [Tests that couldn't measure](earlier-write-offs.md#tests-that-couldnt-measure) | Cache counters at the `manual` level; since settled |
<!-- end index -->

## Also here

- `patches/`: code that never merged, so a lost idea can be rebuilt.
- [REVIEW-2026-12-21-coder.md](REVIEW-2026-12-21-coder.md): candidates from reading the code, ranked. Its worklist, with how each is
  measured: [WORKLIST-2026-12-21-coder.md](WORKLIST-2026-12-21-coder.md).
- `history/`: old READMEs, release notes and the roadmap, as they stood when later ones replaced them.

Switches named here may be gone from the source: on 21 December the losing forms were taken out (`98fc050` is the last commit that
has them). `build/...` paths and "shared folder" are on the author's machine and not published. "Patrick" is the maintainer.

## Adding an entry

Add a `##` section to the current round's file, or start a new file, `YYYY-MM-DD-subject.md`. Its first line is
`Outcome: ` and one sentence that makes sense on its own. Then: the idea, its switch, the build and the reference it was compared
with, the result with its spread, and why it was kept or dropped. Run `tools/attempts.py index`; `tools/check.sh` fails if the
index is stale. Code that isn't on a published branch goes into `patches/`.
