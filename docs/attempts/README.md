# What has been tried

Every speed idea that was tested, wins and losses alike, so nobody repeats one by accident. Search before you try something:

```bash
tools/attempts.py find "prefetch"      # every line that mentions it, with its section and outcome
```

Old sections name scripts that are gone from the tree, most from `tools/archive/`. Git still has them: `git show 61e8567:PATH`.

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

### [16-19 December 2026: several requests at once](2026-12-16-concurrency.md)

| Section | Outcome |
|---|---|
| [The limits, kernel by kernel](2026-12-16-concurrency.md#the-limits-kernel-by-kernel) | 16 token rows is where the decode kernels end; the int8 cap was host-side only and was raised |
| [Where the output changes when a second request joins](2026-12-16-concurrency.md#where-the-output-changes-when-a-second-request-joins) | The int8 rows keep their bits at any step size; attention's kernel choice and mixed steps can still change a request's text |
| [The drafter's acceptance cost](2026-12-16-concurrency.md#the-drafters-acceptance-cost) | Raising the cap keeps each request drafting as it would alone; depth stays 1 |
| [A 2-request and an 8-request step, kernel by kernel](2026-12-16-concurrency.md#a-2-request-and-an-8-request-step-kernel-by-kernel) | Two requests stay on the fast kernels; a prompt beside a decode does not. The split pass for that showed no gain |
| [Registers, LDS and the card's caches (read from the 16 Dec builds)](2026-12-16-concurrency.md#registers-lds-and-the-cards-caches-read-from-the-16-dec-builds) | Raising the row cap changes no served kernel and spills nothing |
| [Deeper drafts for one request](2026-12-16-concurrency.md#deeper-drafts-for-one-request) | The higher cap makes depth 2-3 neither faster nor the same text |
| [Where more rows stop paying (estimate)](2026-12-16-concurrency.md#where-more-rows-stop-paying-estimate) | Estimates, too high from two requests up; the measured column is next to them |
| [Measured: two slots, 16 Dec 2026](2026-12-16-concurrency.md#measured-two-slots-16-dec-2026) | **Two slots kept:** 119 tok/s in total against 88 for one (v0.1.1 improved both since) |
| [Three and four requests, 19 Dec 2026](2026-12-16-concurrency.md#three-and-four-requests-19-dec-2026) | 158-160 tok/s in total at four, 15-18 % over two, with half the context |
| [The elastic KV pool: two full-length requests](2026-12-16-concurrency.md#the-elastic-kv-pool-two-full-length-requests) | **Kept:** a 512K-token pool, an 8 GiB host pool and a 7 GiB prefix cache |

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

### [21 December 2026: NemoChonk-Nano IQ2_XS](2026-12-21-nemochonk-nano.md)

| Section | Outcome |
|---|---|
| [Where it stopped](2026-12-21-nemochonk-nano.md#where-it-stopped) | Paused: its pack failed. The importer converts two `mxfp4` tensors, which is against the rules; they need a kernel |
| [The kernels at its shapes, and its ceiling](2026-12-21-nemochonk-nano.md#the-kernels-at-its-shapes-and-its-ceiling) | Expert kernels are right and near their floor; dense layers read 72 % of the bytes. About 66 tok/s expected, not measured |

### [21 December 2026: the review round on Radiance 2.11.0](2026-12-21-radiance-2.11.md)

| Section | Outcome |
|---|---|
| [The 21 Dec review round (branch `claude/project-thread-3gb117`, built on Radiance 2.11.0)](2026-12-21-radiance-2.11.md#the-21-dec-review-round-branch-claudeproject-thread-3gb117-built-on-radiance-2110) | Steps 0-2 of the worklist. **Served results of steps 3-4 are void** (capped card; see the review in the next file) |
| [Step 1's table](2026-12-21-radiance-2.11.md#step-1s-table) | Superseded: rows 1 and 5 are wrong. Use the corrected table in the next file |
| [Step 2's trace (unchained, 21 Dec night)](2026-12-21-radiance-2.11.md#step-2s-trace-unchained-21-dec-night) | Where a long-context step goes, unchained |
| [Step 2.4's A/B (settings, interleaved, 21 Dec night)](2026-12-21-radiance-2.11.md#step-24s-ab-settings-interleaved-21-dec-night) | `expert-profile` won at every depth on 2.11.0; draft experts in host RAM lost badly |
| [Step 2.3 counters (21 Dec night)](2026-12-21-radiance-2.11.md#step-23-counters-21-dec-night) | No expert is read in place from the host; the PMC route deadlocks a served device |
| [Step 3: dense rows in 16-wave blocks, `G4R_GV_W16=1` (21 Dec night)](2026-12-21-radiance-2.11.md#step-3-dense-rows-in-16-wave-blocks-g4r_gv_w161-21-dec-night) | Bench wins; its served result is void (capped card). Redone on 2.12.0 |
| [The Flash-Next kernels against the kernel checklist (21 Dec, from the source and the v0.1.3 build)](2026-12-21-radiance-2.11.md#the-flash-next-kernels-against-the-kernel-checklist-21-dec-from-the-source-and-the-v013-build) | Two flags: a fixed LDS variable beside the run-time region, and experts in system RAM at long context |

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
| [The two waits: `io_uring`, and prompts left out of expert placement (22 Dec)](2026-12-22-radiance-2.12.md#the-two-waits-io_uring-and-prompts-left-out-of-expert-placement-22-dec) | **`G4R_HEAT_DECODE=1` saves 3.6 ms a step at 128K (+18 % tok/s)** but costs 0.3 at 1K; `=2` (below) doesn't. `io_uring`: nothing |
| [Do more waves pay in the int8 gate and up kernels? `G4R_I8_WIDE=0` (22 Dec)](2026-12-22-radiance-2.12.md#do-more-waves-pay-in-the-int8-gate-and-up-kernels-g4r_i8_wide0-22-dec) | No: `G4R_I8_WIDE=1` stays. Fewer registers don't make up for loading the rows one at a time |
| [The new kernels, benched: `G4R_GV_DOTX`, `G4R_GV_LOGITS`, `G4R_I8_XS` (22 Dec)](2026-12-22-radiance-2.12.md#the-new-kernels-benched-g4r_gv_dotx-g4r_gv_logits-g4r_i8_xs-22-dec) | All faster at the same or lower error. **`G4R_I8_XS` later failed on KL** (below); `G4R_GV_DOTX` not served yet |
| [Prompts left out of expert placement: only their full chunks, `G4R_HEAT_DECODE=2` (22 Dec)](2026-12-22-radiance-2.12.md#prompts-left-out-of-expert-placement-only-their-full-chunks-g4r_heat_decode2-22-dec) | **`=2` keeps the gain at 128K (95-97 tok/s against 81) and costs nothing at 1K** |
| [The output layer and `iq4_xs` experts, served and scored (22 Dec)](2026-12-22-radiance-2.12.md#the-output-layer-and-iq4_xs-experts-served-and-scored-22-dec) | **`G4R_I8_XS` dropped: 0.055 KL from one layer.** `G4R_GV_LOGITS` changes no text; its speed is retested without the other |
| [Dense rows for exactly one or two token rows, early loads, and a leaner expert kernel, benched (22 Dec)](2026-12-22-radiance-2.12.md#dense-rows-for-exactly-one-or-two-token-rows-early-loads-and-a-leaner-expert-kernel-benched-22-dec) | `G4R_I8_LEAN` 10-29 % faster; `G4R_GV_TIGHT` wins on most shapes and is limited to those; early loads lost. Served test below |
| [Flash-Next's n-gram tensors in their published types (22 Dec)](2026-12-22-radiance-2.12.md#flash-nexts-n-gram-tensors-in-their-published-types-22-dec) | **`ple_key` needed no kernel; `ple_conv1d` (f16) got one, `g4r_ple_conv`:** the same bits as Radiance's on the same weights |
| [The winners served: `G4R_I8_LEAN`, `G4R_OVERLAP`, and with `G4R_GV_TIGHT` and `G4R_GV_LOGITS` (22 Dec)](2026-12-22-radiance-2.12.md#the-winners-served-g4r_i8_lean-g4r_overlap-and-with-g4r_gv_tight-and-g4r_gv_logits-22-dec) | **1.8 ms a step at 1K (10 %), 1.6 at 128K, 2.3 with two requests, the same text.** `G4R_GV_W16` on top helps two requests and costs one |
| [The v0.1.5 defaults together: the four winners with `G4R_HEAT_DECODE=2` (22 Dec)](2026-12-22-radiance-2.12.md#the-v015-defaults-together-the-four-winners-with-g4r_heat_decode2-22-dec) | **They add up: 104 tok/s at 128K, 121 at 1K, 160 with two requests.** One request's text is unchanged at every depth |
| [`G4R_GV_DOTX` on Q2_0, served and scored (22 Dec)](2026-12-22-radiance-2.12.md#g4r_gv_dotx-on-q2_0-served-and-scored-22-dec) | **On by default:** 1.8 ms a step at 1K (11 % faster), 0.9 at 128K (6 %), no measurable KL |
| [Where a 128K prompt's time goes (22 Dec, traced)](2026-12-22-radiance-2.12.md#where-a-128k-prompts-time-goes-22-dec-traced) | Experts and dense layers a third each; up to 13 % waiting |

### [23 December 2026: what an extra token row costs, and the n-gram wait](2026-12-23-rows-and-ngram.md)

| Section | Outcome |
|---|---|
| [Where an extra token row's time goes (23 Dec, from traces)](2026-12-23-rows-and-ngram.md#where-an-extra-token-rows-time-goes-23-dec-from-traces) | About a third is the experts' own bytes, a third is dense arithmetic with no bytes to read; about 0.9 of the 4.0 ms isn't in any trace yet |
| [What the n-gram wait is made of (23 Dec, from traces)](2026-12-23-rows-and-ngram.md#what-the-n-gram-wait-is-made-of-23-dec-from-traces) | Reading rows from the drive, not the hand-over: with the rows in RAM the wait is gone. Our served tests do read cold rows |
| [Written, not built: the scales in RAM, `G4R_NGRAM_SCALES=1` (23 Dec)](2026-12-23-rows-and-ngram.md#written-not-built-the-scales-in-ram-g4r_ngram_scales1-23-dec) | Expected 0.6 to 0.8 ms a step on text whose rows aren't in RAM, nothing on text whose rows are; costs 3 GiB of system RAM. Not built, not run |
| [Written, not built: 16-wave dense blocks from three token rows, `G4R_GV_W16=2` (23 Dec)](2026-12-23-rows-and-ngram.md#written-not-built-16-wave-dense-blocks-from-three-token-rows-g4r_gv_w162-23-dec) | Expected 0.67 ms a step with two requests (23.65 to 22.98) and no change with one. Not built, not run |
| [The runs, in order (23 Dec)](2026-12-23-rows-and-ngram.md#the-runs-in-order-23-dec) | Five steps; the first needs no build and can end the n-gram idea by itself |

### [24 December 2026: drafting two and three tokens a step](2026-12-24-drafting-push.md)

| Section | Outcome |
|---|---|
| [Where a deeper draft's extra rows go, and what can make them cheaper (24 Dec)](2026-12-24-drafting-push.md#where-a-deeper-drafts-extra-rows-go-and-what-can-make-them-cheaper-24-dec) | An extra verify row costs about 4.0 ms; exact fixes can take back about 0.6-1.3 ms of it, so depth 2 would gain 3-6 % over depth 1, not 30 % |
| [Depth 2 and 3 have never written depth 1's text (24 Dec, from records)](2026-12-24-drafting-push.md#depth-2-and-3-have-never-written-depth-1s-text-24-dec-from-records) | Greedy text at depth 2-3 differs from depth 1 in Radiance's attention, not in our kernels: a lossy change, priced by KL |
| [Dense rows built for three and four token rows: `G4R_GV_TIGHT=2`, `G4R_GV_TIGHT_RPW=1` (24 Dec)](2026-12-24-drafting-push.md#dense-rows-built-for-three-and-four-token-rows-g4r_gv_tight2-g4r_gv_tight_rpw1-24-dec) | Written, the same bits on the CPU for every dense type, catches a planted error; not built, not timed |
| [DFlash2 with the drafter's own tap: `RADIANCE_DF2_TAP=mean` (24 Dec)](2026-12-24-drafting-push.md#dflash2-with-the-drafters-own-tap-radiance_df2_tapmean-24-dec) | The tap fix is in the plugin and the converter is back; nothing built. DFlash2 pays only from about 2.75 tokens a step |
| [Wave sums pinned against a compiler that sinks them: aiter #9613 (24 Dec)](2026-12-24-drafting-push.md#wave-sums-pinned-against-a-compiler-that-sinks-them-aiter-9613-24-dec) | Written, zero loss (the same bits and instructions); a disassembly check for the pattern; not built |
| [Which depth pays: `tools/profile/depth_table.py` (24 Dec)](2026-12-24-drafting-push.md#which-depth-pays-toolsprofiledepth_tablepy-24-dec) | A tool that turns served depths, or a row-cost table and acceptance, into tokens a ms a depth and the step time each depth must reach |
| [Ideas for the extra rows not written (24 Dec)](2026-12-24-drafting-push.md#ideas-for-the-extra-rows-not-written-24-dec) | SWMMAC, launch counting, a shared prologue, several wave sums at once and passes of four were left out, each for a reason |
| [The runs, in order (24 Dec)](2026-12-24-drafting-push.md#the-runs-in-order-24-dec) | Seven steps for the PC, each with its expected figure and the result that stops it, written before any run |

### [24 December 2026: pricing each kernel's error by injection](2026-12-24-injection.md)

| Section | Outcome |
|---|---|
| [The four sets measured together, added again as excesses (24 Dec, recalculated)](2026-12-24-injection.md#the-four-sets-measured-together-added-again-as-excesses-24-dec-recalculated) | Adding each part's excess over the floor fits all four sets within 1.7 standard errors, the five int8 expert types too: "they don't add up" came from adding ratios that each carry the floor |
| [The injection runs, planned with their expected results (24 Dec, planned)](2026-12-24-injection.md#the-injection-runs-planned-with-their-expected-results-24-dec-planned) | Planned, not run: eight stages, about 90 arms of 4 minutes; every arm's expected r is below, from tools/inject/model.toml as it stood |
| [The injection runs, measured (26-27 Dec)](2026-12-24-injection.md#the-injection-runs-measured-26-27-dec) | Laws for dense layers, experts, the router and the stream. Hand predictions were 2 to 5 times too high for int8 inputs and leaning errors, 3 times too low for the router. An `i8` KV cache costs nothing seen on this text |
| [The error bars were too narrow (27 Dec)](2026-12-24-injection.md#the-error-bars-were-too-narrow-27-dec) | Harmless changes range from KL 0.0067 to 0.0079 on the forced text, and the tool left that out of its error. Costs under about 0.0013 are not told apart; the laws hold, with wider errors |
| [Theory, measurement and time, side by side (27 Dec)](2026-12-24-injection.md#theory-measurement-and-time-side-by-side-27-dec) | Nothing cheap is left to turn into 8 bits on the Coder. The theory has the structure right and the sizes wrong by 0.03 to 2 times, so each group is corrected by its measurement |

### [24 December 2026: the kernel experiment](2026-12-24-kernel-experiment.md)

| Section | Outcome |
|---|---|
| [What others changed since 20-22 December (24 Dec, read only)](2026-12-24-kernel-experiment.md#what-others-changed-since-20-22-december-24-dec-read-only) | Four leads to time here, none tested yet; pinned hot experts dropped on another project's measurement |
| [A test setup with every Coder expert on the card (24 Dec, memory plans only)](2026-12-24-kernel-experiment.md#a-test-setup-with-every-coder-expert-on-the-card-24-dec-memory-plans-only) | Every expert fits up to 96K tokens with one request; not timed yet |
| [Strata on this card and these packs (24 Dec, read only)](2026-12-24-kernel-experiment.md#strata-on-this-card-and-these-packs-24-dec-read-only) | One lead: missing experts computed by the CPU, not tested here. Its drafter norm is already ours |
| [Prompt experts: signs by arithmetic, and no weight prefetch: `G4R_WM_FORM` (24 Dec, bench)](2026-12-24-kernel-experiment.md#prompt-experts-signs-by-arithmetic-and-no-weight-prefetch-g4r_wm_form-24-dec-bench) | Signs without the table lost (+7 % on `iq2_s`); no prefetch won 2-4 %. Not served yet; its switch is now `G4R_WM_PREFETCH=0` |
| [A build of one weight type: `tests/quick.sh` (24 Dec)](2026-12-24-kernel-experiment.md#a-build-of-one-weight-type-testsquicksh-24-dec) | 81 s in place of about 40 minutes, same checksums |
| [Expert decode kernels, all types, in their served form (24 Dec, bench)](2026-12-24-kernel-experiment.md#expert-decode-kernels-all-types-in-their-served-form-24-dec-bench) | The types with a lookup table were held back by arithmetic, not by memory; `G4R_I8_BITS` takes back much of it |
| [Which calculation loses accuracy (24 Dec)](2026-12-24-kernel-experiment.md#which-calculation-loses-accuracy-24-dec) | Against a harmless change, a typical step moves 1.1 times as far with the dense pair forms, 1.2 with int8 experts, **3.8 with the `i8` KV cache** and 13 with `i4r`; `i8` doesn't get worse up to 28K |
| [How much accuracy may be spent: what is published (24 Dec, read only)](2026-12-24-kernel-experiment.md#how-much-accuracy-may-be-spent-what-is-published-24-dec-read-only) | No fixed limit exists; measure this model's own noise floor and judge shortcuts against it ([KL.md](../KL.md#how-much-may-a-faster-kernel-cost)) |
| [Expert weights signed by a byte permute: `G4R_I8_BITS` (24 Dec)](2026-12-24-kernel-experiment.md#expert-weights-signed-by-a-byte-permute-g4r_i8_bits-24-dec) | 2-21 % faster at two token rows on the bench, on all six table types, the same bits. **Served on the Coder: nothing with one request; 0.8 ms (3 %) faster with two, but the control varied by more** |
| [Is the card held back by power? (24 Dec)](2026-12-24-kernel-experiment.md#is-the-card-held-back-by-power-24-dec) | On prompts yes: it sits at its 300 W limit, so less arithmetic should also raise the clock; while decoding it is close to the limit too |
| [One kernel's shortcut at a time (24 Dec)](2026-12-24-kernel-experiment.md#one-kernels-shortcut-at-a-time-24-dec) | No kernel stands out; five int8 expert types at 0.7 to 1.1 times the harmless change make 1.2 together, so they don't add up: it looks like a trigger |
| [Int8 dense rows: `G4R_GV_I8` (24 Dec)](2026-12-24-kernel-experiment.md#int8-dense-rows-g4r_gv_i8-24-dec) | **Won when served: 0.47 ms a step (3 %) with one request, 1.2 ms (6 %) with two.** KL 1.16 times a harmless change on two long texts. Off until its limit is settled and WikiText is scored |
| [WikiText-2 on the real kernels (24 Dec)](2026-12-24-kernel-experiment.md#wikitext-2-on-the-real-kernels-24-dec) | Served kernels 0.0004 KL above harmless changes, with int8 dense rows 0.0012; perplexity the same for both. An error made on purpose shows in both |
| [The 27B's KV formats against the original's recording (24 Dec)](2026-12-24-kernel-experiment.md#the-27bs-kv-formats-against-the-originals-recording-24-dec) | `i8` KV costs nothing that shows, `i6r` very little, `i4r` about half as much again as the pack itself; the kernel control was void |
| [The live kernels against Radiance's reference (24 Dec)](2026-12-24-kernel-experiment.md#the-live-kernels-against-radiances-reference-24-dec) | On a prompt the largest calculation error is in Radiance's linear attention (0.6-0.9 %), the prompt form that solves 64 tokens at a time; our kernels are within about one step of bf16 |
| [One long text forced on every version (24 Dec)](2026-12-24-kernel-experiment.md#one-long-text-forced-on-every-version-24-dec) | Int8 rounding of the dense rows is 1.16 times a harmless change on both texts and doesn't grow with length. **On ordinary text it misses the 0.002 limit by a hair (0.0021)**; the limit was set on texts where every KL is five times smaller |
| [A long reply every version writes alike (24 Dec)](2026-12-24-kernel-experiment.md#a-long-reply-every-version-writes-alike-24-dec) | No error built up over 2,755 tokens, not even a 5 % one. As a pass or fail test it is too easy: the version made bad on purpose passed |
| [Do the parts add up to the whole? (24 Dec)](2026-12-24-kernel-experiment.md#do-the-parts-add-up-to-the-whole-24-dec) | Yes for errors of 1.5 % and more: 5 % in the experts and dense layers gave KL 0.0117 where adding the parts said 0.0122. With the output layer the typical step came out higher than the sum |
| [How much error each part stands: a known error turned up (24 Dec)](2026-12-24-kernel-experiment.md#how-much-error-each-part-stands-a-known-error-turned-up-24-dec) | The output layer is by far the most sensitive, dense layers about twice the experts at 5 %; no flat part, the effect climbs from a floor |
| [Two floors for each part of a step: time and error (24 Dec)](2026-12-24-kernel-experiment.md#two-floors-for-each-part-of-a-step-time-and-error-24-dec) | The dense layers are at their error floor and about 2 ms above their time floor, so that is where to spend: int8 dense rows, never tried |
| [IQ3_S's speed bracketed, and the first shortcuts for it written (24 Dec, CPU only)](2026-12-24-kernel-experiment.md#iq3_ss-speed-bracketed-and-the-first-shortcuts-for-it-written-24-dec-cpu-only) | IQ3_S's own kernels are the Coder's; its extra 8.5 ms a step is experts copied from RAM, more than every kernel shortcut can give. `G4R_TOPK`, `G4R_ROUTE_LOG` and `G4R_I8_NLP` written, not built |
| [The Coder against the original Flash-Next (24 Dec)](2026-12-24-kernel-experiment.md#the-coder-against-the-original-flash-next-24-dec) | The Coder pack is KL 0.91 from the original on general text (0.57 on code) and IQ3_S, not pruned, 0.17. Int8 dense rows' 0.0008 is about a thousandth of the Coder's own distance |

### [24 December 2026: the kernel push, every candidate ranked, the zero-loss ones written](2026-12-24-kernel-push.md)

| Section | Outcome |
|---|---|
| [The ranked list (24 Dec, calculated)](2026-12-24-kernel-push.md#the-ranked-list-24-dec-calculated) | Realistic zero-loss gain 1-2.5 ms a step with one request (118 to about 130-140 tok/s); lossy adds about 1 ms more, most of it from two places; the budget is not what binds |
| [Where to spend the loss (24 Dec, calculated)](2026-12-24-kernel-push.md#where-to-spend-the-loss-24-dec-calculated) | Order-only and exact forms cost nothing above the floor; int8 dense inputs buy 2.9 ms a step per 0.001 KL, fewer experts 0.13-0.21: the router is the dearest place to spend |
| [The wave-sum guard (aiter #9613) (24 Dec, written)](2026-12-24-kernel-push.md#the-wave-sum-guard-aiter-9613-24-dec-written) | Every sum of ours pinned before its one-lane store, the same bits; today's compiler sinks only the last plain add, so nothing is wrong today, and now nothing can be |
| [SWMMAC at 1 to 8 token rows (24 Dec, bench written)](2026-12-24-kernel-push.md#swmmac-at-1-to-8-token-rows-24-dec-bench-written) | Lost at 1-4 token rows, wins only at 8 (the run of 25 Dec, below). It can't give today's dense bits either: bf16 SWMMAC is another order; int8 SWMMAC is exact against an int8 form |
| [The compiled instructions, read in the cloud (24 Dec, static)](2026-12-24-kernel-push.md#the-compiled-instructions-read-in-the-cloud-24-dec-static) | The ideas that needed only a listing are answered: loads and waits in the served kernels are already clean; the slow multiplies are in the forms `BITS` replaces; `gg_gemv_kernel`'s wave number was not uniform |
| [Dense rows with the token values in registers (`G4R_GV_HOLD`) (24 Dec, written)](2026-12-24-kernel-push.md#dense-rows-with-the-token-values-in-registers-g4r_gv_hold-24-dec-written) | The same bits and up to 15 % faster on the bench, nothing when served (the run of 25 Dec, below) |
| [The n-gram row cache, measured first (24 Dec, written)](2026-12-24-kernel-push.md#the-n-gram-row-cache-measured-first-24-dec-written) | `G4R_NGRAM_LOG=2` and `tools/profile/ngram_cache_sim.py` written; no cache until a served log says what it would hit |
| [The PC run plan (24 Dec, planned)](2026-12-24-kernel-push.md#the-pc-run-plan-24-dec-planned) | Steps 1 to 4 run on 25 December (the run of 25 Dec, below); the expected result of each was written before it ran |
| [The run (25 Dec)](2026-12-24-kernel-push.md#the-run-25-dec) | No single kernel form gained anything served; four exact extras together saved 0.6 ms a step with one request and 0.9 with two, and the matrix core loses below 8 token rows |

### [24 December 2026: our own kernels for the Coder's stock parts](2026-12-24-stock-kernels.md)

| Section | Outcome |
|---|---|
| [Where stock's time goes, read in its source (24 Dec, calculated)](2026-12-24-stock-kernels.md#where-stocks-time-goes-read-in-its-source-24-dec-calculated) | Hyper-connections are already at their byte floor, so only launches are left to win with the same bits; the regroup is 36 launches; the small bf16 rows are launch cost with no exact fold |
| [Two folds, same bits (`G4R_HC=4`, `G4R_GDN_RG=1`) (24 Dec, written)](2026-12-24-stock-kernels.md#two-folds-same-bits-g4r_hc4-g4r_gdn_rg1-24-dec-written) | Written and compiled for gfx1201, not run: about 100 and 36 launches fewer a step, 0.3-0.6 ms expected together (2-4 %) |
| [The small bf16 matrices (24 Dec, calculated)](2026-12-24-stock-kernels.md#the-small-bf16-matrices-24-dec-calculated) | No same-bits kernel: the gap is about 50 chained launches, and the only fold that removes one sums in another order |
| [The PC run plan (24 Dec, planned)](2026-12-24-stock-kernels.md#the-pc-run-plan-24-dec-planned) | Planned, not run: six steps, the expected result of each written before it runs |

### [25 December 2026: kernels that add no error (G4R_CR)](2026-12-25-exact-mode.md)

| Section | Outcome |
|---|---|
| [Correctly rounded decode rows: `G4R_CR` (25 Dec)](2026-12-25-exact-mode.md#correctly-rounded-decode-rows-g4r_cr-25-dec) | Written; on the CPU every output equals the exact sum in every order tried; compiled for gfx1201; not built with the SDK or run on the card |
| [`accuracy.sh`'s exact arm kept the int8 dense rows on (25 Dec)](2026-12-25-exact-mode.md#accuracyshs-exact-arm-kept-the-int8-dense-rows-on-25-dec) | Since 91f8e21 (24 Dec) its "exact" arm ran with `G4R_GV_I8=4`; fixed, and a guard stops a new served switch from staying on unclassed |
| [`G4R_CR` did nothing in the built plugin: two startup lambdas with one name (25 Dec)](2026-12-25-exact-mode.md#g4r_cr-did-nothing-in-the-built-plugin-two-startup-lambdas-with-one-name-25-dec) | Found on the PC; cause confirmed in the cloud: clang names lambdas afresh in each reopened anonymous namespace; G4R_CR now read by a named function, with two checks |
| [The run plan for the PC](2026-12-25-exact-mode.md#the-run-plan-for-the-pc) | Written; not run |

### [25 December 2026: launch sizes and masked loads, the two leads of the run plan's listing read](2026-12-25-launch-and-loads.md)

| Section | Outcome |
|---|---|
| [Dense launches padded off a multiple of 2,048 waves: `G4R_GV_PAD` (25 Dec, written)](2026-12-25-launch-and-loads.md#dense-launches-padded-off-a-multiple-of-2048-waves-g4r_gv_pad-25-dec-written) | Written, compiled for gfx1201; the served kernels' instructions unchanged but for two scalar instructions at the tight kernels' entry; untimed. The note behind it names the last 32 waves before a multiple as slow, not the multiple itself, so 0 is the likely result |
| [Masked loads in the prompt kernels: `G4R_WM_FLAT` (25 Dec, written)](2026-12-25-launch-and-loads.md#masked-loads-in-the-prompt-kernels-g4r_wm_flat-25-dec-written) | The K loops have no masked load (by design, as their comments say); the masked loads are in the routed kernels' expert scan, a real loop, and the result stores, once a block. Both written as same-bits forms; compiled; the 39 served prompt kernels' instructions unchanged; untimed |
| [The bench plan for the PC](2026-12-25-launch-and-loads.md#the-bench-plan-for-the-pc) | Written; not run. Waits for the maintainer's yes |

### [The Coder's accuracy budget, step by step](2026-12-27-accuracy-by-step.md)

| Section | Outcome |
|---|---|
| [The run plan (27 Dec, planned)](2026-12-27-accuracy-by-step.md#the-run-plan-27-dec-planned) | Planned, not run: about 79 untimed runs, 11 hours. Held until the maintainer decides after LiveCodeBench |

### [25-27 December 2026: the fast set for the Coder](2026-12-27-fast-set.md)

| Section | Outcome |
|---|---|
| [Three sets against today's switches (26 Dec)](2026-12-27-fast-set.md#three-sets-against-todays-switches-26-dec) | B fastest is 14-20 % faster with one request and 16 % with two; its cost is a KL of 0.0039 on WikiText-2 and 0.013 in long sessions. Not on by default: the 8-bit hyper-connections wait for the maintainer |
| [What the fast set costs in accuracy (26 Dec)](2026-12-27-fast-set.md#what-the-fast-set-costs-in-accuracy-26-dec) | The 8-bit hyper-connections are about 70 % of B fastest's extra drift on WikiText-2, the int8 dense rows 20 %, the int8 experts and the order of sums 10 %, the f16 state about nothing |
| [Four small exact extras (26-27 Dec)](2026-12-27-fast-set.md#four-small-exact-extras-26-27-dec) | **On for the Coder.** Together about 1.5 % faster with two requests, nothing with one, the same bits: `G4R_GV_PAD=1 G4R_GV_FENCE=1 G4R_GV_XS12=1 G4R_DOWN_RGPI=50` |
| [Built for a number of waves (26 Dec)](2026-12-27-fast-set.md#built-for-a-number-of-waves-26-dec) | **Served** in the code for `q4_K` at two token rows: 10 waves a SIMD, 7-16 % faster on the wide layers, the same bits. Other types and row counts lose or gain nothing |
| [Why folded kernels keep losing (27 Dec, from listings)](2026-12-27-fast-set.md#why-folded-kernels-keep-losing-27-dec-from-listings) | A fold removes a cheap launch and adds its work to every block of a costly one; the shape is only part of it |
| [Tried for prompts and memory, nothing found (26-27 Dec)](2026-12-27-fast-set.md#tried-for-prompts-and-memory-nothing-found-26-27-dec) | No gain |
| [Where a step's time goes with B fastest (26 Dec)](2026-12-27-fast-set.md#where-a-steps-time-goes-with-b-fastest-26-dec) | 13.6 ms with one request, two token rows; experts 3.9, linear attention 2.6 before its output projection, waiting for n-gram rows 0.6 |
| [Radiance 2.13.0's source, read for what changed under us (27 Dec, read only)](2026-12-27-fast-set.md#radiance-2130s-source-read-for-what-changed-under-us-27-dec-read-only) | Nothing to port. Replay order is as in 2.12.0. `hc_lds_barrier` there waits for local memory explicitly; our copy (`g4r_hc.hip`) leaves it to the compiler |
| [Prompt kernels with the small scale folded into the weight (27 Dec)](2026-12-27-fast-set.md#prompt-kernels-with-the-small-scale-folded-into-the-weight-27-dec) | On the bench 0 to 11 % faster on the expert types and, as reported that day, 7 to 21 % on three dense types; not built whole, scored or served. Branch `prompt-fold-20261227` |

### [27 December 2026: which steps of the Coder take only exact speedups, which can take a lossy one, and the runs that prove it](2026-12-27-lossy-and-exact.md)

| Section | Outcome |
|---|---|
| [The method in five steps (27 Dec)](2026-12-27-lossy-and-exact.md#the-method-in-five-steps-27-dec) | Accuracy first, then speed: a step gets a lossy path only if it has time left, tolerance, and a lever whose KL per ms beats the int8 dense rows |
| [Each step's accuracy against its time and floor (27 Dec, theory)](2026-12-27-lossy-and-exact.md#each-steps-accuracy-against-its-time-and-floor-27-dec-theory) | The time left is in the experts (1.1-1.6 ms), the n-gram wait (0.7), the output projections (0.68), the linear attention's update (0.2-0.4) and the shared expert (0.26); the damage at one unit is in the state update, the router, the stream and the hyper-connections |
| [Steps that take only exact speedups (27 Dec, theory)](2026-12-27-lossy-and-exact.md#steps-that-take-only-exact-speedups-27-dec-theory) | State update, router, expert sum, shared expert, qkv in layers 0-15, the n-gram wait, the hand-over and QSA's index: about 2 ms left between them, none of it for rounding |
| [Steps that can take a lossy path, and every lossy candidate priced (27 Dec, theory)](2026-12-27-lossy-and-exact.md#steps-that-can-take-a-lossy-path-and-every-lossy-candidate-priced-27-dec-theory) | Of nine lossy candidates only one comes near the int8 dense rows' price: 8-bit hyper-connections past layer 16 (0.0010 KL per ms, 0.0004-0.0038). Fewer experts is 6 to 25 times dearer, a lighter expert type 30 times and barred by the weights rule; narrower inputs and QSA buy no time |
| [The run sheet for the PC (27 Dec, planned)](2026-12-27-lossy-and-exact.md#the-run-sheet-for-the-pc-27-dec-planned) | Planned, not run: five runs on today's build settle the yardstick, the 16-layer split, the router's one-unit cost and fewer experts (about 6 hours); the rest needs one build (about 12 hours more) |

### [27 December 2026: the Coder's forms for IQ2_XS, Q2_0 and IQ3_XXS](2026-12-27-other-packs.md)

| Section | Outcome |
|---|---|
| [What the three packs lacked, and what was written (27 Dec)](2026-12-27-other-packs.md#what-the-three-packs-lacked-and-what-was-written-27-dec) | Five switches written, all off by default; four keep the bits, `G4R_GV_I8X` rounds. Checked on the CPU; not built in the SDK or timed |
| [Expert copies from system RAM: what is feasible (27 Dec)](2026-12-27-other-packs.md#expert-copies-from-system-ram-what-is-feasible-27-dec) | One exact setting to try, the KV pool's floor; the rest rounds or is Radiance's code |
| [Accuracy: what `G4R_GV_I8X` should cost (27 Dec)](2026-12-27-other-packs.md#accuracy-what-g4r_gv_i8x-should-cost-27-dec) | Expected about the Coder's `G4R_GV_I8` cost again per pack; iq4_xs scored alone first, because its int8 experts once failed |

### [27 December 2026: the accuracy method tried on the Coder, from the exact kernels up](2026-12-27-skill-trial.md)

| Section | Outcome |
|---|---|
| [Predictions, before any run](2026-12-27-skill-trial.md#predictions-before-any-run) | Written first; compared with the results in the next section |
| [What the traces said](2026-12-27-skill-trial.md#what-the-traces-said) | From the exact kernels the method reaches the set we ship, once it prices real options instead of steps. 20.1 ms of kernel time a step comes down to 12.6 |
| [Each kernel at each step, first time on the card](2026-12-27-skill-trial.md#each-kernel-at-each-step-first-time-on-the-card) | The exact and pair-sum forms add no error anywhere. The 8-bit form's error is 0.2 to 1.9 % by step, and the steps' prices add up to the whole model's score. At the two output steps 8 bits cost most and save nothing seen |
| [8-bit dense inputs only where they pay (27 Dec)](2026-12-27-skill-trial.md#8-bit-dense-inputs-only-where-they-pay-27-dec) | Five dense steps exact at no time lost: level with one request, 0.12 ms a step faster with two. Their error is gone at each step; the whole model's score is still to come |

### [28 December 2026: Hy4.1-flash IQ2_XXS](2026-12-28-hy41-flash.md)

| Section | Outcome |
|---|---|
| [What the header asks of the kernels](2026-12-28-hy41-flash.md#what-the-header-asks-of-the-kernels) | Open: one weight type has no kernel (`q1_0`), and the model plugin has to let GGUF blocks through in three places; Radiance 2.13.0 has the model itself |
| [A template for the model plugin](2026-12-28-hy41-flash.md#a-template-for-the-model-plugin) | Found: stock's own shared blocks already read GGUF weights; `nemotronh` shows all three places, and ktq's version of this model isn't needed as a base |
| [The `q1_0` kernels](2026-12-28-hy41-flash.md#the-q1_0-kernels) | Won on the bench: right on the card against llama.cpp, and an int8 decode form at 27 us where the exact one takes 87; not served yet |
| [Two units a lane at 1,536 inputs (`G4R_I8_U2`)](2026-12-28-hy41-flash.md#two-units-a-lane-at-1536-inputs-g4r_i8_u2) | Won on the bench: 22 to 29 % faster on all five expert types of this model, the same bits; on by default, not served yet |
| [The converter: every weight has a kernel](2026-12-28-hy41-flash.md#the-converter-every-weight-has-a-kernel) | the plan is accepted, 43,242 weights and 161.5 GiB, 118 GiB of it the lookup table. Not served yet. |
| [First answers](2026-12-28-hy41-flash.md#first-answers) | it answers sensibly. 43 tok/s on exact kernels, 52 on the fast ones, for a question asked before; 17 to 26 for some asked the first time. Nothing tuned. |
| [Where a step goes, and its floor](2026-12-28-hy41-flash.md#where-a-step-goes-and-its-floor) | 20.3 ms a step for text whose table rows are loaded, against a floor of 11.9 ms (84 tok/s). New text was slow for the lookup table's reads, one after another: with `io_uring` allowed, 16 tok/s becomes 40. |
| [Accuracy against llama.cpp](2026-12-28-hy41-flash.md#accuracy-against-llamacpp) | the port agrees with llama.cpp as well as llama.cpp agrees with itself; the fast kernels cost nothing this test can see |
| [Where a long prompt goes](2026-12-28-hy41-flash.md#where-a-long-prompt-goes) | 1,407 and 1,426 tok/s at 16,072 tokens with the rows loaded, 883 the first time; a fifth of it is waiting |
| [Bigger prompt chunks](2026-12-28-hy41-flash.md#bigger-prompt-chunks) | lost; 2,048 stays. 3,072 is three times slower and 4,096 doesn't start |
| [The draft model](2026-12-28-hy41-flash.md#the-draft-model) | works, 30 % faster: 51.4 tok/s without drafts, 66.8 with two a step, and the same four texts word for word. More than three a step loses |
| [Against the full-precision model](2026-12-28-hy41-flash.md#against-the-full-precision-model) | on raw text the 2-bit weights are far from the original: KL 0.85, the same likeliest word 71.9 % of the time. It is the published file's loss, not the server's; not measured on chat |
| [Pictures](2026-12-28-hy41-flash.md#pictures) | works up to 2,048 x 2,048 with the image tower in RAM; 14 answers of 14 equal llama.cpp's word for word, its two misreadings too |
| [The image tower and the staging buffer](2026-12-28-hy41-flash.md#the-image-tower-and-the-staging-buffer) | fixed in the configs: with `vision-tower-placement: ram` new prompts take 40 % less time, and writing is as fast as before |
| [A drafted step, and what each step can stand](2026-12-28-hy41-flash.md#a-drafted-step-and-what-each-step-can-stand) | checking 3 tokens costs 30.9 ms against 20.5 for one, and 8 of the 10.4 more are experts; the served kernels aren't told apart from a harmless change |
| [On Radiance 2.14.0](2026-12-28-hy41-flash.md#on-radiance-2140) | Same text, same speed; upstream's own draft model takes over from our port; copied drafts gain nothing on this model |
| [ISTA's other three builds: types, kernels and memory](2026-12-28-hy41-flash.md#istas-other-three-builds-types-kernels-and-memory) | Works, slowly: Q2_K_XL served on a 40 GB machine at 33.1 tok/s (IQ2_XXS 56.9), its `q2_K` experts on our own kernels (`G4R_Q2K=1`); KL not measured. IQ2_S loads and answers on the same machine, not timed. One 256K request needs a machine of 40 GB for IQ2_S and Q2_K_XL and 48 for Q3_K_S |

### [28 December 2026: kernel time still open on the five packs](2026-12-28-kernel-time-left.md)

| Section | Outcome |
|---|---|
| [The short answer (28 Dec)](2026-12-28-kernel-time-left.md#the-short-answer-28-dec) | Some is left, but less than it looks: most of the time above the floors is either already written behind switches waiting for a card run, or has no known cure. New, unwritten kernel work adds up to about 0.4-0.9 ms a step on the Coder and IQ3_S, all exact or near-exact; the biggest single piece is IQ2_XS's dense iq4 rows, up to about 1.8 ms est., and it is written (`claude/project-thread-s79dai`) |
| [The Coder, and IQ3_S with it (28 Dec)](2026-12-28-kernel-time-left.md#the-coder-and-iq3_s-with-it-28-dec) | About 3.3 ms above the floors in kernels; 0.3-0.6 written, 0.4-0.9 open in small exact pieces, about 1-1.5 without a candidate |
| [IQ2_XS, Q2_0 and IQ3_XXS (28 Dec)](2026-12-28-kernel-time-left.md#iq2_xs-q2_0-and-iq3_xxs-28-dec) | Each has about 1.5-2.6 ms a step of kernel gaps est., nearly all in dense types the Coder hardly has, and all but the output layers written behind switches never built |
| [Prompts (28 Dec)](2026-12-28-kernel-time-left.md#prompts-28-dec) | The largest gap by ratio, but the exact items are small; the big lever rounds and may not pay on this card |
| [What was counted as covered (28 Dec)](2026-12-28-kernel-time-left.md#what-was-counted-as-covered-28-dec) | Served, in v0.1.6, written, or ruled out: listed so the coverage can be checked |
| [Resizable BAR and the launch cost (28 Dec)](2026-12-28-kernel-time-left.md#resizable-bar-and-the-launch-cost-28-dec) | Never measured on this card: BAR has stayed at 256 MiB in every served run, so nobody knows whether a launch gets cheaper with it. The 0.3-0.5 ms figure is hipfire's 3 % applied to our step, not a measurement |
| [What it would take (28 Dec)](2026-12-28-kernel-time-left.md#what-it-would-take-28-dec) | One trace each first; then the paused three-pack build, which already holds most of the written forms |

### [28 December 2026: speedups in outside repositories' code](2026-12-28-outside-code.md)

| Section | Outcome |
|---|---|
| [What was read, and how far](2026-12-28-outside-code.md#what-was-read-and-how-far) | 18 repositories at their newest commit, read by four readers in parallel, each against our plugin's source, SHORTCUTS.md and attempts/; Codeberg and Hugging Face were refused, so upstream Radiance was read through RadianceTP4-Lab's copy of 2.13 |
| [The new speedups, ranked](2026-12-28-outside-code.md#the-new-speedups-ranked) | Nothing big: the outside code holds about 0.3-0.7 ms a step of new exact work on all five packs in small pieces, an exact prompt change worth up to about 6 % of the prompt expert kernels, and two no-build checks that could explain the routed experts' missing millisecond, both with evidence against them already on file |
| [What the code changes in rows we already had](2026-12-28-outside-code.md#what-the-code-changes-in-rows-we-already-had) | Two workgroups a head for the linear-attention update probably gives nothing at our size; the router and its top-k are already one launch; DARTree's cheap extra row is two cards' floor, not a target for one |
| [Read, and nothing new for us](2026-12-28-outside-code.md#read-and-nothing-new-for-us) | Most of the outside decode code is at or behind ours for these shapes; the int8 and f16 prompt forms are lossy and already listed |
| [For the PC, the maintainer decides](2026-12-28-outside-code.md#for-the-pc-the-maintainer-decides) | Two trace readings and one bench run need no build; the exact kernel items go into the next build, smallest first |

### [28 December 2026: prompts, copied drafts and the linear-attention state](2026-12-28-prompts-and-copies.md)

| Section | Outcome |
|---|---|
| [Drafts copied from earlier text, on real agent turns](2026-12-28-prompts-and-copies.md#drafts-copied-from-earlier-text-on-real-agent-turns) | On with up to 3 copied drafts: agent turns gain 4 % with one request and with two, whole-file rewrites 37 and 12 %, chats nothing. Up to 7 is better with one request but loses 4 and 29 % with two. Settings only; goes into v0.1.6 |
| [Prompts read 3,072 or 4,096 tokens at a time on the packs larger than the card](2026-12-28-prompts-and-copies.md#prompts-read-3072-or-4096-tokens-at-a-time-on-the-packs-larger-than-the-card) | Both go into v0.1.6: IQ3_XXS takes 4,096 (prompts 73 % faster than at 2,048), IQ3_S 3,072 (31 % faster). Writing is no slower and no KL is seen |
| [A prompt's attention in one launch instead of eight](2026-12-28-prompts-and-copies.md#a-prompts-attention-in-one-launch-instead-of-eight) | 1.4 % faster prompts, the KL unchanged, no extra memory. Kept, off by default (`G4R_ATTN_WIDE`, branch `attn-one-launch-20261227`), to go in with the folded prompt kernels |
| [How much error the linear-attention state can stand](2026-12-28-prompts-and-copies.md#how-much-error-the-linear-attention-state-can-stand) | About seven times less than theory said, but the f16 state's own rounding is far below what shows. The f16 state stays; nothing coarser than 16 bits belongs there |
| [The faster path on Q2_0, IQ2_XS and IQ3_XXS](2026-12-28-prompts-and-copies.md#the-faster-path-on-q2_0-iq2_xs-and-iq3_xxs) | On for all three in v0.1.6 (the maintainer: if accuracy holds, and it does). Steps run 11-15 % faster on Q2_0 and IQ2_XS, 3-9 % on IQ3_XXS. IQ2_XS also takes 4,096-token chunks; Q2_0 stays at 2,048 |
| [Where a step and a prompt go, all five packs](2026-12-28-prompts-and-copies.md#where-a-step-and-a-prompt-go-all-five-packs) | The kernels take nearly the same time on every pack; the packs differ by the experts copied from system RAM. IQ3_S spends about 20 of its 30 s on a 34,000-token prompt on them. On the Coder after a long prompt the draft head's own experts are off the card, about 0.6 ms a step |
| [Are the hyper-connection weights 6-bit integers with a scale?](2026-12-28-prompts-and-copies.md#are-the-hyper-connection-weights-6-bit-integers-with-a-scale) | No. Not one group of 16 in the Coder's 290 tensors fits, along rows or columns, and at 8 bits almost none. The idea is closed for the Coder; the 8-bit hyper-connections stay a rounding |

### [28 December 2026: speedups others found or shipped since the 27 December review](2026-12-28-reference-mining.md)

| Section | Outcome |
|---|---|
| [What was read, and how far](2026-12-28-reference-mining.md#what-was-read-and-how-far) | About 1,550 pull-request heads and branch tips that moved between 26 December 17:00 UTC and 28 December 01:30 UTC in 33 repositories, about 45 of them read by message or diff, plus 12 papers and the six sources `mined.toml` lists as moved |
| [The new speedups, ranked](2026-12-28-reference-mining.md#the-new-speedups-ranked) | The exact 6-bit hyper-connection lead is closed (the PC found no group of the Coder's that fits); the rest are an exact draft cut by expert count, a lossy expert reuse for IQ3_S, and three smaller exact forms |
| [Already ours, or no use here](2026-12-28-reference-mining.md#already-ours-or-no-use-here) | The deferred delta-net update is already stock Radiance; the grid tables in LDS, the int8 staging inside the kernel and the 24-bit multiplies are ours already; tree drafts, multi-GPU work and other vendors' kernels don't apply |
| [Lossless ways left to speed up experts read from RAM (the maintainer's follow-up)](2026-12-28-reference-mining.md#lossless-ways-left-to-speed-up-experts-read-from-ram-the-maintainers-follow-up) | Not quite exhausted: three exact levers are left, all in where experts sit and when they are copied (Radiance's code), none in our kernels; the first job is a trace of IQ3_S, whose 8.5 ms of copies is arithmetic, never traced |
| [Second run (29 December): experts from RAM, cold n-gram rows and draft checks](2026-12-28-reference-mining.md#second-run-29-december-experts-from-ram-cold-n-gram-rows-and-draft-checks) | Seven new items, five exact: the n-gram reads made parallel and a preloaded set of hot rows for the cold table, the experts already on the card computed before the copied ones and the draft count chosen by its copies for draft checks, and copied drafts on Hy4.1 skipping its 4.2 ms draft pass; AMD's own one-launch-a-layer Flash-Next decode is the big structural source |
| [Third run (29 December): meefik/redline](2026-12-28-reference-mining.md#third-run-29-december-meefikredline) | Redline serves a Qwen4 MoE with our n-gram layer on one R9700, with every expert on the card. Two things are new to us: a draft count chosen by expected tokens a millisecond, which would let copied drafts go to 7 with one request and stay at 3 with two, and the drafter's weights in 8 bits, which leaves the text exact but needs the maintainer's say. Its n-gram answer is to read the whole table into RAM, which doesn't fit our 39 GiB host |
| [Fourth run (29 December): radiance-ktq in depth](2026-12-28-reference-mining.md#fourth-run-29-december-radiance-ktq-in-depth) | Little of ktq's speed carries over. It comes from ktq's own weight format and from models whose experts all fit on the card. Two exact things fit the maintainer's three costs: an 11-bit lossless form of a bf16 lookup table, which the 29 December ruling against rewriting published weights probably rules out, and a faster sampler for verify rows. ktq's own test of its wave rule gained nothing served, so the 256-block expert launch is a short bench with low odds |
| [Fifth run (29 December): radiance-ktq's own repository](2026-12-28-reference-mining.md#fifth-run-29-december-radiance-ktqs-own-repository) | Their 109.9 tok/s is Muse Glimmer 1.5 30B, a model we don't serve, so it says nothing about our kernels. No kernel speedup carries over, but reading how their Hy4 plugin handles experts in RAM showed that ours never asks for the next layer's experts early, which Radiance offers and Flash-Next uses: to be wired and timed. Two crash fixes were checked against our release and don't touch what we serve |
| [For the PC, the maintainer decides](2026-12-28-reference-mining.md#for-the-pc-the-maintainer-decides) | One CPU script decides whether row 1 is worth anything; two route-log readings price rows 2 and 3; none needs the card |

### [29 December 2026: packs built while the weights download](2026-12-29-streamed-packs.md)

| Section | Outcome |
|---|---|
| [Streaming the publisher's files into the converter](2026-12-29-streamed-packs.md#streaming-the-publishers-files-into-the-converter) | Written and tested in the cloud on made-up data: `tools/wstream.py build PACK` builds any pack in `streams.toml` from its |

### [30 December 2026: the kernels, measured on all five packs](2026-12-30-kernel-assessment.md)

| Section | Outcome |
|---|---|
| [A step at two token rows (µs)](2026-12-30-kernel-assessment.md#a-step-at-two-token-rows-µs) | `gg_i8` and `gg_gemv` are 60–70 % of every step; dense is 1.4–2.1 ms above the 639 GB/s floor on all five packs, confirming the 28 December estimates. |
| [The experts: kernel time or copies?](2026-12-30-kernel-assessment.md#the-experts-kernel-time-or-copies) | IQ3_S and IQ3_XXS are copy-bound, not kernel-bound — expert kernel proper 3.2–3.6 ms a step on both, up to 6.2 and 4.6 ms a step waiting inside the launch; the Coder waits 0.11 ms. |
| [The output layer](2026-12-30-kernel-assessment.md#the-output-layer) | q6_K is at its floor (605 GB/s, gap 45 µs); q5_K and iq4_xs leave ~0.16–0.19 ms a step. |
| [The compiled kernels (v0.1.6 `.so`, `kernel_static.py` + `isa_rules.py`)](2026-12-30-kernel-assessment.md#the-compiled-kernels-v016-so-kernel_staticpy--isa_rulespy) | nothing new to fix in the decode-hot kernels — no spills, no sunk wave sums, at most eight quarter-rate multiplies in a loop; the gate/up expert kernels at 10–12 waves (register pressure) are the one suspect. |
| [The waits that are not kernel time](2026-12-30-kernel-assessment.md#the-waits-that-are-not-kernel-time) | n-gram waits are a cold-first-reply and 32K-context effect (median 1.8–2.7 ms a step cold, 4–44 µs warm); slow steps in the spread are stalls, not slower kernels. |
| [What this changes](2026-12-30-kernel-assessment.md#what-this-changes) | the 28 December record's first step (a trace of each pack) is done and its estimates hold; IQ3_XXS joins IQ3_S as copy-bound; no new kernel work is justified by the compiled evidence. |

### [30 December 2026: a streamed pack downloads each byte once](2026-12-30-streaming-once.md)

| Section | Outcome |
|---|---|
| [Where the downloads went](2026-12-30-streaming-once.md#where-the-downloads-went) | **four causes found and removed: 55.2 GiB downloaded for the Coder's 55.2 GiB instead of 158.1, the same pack to the byte** |
| [How it was tested without downloading the model again](2026-12-30-streaming-once.md#how-it-was-tested-without-downloading-the-model-again) | the originals were rebuilt from the pack and served from this machine |
| [Two more packs, and two more faults](2026-12-30-streaming-once.md#two-more-packs-and-two-more-faults) | **both packs are right; a fresh clone couldn't build Flash-Next, and Hy4.1-flash fetched 1.1 GiB of 171 twice: both repaired in v0.1.10** |

### [1 January 2027: a night of card tests on the Coder](2027-01-01-night-on-the-card.md)

| Section | Outcome |
|---|---|
| [Up to 7 copied drafts, and `G4R_WM_SMALLM`](2027-01-01-night-on-the-card.md#up-to-7-copied-drafts-and-g4r_wm_smallm) | Nothing changes: 7 copied drafts gain 8 % on rewrites alone and lose 9 % on agent turns and 37 % on rewrites with two requests; `G4R_WM_SMALLM` doesn't repair it |
| [A launch against a barrier](2027-01-01-night-on-the-card.md#a-launch-against-a-barrier) | A barrier over the whole grid costs 7.3 us at 64 blocks and 53 at 192, a new launch 2.8 to 3.0: persistent layers don't pay |
| [Does every chained launch write the cache back?](2027-01-01-night-on-the-card.md#does-every-chained-launch-write-the-cache-back) | No. Read in Radiance 2.14.0, nothing to gain |
| [More than one draft from the draft head](2027-01-01-night-on-the-card.md#more-than-one-draft-from-the-draft-head) | 2 or 3 drafts gain 10-13 % on agent turns with one request and 3-6 % with two, at no measurable KL, but lose 5-14 % on chats with two; [Radiance's own chooser up to 3](2027-01-01-radiance-settings.md#three-settings-timed-the-hidden-copier-off-up-to-3-drafts-by-radiances-choice-expert-profile) loses 9 % there too. **Two, since v0.1.11** on the maintainer's word |
| [Experts far apart](2027-01-01-night-on-the-card.md#experts-far-apart) | Real, and not ours to place: with experts spread over 20 GiB a down launch takes 16 % longer and a gate and up launch 3 %, about 0.3 ms a step |
| [How many experts two rows share](2027-01-01-night-on-the-card.md#how-many-experts-two-rows-share) | 16.5 of 20 are different, so the experts' floor is 2.64 ms of the 3.74 measured; what is left is mostly explained, at most 0.2-0.3 ms isn't |
| [Weight loads before the int8 staging (`G4R_GV_EARLY`)](2027-01-01-night-on-the-card.md#weight-loads-before-the-int8-staging-g4r_gv_early) | Lost: one row is up to 29 % slower, same bits |
| [The weird list](2027-01-01-night-on-the-card.md#the-weird-list) | Nothing to build: no slow compute unit, no better way to wait, no write-back to save |

### [1 January 2027: which Radiance settings have we missed?](2027-01-01-radiance-settings.md)

| Section | Outcome |
|---|---|
| [Worth a test](2027-01-01-radiance-settings.md#worth-a-test) | Three of the five are timed and none is worth serving; the two for reading prompts are further down |
| [Three settings timed: the hidden copier off, up to 3 drafts by Radiance's choice, `expert-profile`](2027-01-01-radiance-settings.md#three-settings-timed-the-hidden-copier-off-up-to-3-drafts-by-radiances-choice-expert-profile) | Lost: at two requests up to 3 drafts costs chats 9.4 %; the other two gain nothing at one request |
| [Looked at and left](2027-01-01-radiance-settings.md#looked-at-and-left) | Nothing here for the Coder |
| [Reading prompts: `prefix-resume: nearest` and `prefill-span: 2`](2027-01-01-radiance-settings.md#reading-prompts-prefix-resume-nearest-and-prefill-span-2) | Won: `prefix-resume: nearest` alone cuts the wait for a next turn by 13 % at KL 0.005 and doesn't slow writing; **the default since v0.1.11**. With `prefill-span: 2` as well the wait falls 33 %, but rewrites are written 4 % and edits 5 % slower: lost |
| [Two drafts and `prefix-resume: nearest` on the full Flash-Next](2027-01-01-radiance-settings.md#two-drafts-and-prefix-resume-nearest-on-the-full-flash-next) | Won on IQ2_XS: agent turns 30 % faster, chats 8 %, next turns 7 % sooner; **the default of all five Flash-Next packs since v0.1.11** |

### [Earlier write-offs, and tests that could not measure](earlier-write-offs.md)

| Section | Outcome |
|---|---|
| [Earlier write-offs](earlier-write-offs.md#earlier-write-offs) | Drafters, fused MoE, spill fixes, host pool sizes: dropped |
| [Tests that couldn't measure](earlier-write-offs.md#tests-that-couldnt-measure) | Cache counters at the `manual` level; since settled |
<!-- end index -->

## Also here

- `patches/`: code that never merged, so a lost idea can be rebuilt.
- `history/`: the 21 December review of the kernels and its worklist, and the December 13-15 release notes. Older pages are in git:
  `git log --diff-filter=D --name-only -- docs/attempts/history`.

Switches named here may be gone from the source: on 21 December the losing forms were taken out (`98fc050` is the last commit that
has them). `build/...` paths and "shared folder" are on the author's machine and not published.

## Adding an entry

Add a `##` section to the current round's file, or start a new file, `YYYY-MM-DD-subject.md`. Its first line is
`Outcome: ` and one sentence that makes sense on its own. Then: the idea, its switch, the build and the reference it was compared
with, the result with its spread, and why it was kept or dropped. Run `tools/attempts.py index`; `tools/check.sh` fails if the
index is stale. Code that isn't on a published branch goes into `patches/`.
