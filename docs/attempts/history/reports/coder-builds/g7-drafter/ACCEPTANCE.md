# Making the drafter worth more (G7 / B11, widened 14 Dec)

The maintainer, 14 Dec: "not only build a smaller drafter, but investigate speeding up acceptance and making it worthwhile
to use." Marks as in plan.md: [m] measured, [e] estimated from measurements, [g] a guess. Read from the Radiance
2.9.0 image (`radiance --help`, its headers) and this repo's plugin; nothing here was run on the card.
Corrected after G8 (`coder-builds/g8-adaptive/README.md`): at temperature 0 a step that verifies more than 2 rows
probably changes the output, so A3 is out and A1-A2 need `cmp` and the maintainer's call; C2 helps only sampled requests.
B1-B3 and C1 are built (see "Built for llama" at the end).

## Where depth 1 stands

- Depth 0 15.3 ms a step; depth 1 20.2 ms and 1.82 tokens a step on code [m]. So the drafter already pays:
  +38 % on code, +25 % on prose (plan.md 0d).
- Arithmetic for each lever: tok/s = (1 + a) / T at depth 1. One point of acceptance is +0.55 % on code; 0.1 ms
  off the step is +0.5 %.
- Acceptance [m]: code 82 %, tool 79 %, long 66 %, prose 65 %. Depth 2 wins only on code (90.5 vs 89.9) and loses
  on prose (73.4 vs 81.1) because its second draft is accepted much less.
- The extra 4.9 ms of a depth-1 step [e]: verify at 2 rows +1.5-2.5, MTP head pass +1.0-1.6 (of which the 2-bit
  draft head 0.29 [m]), dense and hc at 2 rows +0.3-0.8, accept logic +0.3-0.5. The smaller drafter file (B11)
  takes ~0.02 ms off that [e], so cost cuts on the drafter itself are small. Acceptance and longer accepted runs
  are where the gain is.

## What limits acceptance (read from the code)

1. **The draft head is never rescored on this model.** The plugin drafts from the 2-bit copy of the vocabulary
   head (`mtp.draft_head.weight`, u2 + u8 zero, group 128, plain round-to-nearest). Radiance's own MTP block
   rescores its top 8 against the full head (`logit_rerank`), which its comment says brings agreement with the
   exact head's top token to 99.63 %, and drops acceptance at 4 or 16 candidates. Over a GGUF lm_head that op is
   declared with no weight, so it is skipped (`rad_draft_head.h` `declare_rerank`: `if (!w_lm) return RAD_OK`),
   and the plugin says so for `--draft-coupling`. So today the draft is the 2-bit head's raw top 1.
2. **That 2-bit head was made from the base model's lm_head, not the Coder's.** `tools/drafter.py` maps
   `mtp.draft_head` to `lm_head.weight` of the donor (Qwen3.8-Flash-Next); the trunk verifies with the Coder
   GGUF's own q6_K `output.weight`. If the Coder fine-tune moved its head, every draft is scored by a different head
   than the one that checks it. Not yet known whether it moved.
3. **The MTP layer itself was trained on the base model's bf16 hidden states**, and here it reads the Coder
   fine-tune's at IQ1_M. Long prompts (66 %) suffer most. Only training fixes this.
4. **Every step drafts one token, even when the next 50 tokens are a copy** of something already in the
   conversation (a file being edited, a tool result, code written a turn ago). The bench's prompts are all fresh
   writing, so they never show this; real coding work repeats a lot.

## Options, best value first

| # | Option | Build work | Expected [g] unless marked | Output |
|---|---|---|---|---|
| A1 | **History lookup** (`draft-suffix: on`): when the last 6+ tokens occurred earlier in the prompt or output, verify the earlier continuation (up to 4 or 7 tokens) instead of the head's one draft | None: Radiance 2.9.0 serve keys | Copy-heavy turns (edit a file, repeat code): 1.3-2x on those turns. Fresh writing: about 0, a small loss if lookup steps break issue-ahead | Lookup steps verify up to 5-8 rows; int8 rows cap at 2, so the output probably changes: `cmp` decides, then the maintainer |
| A2 | **Prompt lookup beside the head** (`draft-hybrid: on`, 8-token match) | None | As A1, simpler rule; A1 is the better fit for a serial head by its help text | As A1 |
| A3 (out) | **Adaptive window** (`num-speculative-tokens: 2`, `draft-window: adaptive`): each request settles at depth 1 or 2 from its own acceptance | None | Code takes depth 2's +0.7 %, prose keeps depth 1: +0.2-0.5 % geomean | Out: depth-2 steps verify 3 rows, which breaks byte-identity (G8) |
| B1 | **2-bit draft head rebuilt from the Coder's own head** (`tools/lm_head_shard.py` already dequantises `output.weight`), same encoding and cost | Converter variant | 0 if the heads match; +1-3 points if the fine-tune moved the head | A different drafter: `cmp` as for B11 |
| B2 | **Draft head encoded with `rule=search`** (least squared error, as the Nanbeige DFlash2 recipe does), or GPTQ over a calibration run of the Coder | Converter variant | +0.5-2 points, same cost | As B1 |
| B3 | **Ceiling check: draft with the exact q6_K head** (a non-2-bit draft head makes the plugin draft from the trunk's head) | Converter variant | Costs ~0.9 ms a step, so not for serving; it measures how much B1, B2 and C1 can win at most | As B1 |
| C1 | **Rescore the top 8 against the q6_K head** (a plugin op beside `logits_gemm_ggml`, R=8 rows of q6_K, ~17 KB a step) | Plugin kernel and MTP block wiring, no Radiance patch | Recovers most of B3's gain for ~0.02 ms | As B1 |
| C2 | **Adaptive depth** (`draft-depth: adaptive`, stop when the head's confidence falls under 0.85) and **traversal verify**; both need `draft-coupling`, which needs C1's shortlist | C1 first, then serve keys | At temperature 0 adaptive depth is a fixed depth (G8), so this helps only sampled (temperature > 0) requests | Coupling changes sampled tokens for a fixed seed |
| D1 | **Retrain the MTP layer on the Coder** (self-distillation on the served trunk's hidden states) | Days: hidden-state dumps on llama, training on the card | +3-8 points, most on long prompts; makes depth 2 and C2 pay more | As B1 |
| E1 | **Smaller drafter file (B11, built)**: ~0.02 ms, and 0.35 GB of VRAM that expert_tiered may give to trunk experts | Ready; needs 26 GiB free on llama | 0.1-0.5 % [g], more only if the freed VRAM moves warm experts onto the card | Checked against H0 |

Not open without a Radiance patch: a tree of MTP drafts (trees are for block drafters in 2.9.0) and fusing the
head pass's launches (hc code is Radiance's).

## Order I'd take

1. **A1-A2 tonight on llama, no build** (`accept/accept_sweep.sh`, about 1 h for 6 configs x 3 rounds). It adds two
   copy-heavy prompts (`edit`: repeat 120 lines of the long file with one change; `redo`: a second turn asking for the
   LRUCache again with one rename) to the sweep's four, so the lookup's gain shows; the four standard outputs
   compare with H0.
2. **B1-B3 as converter variants** beside e3 (cloud work, then one conversion each on llama; they reuse the copy B11
   makes). B3 says whether C1 is worth a kernel.
3. **C1 then C2** if B3 shows 2+ points between the 2-bit and exact heads.
4. **D1** only if the maintainer wants the larger, slower project.

## Running the lookup sweep (A1-A3)

**Updated 14 Dec:** run it on the new base instead (a g9-stack 6dd89f4 build with B19.h3 + HC1, as in "Built for
llama" below), with that base's own reference run in place of H0. The cost side of the drafter is planned in
DRAFT-COST-PLAN.md.

From the gguf-on-radiance checkout on llama, with the GPU free:

```
Q4G_HOME=<radiance_home of the build H0 ran on, the dev build> \
  /mnt/project-files/coder-builds/g7-drafter/accept/accept_sweep.sh 3 R S4 S7 H W2 W2S4
python3 -I /mnt/project-files/coder-builds/g7-drafter/accept/accept_report.py build/accept/<stamp> <H0 sweep dir>
```

(Copy the `accept/` folder to the host first if /mnt/project-files is not mounted there.) `Q4G_HOME` should be the
build the H0 reference ran on, so `=H0` in the report means byte-identical to the reference. The configs were
checked with `radiance --check` in the 2.9.0 image (a misspelt key is refused there). Each run's serve log is kept;
the sweep copies the `draft suffix`, `draft window` and `chained launches` lines into `sweep.log`.

Read: tok/s and tok/step for `edit` and `redo` (the lookup's case) against R, the standard four against R and H0
(a loss there is the price on fresh writing), and the `suffix` step counts.

## Built for llama (14 Dec, after "Build them")

Both were tested in the cloud only. Neither changes a serve config or the base model file.

**B1-B3: draft-head variants in the converter.** `g7_convert.sh` takes a head part, alone or joined to an expert
part with `+`:

- `h2c`: the 2-bit draft head rebuilt from the Coder's own q6_K `output.weight` (B1), same encoding and cost.
- `h2s`: as h2c with `rule=search` (B2).
- `hx`: an int8 head, which the plugin does not read as a draft head, so it drafts with the exact q6_K head (B3,
  the ceiling; ~0.9 ms a step slower, not for serving).
- `e3+h2c` etc.: B11's smaller experts and a new head in one file.

Run on llama after the lookup test: `g7_convert.sh all h2c` (the head step needs numpy and reads the Coder GGUF;
no download), then the same for `h2s` and `hx`. Each makes its own copy like B11, so disk is the same question as
B11's (~26 GiB short today). The converter's checks (74) pass, and the rules parse in the Radiance 2.9.0 image.
One unknown: the plan step may leave the `hx` head out of the file entirely; that is fine for the ceiling run.

**C1: rescoring the draft against the q6_K head.** `0003-draft-rerank-ggml-on-g9-stack.patch` (applies on g9-stack
6dd89f4, the new base; `0002-draft-rerank-ggml.patch` is the same change on the old dev b4fdbf7; neither pushed) adds `logit_rerank` rows for q6_K and q8_0 heads to
q4g_kernels and lets the MTP block use them. It is off unless the serve container gets `Q4G_DRAFT_RERANK=1`; the
serve log then says `Q4G_DRAFT_RERANK: the draft head's candidates are rescored against the q6_K head`.

1. Apply `0003-draft-rerank-ggml-on-g9-stack.patch` to a copy of the g9-stack checkout at 6dd89f4 and rebuild the
   plugin there. Serve every drafter test on the new base: `Q4G_I8_HOLD=3 Q4G_HC=2` (B19.h3 + HC1) on top of the
   usual `Q4G_I8=1 RADIANCE_AQL_HOST_CHAIN=1`; `accept_sweep.sh` adds them by default (`BASE_ENV` overrides).
2. On the card: `python3 tests/rerank_ref_test.py --gpu tests/rerank_gpu_check.sh` (every case run on the R9700
   must match the host's run of the kernel's order bit for bit; 17 GPU checks plus the 18 host ones).
3. `Q4G_HOME=<that build's radiance_home> accept/accept_sweep.sh 3 R RR S1 S4`, then `accept_report.py` against the
   new base's own reference run (B19.h3 + HC1). RR's and S1's text should equal R's (the rescore changes only which token is drafted); tok/step and acceptance
   say what it is worth.
4. Watch startup VRAM in RR's serve log against R's: if the rescore rows place `output.weight` a second time
   (~0.5 GB) instead of sharing libr4d's copy, it shows there.

Host checks: the kernel's order against numpy (values within 5e-5, descending, ties on the lower id, pads at the
end, a rank's slice). It compiles for gfx1201 with no register spills; the plugin and the arch compile cleanly.
