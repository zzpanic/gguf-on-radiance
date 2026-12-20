# Adding a kernel or a model: what to apply, what to measure again

What the speed work on Flash-Next Coder taught, as a checklist for the next block type, shape or model. The evidence for each line
is in [attempts/README.md](attempts/README.md); its figures are from that model on one R9700 and are a reason to test something
elsewhere, not a promise. Tools are described in [TESTS.md](TESTS.md). The order of work (ceiling, settings, kernels
last) follows a general method for tuning model servers; the rest is this repository's own record.

## 1. Before writing a kernel

- [ ] **List the shapes and types.** For every quantised tensor: block type, inputs (K), outputs (N), how many layers. Read them from
      the GGUF header; a plan (`PACK_PLAN=1`) then shows which have no kernel.
- [ ] **Is there a kernel already?** Radiance's own comes first. A type with no kernel may convert to one that has, with nothing lost:
      every `mxfp4` value fits a `q8_0` block (`plugins/ggufimport`).
- [ ] **Find the limits that a new shape crosses.** A shape outside a fast kernel's limits still runs, on a slower kernel, without
      a message. Known ones are in section 3.
- [ ] **Work out the ceiling first.** Bytes read a token (dense weights + output layer + the experts used), over the card's 640 GB/s.
      Flash-Next Coder reached about half of that. It shows which part is worth working on: if the new kernel reads a small share of the
      bytes, the best version of it won't show.
- [ ] **Add the PCIe cost** when experts don't all fit on the card: bytes read from system RAM over about 12 GB/s. It can outweigh every kernel.

## 2. What to apply from the start

These won, and are in the shared kernel source or the default settings. Check that the new shape or type really takes each one.

| Lesson | Gain on the Coder | Applies when | Switch |
|---|---|---|---|
| Expert decode in int8: the weights exact, only the activations rounded | experts about 3 times faster a step than the exact kernels, at 6 token rows | the type has an int8 dot (`q4g_i8_has`), up to 4 token rows a step | `Q4G_I8=1` |
| Hold the activations in registers across weight rows | +5.0 % | the wide ("gate_up") types | `Q4G_I8_HOLD=3` |
| Fill idle lanes: three rows a wave when a row needs only one pass of 32 lanes | +0.7 % | K up to 1,024, `q2_0` and `iq4_nl` **only**, so far | `Q4G_I8_TRI=1` |
| Issue a row's loads together | +0.3 % | the wide types | `Q4G_I8_WIDE=1` |
| Keep row addresses in scalar registers | -0.1 ms a step, 0.3-0.5 % | int8 kernels with no hold, or hold 3 | `Q4G_I8_UNI`, on by default |
| Load what a kernel will need before its first wait (hyper-connection rows) | +1.5 % | models with Flash-Next's hyper-connections | `Q4G_HC=2` |
| Chain launches | part of every figure here | the kernel has a chained form and the engine asks for it | `RADIANCE_AQL_HOST_CHAIN=1` |
| Matrix cores for prompts | prompts only | the type is in `q4g_wm_ok`, or Radiance has its own | `Q4G_NO_WMMA` turns it off |
| Draft coupling, with the draft head's top 8 rescored by the real head | acceptance 66 to 76-79 % on sampled text | the model has a 2-bit draft head; needs a rescoring kernel for the output layer's type | `draft-coupling: on`, `Q4G_DRAFT_RERANK=1` |

**The pattern behind them:** fitting a kernel to its shape won. Removing work from registers won. Prefetching, double-buffering and
merging steps mostly lost, because each adds registers, and more registers mean fewer waves running at once.

## 3. Limits that fail quietly

| Limit | Past it |
|---|---|
| 4 token rows a step (`Q4G_I8_MAXM`; requests x (draft depth + 1)) | the exact expert kernels: slower, and slightly different output |
| K above 3,072 | needs the four-unit form (`kI8K4`, up to 4,096), built for `iq2_xxs`, `iq2_xs` and `iq3_xxs` only |
| K not a multiple of the type's block (256, 64 or 32) | no kernel |
| 1,024 experts a layer | no kernel |
| Kernels that spill registers | slower with nothing in the log; `tools/concurrency/kernel_resources.sh` counts spills |

## 4. What to measure again for every model

Never carry these settings over on trust: each depends on the shapes, or on how often the drafts are right.

- [ ] **The hold form** (`Q4G_I8_HOLD` 1 or 3) for the model's own K. Register cost grows with K and with the rows in a pass.
- [ ] **Passes of 4 rows** (`Q4G_I8_QUAD=1`). **Off by default:** it helped the Coder at draft depth 2 and 3, which lost to depth 1
      anyway. A model drafting deeper should test it again.
- [ ] **Draft depth,** from 0 up, on greedy and sampled text. Depth 1 was best for the Coder. With experts in system RAM, drafts can cost
      more than they save: each wrong one may pull experts over PCIe.
- [ ] **Where one kernel takes over from another,** by token rows.
- [ ] **Prompt batch size.** 3,072 was slower than 2,048 on the Coder, and 4,096 ran out of memory.
- [ ] **Acceptance at each draft depth**, with the time a step beside it. More accepted drafts can still be slower.
- [ ] **How draft checking does attention.** It should run as decode does, not through the prompt kernel. Already true for Flash-Next
      (tried as one-row queries, no gain); check a model with different attention.
- [ ] **Host pool size, and speed at full context.** The Coder slowed from 18.8 to 29.6 ms a step at 246K, most likely from experts
      pushed off the card.

## 5. What lost: don't start here

| Idea | Result on the Coder |
|---|---|
| Loading the next row while the current one decodes | dense rows -3.3 %; slower in the expert bench |
| Merging the activation or a regroup into a neighbouring kernel | -0.3 to -0.8 % |
| Non-temporal weight reads | -0.3 to -0.4 %: at two or more token rows they throw away reuse |
| Wave64, compute-unit mode on top of hold 3, pinned wave counts | nothing |
| Paired instructions (VOPD), by patching or compiler flag | inside the noise: the dense rows aren't short of issue slots |
| Smaller staging to fit more waves | slower |

Merging is worth another look only where it removes a whole read of the weights, not just a launch. With chaining on, a launch saved
is worth about 0.04 ms.

## 6. Proving it

0. **Audit the code, no GPU needed.** Radiance's `tests/gpu_kernel_audit.py` on the source (it looks in folders named as Radiance's, so
   link `plugins/q4g_kernels` as `libr4d` in an empty folder), then `tests/chain_check.sh PLUGIN.so` on the build: every chained kernel
   must empty the scalar cache before its first scalar load. An outside audit of 12 Dec 2026 found 45 kernels here that didn't, which could
   have let one read an earlier launch's record. It also lists kernels that spill.
1. **Right first.** The decoder against llama.cpp (`decoder_check`), then each output against the same token alone (`rows_check`), then
   the text against a reference. Forms meant to give the same bits must give the same checksum.
2. **Bench the kernel on its own** (`so_tests.sh moe_bench`), at the model's real N, K and token rows. A form that loses here isn't served.
3. **Then serve it.** Several 0.1-0.3 ms wins in the bench vanished in the server. Both forms from **one build**, at least three boots each,
   interleaved, a control on each side of the candidate; the first boot after a build often runs slow. Below about 0.1 ms a step is noise.
   Count tokens from the server's usage figures, not streamed chunks: a step with drafts sends several in one.
4. **At long context too.** Codes hidden at about half and full context must come back exactly. A short prompt hides experts in system RAM.
5. **Write it down either way** in `attempts/`: the idea, switch, reference, result and reason.

## First use: NemoChonk-Nano, IQ2_XS

**Ceiling, worked out from the pack plan, nothing measured.** One token reads about 4.86 GB on the card:

| Part | GB a token | Share |
|---|---|---|
| Dense layers (int8, from Mistral's release) | 3.50 | 72 % |
| Output layer (int8) | 0.82 | 17 % |
| Experts (10 of 512 a layer) | 0.54 | 11 % |

- At 640 GB/s that is **132 tok/s** without drafting, so about 66 at the half of peak the Coder reached. The one published single-card
  figure, for a different pack, is 64.9.
- **The expert kernels aren't the main lever** while experts are on the card: they read 11 % of the bytes.
- **Experts in system RAM may be.** If a fifth of expert reads came over PCIe, that alone would add about 9 ms to a token whose card
  reads take about 15.
- **So the first things to test are settings:** KV type, what else leaves the card, and draft depth. Smaller dense layers would cut the
  largest share and free about 1.7 GB for experts, but cost quality, so they need a KL comparison first.

Kernels:

Expert shapes: up K 768, N 4,096; down K 4,096, N 768. Types: `iq2_xxs`, `iq2_xs`, `iq3_xxs`, and `q8_0` for two layers' up.

| Item | State |
|---|---|
| Int8, loads together, chaining, scalar addresses | in; the down kernel's scalar addresses only with hold 3 |
| K 4,096 | new form written, **not tested** |
| Hold 1 or 3 at K 4,096 | both built, to be benched |
| **Idle lanes in the up kernel** | **not covered.** K 768 is 24 units, so a wave uses 24 lanes of one pass out of three. The three-rows-a-wave form does this for `q2_0` and `iq4_nl` only. First kernel change to try |
| Passes of 4 rows | built, off; the draft head is made for depth 3, so a step has 4 rows. To be tested |
| `q8_0` up in two layers | Radiance's exact kernel, no int8 form; 2 of 56 tensors |
| Prompts | matrix cores for all its types, ours or Radiance's; not timed |
| Hyper-connections | not applicable: Radiance's own wide-residual kernels |
| Merging relu2 into the expert kernels | not tried; last, see section 5 |
| Draft depth 0 to 3 | to be measured |
