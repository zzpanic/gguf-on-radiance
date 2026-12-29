# 24 December 2026: the kernel experiment

## What others changed since 20-22 December (24 Dec, read only)

Outcome: Four leads to time here, none tested yet; pinned hot experts dropped on another project's measurement

Read: the new commits of the RDNA boosts, KTQ and TP4 lab repositories, by commit message, notes and the diffs named below. Of redgum, project-maya
and Strata only the commit titles. Every figure is theirs, on their model and machine: a reason to test, not a result.

| Lead | Their figure | Why it may fit here | What we know already |
|---|---|---|---|
| **One launch for dense matrices that share an input** (boosts r601, PR #607) | +4.8 %, same text, NemoChonk on two R9700s, four switches together | About 165 of our 299 dense launches a step are matrices of about 1 MB that take 5.6-7.1 us where their bytes need 1.5-2 | Our shared gate + up in one launch lost 0.4 % on 13 Dec, tested only together with a second fold. New since: the fixed cost is measured. Test it alone |
| **Shared-expert down beside the router** in one launch (boosts r603, PR #608) | +0.3 % for this part on Flash-Next, two cards; the contributor saw 1.8-2.1 % for the whole change | The same small matrices | Small. Only after the row above wins |
| **Expert decode with no barrier in the loop:** all activations staged first, weights fetched 4 steps ahead, a short finish for one or two rows (KTQ `7b529b8`) | -6 to -21 % on up + down, 4-64 tokens, two cards; `gate_up` not changed | `iq2_xs`, `iq2_xxs` and `iq1_m` decode are untuned, and our loop has a barrier between chunks | `HOLD=3` already does part of this for `gate_up` |
| **Prompts read RAM experts in place** and skip the copy to the card first (Radiance PR #1680, open; TP4 lab `RADIANCE_PREFILL_STAGER=0`) | -4.6 % prompt time on four cards; +30-66 % on two cards with most experts in RAM | IQ3_S and IQ3_XXS keep experts in RAM; the ring's memory goes back to experts and KV | Not in stock 2.13.0. Our link is PCIe 3.0, half theirs, and another source found in-place reads far slower: it can lose badly |

- **Dropped: pinning the hottest experts on the card.** Boosts built it for Flash-Next IQ3_S on one R9700: hit rate fell from 94.75 to 92.89 % and decode by
  1-2 %, because fixed experts take slots from the ones in use.
- **Already ours:** their IQ3_S decode gain (r583) comes from the grid in LDS and one decode for all rows.
- `vm.compact_unevictable_allowed=0`: the kernel may move pinned host memory while it compacts, and every card waits (carried by the TP4 lab). Worth a look
  at the rare long steps when RAM is nearly full.

## A test setup with every Coder expert on the card (24 Dec, memory plans only)

Outcome: Every expert fits up to 96K tokens with one request; not timed yet

Radiance 2.12.1 with the v0.1.5 plugins, each setup stopped before its weights loaded. All Coder experts take 24.65 GiB, 23.45 without the drafter.

| Setup | Experts on the card | KV cache |
|---|---|---|
| served: two requests, 256K, `i8` | 17.83 GiB at the boot plan, more while the KV cache lends its room | 7.38 GiB |
| one request, 32K or 96K, `i8` | all | 0.65 or 1.52 GiB |
| two requests, 40K each, `i8` | all | 1.51 GiB |
| one request, 112K, `i8` | 24.39 GiB, not all | 1.74 GiB |
| one request, 128K, `i4r` | all | 1.14 GiB |
| one request, 32K, `i8`, no drafter | all | 0.51 GiB; the drafter takes 1.43 GiB |

Use it to time kernels without expert copies over the link. It hides placement, so a win is still served at 256K before it is accepted. Little decode gain
is expected at short context: the served setup already has nearly every expert on the card there.

## Strata on this card and these packs (24 Dec, read only)

Outcome: One lead: missing experts computed by the CPU, not tested here. Its drafter norm is already ours

Read at `112694e`: `docs/AMD_HIP.md`, `EXPERTDEC.md`, `DGX_SPARK_LINUX.md`, `r9700_q4_draft.hpp`. It runs the same GSQ-RCO packs on the R9700. Their machines have
PCIe 4.0 and stronger processors, and their tests other prompts, so the speeds are for orientation only.

| | Strata, R9700, one request | Here, [RESULTS.md](../RESULTS.md) |
|---|---|---|
| Q2_0 decode | 96.3-98.5 tok/s (0.1.40, 17 GiB of the card kept free) | 120.0 |
| IQ3_S decode | 94.6 at 8K, 84.4 at 32K (0.2.7) | 76.6 |
| Coder prompt, 16K | 2,700 tok/s (0.1.32, old) | 3,280 |

- **Already ours: one norm for each of the drafter's four streams** (`--mtp-hnorm stream`, 0.60 to 0.63 accepted there). `rad_block_mtp_hc.h` does it; Radiance
  tried one norm over all four in 2.11.0 and went back (its issue #1469).
- **The CPU computes most of the missing experts** in place of fetching them: IQ3_S 86.1 to 94.6 tok/s at 8K, 67.2 to 84.4 at 32K. It changes bits (KL 0.0013).
  Their processors have many more cores than our four, so time one expert on ours before anything else.
- **Already here in some form:** the table and activations staged in LDS, one weight decode for all token rows, an int8 kernel for gate and up on prompts, and the draft
  stop at 0.5 (STATUS). Their empty-block pad was tested on 19 December: no gain.
- `r9700_q4_draft.hpp` has step times for 1-32 token rows, only 0.6-1.5 ms a row. It doesn't name the model, so they are not a target for us.

## Prompt experts: signs by arithmetic, and no weight prefetch: `G4R_WM_FORM` (24 Dec, bench)

Outcome: Signs without the table lost (+7 % on `iq2_s`); no prefetch won 2-4 %. Not served yet; its switch is now `G4R_WM_PREFETCH=0`

One build (Radiance 2.13.0), all four forms, `wmma_check` against llama.cpp: every case passed for `iq2_s`, `iq3_s` and `iq2_xs`. `moe_bench`, N 1280, K 2560, 2,048 tokens,
256 experts, batches of 20, run in the order 0 1 2 3 0 3 2 1 0. Memory 639 GB/s before. Times are the mean of each form's medians, us; the control drifted up
1.5-1.7 % over the run, evenly, and the order cancels that.

| Form | `iq2_s` | `iq3_s` | `iq2_xs` |
|---|---|---|---|
| 0, as served | 2,075 | 2,302 | 2,190 |
| 1, signs by arithmetic | 2,213 (+6.6 %) | 2,311 (+0.4 %) | not used by this type |
| 2, no weight prefetch | 2,024 (-2.5 %) | 2,205 (-4.2 %) | 2,143 (-2.1 %) |
| 3, both | 2,165 (+4.3 %) | 2,207 (-4.1 %) | same as 2 |

- The idea came from stock's faster `iq2_xxs` prompt kernel, which does both. The sign table wasn't what these kernels wait for: the LDS explanation doesn't carry over.
- They read weights at 110-160 GB/s, far under the card's 639, so memory isn't the limit either. The matrix-core ceiling is still to be worked out.
- Worth at most about 0.5 % of a long Coder prompt: these kernels are about 5 of its 37 seconds. Forms 1 and 3 are out of the source (they are in `92714a7`). Next: serve form 2.

## A build of one weight type: `tests/quick.sh` (24 Dec)

Outcome: 81 s in place of about 40 minutes, same checksums

`-DG4R_ONLY=GG_IQ2_S` leaves the kernels of every other type without a body, and `gg_type()` refuses their launches. Against the full build, `iq2_s`: same checksums on
a prompt and a decode shape, prompt time 2,057 against 2,055 us, `wmma_check` passed with and without the prefetch, `iq3_s` refused. Compare the two forms of a change
inside one quick build, never across builds.

## Expert decode kernels, all types, in their served form (24 Dec, bench)

Outcome: The types with a lookup table were held back by arithmetic, not by memory; `G4R_I8_BITS` takes back much of it

Full 2.13.0 build with every served switch, 10 experts a token drawn at random, batches of 200, 639 GB/s before and after. Floor: the bytes at 639 GB/s.
Several tokens here pick no common experts, so the step from 1 to 4 tokens is the worst case. The last two columns are with `G4R_I8_BITS=1` (its section is below).

| Type, shape | 1 token, us | 2 tokens | 4 tokens | Floor at 4 | Share of the memory's speed at 4 | 4 tokens, `BITS` | Share |
|---|---|---|---|---|---|---|---|
| `iq2_s` 1280x2560 | 24.5 | 42.2 | 81.4 | 65.7 | 81 % | 72.3 | 91 % |
| `iq3_s` 1280x2560 | 28.7 | 51.0 | 99.1 | 88.1 | 89 % | 94.6 | 93 % |
| `iq3_xxs` 1280x2560 | 27.2 | 47.1 | 91.5 | 78.5 | 86 % | 82.6 | 95 % |
| `iq2_xs` 1280x2560 | 26.6 | 45.8 | 88.3 | 59.3 | 67 % | 67.9 | 87 % |
| `iq2_xxs` 1280x2560 | 25.2 | 43.2 | 82.5 | 52.9 | 64 % | 61.3 | 86 % |
| `iq1_m` 1280x2560 | 21.3 | 36.1 | 65.6 | 44.9 | 68 % | 61.2 | 73 % |
| `q2_0` 1280x2560 | 17.8 | 29.2 | 54.2 | 57.7 | 106 % | - | - |
| `iq4_nl` 2560x640 | 18.8 | 31.9 | 57.5 | 57.7 | 100 % | - | - |
| `q2_0` 2560x640 | 12.2 | 19.2 | 32.1 | 28.8 | 90 % | - | - |

- **The shares compare types; they aren't exact distances from a limit.** `q2_0` reads 106 %, so the floor counts too much: tokens drawn at random share an expert now and then,
  and the card's cache may hold some of the weights from the launch before. Not separated.
- Time follows the number of values more than the bytes: `iq1_m` reads half of `iq3_s`'s bytes and takes two thirds of its time.
- For the Coder's gate and up layers (`iq2_s` 20, `iq3_xxs` 17, `iq3_s` 10) `BITS` is worth 0.14 ms a step at 2 tokens and 0.38 at 4, on this bench. The step takes 15.6.
- A first table of the same morning lacked `G4R_I8_LEAN` and read up to a fifth too slow.

## Which calculation loses accuracy (24 Dec)

Outcome: Against a harmless change, a typical step moves 1.1 times as far with the dense pair forms, 1.2 with int8 experts, **3.8 with the `i8` KV cache** and 13 with `i4r`; `i8` doesn't get worse up to 28K

Reference: this model on this engine with every step at its most exact. Then one step at a time goes back to its served form, on the same fixed text, and the KL of each is
its share. All together against the sum of the shares shows whether they add up. What can be switched: KV `bf16` or `i8`, int8 experts (`G4R_I8`; `G4R_FORCE_DECODE=1` to
reach the decode kernels while scoring a text), the dense pair form (`G4R_GV_FACT` and the others), the linear-attention state `f32` or `f16`.

**Measured** on the Coder, plugins ae0140f on 2.13.0, one request, 132 standard texts (51 to 333 tokens) and 48 written tokens each, KL(exact || arm) over the 20 likeliest
tokens on the steps with the same past (`tests/kld_decode.py direct`). Exact: `bf16` KV, `G4R_I8=0`, every `G4R_GV_*` pair form 0. The state is f32 in every arm: no switch.

| One change | KL, mean | Median | Same top token | Texts identical |
|---|---|---|---|---|
| none, run again | 0 | 0 | 100 % | 132 |
| **harmless: `G4R_HC=2`, other last bits** | **0.0034 +- 0.0011** | 0.00003 | 98.65 % | 77 |
| int8 experts | 0.0026 +- 0.0009 | 0.00002 | 98.67 % | 79 |
| dense and output pair forms | 0.0028 +- 0.0010 | 0.00003 | 98.63 % | 76 |
| KV `i8` | 0.0051 +- 0.0014 | 0.00006 | 98.23 % | 66 |
| everything as served | 0.0058 +- 0.0016 | 0.00008 | 98.25 % | 66 |
| KV `i4r` | 0.0107 +- 0.0024 | 0.00021 | 96.82 % | 40 |

**How sure is that?** The steps of a text go together, and five texts of 132 make up about 30 % of a mean. So 132 texts show a difference in the mean of about 0.002, and 0.001 takes 500 to
1,700. By the mean alone `i8` isn't told apart from the floor. The typical step, the ratio to the harmless change on the same step averaged on a log scale, is far steadier:

| One change | Mean, less the harmless one | Typical step, times the harmless one |
|---|---|---|
| dense and output pair forms | -0.0006 +- 0.0014 | 1.07 (1.00 to 1.15) |
| int8 experts | -0.0007 +- 0.0014 | 1.21 (1.12 to 1.30) |
| KV `i8` | +0.0017 +- 0.0018 | **3.77** (3.31 to 4.29) |
| everything as served | +0.0025 +- 0.0020 | 3.91 (3.43 to 4.45) |
| KV `i4r` | +0.0074 +- 0.0025 | 13.0 (11.2 to 15.2) |

One harmless change is one sample of the floor: another could read 1.1 times this one, so the first row isn't told apart from noise. Several are needed.

**By context length,** 24 documents cut to each length, up to 64 written tokens, the same build:

| Context | Harmless change | KV `i8` | Medians |
|---|---|---|---|
| 1,000 | 0.0033 +- 0.0015 | 0.0058 +- 0.0023 | 0.00007, 0.00033 |
| 8,000 | 0.0030 +- 0.0018 | 0.0064 +- 0.0056 | 0.00003, 0.00007 |
| 28,000 | 0.0046 +- 0.0033 | 0.0092 +- 0.0092 | 0.00004, 0.00007 |

No build-up to 28K: the typical step with `i8` moves 4.4 (3.3-5.8), 3.8 (3.1-4.7) and 3.7 (2.9-4.7) times as far as with the harmless change at the three lengths. The means are too unsteady to
say (24 texts). The replies are short, and nothing above 28K was tried.

## How much accuracy may be spent: what is published (24 Dec, read only)

Outcome: No fixed limit exists; measure this model's own noise floor and judge shortcuts against it ([KL.md](../KL.md#how-much-may-a-faster-kernel-cost))

- **Quality doesn't follow small KL values.** 28 quants of Qwen3.6-35B-A3B (experts, like ours): benchmark scores had no relation to KL up to 0.064 against BF16, and fell
  with it above. For a dense 24B model the point was 0.027. The authors say these are not general limits (arXiv 2606.19558).
- Fireworks calls quants under about 0.007 high quality, as a rule of thumb.
- **The floor is not zero.** On Flash-Next IQ3_S other orders of the same sum gave 0.012-0.013 (RDNA boosts, 22 Dec); on other cards and packs Strata measured
  0.0001-0.0013. Ours against llama.cpp is 0.0066-0.0128. The texts and methods differ, so the floor has to be measured here.
- **Small but one-sided can hurt:** Strata's router change (15-37 % faster, KL up) passed single tasks and lost agent tasks, 4.5 of 10 against 5.6, with repetition.
- **Closest to this experiment:** arXiv 2610.15629 prices time and KL per weight group and picks the best set within a limit, on AMD cards. Separate KLs ranked the
  choices well (0.93-0.98) and overstated the sum. It sets precision for weights and the KV cache. Precision inside the arithmetic has been studied too (LAMP, [REFERENCES.md](../REFERENCES.md#building-the-error-budget)), in simulation.
- KV cache: layers differ in how much they mind, the same ones whatever the text, and keys matter more than values (KVTuner, arXiv 2502.04420).

Read in full text: 2606.19558 and 2610.15629, main sections only. The rest from abstracts and search summaries.

## Expert weights signed by a byte permute: `G4R_I8_BITS` (24 Dec)

Outcome: 2-21 % faster at two token rows on the bench, on all six table types, the same bits. **Served on the Coder: nothing with one request; 0.8 ms (3 %) faster with two, but the control varied by more**

The served int8 kernel (`G4R_I8_LEAN`) put signs on eight grid bytes with two multiplies, one of them a full 32-bit one. With `G4R_I8_BITS=1` one subtraction makes the
negatives of four bytes and `v_perm_b32` picks each; the f16 scale is converted by `v_cvt_f32_f16` in place of 13 instructions. Quick build of 2.13.0, both forms in one build,
arms 0 1 1 0, 10 random experts a token, repeats within 1 %, 639.4 GB/s before and after. Checksums equal at every size.

| Type, 1280x2560 | 1 token, us | 2 tokens | 4 tokens |
|---|---|---|---|
| `iq2_s` | 24.8 -> 23.0 | 42.5 -> 38.7 | 82.3 -> 72.3 |
| `iq3_xxs` | 27.6 -> 24.9 | 47.7 -> 43.5 | 92.0 -> 82.6 |
| `iq2_xs` | 26.4 -> 21.6 | 45.5 -> 36.0 | 86.1 -> 67.9 |
| `iq2_xxs` | 25.0 -> 20.6 | 43.0 -> 34.2 | 79.9 -> 61.3 |
| `iq1_m` (scale only) | 21.5 -> 20.4 | 36.5 -> 34.2 | 65.8 -> 61.2 |
| `iq3_s` | 28.9 -> 28.8 | 51.3 -> 50.1 | 99.1 -> 94.6 |

**Served,** Coder, plugins ed8cca6 on 2.13.0, 1,000 tokens of context, three interleaved boots an arm (`tools/ab/ab.sh`):

| | Control, ms a step | `G4R_I8_BITS=1` | Difference |
|---|---|---|---|
| one request | 15.48 (15.47-15.52) | 15.49 (15.42-15.53) | none; the bench promised 0.16. Same text |
| two requests | 22.03 (21.50-22.66) | 21.27 (21.26-21.29) | -0.76, against a spread of 1.16 in the control; best against best -0.24; the bench promised 0.40 |

Why one request gains nothing isn't known. The kernel before it, or its loads, may hide the time saved (`G4R_OVERLAP`, chained launches). To see: a trace of both arms.

**By pack** (calculated: the bench's saving times the gate and up layers of each type; the share of a step assumes 1.85 tokens a step at the published speed):

| Pack | Table types, layers | ms a step, 2 tokens | 4 tokens | Share of a step, 2 tokens |
|---|---|---|---|---|
| Coder | `iq2_s` 20, `iq3_xxs` 17, `iq3_s` 10 | 0.16 | 0.40 | 1.0 % |
| IQ3_S | `iq2_s` 20, `iq3_xxs` 17, `iq3_s` 10 | 0.16 | 0.40 | 0.7 % |
| IQ3_XXS | `iq3_s` 13, `iq2_s` 10, `iq2_xs` 10, `iq2_xxs` 9, `iq3_xxs` 6 | 0.25 | 0.56 | 1.4 % |
| IQ2_XS | `iq2_s` 34, `iq2_xxs` 11, `iq1_m` 3 | 0.23 | 0.55 | 1.6 % |
| Q2_0 | none: `q2_0` has no table and no signs | 0.00 | 0.00 | 0.0 % |

## Is the card held back by power? (24 Dec)

Outcome: On prompts yes: it sits at its 300 W limit, so less arithmetic should also raise the clock; while decoding it is close to the limit too

One minute of 28,000-token prompts (Coder, 2.13.0), ten samples a second: 274-319 W over the fifths of the busy samples, against a limit of 300 W (330 at most). The clock averaged
2.58-2.72 GHz and touched 3.19. Junction 93-96 C of 110, memory 83 of 108: the limit is power, not heat. 
**Decoding too:** 291-298 W in seven of eight timed boots of the A/B above (276 in the other), the clock 3.14-3.23 GHz. So this card is at its limit while it writes as well, unlike the cards in
the literature ([REFERENCES.md](../REFERENCES.md#power-and-heat)). `BITS` drew no less power and ran at no higher clock.

## One kernel's shortcut at a time (24 Dec)

Outcome: No kernel stands out; five int8 expert types at 0.7 to 1.1 times the harmless change make 1.2 together, so they don't add up: it looks like a trigger

Plugins ed8cca6 on 2.13.0, the same 132 texts, each against the exact build. Typical step, times the harmless change:

| `iq2_s` | `iq3_xxs` | `iq3_s` | `iq4_nl` | `q2_0` | all int8 experts | dense `q4_K`-`q6_K` | with output layer | dense `iq4` |
|---|---|---|---|---|---|---|---|---|
| 1.08 (1.01-1.16) | 1.05 (0.97-1.14) | 0.71 (0.65-0.77) | 1.12 (1.04-1.21) | 1.08 (1.01-1.16) | 1.21 (1.12-1.30) | 1.07 (0.99-1.16) | the same text | 0.99 (0.93-1.06) |

Adding as squares, the five types would make about 2.3. The size of the error doesn't show either: the pair forms add almost none and int8 about 0.5 %. A trigger fits, such as a swap between
nearly tied experts; not shown yet.

## Int8 dense rows: `G4R_GV_I8` (24 Dec)

Outcome: **Won when served: 0.47 ms a step (3 %) with one request, 1.2 ms (6 %) with two.** KL 1.16 times a harmless change on two long texts. Off until its limit is settled and WikiText is scored

**Limits set first:** at least 0.3 ms a step; at most 0.002 mean KL more than harmless changes give.

**The rounding, faked in the plain f32 kernel** (`G4R_XQ`, branch `noise-test`; 132 short texts, 2.13.0). Mean KL against the exact build, typical step against a harmless change:

| | bf16 KV | `i8` KV in both arms |
|---|---|---|
| harmless changes | 0.0034, 0.0029, 0.0028 | 0.0038, 0.0033 |
| all dense rows on int8 | 0.0028; 1.18 (1.10-1.26) | 0.0032; 1.19 (1.10-1.28) |
| `q6_K` only | 0.0041; 1.12 (1.05-1.19) | |
| `q4_K` only | 0.0030; 1.02 (0.94-1.09) | |

1.2 was predicted from the noise test. `q6_K` alone above all together shows how far one mean wanders.

**The kernel** (`q4_K`, `q5_K`, `q6_K`, one or two token rows, not the output layer): one int8 scale per 32 activations, eight values with scale and sum in one 16-byte LDS read where the pair form
takes 20 bytes in two, two integer dots for four bf16 ones, and the codes used as stored. Quick build, arms 0 1 1 0, repeats within 2.4 %, 639 GB/s before and after, us:

| N x K | `q6_K`, 1 row | 2 rows | `q4_K`, 1 row | 2 rows |
|---|---|---|---|---|
| 6144x2560 | 26.7 -> 25.0 | 28.7 -> 25.7 | 25.7 -> 18.9 | 32.5 -> 26.2 |
| 2560x6144 | 26.8 -> 25.7 | 27.9 -> 26.6 | 20.5 -> 18.6 | 23.8 -> 20.5 |
| 10240x2560 | 39.7 -> 38.6 | 42.4 -> 39.4 | 37.1 -> 28.2 | 45.1 -> 37.2 |
| 640x2560 | 7.9 -> 6.5 | 9.0 -> 7.1 | 7.2 -> 5.9 | 9.6 -> 6.5 |

By the Coder's own list of dense launches that is 0.35 ms a step at one row and 0.54 at two, with `q5_K` (not timed) counted as `q6_K`. Error against a double-precision sum, random data:
`q4_K` 0.81 %, `q5_K` 0.73, `q6_K` 0.54; the pair form 0.16-0.17.

**Served,** Coder, plugins 746806e on 2.13.0, 1,000 tokens of context, three interleaved boots an arm (`tools/ab/ab.sh`), ms a step:

| | Control | `G4R_GV_I8=1` | Difference |
|---|---|---|---|
| one request | 15.51 (15.47-15.57), 122.1 tok/s | 15.05 (15.05-15.13), 126.3 tok/s | -0.46; drafts accepted as before (237 of 263, 235 of 264) |
| two requests | 21.49 (21.46-21.51) | 21.54 (21.48-21.73) | none: with a draft each they make steps of four token rows, and the kernel takes one or two |

Power was the same, 281-297 W against 288-294 W. 
**Three and four token rows** (`G4R_GV_I8=4`, 8652eb0), bench, three shapes and `N` 640: 20-35 % faster at three rows, 7-29 % at four (least on `q6_K`). Error against an exact sum at four
rows 0.70, 0.64 and 0.59 % for `q4_K`, `q5_K`, `q6_K`; a row's bits don't depend on its neighbours. **Served,** the full build of 8652eb0, three interleaved boots an arm:

| | Control | `G4R_GV_I8=4` | Difference |
|---|---|---|---|
| one request | 15.51 (15.46-15.51), 122.1 tok/s | 15.04 (14.97-15.07), 126.4 tok/s | -0.47 |
| two requests | 21.50 (21.47-23.25), 175.5 tok/s | 20.27 (20.22-20.28), 184.8 tok/s | **-1.23**; one control boot was disturbed, against the other two -1.2 |

A first run is void: disk searches and a download ran beside it, and boots of one arm lay 1.5-2.6 ms apart instead of 0.1.

## WikiText-2 on the real kernels (24 Dec)

Outcome: Served kernels 0.0004 KL above harmless changes, with int8 dense rows 0.0012; perplexity the same for both. An error made on purpose shows in both

Coder, full build of 8652eb0 on 2.13.0, `i8` KV in every version, drafts off, one request. WikiText-2 raw, test split: eight places, 1,000 tokens read and 4,000 forced at each, 32,000 steps
(`KLD_FORCE`, `KLD_PARTS=8`; the first place moved to token 6,777, past characters cut across two tokens). Against the exact kernels, whose perplexity is 5.356:

| Version | Mean KL | Above the harmless two | Typical step, times harmless | Same first choice | Perplexity |
|---|---|---|---|---|---|
| harmless: `G4R_HC=2` | 0.0067 | | 1.00 | 96.25 % | -0.13 +- 0.18 % |
| harmless: `G4R_GV_FACT=1` | 0.0067 | | 1.00 | 96.23 % | +0.04 +- 0.17 % |
| **as served** | 0.0071 | 0.0004 +- 0.0002 | 1.07 | 96.07 % | +0.10 +- 0.18 % |
| **served, `G4R_GV_I8=4`** | 0.0079 | 0.0012 +- 0.0002 | 1.21 | 95.88 % | -0.06 +- 0.18 % |
| bad on purpose: 5 % noise in the dense rows | 0.0328 | 0.0267 +- 0.0013 | 6.4 | 91.31 % | **+1.05 +- 0.37 %** |

- **Int8 dense rows alone add 0.0008 +- 0.0003 KL to what is served.** That is real, found at all eight places, and small. Perplexity against the served version: -0.16 +- 0.19 %, no difference seen; the test
  would have shown about 0.2 %.
- No build-up over 4,000 tokens: the ratio is 1.20, 1.21, 1.21, 1.22 by quarter.
- The faked rounding had said 1.16, so faking it first was a fair guide.
- Not covered: prompts (the first step of each place is left out), two requests, drafts, contexts over 5,000 tokens, tasks.
- KL here is from the exact kernels, not from the original model.

## The 27B's KV formats against the original's recording (24 Dec)

Outcome: `i8` KV costs nothing that shows, `i6r` very little, `i4r` about half as much again as the pack itself; the kernel control was void

Qwen3.8-27B, StillDeadcode's IQ4R-V4 pack, Radiance 2.13.0, no plugins, drafts off, `deterministic: true`, scored against StillDeadcode's public BF16 recording. Every third document,
276,256 positions the model wrote, and the first 160,000 tokens of one coding session, 70,909 positions. Mean KL from the original; "added" is above `bf16` KV, with its 95 % range.

| KV | 196 documents | Added | Coding session | Added |
|---|---|---|---|---|
| `bf16` | 0.00337 | | 0.00248 | |
| `i8` | 0.00338 | 0.00000 (-0.00003 to +0.00003) | 0.00251 | 0.00004 (0.00000 to 0.00008) |
| `i6r` | 0.00347 | 0.00009 (0.00006 to 0.00012) | 0.00262 | 0.00014 (0.00011 to 0.00017) |
| `i4r` | 0.00516 | 0.00178 (0.00158 to 0.00200) | 0.00514 | 0.00266 (0.00243 to 0.00287) |

- **One chat of the 197 documents is left out above.** It alone scores 0.18 and gives 56 % of what `i4r` adds. With it: 0.00785, 0.00780, 0.00797, 0.01176. Left out after seeing the scores;
  the order of the formats is the same either way.
- No build-up along the coding session: every format's KL is as flat over 160,000 tokens as `bf16`'s.
- **The control is void.** A second `bf16` run with the kernel libraries in another order picked the same kernels and gave the same bytes. So this says nothing on what Radiance's own
  rounding costs, only that a repeat is exact.
- Not comparable with the card's 0.00444 for this pack: that is the challenge's private split, this a part of the public one.
- The Coder's `i8` KV moved its text 3.8 times as far as a harmless change. That is a distance between two versions of one pack, on short texts, not a distance from the original, so the two
  figures don't contradict each other, and the 27B's doesn't carry over to a model with experts.

## The live kernels against Radiance's reference (24 Dec)

Outcome: On a prompt the largest calculation error is in Radiance's linear attention (0.6-0.9 %), the prompt form that solves 64 tokens at a time; our kernels are within about one step of bf16

`RADIANCE_OP_ORACLE=*` (Radiance's `core/runtime/oracle.cpp`) runs every launch again on the reference library with the same bytes. Coder, 2.13.0, served settings, a prompt of 900
characters, the first 16 of 48 layers in 25 minutes. The figure is the **worst** element's difference over the largest element, not a typical error; one step of bf16 is about 0.4 %.

| Step | Kernel | Median of the layers | Most |
|---|---|---|---|
| linear attention, chunk scan and solve | Radiance | 0.61, 0.59 % | 0.90, 0.73 % |
| attention, `i8` KV | Radiance | 0.39 % | 0.60 % |
| dense `iq4_xs`, `q4_K` | ours | 0.26, 0.16 % | 0.50, 0.45 % |
| experts `iq2_s`, `q2_0` | ours | 0.23, 0.13 % | 0.28, 0.15 % |
| hyper-connections, read and write | Radiance | 0.19, 0.03 % | 0.40, 0.74 % |
| norms, rotation, router's matrix | Radiance | 0.09-0.20 % | 0.39 % |
| expert choice, scatter, gather, sums | Radiance | 0 | 0, choice 0.31 % |

- Not covered: `iq4_nl` and `iq3_xxs` experts (the check can't undo their layout). The log names a step's first kernel, not the one its size took.
- **With int8 dense rows,** short prompt, all steps but the experts: `q4_K` dense rows go from a median of 0.005 to 0.40 % (largest 0.85), the rest stays as it was. Radiance's own steps, untouched by us, stand
  at 0.44 (attention), 0.44 and 0.29 (linear attention) and 0.26 % (hyper-connections).
- **The expert decode kernels,** 14 launches from the first layers, the worst element as above. Int8 inputs make it 3 to 6 times the exact kernels':

  | | Exact, median (most) | As served, int8 inputs | Launches |
  |---|---|---|---|
  | `iq2_s` | 0.15 % (0.19) | 0.50 % (0.68) | 10 |
  | `q2_0` | 0.13 % (0.31) | 0.75 % (0.92) | 4 |

  So the experts' int8 costs about as much inside a kernel as the dense rows' (0.40 %), and on the text the experts forgive more.
- **Radiance's attention misses its reference by up to 9.5 % in one place, the drafter's own layer** (the launch after `mtp_enter`): 1.7, 9.2, 2.9, 1.5 % by step as served, 1.8, 5.0, 4.7, 3.7, 2.0 % with
  the exact kernels. The twelve layers of the main model stay at 0.7 % or less in all three runs. A wrong draft is rejected, so this can cost accepted drafts and never a word of the reply. Its queries reach 90,
  where the other layers' stay under 15; likely (not shown) the scores are so large that one step of bf16 in a score moves the result by per cents. Not a reason to report it.
- The expert steps are the slow ones, since all 256 experts are unpacked: check the rest with a list of names, and a few expert steps with `RADIANCE_OP_ORACLE_MAX`.
- **A forced text can't hold a character cut across two tokens** (Radiance 2.13.0, with drafts on or off): after the first half its grammar admits only tokens that finish the character by
  character rules (`core/sample/gbnf_mask.cpp`, `plan_fill`), never one named by number, `<[id]>`. The request ends with "no admissible token under its grammar". With drafts on the log blames a
  drafted token instead, which misled us first. 114 of WikiText-2's 297,053 test tokens are such halves; `enough.py` moves a place past them. Not reported upstream.

## One long text forced on every version (24 Dec)

Outcome: Int8 rounding of the dense rows is 1.16 times a harmless change on both texts and doesn't grow with length. **On ordinary text it misses the 0.002 limit by a hair (0.0021)**; the limit was set on texts where every KL is five times smaller

`tests/enough.py cipher`, a grammar of token ids, `i8` KV, plain f32 dense kernels, the rounding faked (`G4R_XQ`), greedy. Limit set before: 0.002 mean KL above the harmless changes.

| | Page with planted errors, 8,297 tokens | Code and prose, 8,000 tokens |
|---|---|---|
| own first choice is the forced token | 96.6 % | 57.8 % |
| two harmless changes, mean KL | 0.0027, 0.0028 | 0.0131, 0.0135 |
| int8 rounding | 0.0032 | 0.0154 |
| above the harmless ones (95 % range) | 0.0005 (0.0001-0.0009) | **0.0021 (0.0015-0.0027)** |
| the same as a ratio | 1.16 (1.02-1.34) | 1.16 (1.11-1.21) |
| 5 % error, on purpose: ratio | 3.43 (3.01-3.89) | 3.62 (3.42-3.83) |
| by block along the reply, int8, times the harmless ones | 1.12, 1.18, 1.04 | 1.16, 1.20, 1.13, 1.35 |
| perplexity, int8 | -0.09 % +- 0.21 | +0.38 % +- 0.46 |

- KL at a planted error is about twice that elsewhere, in every version.
- The ratio is the same on two texts whose KL differs fivefold, for the good version and the bad one. The absolute difference isn't, so a limit in KL holds for one kind of text only.
- The last block of the ordinary text, 1.35, is the highest: one block of one text, to be watched on WikiText.
- A first try forced the words and not the tokens. Versions cut words differently, and a harmless change came out as bad as the bad one. Void.

## A long reply every version writes alike (24 Dec)

Outcome: No error built up over 2,755 tokens, not even a 5 % one. As a pass or fail test it is too easy: the version made bad on purpose passed

`tests/enough.py`: the model copies a page of 2,755 tokens, so all versions write the same text and can be compared to the end. `i8` KV, plain f32 dense kernels, greedy, judged under letters.

| | Mean KL | Typical step by quarter, times the three harmless arms' | Words right |
|---|---|---|---|
| three harmless changes | 0.00005-0.00007 | 1 | all |
| int8 rounding in all dense rows | 0.00008 | 1.2, 1.4, 1.2, 1.0 | all |
| 5 % error in all dense rows | 0.00016 | 4.0, 3.5, 3.1, 3.5 | all |

- The limit (0.002) was set for short ordinary texts, where KL is some fifty times larger: a model that copies is sure of itself. Set a limit for the kind of text it is used on.
- The comparison by quarter does see the bad arm, and neither it nor int8 grows along the page. So the running state doesn't carry the error on, at least while copying.
- Eleven of twelve questions were right in every arm, the bad one too. The twelfth was cut off by the script's own limit of 24 tokens, now 80.
- Next: the page over and over until the context is full (`enough.py loop`), and the same long **ordinary** text through every version. A request's `grammar` can allow one fixed text
  only, and Radiance takes its logprobs from the raw scores, before the grammar's mask (`core/sample/sampler.h`), so they stay the model's own opinion. Read in the source, not tried yet.

## Do the parts add up to the whole? (24 Dec)

Outcome: Yes for errors of 1.5 % and more: 5 % in the experts and dense layers gave KL 0.0117 where adding the parts said 0.0122. With the output layer the typical step came out higher than the sum

`G4R_NOISE` in several parts at once, the same 132 texts and settings as the section below. The expected figures were written down before the run: what each part adds above the harmless change, added up.

| Error in | Mean KL, expected | Measured | Typical step, expected | Measured |
|---|---|---|---|---|
| experts and dense, 1.5 % | 0.0063 | 0.0043 +- 0.0015 | 2.4 | 2.27 (2.08-2.47) |
| the same and the output layer, 1.5 % | 0.0098 | 0.0084 +- 0.0016 | 12.3 | 17.0 (14.5-19.9) |
| experts and dense, 5 % | 0.0122 | 0.0117 +- 0.0036 | 11.4 | 11.3 (10.1-12.8) |

KL grows with the square of an error, so adding KL is adding errors as the root of the sum of squares. Near the noise floor it doesn't hold: five int8 expert types at about 1.0 each made 1.2, not 2.3.
The expected figures carry the spread of the runs they come from, about as wide as the measured ones.

## How much error each part stands: a known error turned up (24 Dec)

Outcome: The output layer is by far the most sensitive, dense layers about twice the experts at 5 %; no flat part, the effect climbs from a floor

Test build with `G4R_NOISE`, the same 132 texts, each against the exact build. Typical step, times one harmless change (95 % range), then mean KL:

| Error added | Experts | Dense layers | Output layer |
|---|---|---|---|
| 0.5 % | 1.10 (1.02-1.18), 0.0033 | 1.22 (1.14-1.31), 0.0032 | not run |
| 0.5 %, leaning | 1.26 (1.18-1.34), 0.0036 | 1.34 (1.25-1.44), 0.0029 | not run |
| 1.5 % | 1.49 (1.39-1.59), 0.0038 | 1.94 (1.80-2.08), 0.0052 | 10.9 (8.7-13.6), 0.0062 |
| 5 % | 4.47 (4.07-4.91), 0.0068 | 7.96 (7.22-8.78), 0.0081 | 185 (141-243), 0.063 |

- For scale: every int8 expert together 1.21, `i8` KV 3.8. Int8 dense rows at about 0.55 % would cost what the int8 experts do.
- The output layer has nothing behind it: its error is the change in the scores. It stays exact.
- This replaces the trigger idea in "One kernel's shortcut at a time" below. A floor that flips of experts would explain, plus a steady climb, fits; flips not counted yet.
- The reference here had int8 experts off but the bf16 pair forms of the dense and output rows on (`coder-default.env` sets them), so it isn't the "exact" of the table below. Both arms
  of each comparison shared them, so the differences stand.
- Limits found on 24 Dec: only 105 of 132 texts still agree at token 12 and 53 at token 47, and those left are the confident ones; half of the mean comes from 1 % of the steps; nothing
  here says what happens over a long reply.
- One harmless change is the yardstick for all of it; repeat with others before relying on differences under about 1.3.

## Two floors for each part of a step: time and error (24 Dec)

Outcome: The dense layers are at their error floor and about 2 ms above their time floor, so that is where to spend: int8 dense rows, never tried

Coder, two token rows. Time: the v0.1.5 trace, floor from bytes at 639 GB/s. Error: calculated on made-up activations, relative to each step's own output; being measured against exact
sums. The error floor is what stays when the step is done exactly and only its result is rounded to bf16, the format the engine passes on. "Text" is a typical step's move against a harmless change.

| Part | Time, ms | Floor | Room | Error | Floor | Text | Reading |
|---|---|---|---|---|---|---|---|
| Dense layers | 5.24 | 3.32 | **1.9** | 0.17 % | 0.17 % | 1.07 x | all accuracy kept, most time to win: **spend here** |
| Experts | 4.23 | 2.5 (1.6-3.1) | 1.7 | 1.25 % | 0.41 % | 1.21 x | already spent, and cheap |
| Hyper-connections | 1.46 | - | with dense | about 0.17 % | 0.17 % | - | Radiance's kernels |
| Output layer | 0.84 | 0.82 | 0 | next to none | next to none | with dense | finished both ways: leave exact |
| Linear attention | 0.75 | 0.35 | 0.4 | about 0.17 % | 0.17 % | - | Radiance's |
| KV cache `i8` | memory | - | - | 0.1-1.1 % | 0.17 % (bf16) | 3.8 x | the dearest item; it buys context, not speed |
| Sum of all layers, in bf16 | - | - | - | about 1.15 % | engine's format | - | Radiance's; the largest that no switch shows |

**The candidate:** activations as int8 on the dense K-quant rows (`q4_K`, `q5_K`, `q6_K`), as the experts have them. The codes fit int8. Against today's bf16 pairs it halves the bytes read
from LDS for each weight row, over half of what a further token row costs, and one four-way dot does the work of two pair dots. Expected error about 0.5 %, as in one expert matrix.
Against it: `iq4_xs` experts in int8 leaned and read KL 0.055, so each type is scored alone.

**Prompts:** int8 matrix instructions run at twice the bf16 rate on this card (353 against 176 T/s). Strata's int8 prompt experts gave +16 to +20 % on an R9700 with the IQ3 packs, and first-token KL no
different (its docs, read 24 Dec). Ours use bf16, for the same old reason.

## IQ3_S's speed bracketed, and the first shortcuts for it written (24 Dec, CPU only)

Outcome: IQ3_S's own kernels are the Coder's; its extra 8.5 ms a step is experts copied from RAM, more than every kernel shortcut can give. `G4R_TOPK`, `G4R_ROUTE_LOG` and `G4R_I8_NLP` written, not built

Worked out with no card, from RESULTS.md, the v0.1.5 trace and the bench tables above. The full inventory, each kernel with its floor and every candidate, is [SHORTCUTS.md](../SHORTCUTS.md).

- **The bracket.** IQ3_S has the Coder's type in every layer and the same 979 MiB of experts for a token row. At about 1.85 tokens a step, 76.6 tok/s is 24.2 ms against the Coder's 15.6. Its 512
  experts a layer take 47 GiB against about 18 GiB of room on the card, and a copy over PCIe 3.0 costs 0.18 ms: about 40 copies a two-row step (94.75 % on the card, RDNA boosts' figure)
  make 7.3 ms, within 15 % of the 8.5 left over. **All the Coder's kernel gaps together are 5.8 ms**, and reaching IQ3_XXS's speed needs 5.5: kernels alone can't keep IQ3_S from being dropped.
- **The arithmetic floor of each expert type** (one 32-weight unit a lane): at one token row, every type's instructions take half its memory time or less (iq3_s 4.3 and 3.1 clocks with
  `BITS` against 8.8). So an exact expert shortcut can close at most the gap between the bench's share of memory speed and 100 %: 5-9 % for the IQ3_S types, about 0.2 ms a step.
- **Searched first:** `tools/attempts.py` for top_k, draft experts, in place, prefetch, pinned; the inference-optimisation notes of 22-24 Dec; two papers (REFERENCES.md: 2610.28369 on static against
  dynamic expert counts, 2412.00099 on routing that prefers cached experts). The draft head with fewer experts was tried on 14 Dec (no gain on the Coder, and a head narrower than the routing
  buffers broke `moe_gather`), so `G4R_TOPK` sets one width for the trunk and the head. Misses are copied, not read in place (21 Dec), so only the routing can avoid them.

| Switch | Class | What it does | CPU check | Expected |
|---|---|---|---|---|
| `G4R_TOPK=N` | lossy | N experts a token (trunk and draft head) in place of 10, weights renormalised as before | none possible: it changes the calculation | IQ3_S, one request: 85-90 tok/s at N = 8, 94-105 at 6, if drafts are accepted as often; the Coder 0.7 ms at 8 (bytes only). KL unknown: well above the harmless floor is likely |
| `G4R_ROUTE_LOG=FILE` | measuring | every decode step's routing (chosen experts, weights, the 32 best scores) to a file | `tools/route_study.py --self-test` | how much weight ranks 9 and 10 carry, how many experts two rows share (the largest unknown in the step's floor), and what Cache-Prior would save |
| `G4R_I8_NLP=1` | exact | `iq4_nl` int8 values looked up by two permutes and an AND, no 32-bit multiply | every one of 65,536 inputs the same bits; the permute emulator matches the gfx1201 compiler's folding for all 256 selectors (`tests/shortcut_check.cpp`, `tests/shortcut_count.sh`) | 48 issue clocks a 32 values for 72; the down rows already run at memory speed, so 0 served |

None was compiled here: the cloud has no Radiance headers. `tests/quick.sh iq4_nl` compiles the kernel change in about 80 s; the other two are in the model plugin and need the full build.
The test list is in the shared folder (`shortcuts/test-list.md`).

## The Coder against the original Flash-Next (24 Dec)

Outcome: The Coder pack is KL 0.91 from the original on general text (0.57 on code) and IQ3_S, not pruned, 0.17. Int8 dense rows' 0.0008 is about a thousandth of the Coder's own distance

Radiance's `kld-ref`, 31,788 positions of [jyohukuchan's recording](https://huggingface.co/datasets/jyohukuchan/qwen38-flash-next-bf16-logits) (revision `5294aa9`, checksums checked, 512 likeliest tokens and the
rest as one sum), 2.13.0, served switches, no drafts, `deterministic: true`. Ranges are 95 %, over blocks of 256 positions.

| | All text | WikiText-2 | Code | Same first choice, all | Next token's loss, all |
|---|---|---|---|---|---|
| Coder, bf16 KV | 0.914 (0.80-1.04) | 0.990 | 0.570 | 71.8 % | +0.58 |
| Coder, `i8` KV | +0.008 (0.004-0.012) | +0.007 | +0.018 | 71.9 % | +0.59 |
| Coder, prompt experts off the matrix unit (`G4R_NO_WMMA=1`) | +0.002 (-0.002-0.007) | -0.002 | +0.017 (0.003-0.032) | 71.8 % | +0.60 |
| IQ3_S, bf16 KV | 0.172 (0.16-0.19) | 0.175 | 0.238 | 87.8 % | +0.05 |

- **The recording is a fair match.** The recording's authors have two other 3-bit packs of the same model, in the engine that made it, at 0.156 and 0.159 on the same WikiText-2 rows. IQ3_S in Radiance has 0.175, so the two engines
  add little that shows.
- **The Coder's distance is its pruning,** not its bits: it lacks half the experts, chosen for code. IQ3_S has the same formats and a fifth of the distance. It is largest where the Coder was not meant to
  go: 4.4 on Japanese, 1.1 on Chinese, 1.0 on English prose, 0.3-0.65 on code. Part of it is meant, so it isn't all loss.
- **Prompt experts on the matrix unit** are no further from the original than the plain kernels. They had no score before.
- **Not covered:** the decode kernels. This reads the text as a prompt; their cost was measured against the exact kernels on WikiText-2 (0.0004, and 0.0008 for int8 dense rows).
- Not comparable with the 0.0224 and 0.068 on other packs' cards: another text, mask and engine.
