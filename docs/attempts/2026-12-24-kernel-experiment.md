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

Outcome: Two leads: one norm a stream in the drafter, and missing experts computed by the CPU. Neither tested here

Read at `112694e`: `docs/AMD_HIP.md`, `EXPERTDEC.md`, `DGX_SPARK_LINUX.md`, `r9700_q4_draft.hpp`. It runs the same GSQ-RCO packs on the R9700. Their machines have
PCIe 4.0 and stronger processors, and their tests other prompts, so the speeds are for orientation only.

| | Strata, R9700, one request | Here, [RESULTS.md](../RESULTS.md) |
|---|---|---|
| Q2_0 decode | 96.3-98.5 tok/s (0.1.40, 17 GiB of the card kept free) | 120.0 |
| IQ3_S decode | 94.6 at 8K, 84.4 at 32K (0.2.7) | 76.6 |
| Coder prompt, 16K | 2,700 tok/s (0.1.32, old) | 3,280 |

- **One norm for each of the drafter's four streams, not one over all four** (`--mtp-hnorm stream`): drafts accepted 0.60 to 0.63, decode +4.3 % on IQ3_S (DGX
  Spark). Radiance went the other way in 2.11.0, as a fix towards the reference, so this may lose. It touches drafts only: the main model still checks every one.
- **The CPU computes most of the missing experts** in place of fetching them: IQ3_S 86.1 to 94.6 tok/s at 8K, 67.2 to 84.4 at 32K. It changes bits (KL 0.0013).
  Their processors have many more cores than our four, so time one expert on ours before anything else.
- **Already here in some form:** the table and activations staged in LDS, one weight decode for all token rows, an int8 kernel for gate and up on prompts, and the draft
  stop at 0.5 (STATUS). Their empty-block pad was tested on 19 December: no gain.
- `r9700_q4_draft.hpp` has step times for 1-32 token rows, only 0.6-1.5 ms a row. It doesn't name the model, so they are not a target for us.
