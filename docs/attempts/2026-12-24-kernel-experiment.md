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
