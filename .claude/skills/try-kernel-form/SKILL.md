---
name: try-kernel-form
description: Try a faster form of one existing kernel in minutes - a number-format trick, another instruction, a smaller table - with both forms in one build, a 0 1 1 0 bench and a bit-for-bit check. Use for "would X make this kernel faster", or before spending a full build on an idea.
---

# Try a form of a kernel

For a new type or shape use `add-kernel`. This is its fast inner loop; what wins still goes through the full build and the server.

1. **Search first** (`find-prior-work`).
   **No idea yet, or only one?** Get a list first: [Find equivalent forms](equivalent-forms.md) writes the step as a formula and goes through the ways to calculate the same thing.
2. **What holds the kernel back?** Bench it with the served switches and compare with its bytes at 639 GB/s. Near the floor: stop. Far from it, with time
   following the number of values and not the bytes: arithmetic, so count the instructions of its inner loop, slow ones first (a 32-bit multiply costs about four).
3. **Ask three things of the calculation:** what is it for, do the stored bits already hold most of the answer, and how wrong may it be? The first two find
   exact tricks, which need no quality test. The third goes through `accuracy-budget` first: the step must tolerate it on the measured chart, and it must be able to save 0.3 ms served.
   Try exact ones first: they cost nothing from the accuracy budget. They help where a kernel waits for arithmetic (expert types with a lookup table), and more with each further
   token row, as the weights are read once and the sums repeat. They do nothing for a kernel at memory speed (the output layer), or where the card has the instruction already.
4. **Work out the most it can save** a step, for each pack: the packs mix weight types differently (`docs/OPTIMISING.md`, last table), so a form can be worth nothing on
   one and most on another. Under 0.1 ms and no other reason (power, other packs): stop.
5. **Prove an exact trick on the CPU,** over every input where that is possible.
6. **Write it behind a switch,** default off, both forms in one build, announced in the log.
7. `tests/quick.sh TYPE,TYPE` builds only those types (1.5 to 4 minutes, no card).
8. `SO=build/quick/NAME.so tests/form_bench.sh SWITCH TYPE...` times it at 1, 2 and 4 token rows and compares the bits. The gain must be well beyond the
   spread between repeats.
9. **Won:** try the other types with the same code, then the full build, `tests/chain_check.sh`, and a served A/B with `tools/profile/power.py` beside it.
   **Lost:** take the code out. Either way: a section in `docs/attempts/`, with the reason.

A trick that won in one kernel is a guess in the next: signs by arithmetic lost 7 % in a prompt kernel on the day another way of doing them won 9-21 % in the decode kernels.
