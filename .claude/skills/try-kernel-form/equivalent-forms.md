# Find equivalent forms of a calculation

For a kernel that waits for arithmetic (prompts, the table types). A kernel at memory speed gains only from reading fewer bytes. An hour at most, no card.

1. **Write the step as a formula, with the storage in it.** Not `y = W x` but, for `iq2_s`: `y = sum over blocks of d x sum over groups of (2n + 1)/8 x sum of (sign x g x x)`, with `g` in {8, 25, 43}, `n` 4 bits,
   `d` an f16 a block of 256. The rewrites hide in the parts a plain formula leaves out.
2. **Count the main loop** of the finished kernel: multiplies, permutes, conversions, table reads, waits, registers, spills, by what each is *for* (unpack, scale, matrix, staging). The largest purpose that isn't the
   matrix itself is the target.
3. **Go through this list,** and write one line for each: what it would remove, what it would add.

   | Rewrite | Ask | Example here |
   |---|---|---|
   | **Move a factor** | can a scale go into the weight, the input, or the end of a longer sum? | `iq2_s`: `(2n+1) g` is at most 1,333, exact in f16, so one scale a block and not sixteen |
   | **Merge a factor into a lookup** | few different values times few scales? | three sizes x sixteen scales: a table of 128 bytes, no multiply |
   | **Another number format, still exact** | how many bits do the products really need: bf16 holds 8, f16 11, f32 24? | products too long for bf16 fit f16 |
   | **Reorder or lengthen a sum** | does a longer chain in the matrix unit save additions outside it? | another order: other last bits, no rounding step more |
   | **Do it once** | is the same thing worked out in every block, for every expert, or for both gate and up? | inputs rounded once a launch, not in each of ten experts |
   | **Split or merge launches** | mostly loses: a merge repeats work in every block of a dear launch | `docs/attempts`, folded kernels |
   | **Narrower or wider blocks** | registers against unpacking more often | 32 tokens a block: 3-4 % slower on experts |
   | **Fewer multiplications** (Strassen) | needs sums of weight blocks, so unpacked weights | not for packed weights |

4. **Drop what can't win:** estimate instructions, bytes, registers and table memory for each. Three blocks have to fit in a pair of units' 128 KB, and 256 registers is the end.
5. **Prove the rest equal** before any kernel: exhaustively where the values are few (all scales times all grid values, in Python), then in `tests/host_check.py` against `Gg<T>`, value by value. Check the *inputs'* real range too,
   from a recording (`tools/tolerance.sh`), when the format changes.
6. **Say which kind of equal it is:** the same bits; another order of the sum (noise, scored with the whole set); or rounded somewhere new (an accuracy cost, `accuracy-budget`).
7. Back to step 5 of [the skill](SKILL.md): write it behind a switch, count the loop again, bench.

Test the smallest pieces first: `iq3_s`'s fold compiled, counted well and was wrong in three values of four (`__builtin_bit_cast` on one element of a vector reads the first element). `host_check` caught it in 15 seconds, before the card.

The count isn't the time. `iq3_s` had a third fewer instructions than `iq2_s` and was 11 % slower, so only the bench decides.
