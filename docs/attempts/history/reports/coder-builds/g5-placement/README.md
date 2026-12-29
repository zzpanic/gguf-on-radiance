# G5: weight placement at load (B9, B10)

On gguf-on-radiance `b4fdbf7`. One patch (B10), behind a runtime switch that is off by default. B9 has no
patch: placement is decided inside Radiance, so its act is a serve setting, written up below for you to decide.
Plugin only, no Radiance patch, no copied Radiance code, no serve config changed, nothing pushed. The model file
on disk is not touched by either.

| file | what |
|---|---|
| `0001-q4g-iq2_s-experts-as-two-block-super-blocks-at-load-.patch` | B10, switch `Q4G_IQ2S_SB2=1`. `git am` on b4fdbf7 |
| `compile-summary.txt` | gfx1201 resource use of every kernel, before and after |
| `compile-summary-g9.txt`, `compile-summary-g9-i8.txt` | the same check on the test branch: VGPRs and scratch of every new kernel next to its iq2_s twin |
| `g5-placement.bundle` | the same commit (ea93089) on branch `g5-placement` from b4fdbf7, as a git bundle |
| `0001-on-g9-stack-q4g-iq2_s-experts-as-two-block-super-blocks.patch` | B10 rebased onto the test branch `g9-stack` (head 4d56693, with B2, B1 and the n-gram commits). `git am` on 4d56693 |
| `g5-placement-g9.bundle` | that commit (16bedf9) on branch `g5-placement-g9`, needs 4d56693. Use this one for the test branch |

## Result on llama (2026-12-13)

Served on build 6d6a9b2 against the 86.03 tok/s reference, output byte-identical: **B10 gave 85.88 tok/s (-0.2 %,
level, within the run-to-run spread).** It is not worth turning on; leave `Q4G_IQ2S_SB2` unset. Its kernel check
was still running when this was written. **B9 was not run, and you chose to drop it**: its serve options below stay
untested and unused.

## B10: iq2_s experts reordered in memory at load (`Q4G_IQ2S_SB2=1`)

**What changes.** With the switch on, the layout hook stores each routed iq2_s expert whose K is a multiple of
512 as 164-byte super-blocks: two llama.cpp blocks of a row with their fields gathered (all 16 units' `qs`
words, then their sign words, then `qh | scales << 8` a unit, then the two `d`). A 32-value unit is then four
naturally aligned loads instead of five (one of them two byte loads). Counted in the compiled kernels: the
decode kernel's weight loads go from 85 to 69, the int8 kernel's from 31 to 28, the matrix-core kernel's
from 127 to 109. Rows keep the same bytes and shape, so **no extra memory** (headroom used: 0).

On the Coder that is the routed `gate_up` experts (K 2560), and the MTP head's if they are iq2_s. The routed `down` (K 640)
can't be iq2_s (its blocks are 256 values), so it is left alone. Dense weights and the embedding are left
alone. Nothing on disk changes: the bytes are rearranged in the load buffer the engine already fills from the
file's planes, and `unrelayout` gives the 82-byte blocks back (the oracle uses it).

**Why output stays byte-identical.** The kernels read the new form through a new type id, `GG_IQ2_S2`. Its
`load` fills exactly the same four raw words as `GG_IQ2_S`'s load, bit for bit, and it inherits iq2_s's decode,
int8 dot, table and matrix-core fragment code, so every value, every product and every sum is computed the
same way in the same order. Unit indices and activation offsets are unchanged (`b * QK + goff` gives the
same position). `gg_moe` still makes every choice (band, int8 or exact, matrix cores, names in
`Q4G_I8_TYPES` / `Q4G_NO_WMMA`) on iq2_s and only swaps the kernel it launches.

**Switch.** `Q4G_IQ2S_SB2`: unset, empty or `0` is today's build; anything else is on. Read once a process by
one function (`q4g_sb2.h`) that both the layout hook and the launch use, so they can't disagree. Through
serve.sh: `Q4G_ENV="-e Q4G_IQ2S_SB2=1 -e RADIANCE_AQL_HOST_CHAIN=1"`. The stored form gets its own layout tag
(`ggml_iq2_s_sb2`), so if anything else ever reads the same weight expecting the stock tag, Radiance refuses at
build with a message instead of misreading it.

**For G1 and G2.** The reorder changes what the kernels index only through the new type id: `gg_i8_kernel`
(G1) and `gg_gemv_kernel` (G2) are not edited, but they get a new instantiation whose `Q::load` reads the new
form, with `Q::UPB` 16 and `Q::BB` 164 in place of 8 and 82. Code in those kernels that only goes through
`Q::load`, `Q::UPB`, `Q::BB`, `Q::QK` and `Q::goff` keeps working. Code that hard-codes the 82-byte iq2_s
layout, or adds a new per-type list or switch, needs a `GG_IQ2_S2` line too. The patch touches their files
only at the dispatch lines (`gg_launch_gemv`, `gg_launch_tiled`, `gg_tab_bytes`, the `GG_I8_EMIT` list,
`gg_load_table`, `gg_moe`), so a merge with G1 or G2 should conflict there at most.

**Compile check (cloud, no GPU).** clang 20 + HIP 5.7 headers + the public Radiance fork's ABI headers,
`--offload-arch=gfx1201 -O3 -ffp-contract=off -nogpulib`, with and without `-DQ4G_I8`, both `.hip` files.
No errors or warnings. Every kernel that exists at b4fdbf7 compiles to the same VGPRs, scratch and
instruction counts (134 of 134, 156 of 156 with `-DQ4G_I8`, 18 of 18 matrix-core). The new sb2 kernels use
the same VGPRs as their iq2_s twins, with one exception: **the chained int8 kernel goes from 96 to 105
VGPRs** (the unchained one 95 to 96). By the compiler's occupancy formula that is 16 to 12 waves a SIMD,
though its 16.6 KiB of LDS a block may already hold it near that. The kernel check below shows whether it
costs anything. This is not the SDK's compiler, so the counts on your box can differ a little.

**Host tests (cloud).** `tests/sb2/run.sh ABI_DIR` (plain g++, no GPU): every unit's four words and every
matrix-core slab's eleven words are equal between the two forms (0 differences over 1280 rows of 2560); the
layout hook with the switch off and on gives the stock tag and bytes for dense weights and for an expert with
K % 512 != 0, the sb2 tag and the rearranged bytes for a K 2560 expert, and `unrelayout` returns every plane
byte for byte.

**On the test branch (`g9-stack`, 4d56693).** B10 conflicted with B2 at the int8 dispatch block, where B2 split
`GG_I8_EMIT` into per-switch forms. The rebase keeps B2's block and adds `if (lt == GG_IQ2_S2) GG_I8_EMIT_UP(GG_IQ2_S2)`
in front of the iq2_s line, and adds `GG_IQ2_S2` to B2's gate_up list (`kUp`) in `gg_i8_kernel`. So **sb2 gets B2's
forms**: with `Q4G_I8_EARLY=1` (and the PIPE and WIDE trials) the sb2 kernel takes the same early, pipelined or wide
loads as iq2_s, and both switches can be on together. B2's forms only change when loads are issued and go through
`Q::load`, `Q::UPB` and `Q::BB`, so they read the super-blocks unchanged, and the int8 dot ignores the unit index, so
16 units a block need nothing new. B1 (`Q4G_I8_TRI`) is for the down types and does not touch iq2_s.

Compiled again on the rebased tree against 4d56693 (same compiler and flags, with and without `-DQ4G_I8`; the
matrix-core file is unchanged by the test branch, so its result above still holds). No errors or warnings. Every
kernel that exists on 4d56693 is unchanged (137 of 137, 206 of 206 with `-DQ4G_I8`: VGPRs, scratch, instruction mix).
**No sb2 kernel uses scratch, so nothing spills.** The int8 kernel per form, VGPRs (waves a SIMD by the formula):

| form (`Q4G_I8_*`) | chained, iq2_s → sb2 | unchained, iq2_s → sb2 |
|---|---|---|
| none | 96 (16) → 105 (12) | 95 (16) → 96 (16) |
| EARLY (B2-1, the one the sitting runs) | 96 (16) → 105 (12) | 95 (16) → 96 (16) |
| PIPE (trial, off) | 124 (10) → 125 (10) | 123 (10) → 124 (10) |
| PIPE + EARLY | 124 (10) → 125 (10) | 123 (10) → 124 (10) |
| WIDE (trial, off) | 105 (12) → 111 (12) | 96 (16) → 110 (12) |
| WIDE + EARLY | 125 (10) → 139 (10) | 124 (10) → 138 (10) |
| WIDE + PIPE | 153 (9) → 159 (9) | 144 (10) → 158 (9) |
| all three | 153 (9) → 159 (9) | 144 (10) → 158 (9) |

With forced chaining, the served forms (none and EARLY) are 105 VGPRs, the same as before the rebase, and well inside
the 128 that keeps 10 waves. The sb2 forms cost at most 14 VGPRs over iq2_s, and only the PIPE and WIDE trials that
the test branch already keeps off go past B2's own 123-154; none spills. The decode and prefill sb2 kernels have the
same VGPRs as iq2_s. Host tests rerun on the rebased tree: all pass.

For the sitting's switch list, the B10 line can be: `B10 | -e Q4G_IQ2S_SB2=1 | moe:iq2_s | G5 | | iq2_s experts
reordered at load (runs only if RUN_B10 says so)`. `tests/moe_bench.sh` passes the switch through to the bench.

**Not checked here:** anything on the card. The kernel check and the H run below are the real test.

## B9: host pool placement (no patch)

**Why there's no plugin patch.** Which expert lives in VRAM and which in the 4 GiB pinned host pool is decided by
Radiance's planner (expert-tiered strategy: draft head first, then a popularity profile, then heat promotes
during the run). The layout hook only says what bytes a weight holds, not where. The plugin could add a
diagnostic or change an access class, but neither moves a byte, so I didn't write one. What does move bytes
is serve settings, and I haven't changed any. I read the planner in the public fork, not 2.9.0 itself, so check
each flag with `radiance serve --help` first.

**What you could try (your call):**
1. **Rank experts by real decode routing.** Serve once with `--expert-stats build/xstats.json` (counted from data
   the engine already copies back: no device work). Then serve with `--expert-profile build/xstats.json`. The
   default ranking comes from the container's profile, which the planner's own notes say is prefill-heavy.
   Optional `--expert-pin-top F` stops heat from demoting the hottest fraction F.
2. **Vision tower to RAM** (`vision-tower-placement: ram`, as in your BetterBench run): 857 MiB of VRAM goes to
   experts, so fewer stream from the pool.
3. **Smaller host pool.** R0 found 2.4 GiB of the 4 GiB pool in use. The log line from R0 (not in the project
   files, so I couldn't size this) says what the pool must hold.

**How this meets G4's n-gram lock.** The pool is pinned memory charged to the same 31g container as the
n-gram table's page cache, so every MiB the pool gives up is a MiB more of the 26.8 GB table the lock
(`Q4G_NGRAM=lock`) can keep resident. Item 2 works the other way: the vision tower then takes 857 MiB of
pinned host RAM, but the experts it lets into VRAM leave the pool, so pairing it with a pool smaller by the
same amount keeps the lock's room unchanged. A good order: 2, then 3 sized from the new log (in-use plus a
margin), then 1. If the pool is too small, check the log for experts falling back to the file tier, which
would be far slower.

**Why output stays byte-identical.** All three change only where each weight's bytes sit. The same kernels read
the same bytes, so every logit is the same.

## Host gate

Run in the one sitting on llama, not separately.

1. **Kernel check (no server, about 5 min).** Build once with `-DQ4G_I8`, then run each line with the switch
   unset and with `Q4G_IQ2S_SB2=1`. The two `checksum` lines must match. Record µs and GB/s.
   - `tests/moe_bench.sh -DQ4G_I8 -- iq2_s 1280 2560 1 10 table i8` (decode, int8)
   - the same at tokens 2 (`... 2560 2 20 table i8`)
   - `tests/moe_bench.sh -DQ4G_I8 -- iq2_s 1280 2560 64 640 table` (prompt side: matrix cores)
   - `tests/moe_bench.sh -DQ4G_I8 -- iq2_s 1280 2560 1 10 table` (decode, exact kernel)
2. **H run** as in host-runs.md: depth 1, forced chaining, `Q4G_I8=1`, with `-e Q4G_IQ2S_SB2=1`. The sweep's
   four prompts and `tests/mtp_bench.py` three times, `cmp` against H0, `gpu errors: 0`, then tok/s against
   90.0 / 81.0 / 87.1. Keep it only if every output is identical and it's faster.
3. B9's serve settings, if you choose any: one at a time, same H run and `cmp`.

The plan's sitting order tests B10 only if G1 leaves the experts under about 450 GB/s. Step 1 prints that figure.
