# G4: n-gram lookup (plan item B7)

Two patches on gguf-on-radiance b4fdbf7, one commit each, both behind one runtime switch that is off by default. Plugin only: no Radiance patch, no copied Radiance code beyond the plugin's existing modified copy of `rad_block_ple.h`. No weights, configs or context length change.

| File | What it is |
|---|---|
| `0001-...lock-keeps-the-n-gram-table-.patch` | Form 1, table placement (`Q4G_NGRAM=lock`). Adds `plugins/qwen4exp_gguf/q4g_ngram_warm.h`; hooks it in `rad_block_ple.h` |
| `0002-...ahead-fetches-the-next-verif.patch` | Form 2, one step ahead (`Q4G_NGRAM=ahead`). `rad_block_ple.h` only. Applies on top of 0001 |
| `test/warm_test.cpp` | Host test of the lock thread on a plain file (no GPU, no Radiance) |

Apply: `git am 0001-*.patch 0002-*.patch` on b4fdbf7, then build as usual.

## Why the lookup is slow

With `ngram-placement: disk` the 26.8 GiB Q4_0 table is Radiance's mapped tier: a pointer into the container's mmap, advised `MADV_RANDOM`, resident only as far as the page cache keeps it. A cold row costs about two synchronous 4 KiB reads (codes page and scale page). `tools/serve.sh` runs the container with `--memory 31g`, and the page cache is charged to that cgroup along with the 4 GiB pinned host pool, the prefix cache and the process, so the whole table can never stay resident. That fits the 2 to 3.5 ms profiled for the depth-1 verify's 32 rows against 0.23 ms warm.

## Form 1: `lock` (table placement)

**What changes.** On the first trunk step, `PleLayer::ids()` reads the planes' addresses (`rad_weight_ptr`) and hands them to a detached host thread at nice 10. The thread:
1. checks that each plane lies inside one file-backed mapping (a RAM or VRAM copy is left alone and logged), and logs how much is resident already (mincore);
2. walks the planes smallest first (scale, then codebook, then codes) in 256 MiB pieces: `MADV_WILLNEED` on the piece, then `mlock`;
3. before each piece, checks the room left: the cgroup limit (v2 `memory.max` or v1 `memory.limit_in_bytes`; MemAvailable without a limit) less non-reclaimable use (current less file LRU) less a margin. It stops when the next piece doesn't fit, at the first mlock error, or when the table is done.

With 31g and the 4 GiB pool, expect the scales (about 3 GiB) and roughly 17 to 19 GiB of the 23.6 GiB codes to lock. So every scale read is warm and about three quarters of code reads are.

**Why it's byte-identical.** It only changes which pages are resident. The gather (Radiance's own `embed_lookup_planes`) reads the same mapping, the same bytes, in the same order. No op, buffer or issue changes; nothing is issued from the hook.

**Risks.**
- A margin too small for memory the process allocates later: the cgroup reclaims other page cache harder or, at worst, OOM-kills the container. That's why the margin defaults to 3 GiB and is a switch.
- The warm-up reads the table once (tens of seconds at drive speed) and competes with the first requests' own misses.
- Other mapped weights lose page cache to the locked table.

## Form 2: `ahead` (one step ahead)

**What changes.** Radiance already has a draft-pass hint for the n-gram rows (`ngram_hint` hist and round ops, then a gather into `b_hint_emb`, which nothing reads). The plugin's copy declared it only for the E4M3 and bf16 tables, on the grounds that "rows in RAM have no reads to start early". Here the planes rows are on the mapping, not in RAM, so with `ahead` the hint is declared for the planes form too, using `embed_lookup_planes` with the same params and weights as the step's own gather. At depth 1 the history pass hashes the token the last verify chose, and the hint fetch is issued last in the draft pass. The host faults those 16 rows into the page cache while the card drafts. The draft token's own 16 rows can't be known ahead, so this roughly halves the cold rows a verify waits on.

**Why it's byte-identical.** The added ops are Radiance's stock ops, and their only output is `b_hint_emb`, which no op reads. The step's gather, its ids and its output are unchanged. The draft pass gains one host op and some PERSIST buffers, which affect timing only.

**Risks.** If the host runs the hint gather in line with the draft pass, it can lengthen the draft by the time of 16 cold rows instead of hiding them. The host check shows which. If no loaded library declares `ngram_hint`, nothing is declared and a log line says so.

## Switch values

| Variable | Values | Default |
|---|---|---|
| `Q4G_NGRAM` | unset, `0`, `off`: today's build. `lock`, `ahead`, `both` (or `lock,ahead`). Unknown words are ignored with a note at declare | off |
| `Q4G_NGRAM_LOCK_MARGIN_MIB` | MiB kept free under the memory limit when locking | 3072 |

Pass through serve.sh as e.g. `Q4G_ENV="-e Q4G_NGRAM=lock"` (add `-e Q4G_NGRAM_LOCK_MARGIN_MIB=4096` to widen the margin).

Log lines to look for:
- `q4g: ngram lock: ...` at start (size, % resident, room, cgroup) and at the end (`X of Y GiB locked in T s, stopped at ...`)
- `Q4G_NGRAM=ahead: the draft passes fetch the next verify's n-gram rows`, or the reason it wasn't declared

## Host gate (plan section S, step 4)

Run each form on its own, then `both`, at depth 1 with forced chaining and the hc work paused, as the H0 reference was taken:
1. **Bytes:** `cmp` each output against the H0 depth-1 reference. Any difference fails the form.
2. **Speed:** tok/s against the 90.0 / 81.0 / 87.1 baselines.
3. **Logs:** for `lock`, the stop reason and GiB locked; for `ahead`, the declare note.
4. **Profile:** the `embed_lookup_planes` time per verify. With `ahead` the profile also shows a second `embed_lookup_planes` row at M=16 in the draft passes; split by M when reading it.
5. Watch the container's memory for the first minutes with `lock` (`podman stats`).

R3 decides which form stays.

## What was checked in the cloud

- **Syntax:** clang 18 `-fsyntax-only -Wall -Wextra -Wshadow` on `rad_block_ple.h` at b4fdbf7, after 0001, and after 0002, against the Radiance 2.2 ABI and arch headers (stub `rad_linear.h`, since the 2.9 SDK headers aren't reachable from here). No errors, and no warnings in plugin files. The 5 warnings left are in Radiance's `rad_fp8.h` and are the same at b4fdbf7. g++ 13 fails on Radiance's own headers, the same way before and after.
- **Lock thread (`test/warm_test.cpp`)** on a 1 GiB mmapped file with `MADV_RANDOM`, page cache dropped before each run:
  - margin 3 GiB: all locked (1.00 of 1.00 GiB in 10.5 s, 100 % resident)
  - margin 16 GiB: nothing locked, stopped at the memory limit
  - margin 12.6 GiB: 0.62 of 1.00 GiB locked, stopped at the memory limit
  - a heap plane was left alone; a second call was ignored
- **gfx1201 registers, spills, LDS:** no device code changed (no `.hip` file is touched), so every kernel's VGPR, SGPR, spill and LDS counts are those of b4fdbf7.

## Not checked here

No GPU, no Radiance 2.9 build, no real model. Not yet known:
- whether `ngram_hint` is declared in the maintainer's 2.9 build
- how Radiance schedules the hint gather
- real lock sizes under the 31g cgroup
- byte identity on the card

## Overlap with other groups

- **G5 / B9:** `host-pool-mib 4096` holds 2.4 GiB in use. Shrinking it frees room for the lock. That's a serve setting, left to G5.
- `ngram-placement: ram` would pin 26.8 GiB and can't fit 31g. It isn't part of this patch, and no serve config was changed.
- Only `plugins/qwen4exp_gguf/rad_block_ple.h` and the new `q4g_ngram_warm.h` are touched.

## Branch

The two commits sit on branch `g4-ngram` from b4fdbf7 (3addb70 lock, a9e2fa8 ahead). `g4-ngram.bundle` here holds that branch: `git fetch /path/g4-ngram.bundle g4-ngram:g4-ngram` in a clone that has b4fdbf7, or apply the two patches with `git am`. The host check runs in the one-sitting script (coder-builds/g9-host/), not separately.
