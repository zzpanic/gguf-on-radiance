# Durable lessons

The standing lessons from the speed work, one line each, and where the full record lives. The full records are in
[attempts/README.md](attempts/README.md) (results and dropped ideas), the round's sections, and the docs named
here; this page is what a fresh agent reads first. A round that produces a new standing lesson adds its line here
in the same commits that record the round (AGENTS.md, Testing: the write-back).

| Lesson | Where the full record is |
|---|---|
| A type added to a row needs all five registration surfaces: `kGgTypes`, `gg_tab_bytes`, the dispatch switches, the row's constraint in `g4r_plugin.cpp`, and the tests' `block_scales.h`; one missing is a `RAD_E_DTYPE` that a served model hides | [NEW-KERNELS.md](NEW-KERNELS.md) section 4; 21 Dec step 3 |
| The sources must be final before a build starts: the compiler reads them at parse time, so an edit mid-build is not in the object and nothing warns; a raw `podman`/`cmake` invocation bypasses the `source_id.sh` record | [BUILD.md](BUILD.md); 21 Dec step 3 |
| GPU counters read 0 at `profile manual`, nonzero at `profile_*` — the profiling level is the gate; multi-counter PMC sets SIGSEGV rocprofv3 on gfx1201 SDK 2.11.0, and a served device deadlocks under `--pmc`, so counters are measured on the bench route | 21 Dec T2 round section; `counters-t2.sh` |
| Times at one profiling level are comparable only with times at the same level: a `profile_*` control for a `profile_*` arm | 21 Dec T2 round section |
| FETCH_SIZE per dense launch is the full weight bytes, L2-cold per launch; a dense row's apparent kernel time in a trace is chain-wait attribution, not bytes | 21 Dec step 1 table and T2 round section |
| A documented error is found, not patched: the cause before the fix, and the guard — a check, a gate, a doc line — in the same round | AGENTS.md (Testing); 21 Dec step 3 |
| A change counts only beyond its own spread, with checksums and text identical on every arm; the spread is measured per case, not assumed | [OPTIMISING.md](OPTIMISING.md); the worklists' pass lines |
| The ≤96-VGPR / 16-wave gate is not the dense rows' limit: at RPW=2 the W16 forms are 95–216 VGPR (q6_K 112, q5_K 143) with zero weight-loop spills, and the 2-row speedup is real — the shared staged copy of the token rows (activation reads → one LDS copy per block), not occupancy; VGPR is invariant across PF | 21 Dec step 3 round section (compiler report) |
| A harness script never run end-to-end can still fail at import time: three `ctx_decode2x2.py` failures (unclosed paren, `os.getsize`, a str token count) each cost a full card boot — `py_compile` the harness before it consumes the card window (`ab3.sh` now guards both decode scripts) | 21 Dec step 3 round section (harness note); `ab3.sh` |
| Editing a bash script while it runs corrupts the run: bash reads the file incrementally, so a mid-run edit shifts the content and re-executes an already-run line in the wrong scope (a function-local `$tag` at top level → `tag: unbound variable`) — finish every edit before the run starts | 21 Dec step 3 round section (harness note) |
| Kernel checksums can't see what the plugin claims: a type added to a default row moves ops from stock with every switch off and every checksum the same (21 Dec step 3). Every build runs `tests/claims_check.sh`, and a switch-off build is served once against the build before it | attempts README, "Review of the 2.11.0 run"; [TESTS.md](TESTS.md) |
| Writing `manual` back after `profile_standard` is not a restore: the profile's clock limits stay (the data-fabric clock held at its lowest, VRAM reads capped at ~159 of 640 GB/s, decode 21 → 58 ms a step for a day). Record the clock state per boot, and measure VRAM bandwidth before a served run | attempts README, "Review of the 2.11.0 run" |
| An A/B arm is only on if its log says so: check each arm's switch banner before reading a result (step 4's first bench ran both arms with the switch off: a hand-kept pass-through list lacked it) | attempts README, "Review of the 2.11.0 run"; `tests/moe_bench.sh` |
| Two requests started together share different steps from boot to boot, so their text hash is not a gate unless the arrival is fixed; the one-request legs carry the text gate | attempts README, "Review of the 2.11.0 run" |
| Stock and this plugin both have a `gg_gemv_kernel<T, ...>` with different type numbers (stock: 1 q5_K, 2 q6_K; ours: 1 iq4_xs, 2 iq2_s). Ours has a sixth template argument. Match a traced kernel to the pack by tensor count and row count before naming its type: the 21 Dec table called stock's q6_K rows a 10x `iq2_s` gap | attempts README, "Step 1's table, corrected" |
| A hard bottleneck has usually been hit and written down by someone else: search before building, then test the note on our own trace, split by matrix shape. 22 Dec: another project's launch-size notes were not our problem, but the check found the loss in one shape (2560x6144: 338 GB/s, against 490 for the same bytes as 6144x2560) | [OPTIMISING.md](OPTIMISING.md) rule 11 |

Dated in the rows' full records, and short on purpose: a lesson that needs a paragraph lives in its doc, and this
line points at it.
| A test that makes its own git repository must drop git's `GIT_*` variables first: in a commit hook they name the real one, and the test's `git init` and commit landed there (22 Dec) | `tests/ab_test.py` |
