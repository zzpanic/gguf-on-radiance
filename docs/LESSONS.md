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

Dated in the rows' full records, and short on purpose: a lesson that needs a paragraph lives in its doc, and this
line points at it.
