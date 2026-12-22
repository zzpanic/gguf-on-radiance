# Benchmarks

The published figures are in [docs/RESULTS.md](../docs/RESULTS.md). This folder holds what they come from.

| Here | What |
|---|---|
| `results/` | one small file a model pack; `tools/results.py` makes the results table from them |
| `runs/` | raw runs, a folder each, named by date |
| `config.json` | the settings every published run uses: one and two requests at once |
| `host-notes.txt` | the machine, saved with each run, since BetterBench doesn't record it |

Speed is measured with [BetterBench](https://github.com/GGZ14/BetterBench): decode over eight kinds of text (weighted code 0.3, reasoning
0.2, prose 0.15, json 0.15, file_edit 0.1, summarization 0.1), 20 passes each, and prompts of 2K to 64K tokens.

## Run one

Nothing else may use the card.

| To | Run | Writes |
|---|---|---|
| publish a pack's speed | `tools/measure.sh NAME speed` | its row in the results table; the raw run stays in `build/measure/` |
| try the default setup | `tools/bench_default.sh NAME` (`QUICK=1` for 5 passes) | `build/bench/NAME/`, not committed |

A published run belongs to a commit: `tools/measure.sh` refuses uncommitted changes and a build made from other plugin sources, and saves the
commit with the figures. Merge such commits, never squash or rebase them, or the link in the results table breaks.

To keep a raw run here, copy its folder to `runs/DATE-SUBJECT/`, replace the machine's name with `test host` (`tools/check.sh` looks for
it), and add a line below.

## The runs

All Flash-Next Coder on one R9700. Builds and settings differ, so the difference between two rows is no measure of any one change.

| Folder | Radiance | Setup | Decode, tok/s | Two requests, tok/s in total | First token | Prompt, tok/s |
|---|---|---|---|---|---|---|
| `2026-12-18-v0.1.1` | 2.10.1 | two slots, draft coupling | **96.0** | 127.1 | 124 ms | 2,675-3,215 |
| `2026-12-16-two-slot` | 2.9.0 | two slots | 88.8 | 119.3 | 133 ms | 2,123-2,968 |
| `2026-12-15-release-rerank` | 2.9.0 | drafts rescored | 91.3 | - | 125 ms | 3,137-3,216 |
| `2026-12-14-release-b19h3-hc1` | 2.9.0 | faster expert kernels; quick run | 82.4 | - | 137 ms | 2,662-3,100 |
| `2026-12-13-release-b1-b2w` | 2.9.0 | chained launches | 79.6 | - | 125 ms | 2,883-3,126 |
| `2026-12-12-llama-swap-vision-ram` | 2.9.0 | vision tower in system RAM; quick run | 77.6 | - | 127 ms | 3,215-3,238 |
| `2026-12-12-direct-vision-vram` | 2.9.0 | one draft token a step; quick run | 74.9 | - | 144 ms | 2,423-3,169 |

A run's folder has `results.json` (raw) and `results.html` (charts, one offline file); most also have `summary.md`, `run.txt` (commits,
switches, options) and the config served.
