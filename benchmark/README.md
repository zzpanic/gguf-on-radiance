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

All on one R9700. Builds and settings differ, so the difference between two rows is no measure of any one change. To see a run's charts,
download its `results.html` and open it in a browser.

| Folder (v0.1.7, Radiance 2.14.0, resizable BAR on) | Model | Decode, tok/s | Two requests, tok/s in total | First token | Prompt, tok/s |
|---|---|---|---|---|---|
| [`2026-12-29-v0.1.7-hy41-iq2_xxs`](runs/2026-12-29-v0.1.7-hy41-iq2_xxs/) | Hy4.1-flash IQ2_XXS, two drafts | **56.9** | 54.0 | 1,699 ms | 746-1,229 |
| [`2026-12-29-v0.1.7-hy41-q2_k_xl`](runs/2026-12-29-v0.1.7-hy41-q2_k_xl/) | Hy4.1-flash Q2_K_XL, two drafts, two requests of 56K instead of 128K | **33.1** | 27.8 | 3,091 ms | 272-446 |

| Folder (v0.1.10's plugins with two drafts a step and `prefix-resume: nearest`, Radiance 2.14.0, no undervolt) | Model | Decode, tok/s | Two requests, tok/s in total | First token | Prompt, tok/s |
|---|---|---|---|---|---|
| [`2027-01-01-two-drafts-coder`](runs/2027-01-01-two-drafts-coder/) | Flash-Next Coder IQ1_M | **154.3** | 173.6 | 112 ms | 3,091-3,219 |
| [`2027-01-01-two-drafts-q2_0`](runs/2027-01-01-two-drafts-q2_0/) | Flash-Next Q2_0 | 171.4 | 178.7 | 175 ms | 2,304-2,754 |
| [`2027-01-01-two-drafts-iq2_xs`](runs/2027-01-01-two-drafts-iq2_xs/) | Flash-Next IQ2_XS | 169.1 | 154.0 | 185 ms | 1,751-3,115 |
| [`2027-01-01-two-drafts-iq3_xxs`](runs/2027-01-01-two-drafts-iq3_xxs/) | Flash-Next IQ3_XXS | 128.0 | 99.9 | 713 ms | 788-2,049 |
| [`2027-01-01-two-drafts-iq3_s`](runs/2027-01-01-two-drafts-iq3_s/) | Flash-Next IQ3_S | 95.2 | 62.2 | 1427 ms | 610-1,143 |

| Folder (v0.1.6, Radiance 2.13.0, resizable BAR on) | Model | Decode, tok/s | Two requests, tok/s in total | First token | Prompt, tok/s |
|---|---|---|---|---|---|
| [`2026-12-28-v0.1.6-coder`](runs/2026-12-28-v0.1.6-coder/) | Flash-Next Coder IQ1_M | **139.4** | 186.6 | 110 ms | 3,316-3,350 |
| [`2026-12-28-v0.1.6-q2_0`](runs/2026-12-28-v0.1.6-q2_0/) | Flash-Next Q2_0 | 140.8 | 175.5 | 182 ms | 1,643-2,487 |
| [`2026-12-28-v0.1.6-iq2_xs`](runs/2026-12-28-v0.1.6-iq2_xs/) | Flash-Next IQ2_XS | 145.8 | 166.7 | 172 ms | 1,409-3,002 |
| [`2026-12-28-v0.1.6-iq3_xxs`](runs/2026-12-28-v0.1.6-iq3_xxs/) | Flash-Next IQ3_XXS | 116.4 | 100.4 | 687 ms | 783-1,993 |
| [`2026-12-28-v0.1.6-iq3_s`](runs/2026-12-28-v0.1.6-iq3_s/) | Flash-Next IQ3_S | 88.0 | 66.4 | 1366 ms | 615-1,193 |
| [`2026-12-28-v0.1.5-coder`](runs/2026-12-28-v0.1.5-coder/) | the Coder on v0.1.5 (Radiance 2.12.0), the same afternoon | 124.4 | 163.2 | 112 ms | 3,349-3,378 |

| Folder (v0.1.5, Radiance 2.12.0, no resizable BAR) | Model | Decode, tok/s | Two requests, tok/s in total | First token | Prompt, tok/s |
|---|---|---|---|---|---|
| [`2026-12-23-v0.1.5-coder`](runs/2026-12-23-v0.1.5-coder/) | Flash-Next Coder IQ1_M | **118.4** | 156.2 | 115 ms | 3,262-3,285 |
| [`2026-12-23-v0.1.5-q2_0`](runs/2026-12-23-v0.1.5-q2_0/) | Flash-Next Q2_0 | 120.0 | 145.4 | 203 ms | 1,568-2,347 |
| [`2026-12-23-v0.1.5-iq2_xs`](runs/2026-12-23-v0.1.5-iq2_xs/) | Flash-Next IQ2_XS | 127.3 | 139.6 | 200 ms | 1,429-2,211 |
| [`2026-12-23-v0.1.5-iq3_xxs`](runs/2026-12-23-v0.1.5-iq3_xxs/) | Flash-Next IQ3_XXS | 98.9 | 89.0 | 755 ms | 816-1,236 |
| [`2026-12-23-v0.1.5-iq3_s`](runs/2026-12-23-v0.1.5-iq3_s/) | Flash-Next IQ3_S | 76.6 | 60.8 | 1476 ms | 631-839 |

Earlier ones, all Flash-Next Coder:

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
switches, options) and the config served. The v0.1.5 and v0.1.6 ones also have the server's memory at the end (`memory.txt`).
