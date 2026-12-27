# Working in this repository

Plugins that let Radiance serve low-bit GGUF quants of large MoE models on **one** 32 GB Radeon AI PRO R9700 (`gfx1201`). The aim is models
that nobody publishes a one-card Radiance quant for. These rules are for people and coding agents alike.

## Always read

The rules and the order of work:

@docs/OPTIMISING.md

Where the work stands: what runs, what is next, what waits for the maintainer.

@docs/STATUS.md

The standing lessons from the work, one line each, and where the full record is:

@docs/LESSONS.md

## How a session runs

1. **Start:** read `docs/STATUS.md` (above) and the newest file in `docs/worklog/`. Run `tools/card.sh status`: a job may still be running.
2. **Pick** the top of "Next" unless the maintainer asks for something else, and load its skill (below).
3. **Search before trying:** `tools/attempts.py find WORDS`. It may have lost already.
4. **Work in a worktree** (`git worktree add`) when a build or a test is reading the main one: an edit during a build isn't in the
   result, and nothing warns.
5. **Use the card through `tools/card.sh COMMAND`,** which waits its turn. Never wait for another script by its name.
6. **Commit small,** one subject each. `tools/check.sh` runs at each commit after `tools/check.sh --install`; otherwise run it first.
7. **Finish:** add the day's steps to `docs/worklog/YYYYMMDD-worklog.md`, bring `docs/STATUS.md` up to date, and write a result into
   its home (`docs/OPTIMISING.md`, Where a measurement goes). What stays only in the conversation is lost.

**One page for each subject, and it says what is true now.** Change the page that has the subject; don't write a second one beside it, and don't
add "since 22 Dec" or "was X, now Y" to it. Replace the old text. Where things go:

| What | Where |
|---|---|
| a fact, setting, figure or rule that holds today | its page in the [map](docs/README.md) |
| what was done, decided or broken | the day's `docs/worklog/` file |
| a test's result, won or lost | `docs/attempts/`, one section |
| what is next, open or waiting | `docs/STATUS.md`, one screen |

A new page needs a subject no page has, and a line in the map. When a page's subject is done, dissolve it: what still holds moves to its
page, the rest to the worklog. A review, plan or report for one task isn't a page. `tools/check.sh` fails on a page missing from the map, a
dated heading, or a STATUS.md past 60 lines.

Plain words in what people read: the maintainer isn't a programmer. Say what a change does for speed, memory or quality before how.

## Skills

In `.claude/skills/`, each a short list of steps over the docs below. An agent without skills can read the files.

| Skill | For |
|---|---|
| `add-model` | a new model or GGUF build, from its header to a served pack |
| `add-kernel` | a block type, shape or faster form |
| `try-kernel-form` | an idea for one existing kernel, tried in minutes |
| `plan-a-test` | whether a test is worth running, how many samples, when to stop |
| `map-accuracy` | how much error each step of a model stands, whatever its speed |
| `accuracy-budget` | spending a measured accuracy budget on speed |
| `score-accuracy` | what a rounding shortcut costs in quality |
| `find-prior-work` | who had the idea before, and what it means here |
| `tune-model` | the next pass on a model that runs |
| `move-radiance` | a new Radiance version |
| `prepare-release` | checks, notes and package; only when a person asks for it, and it never publishes |

- **Load the matching skill before starting** the work it covers; it is the checklist for the task, not an option. If the work teaches
  the skill something its steps don't say, update the skill in the same round.
- When a skill and a doc disagree, the doc is right: fix the skill.

For the general method behind `tune-model`, measuring, ceilings, controls and statistics on any server, install the
[inference-optimisation skill](https://github.com/sybil-solutions/inference-optimisation-skill) (MIT) as well. Where it and this repository differ, this repository's docs apply.
The general method behind `map-accuracy`, `accuracy-budget` and `score-accuracy`, for any model and engine, is the maintainer's `inference-accuracy` skill (not published yet).

## Read before that kind of work

Not imported, because they are long:

| Before you | Read |
|---|---|
| write, change or tune a kernel, or add a block type, shape or model | `docs/NEW-KERNELS.md` |
| try an idea | `tools/attempts.py find WORDS`, then the section it names in `docs/attempts/` |
| move to a new Radiance | `docs/ABI-REBASE.md` |
| run or add a check or benchmark | `docs/TESTS.md` |
| build | `docs/BUILD.md` |
| make or change a pack | `docs/PACK.md` |
| change a served config or a RAM figure | `docs/SERVE.md` |
| quote or compare quality | `docs/KL.md`, `docs/RESULTS.md` |
| copy or update code from another project | `third_party/THIRD_PARTY.md` |

## Outside sources

`mined.toml` lists the repositories we've read for ideas: engines, kernels, quants and models (written only by `tools/mined.py`).
What we take from them is mostly comments and gotchas, and those go into the checklists with the source and commit. Before a
speed pass or a new kernel, run `tools/mined.py check` and read what moved since. A new source: `tools/mined.py add`, then `read`.

Papers, articles and prior work on an idea go in [docs/REFERENCES.md](docs/REFERENCES.md) as they are found, a line each: what it says, what it means here, how far it was read.
Assume an idea isn't new, and search before calling it so.

## Where things stay

- **Weights are served as published.** Each tensor keeps its GGUF type and bits; only their layout may change. No rounding,
  requantising or type conversion, even a lossless one. A type with no kernel gets a kernel that reads its GGUF encoding:
  stock Radiance's only where it is the bit-exact same encoding, ours where none is. That is the expected path.

  The one exception needs the maintainer's explicit permission for that model and tensor type, as an entry in
  `rewrites.toml`, which only the maintainer approves. It covers two cases. One is a format of the same width in which every value
  decodes to the same number (`exact`: +0 and -0 equal, a NaN or infinity fails). The other is a small loss of precision for
  a format the R9700 runs faster (`lossy`), which needs a KL score against the original with and without it, a served speed
  gain (not only a bench), and its own commit and record, apart from other speed changes (OPTIMISING.md, rule 4). The pack
  round trip fails every tensor stored in another type or format that no entry names.

- **Our kernels and model ports stay plugins.** Don't plan pull requests to Radiance for them. A bug or gap in Radiance's core goes
  upstream as an issue, with a way to reproduce it and measurements.
- **Stock Radiance first.** Add or keep a kernel only where stock has none, or ours is measured faster.

## Changing things

- **Anything under `plugins/` or `vendor/`, or `CMakeLists.txt`, `exports.map` or `tests/stub_kernels.cpp`, invalidates a finished build,**
  even a comment. A full kernel build takes 40 minutes or more. Batch such edits, and never make them on a branch whose release kernels are
  already saved.
- Docs, configs, tests and tools don't invalidate a build.
- **Never build over saved release kernels.** Use a new directory.
- **`sources.toml` is the one place** that says which Radiance this builds against, which projects we copy from or credit, and where
  every copied file came from, under which licence and what we changed. Scripts read it.
  **Only `tools/manifest.py` writes it** (`source`, `import`, `update`, `modified`, `rebased`, `set-radiance`; run it with no arguments
  for the list), against `sources.schema.json`, and it rewrites `third_party/THIRD_PARTY.md`'s tables from it each time.
- **Open-source code from any project may be used, as long as it is cited:** a `[sources.NAME]` entry (`tools/manifest.py source`) with its
  licence, copyright and its notice texts kept here (the licence in `LICENSES/`, a project's whole NOTICE file when it has one), then `import`, then `modified` with
  what changed. A copied file keeps its MODIFIED line; `tools/manifest.py check --radiance CLONE` (and `--clone NAME=CLONE` for other
  sources) must pass before a commit that touches any of them.
- **A new switch** gets a default, a line in the docs, and a served test. If it loses, record it in `docs/attempts/` and take it out.
- **One subject a commit.** A Radiance move, a rename and a new kernel are three commits.

## Testing

- `tests/chain_check.sh PLUGIN.so` after every kernel build, then `tests/so_tests.sh` for the types you touched. Read the last line of each
  log: a `FAILED` gets an explanation, not a shrug.
- **A documented error is found, not patched:** when an error is recorded, find its cause before the fix, and leave the guard that stops it
  recurring — a check in `tests/`, a gate in a build or script, or a line in a doc. A fix that only hides the symptom is recorded as a patch,
  the cause still open.
- **One job on the card at a time.** A server, a bench and a test each count as one. Don't stop a server you didn't start.
- Write what was measured, on what, and what wasn't checked. Mark other people's figures as theirs.
- **Every round closes with a write-back:** the round's section records the results, and every standing lesson the round produced gets a line in
  [docs/LESSONS.md](docs/LESSONS.md) and its home doc, committed in the round. A lesson that stays only in the conversation is not kept.

## Releasing

- `tools/package.sh vX.Y.Z` needs a clean tree, kernels built from these sources, `docs/releases/vX.Y.Z.md`, and every required check
  in `checks.toml` passed on that very build (`tools/checks.py status BUILD`; `docs/TESTS.md`, Release checks).
- **Pushing, tagging and publishing are the maintainer's decision, each time.**
- Release notes say which Radiance version the plugins need, what was checked, and what wasn't, including a missing KL score.
- Nothing private in commits, docs or logs: no host names, addresses, home paths, prompts or session links.
