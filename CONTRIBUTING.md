# Contributing

Issues are welcome, and so are fixes. For a new kernel or a speed change, open an issue first: it may have been tried
([docs/attempts](docs/attempts/README.md)).

1. `tools/check.sh --install` runs the quick checks at each commit: ten seconds, no graphics card.
2. The rules are in [AGENTS.md](AGENTS.md), for people and coding agents alike. The three that matter most: weights are served exactly as
   published, a speed claim needs a served before-and-after (`tools/ab/ab.sh`), and copied code is cited (`tools/manifest.py`).
3. A pull request says what was measured, on what card, and what wasn't checked.

A bug report needs the release, the Radiance version, the pack, the card, and the server's log from its start. Take private paths and
prompts out of it first.
