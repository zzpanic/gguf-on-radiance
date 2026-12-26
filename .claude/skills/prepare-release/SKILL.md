---
name: prepare-release
description: Check, document and package a release of the plugins, without publishing it.
disable-model-invocation: true
argument-hint: vX.Y.Z
---

# Prepare a release

Nothing here pushes, tags or publishes. Those are the maintainer's decision, each time.

0. **Manifest:** `tools/manifest.py check --radiance CLONE` passes, and `sources.toml` names the Radiance the build was made against.
1. **Kernels:** the saved build's `release/SOURCES` must equal `tools/source_id.sh`. If not, a new build and all its checks come first.
2. **Checks on that build:** `tools/checks.py status BUILD` lists what `checks.toml` needs. Run each with `tools/checks.py run NAME BUILD`
   (pack checks with `--pack`, `--modeldir`), one card job at a time. A failure stays on record: fix it, or the release waits.
3. **Serve every config that ships,** from that build: short prompts, one full-context prompt, peak RAM. Record it:
   `tools/checks.py record serve-configs BUILD --log LOG --passed`, and each pack's KL score the same way (`kl`, `--pack`).
4. **Docs:** results, RAM tables, `CHANGELOG.md`, versions, links. Search for private things: host names, addresses, home paths, prompts,
   session links.
5. **Notes** in `docs/releases/vX.Y.Z.md`: the Radiance version needed, what is new, what was checked, what wasn't (say if a pack has no KL
   score), and whether existing packs still work.
6. **Package:** commit, then `BUILT=DIR tools/package.sh vX.Y.Z`. It refuses while `tools/checks.py gate BUILD` fails. Unpack the result somewhere new and start a server from it.
7. **Hand over:** what is in `dist/`, its checksum, the open limits, what each shortcut that is on costs in accuracy and saves in time, and one question: publish or not?
