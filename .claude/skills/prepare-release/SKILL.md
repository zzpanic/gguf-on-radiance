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
2. **Checks on that build:** `tests/chain_check.sh`, then `tests/so_tests.sh` for every served type. Every log must end in `all passed`, or the
   notes explain why not.
3. **Serve every config that ships,** from that build: short prompts, one full-context prompt, peak RAM.
4. **Docs:** results, RAM tables, `CHANGELOG.md`, versions, links. Search for private things: host names, addresses, home paths, prompts,
   session links.
5. **Notes** in `docs/releases/vX.Y.Z.md`: the Radiance version needed, what is new, what was checked, what wasn't (say if a pack has no KL
   score), and whether existing packs still work.
6. **Package:** commit, then `BUILT=DIR tools/package.sh vX.Y.Z`. Unpack the result somewhere new and start a server from it.
7. **Hand over:** what is in `dist/`, its checksum, the open limits, and one question: publish or not?
