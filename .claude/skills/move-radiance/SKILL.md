---
name: move-radiance
description: Move the plugins to a new Radiance version or plugin ABI - compare copied files with upstream, rebuild, retest, retune and update versions. Use when Radiance releases a version, when a plugin is refused for its ABI version, or to see what upstream changed in files copied here.
---

# Move to a new Radiance

The steps, traps and current state are in `docs/ABI-REBASE.md`. Follow it; this is the outline.

1. Read `git diff OLD NEW -- abi` in a Radiance clone.
2. `python3 -I tools/manifest.py upstream CLONE NEW`. Sort each change: fix, speed, new model, not ours. **Port fixes first.** Its counts run from
   each copy's base; `git diff OLD NEW -- PATH` gives just this release's part. Port an edited copy by a three-way merge
   (`git merge-file OURS BASE THEIRS`, base = upstream at the copy's base), read every hunk, and check that the result differs
   from upstream's new file by exactly our own lines.
3. Does stock now do something ours does? Measure, and drop ours if stock is as fast.
4. New SDK image, new build directory. Keep the saved release kernels.
5. Tests, cheapest first: `chain_check`, `claims_check` (the default claims, which checksums can't see), then `so_tests`. Untouched kernels must print the same checksums.
6. Serve each model on old and new with the same prompts: text, draft acceptance, speed, one full-length prompt. Start it; don't rely on `--check`.
7. Through `tools/manifest.py` only: `set-radiance CLONE NEW`, `update CLONE NEW --same`, and `rebased FILE NEW` for each ported copy.
   They rewrite `third_party/THIRD_PARTY.md`'s tables; reword `change` where a port changed what we changed, until `tools/manifest.py check --radiance CLONE` passes.
8. Put the state in the page's last section, ticked or open, so the next person can carry on.

No renames, new kernels or tuning in the same commits.
