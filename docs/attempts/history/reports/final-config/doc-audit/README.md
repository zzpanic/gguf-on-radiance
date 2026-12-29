# Documentation audit before the final merge (15 Dec 2026, Brisbane)

Branch (local, not pushed): `claude/project-thread-86nzx4-audit` = drafter branch 6f32943 + the final-config patch
(184dc68, from ../0001-Default-config-...patch) + 12 audit commits (the last two fill the BetterBench figures; no placeholders left). Patches 0001-0012 here, or `doc-audit.bundle`
(6f32943..HEAD). Main (37133fd) is an ancestor, so a merge into main is a fast-forward.

Placeholders for the final BetterBench run: `grep -rn TODO-BETTERBENCH README.md docs benchmark/README.md`
(DATE, BUILD, PASSES, DECODE, TTFT, UPDATE-P99, PP-2K..PP-64K, PP-LOW/PP-HIGH, TRUNC; CHECK is a sentence to delete).
The run belongs in benchmark/release/ (the 14 Dec quick run moved to benchmark/archive/2026-12-14-release-b19h3-hc1/).
