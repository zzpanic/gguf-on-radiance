# Stock-kernels push (24 Dec 2026)

Our own plugin kernels for the parts of a Coder decode step that ran on Radiance's own kernels. Branch `claude/project-thread-1cf2oc` of
gguf-on-radiance-private, on `card-20261224`. Nothing has run on a card.

- `plan-and-record.md`: a copy of `docs/attempts/2026-12-24-stock-kernels.md`: what stock spends, the two same-bits folds, the PC run plan.
- `G4R_HC=4`: Radiance 2.13.0's hyper-connection form G with the write folded in (one launch fewer a connection, about 95 a step). `G4R_HC=5`: the copy without the fold.
- `G4R_GDN_RG=1`: the linear attention's decode update stores its heads in the GGUF's order (36 regroup launches fewer a step).
- Small bf16 matrices: no same-bits form exists; the gap is launch cost.

Cloud tools used (no package installed): `devcc18.sh FILE.hip OUT.s` compiles device code for gfx1201 with Ubuntu's clang 18 and the stand-in
`devstub/hip/hip_runtime.h`. Run from the repository root. Clang 18 lacks two clang 20 builtin names, so the fence there is a full one and
register counts are a first look; the SDK's compiler has the last word.

Radiance 2.13.0's source, which Codeberg won't serve to the cloud: `git clone --filter=blob:none https://github.com/Pearcenator/RadianceTP4-Lab`,
then commit `fdf733d9` (the second parent of its merge `eab4949`). `tools/manifest.py check --radiance CLONE` passed against it for all 47 copies
(tag it locally first: `git tag v2.13.0 fdf733d9`).
