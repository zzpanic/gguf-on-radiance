# Earlier write-offs, and tests that could not measure

## Earlier write-offs

Outcome: Drafters, fused MoE, spill fixes, host pool sizes: dropped

| Idea | Result | Why dropped | Code |
|---|---|---|---|
| B11, smaller MTP drafter (the head's 512 routed experts re-encoded) | Not run; expected about 0.2 % [guess] | The maintainer kept the current drafter (13 Dec) | `d62de23`, `93cbfb2` (`tools/g7`); shared folder `coder-builds/g7-drafter` |
| DFlash2 drafter, 3 and 7 tokens | 55.9 and 33.1 tok/s (12 Dec, unchained), well below MTP | The maintainer stays with MTP (13 Dec). The tap fix (layer output averaged over the hc streams) was written but never run | `patches/dflash2-tap-mean.patch` (applies at b4fdbf7, `RADIANCE_DF2_TAP=mean`) |
| B12, adaptive MTP depth | Not run. Radiance 2.9.0 has it as settings; `draft-depth: adaptive` does nothing adaptive at temperature 0, and `draft-window: adaptive` could only choose depth 0 or 1 | Depth 2-3 and depth 0 both change the text against the depth-1 reference; likely gain 0 on code and tool, 0-3 % on prose [guess] | settings only; shared folder `coder-builds/g8-adaptive/README.md` |
| MTP depth 2 and 3 | 66.0 and 65.2 tok/s unchained against 82.5 at depth 1; 81.7 and 80.8 with the int8 cap at 4 | Slower, and the output differs from depth 1 | settings only |
| int8 token cap 4 | Built, not served: depth 2 and 3 only tie depth 1 | No gain; out under the no-accuracy-loss rule | |
| Fused MoE step B (one quantise a token, SwiGLU in the gate_up epilogue) | Bit-identical, about 1 % slower unchained; tested again 12 Dec | Not kept (run R5 dropped) | `patches/moe-fuse-0001-step-B.patch` (`Q4G_MOE_FUSE=b`), then `patches/moe-fuse-0003-step-B-fixes.patch`, without which it doesn't load in a server (step B alone, without step A) |
| Fused MoE step A (shared expert folded into the routed launches) | Runs the shared expert in int8 | Failed the accuracy gate | `patches/moe-fuse-0002-step-A.patch` (needs step B) |
| Occupancy hint for the fused kernels | Spilled the step B kernels to scratch in the cloud compile | Not worth a run | `-DQ4G_I8F_WAVES=1` in step B's patch |
| Software-pipelined row loads on the exact kernel (Q4G_PIPE) | Slower | Register pressure | earlier work, not kept |
| Expert kernel grid cap 256 to 1024 or 4096 | No change, or slower | No gain | earlier work, not kept |
| Spill fix by volatile kernarg reload | 20 % slower | Rejected | earlier work, not kept |
| Spill fix by a per-item record | Spills halved, no speed change | Dropped as a build of its own; 0002 only if the SDK compiler shows spills in `gg_i8_kernel` | `patches/spill-0001-gemv-per-item-record.patch`, `patches/spill-0002-i8-per-item-record.patch` |
| LDS swizzle | Not built | Cannot raise resident rows at these shapes | |
| Regroup fusion (first try) | Sized at 0.4-1.5 % of a step | Dropped as small; came back as B5, which lost (above) | `3943529` |
| Chained matrix-core (wmma) prefill kernels | Not built | Prefill kernels never launch at chain heights | |
| 20 GiB host pool | Prompts 10-20 % slower | Pool set back to 4 GiB (8 GiB since 16 Dec, for two full-length requests) | settings only |
| Host pool A/B for a longer context (run R4) | Not run | The context stays at 262,144 (the maintainer, 13 Dec) | |
| Prefill profile, chained (run R6) | Not run then; done on 19 Dec (below) | | |
| Resizable BAR | Not possible | The BAR stays at 256 MiB on this host | |
| int8 activations on dense rows, int8 matrix cores for prefill, expert kernels that reorder sums | Not tried | Ruled out when output had to stay byte-identical. **Reopened 24 Dec:** a form that rounds may now buy speed, judged against the noise floor ([the two floors](2026-12-24-kernel-experiment.md)) | |

## Tests that couldn't measure

Outcome: Cache counters at the `manual` level; since settled

| Test | Result | What it means | Where |
|---|---|---|---|
| Cache counters on the expert and dense benches (T2 of `tools/archive/g9/CACHE.md`, 13 Dec) under `rocprofv3 --pmc` in `radiance-sdk:2.9.0` on gfx1201 | `FETCH_SIZE`, `GL2C_HIT`, `GL2C_MISS`, `GL2C_EA_WRREQ` and `GL2C_EA_WRREQ_64B` read zero on every dispatch; `WRITE_SIZE` isn't offered | These counters can't size cache traffic at level `manual`, which is why 13 Dec read zero. **21 Dec: cause settled and the step re-measured** ("Step 2.3 counters" above): `profile_standard` + each counter singly + the bench route, 40/40 runs — FETCH_SIZE = the full weight bytes per launch (M=2 ≈ M=1, second token row from cache), L2 misses ≈ the weight bytes and EA_RDREQ ≈ misses (the external/DRAM path, not host/PCIe), L2 hits exceed misses (in-launch re-reads, no fetched staging traffic), VALU-heavy instruction mix. Still unmeasured: write traffic (`WRITE_SIZE` not offered at any level) and the served kernels themselves (the served boot deadlocks under `--pmc`) | `tools/archive/g9/CACHE.md` T2 |
