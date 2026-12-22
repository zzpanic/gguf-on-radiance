# Building the model pack

The pack is the Radiance container the server reads. One script makes every one:

| model | GGUF | pack, in `build/model/` |
|---|---|---|
| Flash-Next Coder, IQ1_M | 59 GB | `qwen3.8-flash-next-coder-iq1_m.rad`, 61 GB |
| Flash-Next, IQ3_S | 84 GB | `qwen3.8-flash-next-iq3_s.rad`, 87 GB |
| Flash-Next, IQ3_XXS | 76 GB | `qwen3.8-flash-next-iq3_xxs.rad`, 80 GB |
| Flash-Next, IQ2_XS | 68 GB | `qwen3.8-flash-next-iq2_xs.rad`, 73 GB |
| Flash-Next, Q2_0 | 66 GB | `qwen3.8-flash-next-q2_0.rad`, 69 GB |

It holds the GGUF's own blocks (nothing is
requantised), the tokenizer and chat template from the GGUF's metadata, the vision tower from the mmproj,
a 26.8 GiB n-gram table that the server reads from disk, and the MTP draft head.

Check the model licences in `THIRD_PARTY.md` first. A pack holds the weights, so it stays on your machine.

## 1. Download

For Flash-Next Coder, from <https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF>, into one folder
(MODELDIR):

- the two IQ1_M shards, `...IQ1_M-00001-of-00002.gguf` and `...IQ1_M-00002-of-00002.gguf` (about 59 GB)
- `mmproj-Qwen3.8-Flash-Next-BF16.gguf`

The shards sit in an `IQ1_M/` folder on Hugging Face, and `tools/pack.sh` wants all three files side by side, so move
them up after the download:

```
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF --include 'IQ1_M/*.gguf' 'mmproj-*BF16*' --local-dir MODELDIR
mv MODELDIR/IQ1_M/*.gguf MODELDIR/
```

For Flash-Next, from <https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF>, into a folder of its own:

```
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include 'IQ3_S/*.gguf' 'mmproj-*BF16*' --local-dir MODELDIR
mv MODELDIR/IQ3_S/*.gguf MODELDIR/
```

For another build, put its name (`IQ3_XXS`, `IQ2_XS`, `Q2_0`) in place of `IQ3_S`. **Q2_0 waits on a kernel.** Its GGUF
holds the projection that reads the n-gram table (`ple_key`) as `q2_0`, where the other builds keep it in bf16, and no kernel
reads a `q2_0` `ple_key` yet (`docs/NEW-KERNELS.md`, Kernels still missing). Packs made before 21 December took the bf16 one out of
the IQ2_XS GGUF in its place (`tools/fetch_ple_key.py`); that is a substitution, so `tools/skeleton.py` now stops on it and the
round trip fails it, until a kernel reads the GGUF's own tensor.

Every float tensor keeps its GGUF type: an f32 norm stays f32, an f16 tensor f16. `tools/skeleton.py` records each one's type
in the checkpoint's config (`qwen4exp.gguf_float_types`), the model plugin declares the weight in that type, and the skeleton
prints each type with its tensors and bytes. Where no kernel reads a weight in its GGUF type, Radiance refuses it at load and
names it; that is a kernel to write, or stock Radiance's to use, never a conversion. Packs made before 21 December stored as bf16
every float tensor that the arch read as bf16, whatever its GGUF type, and the round trip fails any that the GGUF holds in f32.

The n-gram shard (28.8 GB) and the mmproj are the same files in both repositories and for every build.

## 2. The MTP head donor

The GGUF has no MTP head. The default config drafts with the head from StillDeadcode's Flash-Next IQR-V4
container (<https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4>, Qwen Community License 1.0).
That file is 122 GB
and only its head is used, so this fetches the head alone (1.6 GB):

```
python3 tools/fetch_mtp_head.py DONOR.rad
```

The result is a sparse file: `ls -l` shows 122 GB, `du` 1.6 GB. Its byte ranges are pinned to one revision and checked
by sha256. Keep it on a filesystem with sparse files (ext4, xfs, btrfs). The whole `.rad` file, or a pack this script
made earlier, also works as the donor. It can be deleted afterwards.

## 3. Pack

Needs `tools/build.sh` first, or the prebuilt tarball's `convert/build` copied into the clone as `build`. CPU only, in
the stock runtime image. The converter runs in a 4 GB container and needs well under 1 GB of its own; on the test host
Flash-Next Coder's conversion took 18 minutes, reading an SSD and writing a hard disk.

```
tools/pack.sh MODELDIR DONOR.rad
```

What it does:

1. Lists the donor's head with `rad-info -v` (`build/pack/donor.list`) and stops if it holds none.
2. Writes a skeleton checkpoint (`tools/skeleton.py`): the GGUF's tensors under the names Radiance's
   architecture maps, the vision tower (`tools/vision.py`), the tokenizer (`tools/tokenizer.py`), and the head
   (`tools/drafter.py`: its plain bf16 weights copied from the donor with the norm gains +1, its quantised
   weights left for `rad-convert --reuse` to take from the donor).
3. Runs `rad-convert --plan-only`, so a rule the plugins refuse stops it before anything is written. From that plan
   `tools/changed.py` lists every tensor that must not come from the donor: `--reuse` alone copies any weight that
   matches by name, shape and encoding, and the donor is empty outside the head.
4. Converts, and stops if anything but the head's quantised weights was copied from the donor.
5. Lists the pack, and stops if the head is missing or any weight is all zeros (`tools/check_pack.py`).
6. Rebuilds every tensor of the GGUF and the mmproj from the pack and compares it with the file, and stops on any difference
   (`tools/pack_roundtrip.sh`, below). `build/pack/pack.sha256` holds the pack's hash.

**A pack that v0.1.2's `tools/pack.sh` made from the sparse donor is broken:** some of its weights are zeros, and the
model writes gibberish. Build it again. To check a pack, run `rad-info -v PACK.rad > PACK.list` in the runtime image
and then `python3 tools/check_pack.py PACK.list PACK.rad`. A pack made from the whole 122 GB donor doesn't have the
zeros (Flash-Next Coder and the donor share those weights), but its head's norm gains lack the +1, so its drafts are
rarely accepted and it decodes slower; `check_pack.py` doesn't see that.

`PACK_PLAN=1` stops after step 3's plan. `PACK_MBPS=20` keeps the writes to 20 MB a second, for a hard disk that a
full-speed write would bring to a halt.

It never overwrites a pack: move the old one aside first. `tools/pack.sh MODELDIR --no-mtp` packs without the
head, for the configs that don't draft. A third argument writes the pack somewhere else.

Logs: `build/pack/plan.log`, `build/pack/convert.log`.

## The round trip

A pack holds the GGUF's blocks unpacked into Radiance's planes. `tools/pack_roundtrip.sh PACK.rad MODELDIR [DONOR.rad]` packs
them back (`vendor/libquant`'s `pack_of`) and compares every block with the GGUF's, byte for byte, and unpacks the GGUF's blocks
and compares them with the pack's planes, since packing back ignores a few bits (`iq2_xxs`'s eighth sign bit). Float tensors
must be the file's bytes in the file's type: a type conversion fails, lossless or not, such as an f32 norm stored as bf16.
Every tensor of the GGUF and the mmproj must be held by some pack weight. What doesn't come from them is listed by name and
checked: the MTP head against its donor's planes, what `tools/skeleton.py` derives (`ssm_a_log`, the PLE tables) by
recomputing it. A pack weight that fits none of these fails, and so does a tensor taken from another file in place of the
GGUF's (the Q2_0 build's bf16 `ple_key`) or an `mxfp4` tensor written as `q8_0`. The mmproj's tensors are compared too: the
vision tower is stock Radiance's, and where it declares bf16 for an f32 tensor of the mmproj the round trip fails it. Each failure names the tensor, its type in the
GGUF and what the pack holds, and `tools/pack.sh` stops: the same way Radiance stops at a weight that no kernel reads.

The one exception is a conversion that `rewrites.toml` permits for this pack, with the maintainer's explicit permission
(`AGENTS.md`). `tools/skeleton.py` applies it to the float tensors the entry names, checking every value, and prints each as
CONVERTED; the round trip checks it again and passes it as CONVERTED by name. An `exact` entry must give every value the
same number in a format of the same width (+0 and -0 equal, a NaN or infinity fails); a `lossy` one must keep every finite
value finite, and its KL score and served gain are recorded where the entry says. Block formats can't be entered yet: the
round trip would first need to decode both sides. `python3 tools/rewrites.py check` validates the file.

`tools/pack.sh` runs it last. It needs the SDK image and the plan pass's `build/pack/sources.jsonl` and `build/pack/skel/`.
For a pack made before, write those without converting (`PACK_PLAN=1 tools/pack.sh MODELDIR DONOR.rad /tmp/unused.rad`), then
run it. Where the SDK's headers declare Radiance's encoding functions without defining them, set `RADIANCE_SRC` to a Radiance
checkout at the version `sources.toml` names. It reads the pack and the GGUF whole: for Flash-Next Coder, about as long as the
disks take to read 120 GB. The report is `build/pack/roundtrip/report.jsonl`, a line a tensor and a summary last.

## Check the pack

```
tools/serve_default.sh --check
```

(It looks for the plugins in `build/release/radiance_home`. With the prebuilt tarball, set `G4R_HOME` to its
`radiance_home`.)

The engine reads the config and the pack and exits. Then serve it ([SERVE.md](SERVE.md)) and run the smoke test.
