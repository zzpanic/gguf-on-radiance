# Building the model pack

The pack is the Radiance container the server reads:

| model | GGUF | pack, in `build/model/` |
|---|---|---|
| Flash-Next Coder, IQ1_M | 59 GB | `qwen3.8-flash-next-coder-iq1_m.rad`, 61 GB |
| Flash-Next, IQ3_S | 84 GB | `qwen3.8-flash-next-iq3_s.rad`, 87 GB |
| Flash-Next, IQ3_XXS | 76 GB | `qwen3.8-flash-next-iq3_xxs.rad`, 80 GB |
| Flash-Next, IQ2_XS | 68 GB | `qwen3.8-flash-next-iq2_xs.rad`, 73 GB |
| Flash-Next, Q2_0 | 66 GB | `qwen3.8-flash-next-q2_0.rad`, 69 GB |
| Hy4.1-flash, IQ2_XXS, with its draft model and image tower | 44 GB, and the 127 GB lookup table | `hy4.1-flash-iq2_xxs.rad`, 176 GB |
| Hy4.1-flash, IQ2_S, the same; not packed here yet | 54 GB, and the same table | `hy4.1-flash-iq2_s.rad`, 186 GB |
| Hy4.1-flash, Q2_K_XL, the same | 59 GB, and the same table | `hy4.1-flash-q2_k_xl.rad`, 189 GB |
| Hy4.1-flash, Q3_K_S, the same; not packed here yet | 69 GB, and the same table | `hy4.1-flash-q3_k_s.rad`, 201 GB |

It holds the GGUF's own blocks (nothing is
requantised), the tokenizer and chat template from the GGUF's metadata, the vision tower from the mmproj,
the n-gram or lookup table that the server reads from disk (26.8 GiB on Flash-Next, 118 on Hy4.1-flash), and the draft head or model.

Check the model licences in `third_party/THIRD_PARTY.md` first. A pack holds the weights, so it stays on your machine.

## Streamed packs

```
tools/wstream.py build hy4.1-flash-iq2_xxs
```

builds a pack straight from its publisher's files. The large files are downloaded while the converter reads them, so no whole GGUF is
ever on the disk, and nothing is left to delete afterwards. **Four packs have been built with it from Hugging Face so far,** every file matching its checksum: Hy4.1-flash Q2_K_XL and IQ2_S, Flash-Next Coder and IQ2_XS. Each byte is downloaded
once: the Coder took 34 minutes and 59 GB ([record](attempts/2026-12-30-streaming-once.md)). Use v0.1.10 or newer: v0.1.7's and v0.1.8's own copies fetch much of a pack several times over, and v0.1.9's stops at once on a Flash-Next pack in a fresh clone (`mkdir -p build/stream` gets past it). Every pack in `streams.toml` builds this way: the four Hy4.1-flash builds
(`hy4.1-flash-iq2_xxs`, `-iq2_s`, `-q2_k_xl`, `-q3_k_s`) and the five Flash-Next ones (`qwen3.8-flash-next-coder-iq1_m`,
`qwen3.8-flash-next-iq3_s`, `-iq3_xxs`, `-iq2_xs`, `-q2_0`). `tools/wstream.py plan` lists them with what each downloads.

**Needs:** `tools/build.sh` first, or the prebuilt tarball's `convert/build` copied into the clone as `build` (and, for Flash-Next, the SDK image, [step 3](#3-pack)); `fusermount3` (the `fuse3` package; most Linux systems have it); Python 3.11 or
later. Nothing to install from Python's package index.

**Disk:** the pack (`plan` gives each size: 176 GB for Hy4.1-flash IQ2_XXS), the pack script's work folder (4 GB), and at most
`--window` of downloaded pieces at once (8 GiB). Building from local files instead needs the GGUFs as well: 174 GB more for
Hy4.1-flash IQ2_XXS, of which 127 GB is its lookup table. The pieces and the work folder go in `build/stream/`, the pack in `build/model/`; put both on an SSD, or give `--cache DIR` and `--out PATH`. A pack
written elsewhere is served with `MODEL=PATH`.

**RAM:** under 1 GB for the downloader, besides what the pack script takes.

**Downloads:** every byte once (59 GB for the Coder, 174 GB for Hy4.1-flash IQ2_XXS). The last lines say what each file took. A piece
read again after it left the window is fetched again, which a normal build doesn't do. The small tensors, which are read before the
conversion and, for Flash-Next, after it, are fetched first and kept (up to half the window) for as long as something reads them. Flash-Next's [round trip](#the-round-trip) compares with the
checksums of the published tensors, so it downloads nothing.

**What is checked.** Every file is pinned in `streams.toml`: the repository's revision, the file's size and its sha256. Without a
manifest, a second reader hashes each file in order, and the whole file's sha256 must equal the pin; every piece must arrive the same
each time it is fetched. A pack built from bytes that fail is renamed `OUT.rad.unverified`, and the build fails. With a manifest (the
sha256 of every 32 MiB piece and every tensor), each piece is checked as it arrives, before anything reads it; the small tensors fetched
by themselves are checked once the rest of their piece is here, and wrong ones stop the build. A streamed build leaves
one in `build/stream/manifests/` for the next; `tools/wstream.py manifest FILE OUT.json` makes one from a local copy; manifests kept
in `streams/` serve everyone.

How it works: the files appear in a folder (`build/stream/work/PACK/mnt/`) at their full size, through FUSE, and the pack's own script
(`tools/hy41_pack.sh`, `tools/pack.sh`) reads them as it would read local files. A read waits until its 32 MiB piece is here, fetched
with an HTTP range request, and the next few pieces are fetched ahead. A dropped connection goes on from the byte reached; a stopped
build starts its conversion again, reusing the pieces still in the cache.

A build killed while it was still planning can be started again with the same command. Once the pack is being written, delete the unfinished `.rad` and its `.journal` first: it starts from the beginning.

Options: `--window GIB`, `--jobs N` (downloads at once, 8), `--out PATH`, `--allow-other` (when the converter's container runs as
another user than you, such as root's podman; needs `user_allow_other` in `/etc/fuse.conf`), `--base-url URL` (a mirror laid out as Hugging Face is). `HF_TOKEN` is sent to
huggingface.co only. `tools/wstream.py mount PACK DIR` shows a pack's files in DIR for any other tool until it is unmounted, and
`tools/wstream.py check` compares the pins with the repositories.

The steps below build from files already downloaded: the way to check a streamed pack, and the fallback.

## Building from local files

As with streaming, `tools/build.sh` comes first, or the prebuilt tarball's `convert/build` copied into the clone as `build`.

For Hy4.1-flash, download the four large files that `streams.toml` names for the build, `tools/wstream.py fetch hy4.1-flash-iq2_xxs HFDIR`
fetches the original model's small files, and then

```
tools/hy41_pack.sh GGUF ENGRAM.gguf HFDIR OUT.rad DFLY.gguf MMPROJ.gguf
```

The rest of this part is Flash-Next's.

### 1. Download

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

For another build, put its name (`IQ3_XXS`, `IQ2_XS`, `Q2_0`) in place of `IQ3_S`.

Every tensor keeps the type the GGUF gives it. Where no kernel reads a type, Radiance refuses the pack and names the tensor.

The n-gram shard (28.8 GB) and the mmproj are the same files in both repositories and for every build.

### 2. The MTP head donor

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

### 3. Pack

Needs `tools/build.sh` first, or the prebuilt tarball's `convert/build` copied into the clone as `build` and the SDK image, which the round trip runs in:
`podman build -t localhost/radiance-sdk:2.14.0 -f sdk/Containerfile sdk`. CPU only, in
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

**A pack made with v0.1.2 is broken** and writes gibberish: make it again. To check any pack, run `rad-info -v PACK.rad > PACK.list` in the runtime
image, then `python3 tools/check_pack.py PACK.list PACK.rad`.

`PACK_PLAN=1` stops after step 3's plan. `PACK_MBPS=20` keeps the writes to 20 MB a second, for a hard disk that a
full-speed write would bring to a halt.

It never overwrites a pack: move the old one aside first. `tools/pack.sh MODELDIR --no-mtp` packs without the
head, for the configs that don't draft. A third argument writes the pack somewhere else.

Logs: `build/pack/plan.log`, `build/pack/convert.log`.

## The round trip

`tools/pack_roundtrip.sh PACK.rad MODELDIR [DONOR.rad]` proves the pack holds the published weights. It rebuilds every tensor of the GGUF and the
mmproj from the pack and compares it byte for byte, in the file's own type: a conversion fails, even a lossless one. What doesn't come from
those files is listed and checked: the draft head against its donor, and the few tables `tools/skeleton.py` derives by working them out again.
Each failure names the tensor, and `tools/pack.sh` stops.

The one exception is a conversion the maintainer has permitted in `rewrites.toml` for that model and tensor ([AGENTS.md](../AGENTS.md)). It is
checked value by value and listed as CONVERTED.

`tools/pack.sh` runs it last. It needs the SDK image and the plan pass's `build/pack/sources.jsonl` and `build/pack/skel/`.
For a pack made before, write those without converting (`PACK_PLAN=1 tools/pack.sh MODELDIR DONOR.rad /tmp/unused.rad`), then
run it. Where the SDK's headers declare Radiance's encoding functions without defining them, set `RADIANCE_SRC` to a Radiance
checkout at the version `sources.toml` names. It reads the pack and the GGUF whole: for Flash-Next Coder, about as long as the
disks take to read 120 GB.

A streamed build runs it after the downloads' checksums are proved, with `SUMS=FILE`: the published sha256 of every tensor. Each quantised tensor
is then put together from the pack's rows and hashed, and the GGUF's own copy isn't read: only its header and small tensors are, which are
still there. A changed bit fails both ways (`tests/pack_roundtrip_test.sh` runs its cases both ways). The report is `build/pack/roundtrip/report.jsonl`, a line a tensor and a summary last.

## Check the pack

```
tools/serve_default.sh --check               # Flash-Next Coder
tools/serve_default.sh hy41-flash --check    # any other model: its name, from SERVE.md
```

(It looks for the plugins in `build/release/radiance_home`. With the prebuilt tarball, set `G4R_HOME` to its
`radiance_home`.)

The engine reads the config and the pack and exits. Then serve it ([SERVE.md](SERVE.md)) and run the smoke test.
