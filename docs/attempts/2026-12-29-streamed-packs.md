# 29 December 2026: packs built while the weights download

The maintainer, 29 December: Hy4.1-flash needs a streamed download and pack builder, and streaming should be the usual way any pack
is built. A Hy4.1-flash IQ2_XXS pack from local files needs the 44 GB GGUF and the 127 GB lookup table on the disk beside the 176 GB
pack it makes: 350 GB at once, half of it deleted afterwards.

## Streaming the publisher's files into the converter

Outcome: Written and tested in the cloud on made-up data: `tools/wstream.py build PACK` builds any pack in `streams.toml` from its
pinned files with at most 8 GiB of them on the disk at once. Not run on the PC: no real file has been streamed yet

**What decided the design.**

- **The converter maps each GGUF whole and reads it in its own order.** `ggufimport` (`gguf_src.h`) opens the file, checks its size
  and maps it; `rad-convert` asks for weights in Radiance's order, not the file's, and the order isn't documented. The skeleton
  (`tools/skeleton_hy41.py`, `tools/skeleton.py`) maps it too. So the files have to look like whole local files, and a read has to
  wait for its bytes, wherever they are.
- **ISTA's files are single files,** none split (the Hy4.1-flash repository at `e19a28a9`); Flash-Next's are two shards, the second
  (the n-gram table) the same file in every build.
- **A plugin change would cost a 40-minute build** and a new Radiance version's port: the files are shown through FUSE instead,
  spoken directly from Python (no library to install; `fusermount3` mounts it for an ordinary user, and the converter's rootless
  podman container reads it as the same user). The pack scripts don't change.
- **Hugging Face's only checksum is the whole file's sha256,** so without a manifest a second reader hashes each file in order, and
  every piece fetched twice must arrive the same. A failed check renames the pack `.unverified`.

**Tested here** (`tests/wstream_test.py`, a made-up repository on this machine answering byte ranges through a redirect, 1 MiB
pieces, a 28 MB GGUF and a 3 MB plain file): 19 checks pass. The pack script stand-in reads every tensor in a shuffled order
through gguflib's mmap; ggufimport's own reader, compiled here, sees the same bytes through the mount as from the file; 200 reads at
random places; a window under half the file stays within 12 MiB on the disk; connections dropped after 300 KB in every third answer;
one wrong byte refuses the pack without a manifest and is fetched again with one; mounted as root and through `fusermount3`.

- **Speed through the mount:** a 2 GB file read with `cat` from a server on this machine at about 500 MB/s, downloads included.
  A home connection is the limit, not this.
- **Shuffled reads cost downloads:** the stand-in's shuffled order with a window under half the file fetched the GGUF about four
  times. A converter that reads in the file's order fetches it once. How the real one reads is step 3 below.

**Pins:** read on 27-28 December through a fetch tool's stored copies of the Hugging Face API (the shell here can't reach Hugging
Face), some a few days old. `tools/wstream.py check` compares them with the repositories; a wrong pin can only stop a build.

**Not done:** a manifest for any real file (the maintainer has the IQ2_XXS GGUF, the lookup table, the draft model and the mmproj:
step 2 makes theirs); a round trip for Hy4.1-flash (there is none for local packs either); Flash-Next's round trip from tensor
checksums, so its shards aren't downloaded twice; NemoChonk (its release is fetched with holes by `tools/nemochonk.py`, already a
download of only what is used).

### Run sheet for the PC

No card. Disk: about 190 GB free for step 4 (the pack, 4 GB of work folder, the 8 GiB window), on the SSD the packs live on. The
existing pack `build/model/hy4.1-flash-iq2_xxs.rad` stays where it is.

| Step | Run | Expected | Stop if |
|---|---|---|---|
| 0 | `tools/check.sh` (runs `tests/wstream_test.py`); `which fusermount3` | all pass, FUSE checks included (not skipped) | the FUSE checks skip: install `fuse3` |
| 1 | `tools/wstream.py check` | `ok` for every file of every pack | a `DIFF`: correct streams.toml from what it prints, and say so in the record |
| 2 | `tools/wstream.py manifest GGUF streams/SHA.json --sha256 SHA` for the local IQ2_XXS GGUF, the lookup table, the BF16 draft model and the BF16 mmproj (SHA from streams.toml; about the time to read 174 GB) | four manifests; each run ends with the pinned sha256 | a sha256 differs from the pin |
| 3 | `PACK_PLAN=1 tools/wstream.py build hy4.1-flash-iq2_xxs --out /tmp/plan.rad`, with step 2's manifests moved aside | the plan accepted, a few hundred MB downloaded (the headers and what the skeleton reads) | the plan is refused: compare `build/pack-hy41-*/plan.log` with a local plan |
| 4 | `tools/wstream.py build hy4.1-flash-iq2_xxs --out build/model/hy4.1-flash-iq2_xxs-streamed.rad` with no manifests (a user's first build), then `sha256sum` of both packs | `whole file matches its pinned sha256` for all four files; the same sha256 as the existing pack | the sha256s differ: `cmp` the two and `rad-info -v` both; a header difference from a newer build is expected, a weight's isn't |
| 5 | the lines `downloaded for` that step 4 printed | about 174 GB in all | far more: the converter reads out of the file's order; note how, and try `--window 32` |
| 6 | the same build with step 2's manifests in `streams/` and its own `--out` | `checked against its manifest`; the same sha256 | |

If the existing pack was made by an older build of the plugins, step 4's comparison needs a local pack from the same build: run
`tools/hy41_pack.sh` on the local files to another `--out` first (another 176 GB). Commit step 2's manifests if step 6 passes: every
later IQ2_XXS build then checks each piece before the converter reads it.

For Flash-Next, the same steps with `qwen3.8-flash-next-coder-iq1_m` against the existing Coder pack, after step 4 on Hy4.1-flash.
`tools/pack.sh`'s round trip reads both shards a second time: about 120 GB downloaded, not 60.
