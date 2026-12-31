# 30 December 2026: a streamed pack downloads each byte once

The maintainer, 30 December, after the first Flash-Next pack built by streaming fetched 158 GiB for files of 55: fix the builder so that it is efficient
and not wasteful.

## Where the downloads went

Outcome: **four causes found and removed: 55.2 GiB downloaded for the Coder's 55.2 GiB instead of 158.1, the same pack to the byte**

That first build (`tools/wstream.py` of v0.1.8, 1 hour 50 minutes, the 8 GiB window), by stage:

| Stage | Downloaded | What it needed |
|---|---|---|
| skeleton | about 27 GiB | 2.4 GiB: the headers, 777 small unquantised tensors and the mmproj |
| conversion | about 61 GiB | the files, 55.2 GiB |
| round trip, its plan | about 14 GiB | the same small tensors again |
| round trip, comparing blocks | about 56 GiB | nothing, given the tensors' checksums |

**The causes, and what is done now.**

1. **Small tensors dragged in whole pieces.** The skeleton and the round trip's plan read 1.5 GB scattered through shard 1 in 121 places. Each read fetched its 32 MiB piece and the
   four after it, so the whole shard came. The header says where these tensors are: they are now fetched by themselves at the start and kept to the end (up to half the window).
2. **The round trip read the GGUF again.** It now rebuilds each tensor from the pack, in the file's order, and compares its sha256 with the published file's, which the build has already
   proved (`SUMS=FILE` for `tools/pack_roundtrip.sh`). The check is as strict: its 17 test cases run both ways, the second with the GGUF's data blanked, and two more give wrong or missing checksums. Local builds compare with the file as before.
3. **`rad-convert` goes through the file twice:** 24,700 small weights first, the experts, then the 135 large ones, a few matrices at the start of each layer. Reading ahead at the end of those fetched the
   200 MB of experts that follow, long converted: 15.3 GiB, found only by the first full-size run. Now nothing is fetched ahead that was read before, and when the window is full, what was read goes
   first and what is still to be read stays.
4. **The checksum reader fell behind.** Without a manifest a second reader hashes each file in order. It started on a file before anything read it (2 GiB fetched and dropped), and it fetched one
   piece at a time: from this machine that is quick, but at Hugging Face's delays a piece takes about 7 seconds, so the converter got far ahead, pieces were dropped before they were hashed, and 9 GiB came
   twice. It now starts with the first read and fetches several pieces at once, and the converter waits when half the window is waiting to be hashed.

`tests/wstream_test.py` has a build in the shape of the real one (small tensors, experts, the other matrices, a check) and counts what its server sends: 1.00 times the files now, 1.73 without the third change. A second test plays the Coder's build at its real proportions, with chunks of 4 KiB and Hugging Face's delays scaled down, in about 10 seconds: 1.00 times now, 1.44 before the fourth change with the window it is run at (170 pieces of the 256 in 8 GiB). It repeats 2 to 14 % with a window of 100 pieces.

**More downloads at once.** Hugging Face takes about 1.2 seconds to begin each answer. Measured here once, with 32 MiB pieces: 1 at a time 11 MB/s, 8 at a time 42, 16 at a time 36; 4 at a time gave 5 to 34, so single figures say little. `--jobs` is 8 now, and as many pieces are fetched ahead.

## How it was tested without downloading the model again

Outcome: the originals were rebuilt from the pack and served from this machine

- The round trip rebuilds every quantised tensor, so a scratch copy of it wrote them back into two empty GGUFs. The small tensors came from Hugging Face (2.41 GiB in 108 s, the first real use of change 1). Both shards and the mmproj then had
  the published sha256: a proof of the pack too.
- A small server on this machine gave them out by byte ranges and wrote down each request, which is how cause 3 was found.

| Full-size build of the Coder | Downloaded | Time | Pack |
|---|---|---|---|
| v0.1.8's script, from Hugging Face | 158.1 GiB | 110 min | sha256 `f41a3324...` |
| changes 1, 2 and 4, from this machine | 70.6 GiB | 23 min | the same |
| changes 1 to 3 and half of 4, from this machine with 1.2 s a request and 6 MB/s a download | 64.0 GiB when stopped, in the last check | 43 min | the same |
| all four, from Hugging Face, no manifest | 55.24 GiB, no piece twice | 34 min, 25 of them downloading at 39 MB/s | the same |

In the last run every file matched its published sha256, and the round trip rebuilt all 24,879 weights and matched each tensor's checksum.

**Not tested then:** Hy4.1-flash (the same code; it has no round trip, and its script reads its files in one more order), and a window below 8 GiB on a real pack. Hy4.1-flash came the same evening:

## Two more packs, and two more faults

Outcome: **both packs are right; a fresh clone couldn't build Flash-Next, and Hy4.1-flash fetched 1.1 GiB of 171 twice: both repaired in v0.1.10**

The maintainer asked for v0.1.9's script to be tried on two more packs, from a fresh clone, written to a hard disk at 18 MB/s at most (so the times say nothing about the script):

| Pack | Downloaded | Twice | Time | Checked |
|---|---|---|---|---|
| Flash-Next IQ2_XS | 64.2 GiB | nothing | 1 h 50 min | three files' sha256; 49,455 weights rebuilt from the pack |
| Hy4.1-flash IQ2_S | 170.8 GiB | 1.1 GiB | 3 h 6 min | four files' sha256; 43,667 weights, none empty |

1. **Every Flash-Next build stopped at once in a fresh clone.** The draft head is fetched to `build/stream/`, and nothing made that folder. Every earlier build ran in a clone that had it. The builder makes it now, and the test's own prepared file goes to a folder that isn't there.
2. **Hy4.1-flash's small tensors held half the window to no use.** They were kept to the end for the round trip, which this model doesn't have: 4 GiB. `rad-convert` takes the experts first, then the 118 GiB lookup table, and the 2.7 GiB of other matrices last. Those came with the experts
   and had to wait two hours for the table to go by, in what was left of the window; those of the first dozen layers were pushed out and fetched again in the last minutes. Now small tensors go once they are read, their whole piece was checked and the checksum reader is past
   it, when the pack has no check of its own. The header always stays.

**How it was tested:** the build replayed at its real layout (the four files' headers), with pieces of 4 KiB, Hugging Face's delays scaled down and a third of the table: 0.3 GiB twice with a manifest and 1.0 without for v0.1.9's script, nothing with the repair. A shorter form is in `tests/wstream_test.py`: 0 MiB
in six runs on an overloaded machine, against 736 to 952.
**Not tested:** a whole Hy4.1-flash build with the repair.
