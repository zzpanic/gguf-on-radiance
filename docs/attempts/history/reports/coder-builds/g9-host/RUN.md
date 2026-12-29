# G9: one test sitting on llama (run sheet)

One script runs host-runs.md section S end to end and writes one table: `g9_sitting.sh`.
Written 13 Dec 2026 (Brisbane) in the cloud. **Nothing here has run on the GPU.** It was checked with shellcheck
and a full dry run on a fake repo with a fake podman (`dryrun.sh`, every stop rule and every row kind).

On the `g9-stack` branch these files sit in `tools/g9/`. Every command below runs from the repo root,
`~/source/gguf-on-radiance`.

## 1. Get the branch and check (no GPU, a few minutes)

```
cd ~/source/gguf-on-radiance
git status --short          # must print nothing; if it lists files, stop here and say what it shows
git fetch github
git switch g9-stack          # first time: git switch -c g9-stack --track github/g9-stack
git merge --ff-only github/g9-stack   # brings the local branch up to the pushed head
git log --oneline b4fdbf7..HEAD
bash tools/g9/g9_sitting.sh check
```

Don't fetch-and-merge while a `g9_sitting.sh` run is going: bash reads the script as it runs, so changing it
under a running `ref` or `run` can break that run. Wait for it to stop first.

`check` changes nothing. It reads the whole model once for the sha256 and stops on its own. Read four things:

- **"preflight ok"** and **"no BRANCH: only ref can run"** at the end (BRANCH is set only for the sitting).
- **The card is free.** It stops if any q4g or radiance container runs or port 5810 answers. It never stops them.
- **The helper usage lines.** The sweep call is the expert group's: `python3 -I tests/mtp_sweep.py B {round} {out}`,
  and `python3 -I tests/mtp_bench.py {out}`. If the printed head of either script says otherwise, set
  `SWEEP_CMD` / `BENCH_CMD`.
- **The B12 config preview.** The two added lines must land under the Coder's model entry, 4 spaces in.

## 2. The reference (H0, about 30 min of GPU)

**The reference has to be recorded with the throwaway round.** The 01:05 one (fixed nonce, warm-up, no
throwaway round) is refused by its method stamp. Its rounds 2 and 3 look right, but with only two of them the
reference's round range, which the keep rule uses, rests on two points, so record it again. The first one was
measured with a new nonce every round and no warm-up. The script now measures with one fixed nonce and an untimed warm-up, so its speeds and texts
can't be compared with that run. The script stamps the method in `source.txt` and refuses a reference without
the same stamp (check mode says so too). Move the old one aside first:

```
mv build/ref/g9-d1-ab-i8 build/ref/g9-d1-ab-i8.no-prime
bash tools/g9/g9_sitting.sh ref
```

How every served run is measured now (the reference and the sitting alike):
- **Warm-up.** After each server start, one untimed pass of the sweep (nonce `w`, so it never primes the timed
  prompts) fills the page cache and lets the expert placement settle. Its output is `warm-rN.json`. A warm-up
  that fails, hangs or logs a GPU error stops the sitting like a timed round. `WARMUP=0` turns it off.
- **Fixed nonce.** Every timed round sends the same prompt text (nonce `1`), so rounds can be compared byte for
  byte with each other. Each round starts a fresh server, and the prefix cache lives in that server's memory, so
  a fixed nonce gets no cache hits. `NONCE=round` gives the old per-round nonce.
- **Throwaway round.** Before the first timed round of every run (ref, yolo or the sitting), one whole round is
  served and thrown away: server start, warm-up, sweep and mtp_bench, stop. It is kept as `prime-*.json`/`.txt`
  (copied into the reference folder too, for reading) and never counted. The 01:05 reference showed why: round 1
  was about 8 % slower than rounds 2 and 3 on every prompt (geomean 79.25 against 86.19 and 86.07) even after
  the warm-up. `PRIME=0` turns it off.
- **Model hash.** The sha256 now reads the model with O_DIRECT (`dd iflag=direct`), so it doesn't fill the page
  cache and push out the 26.8 GiB n-gram table (`ngram-placement: disk`) just before timing. If the file system
  refuses O_DIRECT it falls back to a plain read and says so in the log; the throwaway round then refills the cache.
- **Spread.** After each config the log prints the round-to-round spread of the tok/s geomean and how many
  rounds a 0.5 % tok/s difference would need (`SPREAD_PCT`). That is for reading only; it is not the keep rule.

**Keep rule (the maintainer, 13 Dec): no minimum gain.** Many small proven wins add up, so a switch is kept, and
stacked, when its output matches H0 byte for byte and it is proven faster, however small:
- **With a kernel bench** (B1, B2, B6, B8, B10): the bench must show a time drop beyond the bench's own
  run-to-run spread on some row (spread = the larger of the off and on rounds' max minus min), with no row
  slower beyond it. This is the main proof, since the bench is far less noisy than tok/s. The end-to-end ms a
  decode step must also not be slower than all-off beyond the spread (the larger of all-off's and H0's round
  ranges, per prompt).
- **With no kernel bench** (B3, B4, B5, B13 folds, B7, B11, B12): the end-to-end ms a decode step must drop
  beyond that spread on some prompt, with none slower beyond it.

The table lists each config's kernel us saved (sum over its bench rows, with the largest row spread), its ms a
step and ms a step saved a prompt, and the keep verdict; the log has every bench row's off, on, saved and spread.
Every kept switch goes into the stacked run (the lowest mean ms a step of each family's forms).

Model sha256, then `build/ab-i8` (b4fdbf7, clean; never `serve-i8-5`) served at depth 1 with forced chaining,
3 rounds, a fresh server each round, as `coder-expert-i8/run_d1.sh` does. No build, no switches. Then the sha256
again, and it stops. It refuses if a reference already exists. It saves `build/ref/g9-d1-ab-i8/` with
`sweep-r1..3.json` and `bench-r1..3.json` (the layout `cmp_d1.py` reads) and prints its tok/s against
90.0 / 81.0 / 87.1 / 77.4 (for reading only) and its spread. The three mtp_bench runs must match each other, and
with the fixed nonce the three sweep rounds must too, or it stops.

## 2a. The one-go run with every switch on (yolo; about 30 min of GPU)

The maintainer wants to see the whole lot together first. After the reference, before the sitting:

```
BRANCH=g9-stack bash tools/g9/g9_sitting.sh yolo
```

It runs the check, builds the branch once (reused by the sitting), then serves once with every switch in
`YOLO_IDS` on at the same time: B2-1 (`Q4G_I8_EARLY`), B1 (`Q4G_I8_TRI`), B10 (`Q4G_IQ2S_SB2`), B6 both
(`Q4G_GV_EARLY`, `Q4G_GV_NEXT`), B7 both (`Q4G_NGRAM=both`; its lock keeps `Q4G_NGRAM_LOCK_MARGIN_MIB` free and the
memory watch stops the run under 1 GiB left), and the folds and load flags: B5 (`Q4G_FOLD_REGROUP`), B3 (`Q4G_FOLD_SILU`),
B13 with B4 (`Q4G_FOLD_SHGU`, `Q4G_FOLD_SHACT`) and B8 both (`Q4G_NT_MOE`, `Q4G_NT_DENSE`). It also checks each
fold's build log line ("reads the delta net's order", "computes silu_mul in its staging", and so on) and names any
that did not take. A switch still marked TODO is left out and named. PIPE, WIDE and B12 stay off. The smaller
drafter is served in place of the model only if `build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad` exists;
otherwise it says so and goes on without it. Same warm-up, fixed nonce and rounds as the reference.

It compares every round byte for byte with the reference and reports tok/s, ms a step (and saved against H0) and
acceptance a prompt. **If the output differs, it says so and stops**: the sitting (`run`) then finds which switch.
It stops at the first hang, GPU error or mismatch, with no retry, and leaves nothing running. It needs the
reference recorded the new way (section 2) and refuses an old one.

## 2c. Kernel benches only (kbench; about 30 min of GPU, no server)

Checksums and timing for each switch's kernel against its off form, on the build that is already there, with no
served run, no reference and no model hash:

```
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh kbench
```

Keep `BRANCH` at the commit that was built (6d6a9b2 here): later g9-stack commits only change `tools/g9/`, and a
new `BRANCH` commit means a new worktree and a full rebuild. The scripts themselves run from the checkout, so pull
g9-stack first (`git merge --ff-only github/g9-stack`). It reuses `build/g9/home-<commit>` and the worktree, and
builds `build/moe_bench_DQ4GI8` and `build/gemv_bench_DQ4GI8` in the worktree only if they are missing (the bench
scripts drop the underscores of `-DQ4G_I8`). Then, for every switch with a kernel bench, `ROUNDS` rounds of off
then on at M=1 and M=2, the same as step 4 of the sitting. The card must be free: it refuses to start while a
`q4g`/`radiance` container runs.

It writes `build/g9/run-<time>/kbench.md`: one line a switch with the checksum result, whether the bench proves it
faster (a row drops beyond the bench's own spread, no row rises beyond it), the us saved over all rows and the
largest row spread, then each switch's rows. Switches with no kernel bench (B7, the folds B5, B3, B13, the
drafter) are listed as such; they need a served run. A GPU error or a hang stops it, as in the sitting; a checksum
that differs or a bench that fails is noted and it goes on. `g9_sitting.sh report build/g9/run-<time>` redoes
`kbench.md` from the saved bench output.

## 2d. A sequence of runs with one full model hash (SHA_QUICK=1)

Every run hashes the whole model at its start and end (about 6 minutes of a 16.5-minute single-switch yolo run).
For a sequence of runs on the same model, hash once before and once after, and let the runs in between compare
the model's size, modified time and inode with the last full hash:

```
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh check         # full hash; writes build/g9/model-sha.stamp
SHA_QUICK=1 YOLO_IDS=B1 BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo
SHA_QUICK=1 YOLO_IDS=... BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo   # one a switch, as before
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh check         # full hash after the last run
```

Every full hash that matches leaves the stamp, so a run without a stamp, or whose model's size, modified time or
inode no longer match it, just hashes in full as before. A hash that differs stops the run and removes the stamp.
Without `SHA_QUICK=1` nothing changes. `tools/g7/g7_convert.sh` (the drafter conversion) always hashes in full.

## 2e. Registers and occupancy (regs; minutes, no GPU)

```
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh regs
```

Reads the built `q4g_kernels` library in `build/g9/home-<commit>` (and `REGS_OLD_HOME`, default
`build/ab-i8/radiance_home`, for comparison): it takes the gfx1201 code objects out of the `.hip_fatbin` offload
bundles and reads each kernel's VGPRs, SGPRs, spills, LDS and scratch from its metadata note. It builds nothing,
serves nothing and opens no GPU device, and it skips the card check, so it can run while a served run holds the
card. Bundles compressed with zstd are opened by Python 3.14 or the `zstd` tool if either is on the host, and
otherwise by `clang-offload-bundler` in the SDK image, run as `q4g-g9regs` with no devices and no network.

It writes `build/g9/run-<time>/regs.md`: for each switch, its off and on kernel forms side by side (the forms are
the template arguments the launch code picks: `gg_i8_kernel`'s OPT bits, `gg_gemv_kernel`'s PF bits,
`gg_gemv_x_kernel`'s fold), with VGPRs, waves a SIMD, SGPRs, spills, LDS and scratch, and the off form's VGPRs in
the old build. Waves a SIMD is given for a 192 KB and a 128 KB register file, since the notes don't say which RDNA4
has. The planner's guesses (B6 q4_K 64 to 99 VGPRs, B3 and B5 20 to 25 more, B10 a quarter of the waves) sit beside
the numbers. Every kernel's counts are also in `regs/new.json` and `regs/old.json`.

## 2f. Cache and datapath tests (plan 0n T1-T3; about 1 h of GPU, no code)

The maintainer said yes on 13 Dec. Run these after the kernel checks finish, with the card free. They build nothing, push
nothing, delete nothing and change no file in `serve/`: the serve config is mounted read-only, as `tools/serve.sh`
does. Everything they write goes under one new folder `$O`. T2's counter step may need a host setting; that part is
separate (T2b) and the maintainer's to apply, so T1 and T3 don't wait on it.

**Setup (all three tests use it).** From the repo root, in one shell:

```
cd ~/source/gguf-on-radiance
C=6d6a9b29c0f7; WT=build/g9/src-$C; H9=build/g9/home-$C; R=$PWD
O=build/g9/cache-$(date +%Y%m%d-%H%M); mkdir -p $O
podman ps --format '{{.Names}}' | grep -E 'q4g|radiance' && echo "CARD BUSY: stop here"
ls -d $H9 $WT/build/moe_bench_DQ4GI8 $WT/build/gemv_bench_DQ4GI8    # all three must exist
SDK=localhost/radiance-sdk:2.9.0
SRV=(--rm --replace --name q4g-serve --memory 31g --device /dev/kfd --device /dev/dri --group-add keep-groups
  --ulimit memlock=-1:-1 --ipc=host -p 127.0.0.1:5810:5810
  -v $R/$H9/radiance_home:/plugins:ro -v $R/build/model:/model:ro -v $R/build/cache:/cache
  -v $R/build/tune:/opt/radiance/share/radiance/tune -v $R/serve/coder-mtp.yaml:/config.yaml:ro -v $R/$O:/o
  -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance -e Q4G_I8=1 -e RADIANCE_AQL_HOST_CHAIN=1)
up() { until curl -sf 127.0.0.1:5810/v1/models > /dev/null; do sleep 3; done; grep -m1 'chained launches' "$1"; }
```

`SRV` is `tools/serve.sh`'s own flag list with the all-off build (`$H9`, the same as H0) and forced chaining, plus
one mount for the output. If `up` prints anything but `chained launches: on`, stop that test.

### T3. Clocks and PCIe while serving (runs beside T1; reading only)

Find the R9700's sysfs folder (the one whose `pp_dpm_mclk` lists GDDR6 levels; ignore an iGPU), then start the
sampler. It only reads files.

```
for c in /sys/class/drm/card*/device; do [ -r $c/pp_dpm_mclk ] && echo "$c $(cat $c/device)" && cat $c/pp_dpm_mclk; done
D=/sys/class/drm/cardN/device        # put the R9700's cardN here
cat $D/max_link_speed $D/max_link_width > $O/t3-max-link.txt
( while :; do echo "== $(date +%T)"; for f in pp_dpm_mclk pp_dpm_sclk pp_dpm_fclk current_link_speed \
    current_link_width gpu_busy_percent mem_busy_percent; do [ -r $D/$f ] && echo "$f: $(tr '\n' ' ' < $D/$f)"; done
    sleep 1; done ) > $O/t3-clocks.log 2>&1 &
T3=$!
```

Leave it running through T1, then `kill $T3`. In `pp_dpm_*` the level in use has a `*`.

### T1. Kernel trace of served depth-1 steps (about 35 min)

The runtime image has no profiler, so the server runs in the SDK image, which has `/opt/rocm/bin/rocprofv3`. The
13 Dec try of this was slower in the SDK image, most likely because the copied serve script mounted an empty tune
folder (host-runs R1a). `SRV` mounts the real `build/tune`, so step 2 checks the speed first.

1. Find the server's start command (no GPU):
```
podman inspect --format '{{json .Config.Entrypoint}} {{json .Config.Cmd}}' docker.io/stilldeadcode/radiance:2.9.0 | tee $O/t1-entry.txt
podman run --rm --entrypoint sh $SDK -c 'ls -l /opt/rocm/bin/rocprofv3 /opt/radiance/bin' | tee -a $O/t1-entry.txt
E=/opt/radiance/bin/...     # the entrypoint's first word, which must also be listed in the SDK image
```
   If the entrypoint has more words after the first, put them in front of `--config` in steps 2 and 3.

2. The same server in the SDK image, untraced, as a speed check:
```
podman run "${SRV[@]}" --entrypoint "$E" $SDK --config /config.yaml > $O/t1-plain.log 2>&1 &
up $O/t1-plain.log
python3 -I tests/mtp_bench.py $O/t1-plain.json
podman stop -t 60 q4g-serve; wait
```
   Read: tok/s within 3 % of H0 (89.9 / 81.1 / 87.3 / 77.1) means the trace stands for the real server. If not,
   go on anyway and say so; kernel times still count, but whole-step times then read as estimates.

3. Traced:
```
podman run "${SRV[@]}" --entrypoint /opt/rocm/bin/rocprofv3 $SDK --kernel-trace --output-format csv \
  -d /o/trace -- "$E" --config /config.yaml > $O/t1-trace.log 2>&1 &
up $O/t1-trace.log
python3 -I tests/mtp_bench.py $O/t1-trace.json
podman stop -t 60 q4g-serve; wait        # rocprofv3 writes its files as the server exits
find $O/trace -name '*kernel_trace.csv' -exec ls -l {} +
```
   The trace's text should match `t1-plain.json`; its speed will read lower (the trace costs time).

4. Read it with `trace_steps.py` (in the shared folder, `coder-speedup-plan/tools/trace_steps.py`; the
   coordinator sends it):
```
K=$(find $O/trace -name '*kernel_trace.csv' | head -1)
python3 -I trace_steps.py $K 60 logits | tee $O/t1-steps.txt
```
   If it says too few `logits` kernels, list the names and use the one that runs once a step at about 1.2 ms:
   `python3 -I -c "import csv,sys,collections as c; n=c.Counter(r['Kernel_Name'][:80] for r in csv.DictReader(open(sys.argv[1]))); print(*n.most_common(60),sep='\n')" $K`

Then `kill $T3` (T3's sampler).

### T2. Cache counters on the expert and dense kernels (about 20 min, no server)

The benches from the kernel checks, run under `rocprofv3 --pmc` in the SDK image.

```
B=(podman run --rm --network none --name q4g-g9bench --memory 8g --device /dev/kfd --device /dev/dri
  --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host -e Q4G_I8=1 -v $R/$WT:/p -v $R/$O:/o $SDK)
"${B[@]}" /opt/rocm/bin/rocprofv3 --list-avail > $O/t2-list.txt 2>&1; echo "list exit $?"
grep -oE '\b(FETCH_SIZE|WRITE_SIZE|GL2C_[A-Z0-9_]+|TCC_[A-Z0-9_]+|TCP_[A-Z0-9_]+|MALL_[A-Z0-9_]+|SQ_INSTS_[A-Z0-9_]+|SQ_WAVES|SQ_BUSY_CYCLES|GRBM_GUI_ACTIVE)\b' \
  $O/t2-list.txt | sort -u | tee $O/t2-names.txt | head -80
```

If the list fails or says permission, not supported or no counters, stop T2 here and send the error line: that is
T2b. Otherwise run the sets below. A name not in `t2-names.txt` is swapped for the nearest listed one (for example
`TCC_HIT_sum` for `GL2C_HIT`); say which.

```
for s in "FETCH_SIZE" "WRITE_SIZE" "GL2C_HIT GL2C_MISS" "GRBM_GUI_ACTIVE" "SQ_INSTS_VALU SQ_INSTS_LDS" "SQ_INSTS_SALU SQ_WAVES"; do n=${s// /_}
  for c in "moe_bench_DQ4GI8 iq2_s 1280 2560 1 10 table" "moe_bench_DQ4GI8 iq2_s 1280 2560 2 10 table" \
           "moe_bench_DQ4GI8 iq4_nl 2560 640 2 10 table" "gemv_bench_DQ4GI8 q4_K 640 2560 2 env" \
           "gemv_bench_DQ4GI8 iq4_nl 2560 640 2 env"; do t=${c// /_}
    timeout -k 30 600 "${B[@]}" /opt/rocm/bin/rocprofv3 --pmc $s --output-format csv -d /o/t2/$n/$t -- /p/build/$c \
      > $O/t2-$n-$t.log 2>&1; echo "$n $t exit $?"
  done; done
python3 -I - $O/t2 <<'PY' | tee $O/t2-summary.txt
import csv, glob, sys, collections, statistics as st
for f in sorted(glob.glob(sys.argv[1] + "/**/*counter_collection.csv", recursive=True)):
    d = collections.defaultdict(list)
    for r in csv.DictReader(open(f)):
        d[(r["Kernel_Name"][:60], r["Counter_Name"])].append(float(r["Counter_Value"]))
    tag = "/".join(f.split("/t2/")[1].split("/")[:2])
    for (k, c), v in sorted(d.items()): print(tag, "|", k, "|", c, "| n", len(v), "| median", st.median(v))
PY
```

If the summary stops with a missing column, send the CSV's first line instead.

What it answers: the weights are about 10.5 MB for ten iq2_s experts, about 9.2 MB for ten iq4_nl downs and about
0.9 MB for each dense matrix [e]. If FETCH_SIZE a launch is near those at M=2 as at M=1, the second token row comes
from cache and the kernels only stream weights. Much more than that points to activation or staging traffic. The `SQ_INSTS_*` counts against `GRBM_GUI_ACTIVE` say whether a kernel is busy issuing unpack and multiply
instructions rather than waiting on memory (plan B17).

### T2b. Counter access (the maintainer's step, only if T2's list or a run is refused)

On most machines `rocprofv3 --pmc` needs nothing beyond the GPU devices the command already passes. If it is
refused, the fix is a host setting, such as more privilege for that one bench container or a kernel setting for
performance counters. That is the maintainer's to choose and apply on his PC. Llama doesn't change it; send the exact error
line, and the planner says which setting it points to.

### Send back

`$O/t1-steps.txt`, the tok/s lines of `t1-plain.json` and `t1-trace.json`, `$O/t3-max-link.txt` and the
`t3-clocks.log` lines from the middle of a run, `$O/t2-names.txt` and `$O/t2-summary.txt` (or T2's error line), and
any stop with its reason. Leave nothing running: `podman ps` shows no `q4g` container at the end.

## 2g. The next set (plan 0m: B6 on iq4 types only, B14, the quantise cost test)

Pull g9-stack first (`git fetch github && git merge --ff-only github/g9-stack`, head 1fd25d7 or later; B14 builds at aed6407, which holds it). Three parts, in this order:

**1. B6 on iq4_xs and iq4_nl only, on the existing build (no rebuild).** `Q4G_GV_TYPES` is read at run time, so the
6d6a9b2 build takes the new lines as is. Kernel benches first (about 20 min), then one served run a form:

```
KBENCH_IDS="B6.early.iq4 B6.next.iq4 B6.both.iq4 B2-1 B10 B2-2 B2-W" BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh kbench
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh check
SHA_QUICK=1 YOLO_IDS=B6.early.iq4 BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo
SHA_QUICK=1 YOLO_IDS=B6.next.iq4 BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo
SHA_QUICK=1 YOLO_IDS=B6.both.iq4 BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo
BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh check
```

B2-2 (`Q4G_I8_PIPE`) and B2-W (`Q4G_I8_WIDE`) are plan 0m item 5 (B15): the existing gate_up forms that keep more
rows in flight, byte-identical, already in the 6d6a9b2 build. They cost registers (about 123-154 VGPRs), so serve one
only if its bench rows win: `SHA_QUICK=1 YOLO_IDS=B2-2 BRANCH=6d6a9b2 bash tools/g9/g9_sitting.sh yolo` (or B2-W).

`KBENCH_IDS` limits kbench to the switches named. Without it, kbench on 6d6a9b2 also runs B14's lines, which that
build does not have: their checksums match and nothing is faster.

**2. B14, dense iq4_nl rows at K <= 1024 two or three a wave (`Q4G_GV_ROWS`, one rebuild).** The switch is new
plugin code, so `BRANCH=aed6407` builds a new home and worktree once (about 28 min, plus the two bench builds), and
the later runs reuse it. With it off every existing kernel is the same code as 6d6a9b2's (checked in the cloud:
792 of 792 kernels unchanged for gfx1201). Its two new kernels use 219 VGPRs, no spills; the two-row form it
reuses has 157, the one-row form 95.

```
KBENCH_IDS="B14.r2 B14.r3" BRANCH=aed6407 bash tools/g9/g9_sitting.sh kbench
SHA_QUICK=1 YOLO_IDS=B14.r3 BRANCH=aed6407 bash tools/g9/g9_sitting.sh yolo     # or B14.r2, whichever kbench favours
SHA_QUICK=1 YOLO_IDS="B1 B14.r3" BRANCH=aed6407 bash tools/g9/g9_sitting.sh yolo   # the stack, if B14 wins
```

With B14 on, B6 no longer applies to those iq4_nl rows, so don't stack B14 with a B6 form for that type.

**3. What re-quantising costs in the int8 expert kernels (plan 0n T5; no plugin build).** It builds two kernel
benches (about 28 min each, no GPU: `BUILD_ONLY=1` builds them while the card is busy), then times the gate_up
kernels as they are against a bench-only copy that skips the quantise (wrong output, timing only):

```
BUILD_ONLY=1 bash tools/g9/quant_cost.sh    # optional, while the card serves something else
bash tools/g9/quant_cost.sh                 # the card must be free; about 10 min
```

It writes `build/quant-cost-<time>.txt` and prints, for iq2_s, iq3_s and iq3_xxs at 1280 x 2560 and M=1 and 2,
the median us as is and with the copy, the us saved, the as-is spread, and the depth-1 sum. A saving under the
spread drops the quantise-once idea (B16); one above it is the case for the real kernel (T6).

## 2h. Own time a kernel, instruction counters and one thread trace (plan 0n; the maintainer said yes 13 Dec ~18:11)

Five parts, after 2g or between its parts, with the card free for parts 2 and 3; parts 1, 4 and 5 are CPU only. They build nothing, push nothing,
delete nothing and change no file in `serve/`. Everything they write goes under one new folder `$O2`. Use the setup of
2f (`C`, `WT`, `H9`, `R`, `SDK`; the plugin mount is `-v $R/$H9/radiance_home:/plugins:ro`, fixed on 13 Dec), and
pull g9-stack first so `tools/g9/trace_excl.py` is there.

```
cd ~/source/gguf-on-radiance
C=6d6a9b29c0f7; WT=build/g9/src-$C; H9=build/g9/home-$C; R=$PWD; SDK=localhost/radiance-sdk:2.9.0
O1=build/g9/cache-20261213-1744                   # T1's folder, from the 13 Dec run
O2=build/g9/att-$(date +%Y%m%d-%H%M); mkdir -p $O2
ls tools/g9/trace_excl.py $WT/build/moe_bench_DQ4GI8 $WT/build/gemv_bench_DQ4GI8   # all three must exist
```

**1. Each kernel's own time, from T1's trace (CPU only, a minute).** In a chained step a kernel starts before the one
ahead of it ends, so its duration includes that wait (T1's durations sum to 33.5 ms in a 20.3 ms step).
`trace_excl.py` gives each kernel only the time after the kernel ahead of it ended, and cuts steps at the lm_head
GEMM the same way `trace_steps.py` does (its first line names the kernel it chose).

```
K=$(find $O1/trace -name '*kernel_trace.csv' | head -1); echo $K
python3 -I tools/g9/trace_excl.py $K 60 | tee $O2/own-time.txt
```

If its first line names the wrong kernel, pass the part of the right name that `trace_steps.py $K list` shows as the
third argument, as in T1. Read: `idle` should be near T1's 1.0 ms, and `own time` plus `idle` near the 20.3 ms span.

**2. Instruction counters on three bench kernels (about 10 min).** The two sets added to T2 after the 13 Dec run.

```
B=(podman run --rm --network none --name q4g-g9bench --memory 8g --device /dev/kfd --device /dev/dri
  --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host -e Q4G_I8=1 -v $R/$WT:/p -v $R/$O2:/o $SDK)
for s in "SQ_INSTS_VALU SQ_INSTS_LDS" "SQ_INSTS_SALU SQ_WAVES" "SQ_BUSY_CYCLES GRBM_GUI_ACTIVE"; do n=${s// /_}
  for c in "moe_bench_DQ4GI8 iq2_s 1280 2560 2 10 table" "moe_bench_DQ4GI8 iq4_nl 2560 640 2 10 table" \
           "gemv_bench_DQ4GI8 q4_K 640 2560 2 env"; do t=${c// /_}
    timeout -k 30 600 "${B[@]}" /opt/rocm/bin/rocprofv3 --pmc $s --output-format csv -d /o/pmc/$n/$t -- /p/build/$c \
      > $O2/pmc-$n-$t.log 2>&1; echo "$n $t exit $?"
  done; done
```

Summarise with the Python block of T2 (2f), pointed at `$O2/pmc`, into `$O2/pmc-summary.txt`. A counter that isn't in
2f's `t2-names.txt` is swapped for the nearest listed one, or left out; say which.

**3. One thread trace of the iq2_s int8 gate_up kernel (about 20-30 min).** `rocprofv3 --att` records what each wave
issues and where it waits, instruction by instruction, on one compute unit. It says whether this kernel stalls on
memory or on its unpack instructions (plan B17). Check first that this profiler build has it and that the decoder
library it needs is in the SDK image:

```
"${B[@]}" /opt/rocm/bin/rocprofv3 --help 2>&1 | grep -iE 'att|thread.trace|kernel-include|iteration' | tee $O2/att-help.txt
"${B[@]}" sh -c 'ls /opt/rocm/lib | grep -i trace' | tee -a $O2/att-help.txt
```

If `--att` isn't listed, or no `rocprof-trace-decoder` library is in the image, stop part 3 and send `att-help.txt`.
Installing the decoder would be an install on the maintainer's machine and is his call. If llama ran `--att` in October with
other flags, use those and say so. Otherwise:

```
timeout -k 30 900 "${B[@]}" /opt/rocm/bin/rocprofv3 --att --kernel-include-regex 'gg_i8_kernel' \
  --kernel-iteration-range '[5-6]' -d /o/att -- /p/build/moe_bench_DQ4GI8 iq2_s 1280 2560 2 10 table \
  > $O2/att.log 2>&1; echo "att exit $?"
find $O2/att -type f | head -40 > $O2/att-files.txt; du -sh $O2/att
```

If `--kernel-iteration-range` is refused, drop it and run once more. The options `--att-target-cu`,
`--att-shader-engine-mask` and `--att-buffer-size` can stay at their defaults. Read the decoded output's per-instruction
stats (a `stats` CSV or JSON beside the trace) for the stall share of: global loads waiting (`s_waitcnt vmcnt`), LDS
(`lgkmcnt`), the `v_dot4` lines, and the unpack lines between the load and the dot.

**4. Which tensors run iq2_s through the dense kernel (CPU only, a minute).** T1's trace has 128 calls a step of
`gg_gemv_kernel<2, …>` (type 2 is iq2_s), beside 20 of the int8 `gg_i8_kernel<2, …>` (the routed gate_up). The cloud
can't read the model's tensor list, so this lists the iq2_s tensors with their shapes and groups those trace calls by
their full template and grid. Point `GGUF` at the first shard, as in 2b.

```
GGUF=MODELDIR/...IQ1_M-00001-of-00002.gguf
python3 -I - "$GGUF" <<'PY' | tee $O2/iq2s-tensors.txt
import sys, re, collections; sys.path.insert(0, "tools"); import gguflib
g = gguflib.GGUF(sys.argv[1]); c = collections.Counter()
for t in g.tensors.values():
    if gguflib.TYPES.get(t.type, ("?",))[0] == "iq2_s":
        c[(re.sub(r"blk\.\d+\.", "blk.N.", t.name), tuple(t.shape))] += 1
for (n, s), k in sorted(c.items()): print(f"{k:4d} x {n} {s}")
PY
python3 -I - $K <<'PY' | tee $O2/iq2s-gemv-calls.txt
import csv, sys, collections
d = collections.Counter(); cols = None
for r in csv.DictReader(open(sys.argv[1])):
    n = r["Kernel_Name"].replace("(anonymous namespace)::", "")
    if "gg_gemv_kernel<2," not in n.replace(" ", ""): continue
    if cols is None: cols = [k for k in r if "Grid" in k or "Workgroup" in k]; print("columns:", cols)
    d[(n[n.find("gg_gemv_kernel"):n.rfind(">") + 1],) + tuple(r[k] for k in cols)] += 1
for k, v in d.most_common(12): print(v, k)
PY
```

**5. Whose gemv kernels the type-0 and type-2 calls are (CPU only, a minute).** The plugin's `gg_gemv_kernel` and
Radiance's own (`libr4d/r4d_ds41_ggml.hip`) share a name and template, but number types differently: in the plugin
0 is q4_K and 2 is iq2_s, in Radiance 0 is q8_0 and 2 is q6_K. Part 4 found no dense iq2_s tensor, so this counts every
tensor type in the model and groups T1's calls of those two names by kernel id, registers and LDS size, which differ
between the two builds. `g9_sitting.sh regs` (RUN.md 2e) lists the plugin's own kernels with their registers, to match.

```
python3 -I - "$GGUF" <<'PY' | tee $O2/tensor-types.txt
import sys, re, collections; sys.path.insert(0, "tools"); import gguflib
g = gguflib.GGUF(sys.argv[1]); c = collections.Counter()
for t in g.tensors.values():
    ty = gguflib.TYPES.get(t.type, (f"type{t.type}",))[0]
    c[(ty, re.sub(r"blk\.\d+\.", "blk.N.", t.name))] += 1
for (ty, n), k in sorted(c.items()): print(f"{ty:8s} {k:4d} x {n}")
PY
python3 -I - $K <<'PY' | tee $O2/gemv-ids.txt
import csv, sys, collections
d = collections.Counter(); keys = None
for r in csv.DictReader(open(sys.argv[1])):
    n = r["Kernel_Name"].replace("(anonymous namespace)::", "")
    if not any(f"gg_gemv_kernel<{t}," in n.replace(" ", "") for t in "02"): continue
    if keys is None:
        keys = [k for k in r if k in ("Kernel_Id", "Code_Object_Id", "VGPR_Count", "Accum_VGPR_Count", "SGPR_Count",
                                      "LDS_Block_Size", "Private_Segment_Size", "Scratch_Size") or "Grid_Size" in k]
        print("columns:", keys)
    d[(n[n.find("gg_gemv_kernel"):n.rfind(">") + 1],) + tuple(r[k] for k in keys)] += 1
for k, v in d.most_common(20): print(v, k)
PY
```

**Send back:** `$O2/own-time.txt`; `iq2s-tensors.txt` and `iq2s-gemv-calls.txt`; `tensor-types.txt` and `gemv-ids.txt`; `$O2/pmc-summary.txt` (or the failing log's last lines); `att-help.txt`,
`att-files.txt`, the last 20 lines of `att.log` and, if it decoded, the top 30 lines of its per-instruction stats by
stall cycles; any stop with its reason. Leave nothing running: `podman ps` shows no `q4g` container at the end.

## 2b. The smaller drafter for step 7 (B11; CPU only, before the sitting)

The maintainer kept B11 in the sitting. `tools/g7/g7_convert.sh` makes a separate copy of the model with the smaller MTP
head; it never writes `build/model/`, and checks the model's sha256 before and after. It fetches about 5 GB from
huggingface.co (`HF_TOKEN` if gated). Details are in `tools/g7/README.md`.

```
GGUF=MODELDIR/...IQ1_M-00001-of-00002.gguf MMPROJ=MODELDIR/mmproj-Qwen3.8-Flash-Next-BF16.gguf bash tools/g7/g7_convert.sh all e3
```

If its plan step refuses e3, run `bash tools/g7/g7_convert.sh convert e3d4` and use `build/g7/e3d4/` below. The
output is `build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad` (same file name, so `serve/coder-mtp.yaml` works as is).

## 3. The sitting (about 4 to 5 h of GPU)

```
cat build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad > /dev/null     # the copy's page cache starts cold
DRAFTER_MODEL=build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad BRANCH=g9-stack bash tools/g9/g9_sitting.sh run
```

`DRAFTER_CONFIG` stays empty. Leave `DRAFTER_MODEL` out to skip step 7. B11's expected gain is small (about
0.2 %); under the keep rule that counts if it is proven, and its output must still match H0 byte for byte.

| Step | What runs | Gate |
|---|---|---|
| 0 | Model sha256 against b3877a7d…3f3ba (again at the end, even after a stop). Writes B12's config copy under `build/g9/` | Same hash |
| 1 | Build once: a git worktree of BRANCH at `build/g9/src-<commit>`, `tests/build_variants.sh i8` in it, plugin home copied to `build/g9/home-<commit>`, `tests/moe_bench.sh -DQ4G_I8` and `tests/gemv_bench.sh` there (`build/moe_bench_DQ4GI8`, `build/gemv_bench_DQ4GI8`). Reused if present; a missing bench is built even on a reused home | Build succeeds |
| 2 | H0: reused from step 2 above (recorded here only if missing) | |
| 3 | New build, every switch off | Every prompt's text same as H0, round for round; no prompt's median more than 3 % below H0's recorded median |
| 4 | Kernel checks, no server, off and on, 3 rounds: moe_bench for B2-1 (EARLY) and B1 (TRI) at M=1 (10 experts) and M=2 (10, 20); G5's four bench lines for B10 | `checksum` lines match |
| 5 | One switch at a time, 3 rounds each, in switches.conf order; B10 only if the best iq2_s gate_up stays under 450 GB/s | Same as H0; kept by the keep rule above |
| 6 | Every kept switch together, however small (one form a family, the lowest ms a step) | Same as H0 |
| 7 | B11's drafter, if `DRAFTER_MODEL` is set | Same as H0; kept if ms a step drops beyond the spread |
| 8 | B12, optional (`RUN_LATE=0` skips it): the adaptive window on a config copy, never stacked | Its two startup lines in the serve log; same as H0; kept by the keep rule |

Every served run must log `chained launches: on`. Lines still marked TODO in `switches.conf` are listed as "not
run" (none are left). PIPE and WIDE are commented out: the expert README keeps them off.

**The folds (B5, B4, B3, B13; coder-builds/g3-folds/README.md).** This is the first real compile of their
model-side code (`rad_block_gdn_q.h`, `rad_block_moe_q.h`): the cloud had no 2.9.0 SDK, so a build error in step 1
is most likely a name to fix there. Each fold is served with its own build log line as its `expect`; a fold whose
line is missing is "not run (settings not read)", not counted. B3 and B4 compute `silu_mul` and `act_mul` with the
public fork's formula; if 2.9.0 rounds differently, their output differs from H0. A fold whose output differs is
served once more with `-e Q4G_FOLD_TYPES=q4_K,iq4_xs,iq2_s,iq3_s,q2_0` (iq4_nl layers left unfolded, the README's
rule; `switches.conf` field 9) as `B3.fb` and so on, and kept by the same rule if it then matches. If a `.fb`
form is stacked, its `Q4G_FOLD_TYPES` applies to every fold in the stacked run.

**It stops the sitting, with no retry,** on a timeout (hang), a GPU error (serve log, bench output or amdgpu lines
in the kernel log), a server that exits, a bench script that fails, chaining not on, the container's memory
running short (under 1 GiB left, or an OOM kill; the lock form of B7 fills most of the 31 GB container), the
all-off build differing from H0 or running slow, or the stacked run differing. **A single switch** whose output or
kernel checksum differs, or whose kernel bench fails without a GPU error, is dropped and the sitting goes on, as
section S says. `STOP_ON_MISMATCH=1` stops instead. On any exit it stops only its own containers (`q4g-serve`,
`q4g-g9bench`), re-hashes the model and writes the table.

## What it leaves

- `build/g9/run-<time>/results.md`: one row a config with code / prose / tool / long tok/s, geomean, round
  spread, change against all-off, ms a decode step and draft acceptance for each prompt, sweep and bench compare, kernel result, peak container memory and pass or fail. Every serve
  log, output JSON, `cmp.txt` (first differing character) and `mem.log` sits beside it.
- `build/ref/g9-d1-ab-i8/`: the depth-1 reference, reused by later sittings.
- `build/g9/src-<commit>` (a git worktree), `build/g9/home-<commit>` and `build/g9/coder-mtp-g8-window.yaml`.
  Nothing in `serve/`, `build/ab-i8` or `build/serve-i8-5` is touched. Nothing is pushed or merged.

## What I couldn't check from the cloud

- **`tools/serve.sh` taking a `Q4G_HOME` under `build/g9/`.** It took `build/...` paths before; the new home is
  copied under `build/` for that reason.
- **The worktree build.** If `tests/build_variants.sh` needs untracked files from the main checkout, step 1 stops.
- **G5's bench lines** end in `table i8`, as its README writes them for `moe_bench.sh`. If the binary refuses that,
  B10 is dropped with "kernel bench failed", and the sitting goes on.
- **The dense bench (B6)** is `tests/gemv_bench.sh` (built in step 1) run in its `env` mode; B6's three forms
  (early, next, both) are dot forms of one switch, so only the fastest passing one is stacked.
- **Timeouts:** server start 25 min, sweep round 30 min, bench round 15 min, each kernel bench 10 min. Change them
  with `START_TIMEOUT`, `SWEEP_TIMEOUT`, `BENCH_TIMEOUT`, `KBENCH_TIMEOUT`.
- **tok/s** is read from `prompts.<name>.decode_tps` in the sweep JSON. If that fails, step 3 stops; set
  `TOKS_RE` and run `g9_sitting.sh report build/g9/run-<time>` to redo the table from the saved files.

## Last step

Run it on llama once the maintainer says yes.
