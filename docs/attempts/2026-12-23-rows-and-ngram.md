# 23 December 2026: what an extra token row costs, and the n-gram wait

Worked out on the CPU from the source and from traces already made; the card was busy. **Measured** means read from a trace or an earlier
run, **calculated** means arithmetic on measured figures, **inferred** means the likeliest reading. The code here isn't built.

## Where an extra token row's time goes (23 Dec, from traces)

Outcome: About a third is the experts' own bytes, a third is dense arithmetic with no bytes to read; about 0.9 of the 4.0 ms isn't in any trace yet

No trace of today's build has steps of two and four rows, so the split comes from 18-19 December's (Radiance 2.10.1, chained), all four
of one kernel source. Mean own time a step in us (`tools/profile/row_cost.py`), **measured**:

| Part | 1 row | 2 rows | 3 rows (depth 2) | 2 rows | 4 rows | One more row, from 2 to 4 |
|---|---|---|---|---|---|---|
| Dense layers | 5310 | 6659 | 8770 | 6647 | 9330 | **1340** |
| Experts | 2452 | 3845 | 5737 | 4672 | 7090 | **1210** |
| Linear attention | 491 | 672 | 748 | 673 | 1225 | 280 |
| Output layer | 829 | 1039 | 1297 | 1026 | 1473 | 220 |
| Hyper-connections | 2850 | 3069 | 3366 | 3059 | 3369 | 160 |
| Draft pass | 24 | 486 | 944 | 484 | 536 | 30 |
| Router, attention, the rest | 1366 | 1485 | 1591 | 1489 | 1577 | 40 |
| The card waits | 1233 | 1260 | 1466 | 1451 | 1724 | 140 |
| **Step** | 14554 | 18515 | 23918 | 19500 | 26322 | **3410** |

The last three columns are two requests (one trace); the first three are one request at depth 0, 1 and 2. A deeper draft also pays another draft pass,
about 0.46 ms, on top of its row.

- **Experts take what their bytes need.** An extra row reads at most 0.96 GB more, 1.5 ms at 639 GB/s (calculated; two rows that agree on
  experts read less). They took 1.2 to 1.4. There is no waste to remove here, only bytes.
- **Dense layers read nothing extra and still take 1.3 ms:** each weight is multiplied once more for every row. About 299 launches share it, 4 to 5 us for
  each 13 MB matrix. The new kernels didn't change that: q6_K 2560x6144 goes from 40.7 to 50.1 us between two and four rows in the old form and
  from 32.1 to 41.9 with `G4R_GV_FACT=2` (22 December's benches).
- The launches are the same 1,048 at two rows and at four, so no launch cost is added.

Carried to today's 4.0 ms a row (23.65 less 15.61, over two rows), **inferred**:

| | ms a row | How sure |
|---|---|---|
| Experts' bytes | 1.2 | measured on the old kernels; `G4R_I8_LEAN` isn't benched at four rows |
| Dense arithmetic | 1.3 | measured on the old kernels; the bench says the new ones cost the same a row |
| Linear attention | 0.3 | measured; the kernel is the same |
| Output layer and hyper-connections | 0.1 | calculated from the new kernels' benches (stock's hyper-connections: 0.6 us a row) |
| Small parts and waits between launches | 0.2 | measured |
| **Not in these traces** | **0.9** | the difference |

So of the 2.4 ms above the most its experts can need (1.6) about 1.5 is accounted for, most of it dense arithmetic. **The likeliest rest is n-gram rows read
from the drive:** two more rows are up to 64 more reads, about 45 of them not in RAM, at 43 us each 1.9 ms a step or 0.97 a row (calculated,
next section). The old two-request trace had its texts in RAM, so it couldn't show this. Run 1 below settles it.

## What the n-gram wait is made of (23 Dec, from traces)

Outcome: Reading rows from the drive, not the hand-over: with the rows in RAM the wait is gone. Our served tests do read cold rows

The path: the card hashes the last three tokens to 16 row ids a token (`ngram_ids`, first in the step) into host memory. The CPU thread
waits for that one kernel, asks the page cache for the rows' pages (`rowprefetch.h`), decodes them, and queues a 10 KB copy
(`copy2d16`). In between, the card runs the layers in front of the n-gram layer: about 310 us at depth 1. Only what outlasts them is a wait.
Arrival and decoding already overlap that work; reading outlasts it. Nothing behind the n-gram layer can move ahead, since every later layer
reads its sum.

A GGUF's row lies in two places: 80 bytes of codes, 10 of scales. So a cold row is **two reads** of 4 KiB, and a step's 32 rows are up to 64.

`tools/profile/ngram_wait.py` on the traces, **measured**, us a step:

| Trace, reply | From the ids to the copy, median | The card waits, median | Steps with no wait |
|---|---|---|---|
| 19 Dec, 1K, that round's usual text | 435 | **58** | 64 % |
| the same boot, 32K | 1200 | 838 | 26 % |
| the same boot, 128K | 706 | 294 | 47 % |
| the same boot, 246K | 1191 | 711 | 24 % |
| 22 Dec, 1K, chained | 1939 | **1616** | 16 % |
| 22 Dec, 128K, chained | 1515 | 1131 | 16 % |

- **With the rows in RAM the whole hand-over hides behind the 310 us** of layers: 345 to 370 us from ids to copy in most steps of the 19
  December trace, on the same path. So it isn't what the wait is made of.
- **The wait follows the text.** The chained and unchained boots of 22 December wrote the same reply, and the same step waits long in both
  (correlation 0.62; 0.40 one step to either side). A hand-over cost wouldn't know the text.
- **A rough test of the drive** (about 1,500 reads of the pack from a script, once, while the benchmark ran): 64 cold pages, asked for one after another as the
  engine does and then read, took 2.7 to 3.6 ms after a first try of 5.3; 32 pages 1.3 to 1.8 ms; pages already in RAM under 0.1. **About 43 us a page, whether 32 or
  64 are asked for together,** so half the reads is half the time. 1.94 ms is then about 45 cold pages of 64 (calculated). 4 and 16 reading threads
  did worse, but the script's own overhead is in that.
- **Our served tests aren't as warm as we thought** (inferred). `tools/ab/decode.py` asks for each text once a boot, and a boot reads 30 GB of
  weights through the same memory, as a 128K prompt then does with table rows. The traced step's kernels add up to 16.1 ms with 0.25 of short gaps,
  and nearly the same settings served 17.3: about 1 ms of waiting has to be in the served figure too.
- **Why locking the table gained 0.3 % on 14 December** (inferred): those tests asked the same prompts again and again in one boot, and 4 GiB was
  pinned for experts where it is 19.4 GiB now with the prefix cache and snapshots. The rows were in RAM already.

Corrects the guess in STATUS.md that it is the hand-over, "not the drive".

## Written, not built: the scales in RAM, `G4R_NGRAM_SCALES=1` (23 Dec)

Outcome: Expected 0.6 to 0.8 ms a step on text whose rows aren't in RAM, nothing on text whose rows are; costs 3 GiB of system RAM. Not built, not run

The scales are 2.98 GiB of the 26.82 GiB table and half of its reads. With the switch the plugin serves the decode gather itself
(`plugins/g4r_kernels/g4r_ngram.h`, a CPU kernel for up to 128 rows) and copies the scale plane into its own memory once, in a low-priority
thread. The weights are the published ones and the output is the same, bit for bit (`tests/ngram_check.sh`: five forms, 77 checks, passed).

- **Expected gain (calculated):** of about 45 cold pages, some 22 are scales. The page cache has about 8 GiB for the table (31 GiB container, 19.4
  pinned, a few for the process) and loses 3 of it, which makes about 3 more code pages cold. 19 pages fewer at 43 us is 0.8 ms; I would count on 0.6. Two requests: up to twice that.
- **Cost:** 3 GiB of RAM. The thread leaves the scales on the drive, and says so, unless 3 GiB more than it needs is free. On a 32 GB machine
  that means a smaller prefix cache.
- **Not covered:** prompts, which stay on Radiance's gather. The copy takes a few seconds after the first decode step, so the first reply after
  a start shows less. A server stopped in those seconds can fault on its way out.
- `G4R_NGRAM_LOG=1` writes when each gather began, its cold pages, and the time asking and reading. `ngram_wait.py` joins it to a trace and
  prints arrival, asking, reading and upload apart.

Considered and not written:

- **Fetching the chosen token's rows while the card drafts** (`Q4G_NGRAM=ahead`, 13 December): half the reads would start about 0.78 ms earlier, but
  it cost 0.3 ms a step when rows were in RAM, and nobody knows why. Worth reopening only if run 3 still shows 0.6 ms or more of waiting.
- **Rows stored whole in the pack** (a row's codes and scales side by side, as the GGUF has them): half the reads and no RAM. It needs new packs and
  Radiance's `embed_lookup_ggml` form for this table. The better end state if the scales in RAM win.
- **The table on a faster drive:** `ngram-placement: disk=DIR` in Radiance keeps a copy there. A setting, for machines that have one.
- **More reading threads:** no sign of a gain in the rough test. The rows are asked for together already.

## Written, not built: 16-wave dense blocks from three token rows, `G4R_GV_W16=2` (23 Dec)

Outcome: Expected 0.67 ms a step with two requests (23.65 to 22.98) and no change with one. Not built, not run

`G4R_GV_W16=1` was left off because it takes effect from two token rows: 0.67 ms faster with two requests and 0.24 slower with one, both **measured** on 22
December, same text. One request at depth 1 never has more than two rows, and two requests have four. `=2` starts at three rows, so it should keep the first figure
and lose the second. No new kernel: the same compiled forms, chosen by another rule. It would also help a depth-2 draft, whose steps have three rows.
Steps of two rows left when one of two requests ends keep today's form.

**No other row change was written.** The dense layers' 1.3 ms a row is arithmetic, and the forms that could lower it (`G4R_GV_TIGHT` built for four rows) gained
from nothing to 19 % at two rows depending on the shape: a bench has to say first (run 5).

## The runs, in order (23 Dec)

Outcome: Five steps; the first needs no build and can end the n-gram idea by itself

Set once: `MODEL` (the Coder's pack), `G4R_CORPUS` (the frozen folder of texts), `REL` (the v0.1.5 build's `radiance_home`). Every script waits its turn on the card.
Depths such as 1037 pick a text no run has used before; asked twice, the second reply's rows are in RAM.

1. **Is it the drive, and what is in a row today?** No build, about 5 minutes.
   ```bash
   G4R_HOME=$REL tools/profile/trace.sh rows-now -- 1037 1037 --two 1039 --two 1039
   T=$(find build/trace/rows-now -name '*kernel_trace.csv')
   python3 -I tools/profile/ngram_wait.py $T; python3 -I tools/profile/row_cost.py $T
   ```
   Decides: the first reply's wait less the second's is what cold rows cost, for one request (replies 1, 2) and two (3, 4). **Drop `G4R_NGRAM_SCALES` if that is under 0.4 ms.**
   `row_cost.py` gives today's table at two and four rows; the 0.9 ms should turn up as waiting.
2. **Build,** 40 minutes or more on the CPU, with nothing being timed: `tests/build_variants.sh i8next`, then
   ```bash
   P=build/cmake-i8next/radiance_home/kernels/g4r_kernels.so
   tests/ngram_check.sh; tests/chain_check.sh $P; tests/claims_check.sh $P; tests/so_tests.sh
   for w in 0 1 2; do for m in 2 4; do G4R_GV_K56=1 G4R_GV_FACT=2 G4R_GV_TIGHT=1 G4R_GV_W16=$w SO=$P tools/card.sh tests/so_tests.sh gemv_bench q6_K 2560 6144 $m; done; done
   ```
   The claims must be unchanged. The bench must give one checksum for each row count, and `=2` the time of `=0` at two rows and of `=1` at four.
3. **Where a gather's time goes,** without and with the scales in RAM. The first reply only lets the copy finish.
   ```bash
   export G4R_HOME=$PWD/build/cmake-i8next/radiance_home
   tools/profile/trace.sh ng-log G4R_NGRAM_LOG=1 -- 1041 1043 1043
   tools/profile/trace.sh ng-ram G4R_NGRAM_LOG=1 G4R_NGRAM_SCALES=1 -- 1041 1043 1043
   for t in ng-log ng-ram; do python3 -I tools/profile/ngram_wait.py $(find build/trace/$t -name '*kernel_trace.csv') build/trace/$t/serve.log; done
   ```
   Decides: arrival, asking, reading and upload apart, and cold pages of each kind. **Drop it if reply 2's wait falls by less than 0.4 ms,** or if `ng-ram`'s log says the scales stayed on the drive.
4. **The served A/B,** about an hour. `arms.txt`, with the build's full path for `HOME`:
   ```text
   base   HOME docker.io/stilldeadcode/radiance:2.12.0
   scales HOME docker.io/stilldeadcode/radiance:2.12.0 G4R_NGRAM_SCALES=1
   w16    HOME docker.io/stilldeadcode/radiance:2.12.0 G4R_GV_W16=2
   both   HOME docker.io/stilldeadcode/radiance:2.12.0 G4R_NGRAM_SCALES=1 G4R_GV_W16=2
   ```
   ```bash
   DEPTHS="500 1000 1049 128000" NEEDLE=both tools/ab/ab.sh rows-ngram arms.txt
   ```
   500 only lets the copy finish. **Keep `scales`** at 0.3 ms or more at 1000 and 1049, the text the same, prompts no slower and the needle found. **Keep `w16`** at 0.3 ms or
   more with two requests and within 0.1 ms with one. Look at the system's free RAM during `both`.
5. **Only if run 1 still has the dense layers above 1 ms a row:** the shapes that carry it, at one to four rows, on the finished build:
   ```bash
   export SO=$P G4R_GV_K56=1 G4R_GV_FACT=2 G4R_GV_IQ4DOT=1 G4R_GV_TIGHT=1
   for c in "q6_K 2560 6144" "q6_K 10240 2560" "q5_K 10240 2560" "q4_K 10240 2560" "iq4_xs 10240 2560"; do for m in 1 2 3 4; do
     for w in 0 1; do echo "$c rows $m w16 $w"; G4R_GV_W16=$w tools/card.sh tests/so_tests.sh gemv_bench $c $m; done; done; done
   ```
   Decides whether `G4R_GV_TIGHT` for four rows is worth writing: only if four rows with 16 waves still take 8 us or more over two on the 13 to 21 MB shapes.
   Below that it could gain at most about 0.3 ms a two-request step.
