# Host runs to queue after the MTP depth sweep (13 Dec)

Status (13 Dec, ~11:00): builds stacked on `g9-stack` except the folds and B8; new H0 being recorded (section H0).
Status (13 Dec, ~16:45): single switches all byte-identical; only B1 is faster (+0.7 %); B6.next is -3.3 %. Next runs
in plan 0m: stack B1, then B6.next and B6.early with `-e Q4G_GV_TYPES=iq4_xs,iq4_nl` (no rebuild), then the kernel bench.
Status (13 Dec, ~14:00): all-off run matched H0 byte for byte and at the same speed, so the switches cost the 4.4 %.
Test order for the switches is in plan 0l: the served runs need no rebuild and no branch fix; the kernel checks wait for a small script change.
Status (13 Dec, ~13:40): new H0 recorded (89.9 / 81.1 / 87.3 / 77.1, spread 0.13 %). First yolo, every switch on:
byte-identical but about 4.4 % slower. Switches-off run on the new build is under way. Fix the bench-name paths in
`g9_sitting.sh` before the full sitting (plan 0j).
Earlier status (13 Dec, ~09:20): measuring is paused while builds start (the maintainer: too many repeated benchmarks). Order is
now plan section 0f: plugin-only builds, routed experts first, pause before hc.
- Done: depth sweep (depth 1 kept), R0, R2, R8 (passed), R7, R7b.
- Finishing: R3, since B7 needs it. Nothing else new until the first build is ready.
- Next GPU run: one sitting (section S) once the cloud builds are ready, in place of one H per build.
- On hold: R1, R1a, R1b, R1c, the R2 rerun. Dropped: R4, R5 (step B tested 12 Dec, not kept), R6 (prefill, later).

All runs: the dev build only, b4fdbf7 with no local edits (`build/ab-i8`, written `DEV_HOME` below for its
`radiance_home`). Not `build/serve-i8-5`: on this host it holds the unmerged fused MoE work, though the README and
`tests/serve_i8.sh`, `tests/serve_i8_five.sh` name it as the served build. Rebuilding it from dev with
`tests/build_variants.sh i8` would also do. Every run also sets `Q4G_I8=1` and `RADIANCE_AQL_HOST_CHAIN=1`,
card free, server restarted between runs. Stop a run at its gate and report; no retries. R7 and R7b need no GPU. R4 is dropped: the context stays at 262,144 (the maintainer, 13 Dec). Items numbered as in the Coder speedup plan.

## R8. Chain-record flush check (C1) — done 13 Dec on `build/serve-i8-5`, passed (20 of 20 identical)

1. Read only, no GPU:
```
grep -h "chained launches" build/serve*.log build/ab-i8/*.log 2>/dev/null | tail -5
cd ~/source/radiance && grep -rn "rad_kernel_chain" libr4d/ core/plugin/ | head -20
```
   Report the `chained launches` line of a forced run and what libr4d's `rad_kernel_chain` returns.
   Decision: "keep the packet processor's acquire" or libr4d answering 1 means no risk: skip step 2, report.
   "their packets take no acquire" means libr4d's chained kernels run without the record flush: do step 2.
2. Repeat soak, forced chaining, depth 0 and depth 1: `tests/mtp_bench.py` ten times each on one server start,
   then `cmp` every JSON against the first. Gate: all byte-identical and `gpu errors: 0`. Report the count of runs
   that differ, if any. Any difference is the race: report it before the other runs.

## R0. Two-minute checks (no GPU load) — 5 min

```
podman inspect --format '{{json .Config.Entrypoint}} {{json .Config.Cmd}}' docker.io/stilldeadcode/radiance:2.9.0
podman run --rm --entrypoint /opt/radiance/bin/rad-info -v "$PWD/build/model:/model:ro" \
  docker.io/stilldeadcode/radiance:2.9.0 -v /model/qwen3.8-flash-next-coder-iq1_m.rad | grep -iE "draft|mtp|ngram|n-gram" | head -40
grep -iE "host.?pool|placement|tier|pinned|ngram|n-gram|draft|rerank|chain|kernel arg" build/serve.log | head -60
fincore build/model/* 2>/dev/null; free -g
```
Report: the entrypoint (needed for R1), whether a draft head is in the file (item 7), what the log says lives in the
host pool and where the n-gram table sits (items 6, 13), and how much of the model file is in page cache.

## R1. Kernel trace of plain decode steps with rocprofv3 — 30 min — on hold 13 Dec

The sdk image has `/opt/rocm/bin/rocprofv3`; the runtime image does not, so the server runs in the sdk image.

1. `mkdir -p build/trace && cp tools/serve.sh build/trace/serve-trace.sh`, then edit the copy:
   - image `docker.io/stilldeadcode/radiance:2.9.0` → `localhost/radiance-sdk:2.9.0`;
   - add `--entrypoint /opt/rocm/bin/rocprofv3` before the image (only when `TRACE=1`);
   - after the image: `--kernel-trace --output-format csv -d /cache/trace/$LABEL -- <ENTRYPOINT from R0> --config /config.yaml`.
2. **Gate A, same engine speed in the sdk image:** run the copy with tracing off at depth 0
   (`serve/coder-d0.yaml`) and `python3 -I tests/mtp_bench.py build/trace/sdk-d0.json`.
   Pass: code within 3 % of 65.0 tok/s (the 12 Dec forced depth-0 figure; the 13 Dec sweep has 64.9) and output identical to the runtime image's JSON. Fail: stop R1 and report
   the gap (the sdk image's ROCm differs from the runtime's), then use the fallback below.
3. Traced runs, depth 0 then depth 1 (`serve/coder-mtp.yaml`): start with `TRACE=1 LABEL=d0` (then `d1`), send
   "Say hi." (5 tokens), then one code request of 200 tokens at temperature 0 (the `run.sh` request is fine), then
   `podman stop -t 60 q4g-serve` and wait for it to exit so rocprofv3 writes its files.
4. **Gate B:** a `*kernel_trace.csv` under `build/cache/trace/d0/` with at least 60 lm_head kernels. To find the
   lm_head kernel's name: the kernel with one call a step and ~880 us.
5. Analyse with `python3 -I trace_steps.py CSV 60 MARK` (script in the shared folder,
   coder-speedup-plan/tools/trace_steps.py; MARK = part of the lm_head kernel name). At depth 1 a step may hold two
   lm_head-style kernels (draft and verify): then use the verify one as MARK, or count two windows as a step.

Send back: both outputs in full. Decision: if gaps plus kernels under 5 us come to 1.5 ms or more a step,
fusion (item 12) stays first; under 0.7 ms, hc forms (item 2) go first.

Gate A failed on 13 Dec (pat's report: the sdk image decoded below 65 tok/s). Do R1a, then R1b; R1c only if R1b fails.

## R1a. Why the sdk image was slower (read only, no GPU) — 5 min — on hold 13 Dec

Gate A's result (served from `build/serve-i8-5`): 59.4 tok/s code, with `chained launches: on`, so the env is ruled out. The shortfall is 8.6 %,
so the last step of R1c (trace in the sdk image anyway if under 5 %) does not apply.

Likely cause, my error in R1 step 1: `serve.sh` sets `here` to the folder above the script, so the copy in
`build/trace/` mounts `build/build/tune` (empty) as the tune folder and `build/build/cache` as the cache. With no
tune files the engine runs default kernel configs, which would explain a slower step. Check with
`ls build/build/tune build/tune | head`. If that is it, set `here=` to the repo root in the copy and rerun Gate A once.
Then:
```
for img in docker.io/stilldeadcode/radiance:2.9.0 localhost/radiance-sdk:2.9.0; do
  echo "== $img"
  podman inspect --format '{{json .Config.Env}}' "$img"
  podman run --rm --entrypoint sh "$img" -c 'cat /opt/rocm/.info/version; ls /opt; \
    ls /opt/radiance/share/radiance/tune 2>&1 | head -3; command -v python3; \
    ls /opt/rocm/lib | grep -E "rocprofiler|hsa-runtime64|amdhip64"; \
    sha256sum /opt/radiance/bin/* /opt/radiance/lib/*.so* 2>/dev/null | head -20'
done
```
and from the sdk run's serve log: the `chained launches` line and any line about tune files.
Decision:
- The sdk run's log shows no forced chaining, or no tune files at `/opt/radiance/share/radiance/tune`: fix the
  copy (`Q4G_ENV="-e RADIANCE_AQL_HOST_CHAIN=1"`, `Q4G_HOME=DEV_HOME`, the tune mount at the
  sdk image's path) and rerun Gate A once. 58 tok/s or so is the unforced figure, which points to the env.
- Otherwise the two images' engine or ROCm differ: go to R1b, which keeps the runtime image and brings in only the
  profiler.

## R1b. rocprofv3 mounted into the runtime image — 20 min — on hold 13 Dec

The engine and its ROCm stay the runtime image's; only the profiler comes from the sdk image, so no speed gate is
needed with tracing off. The risk is that the sdk image's profiler library does not attach to the runtime image's
HSA runtime if their ROCm versions differ (R1a shows both).

1. Copy the profiler out of the sdk image, no GPU:
```
mkdir -p build/rocprof
podman run --rm --entrypoint sh localhost/radiance-sdk:2.9.0 -c \
  'cd /opt/rocm && tar -ch bin/rocprofv3 lib/rocprofiler-sdk lib/librocprofiler-sdk.so*' | tar -x -C build/rocprof
grep -nE "ROCPROF_|ROCP_TOOL|LD_PRELOAD|ROCM_PATH|import " build/rocprof/bin/rocprofv3 | head -40
```
   If the grep shows it imports a Python package under `/opt/rocm/lib/python*`, add that folder to the tar list.
   If the runtime image has no `python3` (R1a), skip the script: set the `ROCPROF_*` variables and the `LD_PRELOAD`
   that the grep shows it sets, by hand, with `-e`.
2. `cp tools/serve.sh build/trace/serve-rp.sh` and edit the copy, keeping the runtime image:
   - add `-v $here/build/rocprof:/rp:ro` and `-e LD_LIBRARY_PATH=/rp/lib` (put the image's own LD_LIBRARY_PATH from
     R1a after `/rp/lib:` if it has one);
   - when `TRACE=1`: `--entrypoint /rp/bin/rocprofv3` before the image, and after it
     `--kernel-trace --output-format csv -d /cache/trace/$LABEL -- <ENTRYPOINT from R0> --config /config.yaml`.
   - Note: `here` in the copy must still be the repo root, so set it to the repo path in the copy.
3. Run R1 steps 3 to 5 with this copy (`Q4G_HOME=DEV_HOME`,
   `Q4G_ENV="-e RADIANCE_AQL_HOST_CHAIN=1"`).
4. **Gate C:** the traced server starts, the code request's output matches the runtime JSON, and the CSV holds at
   least 60 lm_head kernels. Also report the traced step time (lm_head to lm_head) against 15.3 ms; the excess is
   the trace's own cost. Fail (no CSV, a crash, or an error about versions): stop and go to R1c.

## R1c. Fallback: true op times with rad-kbench — 15 min — on hold 13 Dec

`tests/kbench_gpu.sh` points `RADIANCE_HOME` at the default build. Make an untracked copy for the int8 build:
```
sed 's#/b/cmake/radiance_home#/b/ab-i8/radiance_home#' tests/kbench_gpu.sh > tests/kbench_i8.sh
chmod +x tests/kbench_i8.sh
M=build/model/qwen3.8-flash-next-coder-iq1_m.rad
tests/kbench_i8.sh $M --help | head -60
```
Use the timing flags that `--help` shows (iterations, warm-up), then run `--op` `silu_mul`, `act_mul`, `sigmoid`,
`mul`, `moe_gather`, `hc_write_read`, and one N=640 K=2560 gemm. Send back the us a call for each.
Reading: c = the profiler's cost an op = profiled us a call (13 Dec table) less kbench's, averaged over the small
ops. Then the gap a step = 15.3 ms - (19.7 ms - 846 x c) = 846 x c - 4.4 ms: c = 6 us gives 0.7 ms, c = 7 us
1.5 ms. kbench runs an op alone with warm caches, so its times read low and this gap reads high: it is an upper
bound [e]. Same decision as R1.

If R1c's gap lands between 0.7 and 1.5 ms and Gate A's shortfall was under 5 %, run R1 step 3 in the sdk image
anyway: the gaps it shows are then usable as [e].

## R2. Depth-1 per-op profile — done 13 Dec on `build/serve-i8-5`; the rerun is on hold

`cp build/prof/coder-prof.yaml build/prof/coder-prof-d1.yaml` and set `num-speculative-tokens: 1`; point
`run.sh` at it (or pass it), then
`Q4G_HOME=DEV_HOME build/prof/run.sh b4-i8-d1-forced-20261213 Q4G_I8=1 RADIANCE_AQL_HOST_CHAIN=1`
and `python3 -I build/forced/prof_delta.py build/prof/b4-i8-d1-forced-20261213.log 60` with no filter
(`tests/prof_delta.py` at b4fdbf7 crashes on rows with N but no K; use the host's fixed copy everywhere).
Gate: `gpu errors: 0`. Send back the whole table, not only the top rows.
The 13 Dec run overlapped a model hash read, so its host-side times may read high. Send that table, then run R2
once more on a quiet host at the end and send both. Also send the header line (ops a step and total) and the
MTP block's own rows (its hc block and MoE), which the relayed top rows did not show.

## R3. n-gram lookup: cold against warm — 15 min

Three times: restart the server (depth 0), run `tests/mtp_bench.py` twice in a row (first and second JSON), and
`fincore` the model file before and after. Then one profiled run right after a restart and one after a warm-up, each
read with `python3 -I tests/prof_delta.py LOG 60 embed_lookup`.
Gate: none; report. Decision: if the first bench after a restart is more than 3 % slower than the second, or the
lookup is over 1 ms a step in either profile, item 13 moves up.

**13 Dec status.** A first H0 was recorded at 10:10 from `build/ab-i8` (3 rounds, chained on: code 80.3, prose 73.0, tool
84.4, long 77.2 tok/s medians) and retired: round 1 was slowest everywhere and each round used a different prompt nonce.
The G9 script (`tools/g9` on the branch `g9-stack`) now adds a warm-up round, a fixed nonce, a gate against the
reference's own medians, absolute paths and a report of ms a step, acceptance and spread. Llama is recording the new
H0 now. Speeds are judged against the new H0's medians, not the sweep's 90.0 / 81.0 / 87.1.

**Keep rule (the maintainer, 13 Dec, 11:24): no minimum gain.** The 0.5 % bar is gone; proven small wins stack. A switch is
kept when its output is byte-identical to H0, its kernel bench (step 3 of S) drops by more than that bench's own
spread, and end-to-end ms a step is not slower than H0 beyond H0's spread. A switch with no kernel bench (B7, B9,
B10, B11) is kept when ms a step is below H0 by more than H0's spread. So the end-to-end rounds only guard against a
slowdown (3 may be enough), and the kernel bench is repeated until its spread is smaller than the drop it shows.

## H0 (was R9). The depth-1 reference, from the dev build — 15 min, once, before any build is tested

Settled 13 Dec by the host session: `build/ab-i8` is b4fdbf7 with no local edits (the same commit as GitHub dev and
Forgejo main), and the depth sweep's 90.0 / 81.0 / 87.1 came from it. `build/serve-i8-5` holds unmerged fused MoE
work, so it is not the reference and serves no test.
1. Serve `DEV_HOME` at depth 1 with `Q4G_I8=1` and `RADIANCE_AQL_HOST_CHAIN=1`. Check that the serve log's
   `chained launches` line says on.
2. Run the sweep's four prompts and `tests/mtp_bench.py` three times. The three bench outputs must match each other.
3. Save them as `build/ref/d1-dev-sweep/` and `build/ref/d1-dev-bench.json`. Every later gate compares against these.

Runs made on `serve-i8-5` before this (R1 Gate A, R2, R8): the fused MoE code there acts only when `Q4G_MOE_FUSE`
is set, by its README, so their figures probably carry over; the sitting's steps 1 and 2 check that on dev.
The chain-ab `run.log` A/B had chained launches off in both arms, so it measured nothing about chaining; any
plugin-chain A/B has to run with `RADIANCE_AQL_HOST_CHAIN=1` in both arms and check that log line.

## S. One sitting for every build (about 3 h 10 min of GPU, plan 0g)

Run by the G9 script, which takes each `Q4G_HOME` as an argument instead of the scripts' fixed `build/serve-i8-5`. One build of the stacked branch (made from dev), all switches off by default. Stop the sitting on any `gpu errors` line; a switch that fails `cmp` is dropped, not retried.
1. **H0 reference (15 min):** the dev build (`DEV_HOME`, b4fdbf7) at depth 1 with forced chaining, the log showing `chained launches` on: the sweep's four prompts and `tests/mtp_bench.py` three times. Save as the reference.
2. **Switches off (10 min):** the new build with every switch off. Gate: identical to H0, and tok/s within the new H0's spread of its medians.
3. **Kernel checks (15 min, no server):** `tests/moe_bench.sh i8` and the dense bench that G2 adds, for each kernel switch, off and on, at M=1 and M=2. Gate: `checksum` lines match. Record µs and repeat each bench until its spread is smaller than the drop it shows.
4. **Yolo run (10 min, the maintainer, 13 Dec):** every within-budget switch on at once (each kernel switch that passed step 3, plus B7, B8 and B9). The H run, `cmp` against H0, ms a step and tok/s. This shows the whole gain early; if `cmp` fails, step 5 finds which switch did it.
5. **One switch at a time, on the build that already exists (about 11 min each; order, reasons and the exact command in plan 0l):** one switch added alone to the all-off build, through yolo mode with one id in `YOLO_IDS`, `BRANCH=6d6a9b29c0f7`, `MOE_BIN=build/moe_bench_DQ4GI8` and `YOLO_DRAFTER=none`. Order: B8.moe, B8.dense, B10, B2-1, B1, B6.early, B6.next, B5, B3, B13.b4, B7.ahead. The kernel checks (step 3) wait for the script's `kernel` mode; B7's lock form waits for a higher memory-lock limit.
6. **Stacked (10 min):** every switch that passed the keep rule, together. Gate: identical to H0. Report tok/s against the sum of the single gains.
7. **Drafter (15 min, separate):** B11's smaller drafter file (expected about 0.2 %) at depth 1, `cmp` against H0. Kept only if identical and ms a step is below H0 by more than H0's spread.

## H. End-to-end check for each build — 10 min (plan 0f)

1. Kernel check first (no server, 2 min): `tests/moe_bench.sh` with `i8` on the old and new kernel for each
   changed type at M=1 and M=2. Gate: the `checksum` lines match. Report the us figures and the new kernel's
   VGPR and spill counts.
2. Serve the new build at depth 1 with `RADIANCE_AQL_HOST_CHAIN=1`. Run the sweep's four prompts and
   `tests/mtp_bench.py` three times.
3. `cmp` every output against the H0 reference. Gate: all identical and `gpu errors: 0`.
4. Report median tok/s and ms a step for code / prose / tool against the H0 medians. Keep the build if it passes
   the gate and the keep rule (no minimum gain: a proven drop, not slower beyond H0's spread); otherwise report and
   go back to the last kept build.

## R5. Fused MoE step B on the chained build — dropped 13 Dec (step B tested 12 Dec, not kept)

The step B build (patch 0001 of coder-moe-fuse, the one behind `build/prof/fuseb-new.log`), served with
`Q4G_ENV_EXTRA="-e Q4G_MOE_FUSE=b -e RADIANCE_AQL_HOST_CHAIN=1"`; reference: the same build without
`Q4G_MOE_FUSE` and with `Q4G_I8=1`. `tests/mtp_bench.py` three times each at depth 0 and depth 1.
Gate: output identical to the reference at both depths, and at depth 1 also to the R9 bench reference. (Dropped, so no keep rule applies; the old 0.5 % bar is gone for every run.)

## R6. Prefill profile, chained — dropped 13 Dec (prefill comes later)

One fresh 8K-token prompt at depth 0 with profile-ops on (`run.sh` with a long prompt), read per 2048-token chunk.
Also the unforced ttft for the 44K prompt, if it was not recorded, to set against 13.75 s forced.
Gate: `gpu errors: 0` and output identical to unforced.

## R7. Size the hc-only copy (no GPU) — done 13 Dec

Radiance v2.9.0: `r4d_hc_bf16.hip` 7,567 lines; F8 checks at 1702 and 1755; `fuses` 7086, `pre_shape` 7126-7131,
`pre_per` 7299-7439; extra headers r4d_gdn_args.h 61, r4d_chain.h 161, r4d_gdn_wmma.h 111, r4d_fwht.h 112,
r4d_hc_fp8.h 3, r4d_q8.h 90; rows at r4d_rows.cpp 4374-4396.

## R7b. Pin the hc-only copy's size (no GPU) — done 13 Dec

Output in build/trace/r7b.txt on the host (457 lines). Counts in r4d_hc_bf16.hip: gdn_ 4, fwht 3, q8 16, wmma 3.
r4d_chain.h: the plugin's copy differs only by a header comment and the PR 1104 flush (see R8). Still wanted from
r7b.txt: the `hc_read_a_kernel`, `hc_read_fused_kernel`, `hc_read_aw_kernel` and `hc_up_mix_body` grep lines,
the sed 1660-1780 block, and the lines that hold the gdn_, fwht, q8 and wmma matches.
