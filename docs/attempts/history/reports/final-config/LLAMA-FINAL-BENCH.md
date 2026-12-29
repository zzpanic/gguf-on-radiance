# Final config on llama-swap, then a final BetterBench (the maintainer, 14 Dec: "Make what we have the final config")

Final config = the release defaults (serve/coder-default.env: Q4G_I8, forced chaining, B1, B2-W, B19.h3, HC.1)
plus rescoring, Q4G_DRAFT_RERANK=1. Rescoring needs the drafter code, so serve from the round 2 i8 build in the
drafter worktree (build/drafter/src at 6f32943), not build/release. Nothing to fetch. Make no commits, push
nothing, and leave the repo's serve/ files as they are: the change lives only in llama-swap's config.

1. Keep a copy of llama-swap's config, so it can go straight back:
   - Find the file llama-swap was started with (`ps -o args= -C llama-swap`, its --config argument).
   - `cp -p CONFIG CONFIG.bak-$(date +%Y%m%d-%H%M)` and note the backup's path in your report.

2. Change only the Coder's entry (qwen3.8-flash-next-coder):
   - Q4G_HOME: ~/source/gguf-on-radiance/build/drafter/src/build/serve-i8-5/radiance_home
   - the container env: keep `--env-file .../serve/coder-default.env` and add `-e Q4G_DRAFT_RERANK=1`
     (the worktree's env file at 6f32943 doesn't have that line yet).
   - Keep the model file, serve/coder-default.yaml, port and everything else as they are.
   - Check the i8 build's flags match tools/build.sh's served build (-DQ4G_I8, Q4G_I8_MAXM 2); if not, stop and say so.
   - Reload llama-swap, load the Coder with one short request, and check the switch reached the container:
     `podman exec <the Coder's container> env | grep -E 'Q4G_DRAFT_RERANK|Q4G_I8|Q4G_HC'`.

3. Final BetterBench, full (20 passes a category, about an hour), no concurrency, through llama-swap. Send three
   short untimed "Say hello." requests first, as tools/bench_default.sh does, then:
   ```
   O=~/source/gguf-on-radiance/build/drafter/final-bench-$(date +%Y%m%d-%H%M); mkdir -p $O
   BETTERBENCH_NO_UPDATE_CHECK=1 betterbench run --endpoint <llama-swap's /v1 endpoint> --model qwen3.8-flash-next-coder \
     --no-concurrency --name flashnext-coder-final --out $O/results.json \
     --note engine=radiance --note engine_version=2.9.0 --note quant=iq1_m --note kv=i8 --note spec=mtp1 \
     --note tp=1 --note seqs=1 --note ctx=262144 --note vision=ram --note chain=forced --note phase=full-no-concurrency \
     --note switches=Q4G_I8,RADIANCE_AQL_HOST_CHAIN,Q4G_I8_TRI,Q4G_I8_WIDE,Q4G_I8_HOLD=3,Q4G_HC=2,Q4G_DRAFT_RERANK \
     --note served_via=llama-swap --note plugins_commit=6f32943 --note build_commit=6f32943 2>&1 | tee $O/betterbench.log
   betterbench report $O/results.json > $O/summary.md
   ```
   (If this betterbench has no --out, copy results.json and results.html from the newest ~/.betterbench/runs
   folder of that name into $O.)

4. Report: weighted decode tok/s, each category's decode tok/s, TTFT p50, prefill at 2K-64K, how many runs hit the
   token limit, and the path of $O. Compare against the release's BetterBench in benchmark/release/ (82.4 tok/s
   weighted, a quick 5-pass run on fb9269e, so quick against full). The 92.85 tok/s release figure is the greedy
   geomean from a different benchmark (the 6dd89f4 run), so it is not comparable to BetterBench; leave it out of
   the comparison or label it as such.

If anything fails (the Coder won't load, the env check is wrong, the bench errors): copy the backup over the
config, reload llama-swap, check the Coder answers as before, and report where it stopped.
