# Round 3 on llama: confirm rescoring before it joins the defaults (the maintainer, 14 Dec: "Confirm, then add it")

Same branch and build as round 2 (head 6f32943, i8 build), nothing to fetch or build, nothing to push.
Unload the Coder from llama-swap first and put it back afterwards. About 50 min.

```
cd ~/source/gguf-on-radiance; R=$PWD; WT=build/drafter/src
git -C $WT log --oneline -1                      # must be 6f32943
H1=$R/$WT/build/serve-i8-5/radiance_home; ls -d $H1
O=build/drafter/run-$(date +%Y%m%d-%H%M)-confirm; mkdir -p $O
BASE="--env-file $R/$WT/serve/coder-default.env"
podman ps --format '{{.Names}}' | grep -E 'q4g|radiance' && echo "CARD BUSY: stop here"

# 1. Memory: serve each config once, idle after load, and read the card's VRAM (about 10 min)
for l in R RR; do
  e=""; [ $l = RR ] && e="-e Q4G_DRAFT_RERANK=1"
  Q4G_HOME=$H1 Q4G_ENV="-e Q4G_I8=1 -e RADIANCE_AQL_HOST_CHAIN=1 $BASE $e" SERVE_LOG=$R/$O/mem-$l.serve.log \
    tests/start_server.sh serve/coder-mtp.yaml
  sleep 20; rocm-smi --showmeminfo vram | tee $R/$O/mem-$l.txt
  grep -iE 'vram|placed|resident|weights|GiB' $R/$O/mem-$l.serve.log | head -20 >> $R/$O/mem-$l.txt
done
podman stop -t 10 q4g-serve

# 2. Speed: 5 rounds, R and RR alternating within each round (about 40 min)
BASE_ENV="$BASE" Q4G_HOME=$H1 SWEEP_OUT=$R/$O/sweep $WT/tools/drafter/accept/accept_sweep.sh 5 R RR
python3 -I $WT/tools/drafter/accept/accept_report.py $O/sweep | tee $O/sweep-report.txt
```

Clean means all three:
- RR's text equals R's in every output of every round (no `!R` in the report).
- RR's geomean tok/s beats R's in at least 4 of the 5 rounds, and by 2 % or more over all 5.
- Used VRAM with RR is within 0.5 GB of R's (more would mean a second copy of the q6_K output layer).

Send back sweep-report.txt, the per-round geomeans for R and RR, mem-R.txt and mem-RR.txt, and any serve log
that stopped.
