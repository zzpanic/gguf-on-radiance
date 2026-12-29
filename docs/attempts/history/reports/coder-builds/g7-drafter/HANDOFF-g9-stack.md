# G7 / B11 for the g9-stack branch

The maintainer chose to keep the smaller MTP drafter in the one test sitting as step 7 (13 Dec 2026). What the branch needs:

1. **Files**, e.g. as `tools/g7/`: `g7_convert.sh`, `mtp_fetch.py`, `mtp_recipe.py`, `verify_planes.py`, `README.md`,
   and `test/` (`fixtures.py`, `fake_podman.py`, `g7_test.py`). `g7_convert.sh` finds its helpers in its own folder,
   so any folder works; the README's paths say `build/g7-drafter/` and would change to match.
2. **The skeleton change**: `0001-skeleton-mtp-as-is.patch` (tools/drafter.py, tools/skeleton.py; adds `--mtp-as-is`;
   +13 −4; applies on b4fdbf7). It can be applied to `tools/` on the branch. `g7_convert.sh` checks
   `grep mtp-as-is tools/skeleton.py` and patches only its own copy of `tools/` when the branch lacks it.
3. **Before the sitting** (CPU only; never writes `build/model/`; sha256 checked before and after; about 5 GB from
   huggingface.co, `HF_TOKEN` if gated):

       GGUF=MODELDIR/...IQ1_M-00001-of-00002.gguf MMPROJ=MODELDIR/mmproj-Qwen3.8-Flash-Next-BF16.gguf bash tools/g7/g7_convert.sh all e3

   If its plan step refuses e3, `bash tools/g7/g7_convert.sh convert e3d4` is the fallback. Output:
   `build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad` (same file name, so `serve/coder-mtp.yaml` works unchanged).
4. **Step 7 line for RUN.md**:

       cat build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad > /dev/null     # the copy's page cache starts cold
       DRAFTER_MODEL=build/g7/e3/qwen3.8-flash-next-coder-iq1_m.rad BRANCH=g9-stack bash tools/g9/g9_sitting.sh run

   `DRAFTER_CONFIG` stays empty. Expected gain is small (about 0.2 %, under the 0.5 % bar); output must still match
   H0 byte for byte.
5. **Cloud check**: `python3 -I tools/g7/test/g7_test.py REPO [--docker]`, 45 checks, all pass in the cloud.
