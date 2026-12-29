#!/bin/bash
# tools/serve_default.sh [coder | flash-next[-BUILD] | hy41-flash[-BUILD]] [--bg | --check]: serve a model's default config on the served build, with
# the switches in serve/coder-default.env. Listens on 127.0.0.1:5810; nothing else may use the card.
#
#   coder        (default) Flash-Next Coder, serve/coder-default.yaml: two requests at once, 262,144 tokens of context each
#   flash-next   Flash-Next, serve/flash-next-iq3s.yaml: one request at a time, 262,144 tokens, a 40 GB machine
#   flash-next-q2_0, flash-next-iq2_xs, flash-next-iq3_xxs
#                Flash-Next's smaller builds, serve/flash-next-BUILD.yaml: the same with a smaller host pool
#
#   hy41-flash (IQ2_XXS), hy41-flash-iq2_s, hy41-flash-q2_k_xl, hy41-flash-q3_k_s
#                Hy4.1-flash, serve/hy41-flash-BUILD-draft.yaml: two requests of 131,072 tokens each, a 40 GB machine (Q3_K_S: 64 GB)
#
#   (no option)  foreground; stop with Ctrl-C or `podman stop g4r-serve`
#   --bg         background: log in build/serve-default.log, returns once /health answers (up to 6 minutes)
#   --check      the engine's own check of the config and model, then exits
#
# MODEL (default: that model's pack in build/model/, where tools/pack.sh and tools/wstream.py write it) and G4R_HOME (default
# build/release/radiance_home, made by tools/build.sh) pick another pack or build.
set -eu
. "$(dirname "$0")/../tools/g4r_env.sh"     # old Q4G_* settings still count
here=$(cd "$(dirname "$0")/.." && pwd)
case ${1:-} in
  flash-next) shift; pack=qwen3.8-flash-next-iq3_s; config=$here/serve/flash-next-iq3s.yaml
              export G4R_MEMORY=${G4R_MEMORY:-37g} ;;
  flash-next-q2_0|flash-next-iq2_xs|flash-next-iq3_xxs)
              b=${1#flash-next-}; shift; pack=qwen3.8-flash-next-$b; config=$here/serve/flash-next-$b.yaml
              case $b in q2_0) m=26g ;; iq2_xs) m=28g ;; *) m=34g ;; esac; export G4R_MEMORY=${G4R_MEMORY:-$m} ;;   # room for the n-gram scales too
  hy41-flash|hy41-flash-iq2_s|hy41-flash-q2_k_xl|hy41-flash-q3_k_s)
              b=${1#hy41-flash}; b=${b#-}; b=${b:-iq2_xxs}; shift; pack=hy4.1-flash-$b; config=$here/serve/hy41-flash-$b-draft.yaml
              # its output layer isn't rescored for drafts, its hyper-connections are small and stay exact, and its lookup table wants io_uring; q2_K experts are ours alone
              G4R_ENV="-e G4R_DRAFT_RERANK=0 -e RADIANCE_HC_QUANT_E4M3=0 $(case $b in q2_k_xl|q3_k_s) echo '-e G4R_Q2K=1' ;; esac) ${G4R_ENV:-}"
              export G4R_IOURING=${G4R_IOURING:-1} G4R_MEMORY=${G4R_MEMORY:-$(case $b in q3_k_s) echo 48g ;; q2_k_xl) echo 38g ;; *) echo 36g ;; esac)} ;;
  *) [ "${1:-}" != coder ] || shift; pack=qwen3.8-flash-next-coder-iq1_m; config=$here/serve/coder-default.yaml ;;
esac
model=${MODEL:-$here/build/model/$pack.rad}
config=${CONFIG:-$config}
export G4R_HOME=$(realpath "${G4R_HOME:-$here/build/release/radiance_home}")
export G4R_ENV="--env-file $here/serve/coder-default.env ${G4R_ENV:-}"
[ -f "$model" ] || { echo "no pack at $model (tools/pack.sh)"; exit 1; }
[ -d "$G4R_HOME" ] || { echo "no build at $G4R_HOME (tools/build.sh)"; exit 1; }
case ${1:-} in
  --print) echo "$(realpath "$model") $config $pack"; exit 0 ;;     # what would be served, for tools/measure.sh
  --check) exec "$here/tools/serve.sh" "$model" "$config" --check ;;
  --bg)
    podman stop -t 10 g4r-serve >/dev/null 2>&1 || true
    if fuser /dev/kfd >/dev/null 2>&1; then echo "GPU BUSY: something else holds /dev/kfd"; exit 1; fi
    log=${SERVE_LOG:-$here/build/serve-default.log}
    setsid -f "$here/tools/serve.sh" "$model" "$config" > "$log" 2>&1
    for i in $(seq 1 180); do
      curl -sf -m 2 http://127.0.0.1:5810/health >/dev/null && { echo "ready after $((i*2)) s (log: $log)"; exit 0; }
      if [ "$i" -gt 5 ] && ! podman container exists g4r-serve; then echo "THE SERVER STOPPED:"; grep -E "^E" "$log" | tail -5; exit 1; fi   # a refused config, say
      sleep 2
    done
    echo "NOT READY after 6 minutes; see $log"; exit 1 ;;
  "") exec "$here/tools/serve.sh" "$model" "$config" ;;
  *) echo "usage: tools/serve_default.sh [coder | flash-next[-q2_0 | -iq2_xs | -iq3_xxs] | hy41-flash[-iq2_s | -q2_k_xl | -q3_k_s]] [--bg | --check]"; exit 1 ;;
esac
