#!/bin/bash
# Serve a converted model with these plugins in the stock Radiance image, in the foreground.
# Nothing else may be using the card.
#
#   tools/serve.sh MODEL.rad [CONFIG.yaml] [--check]
# G4R_HOME=DIR serves another build of the plugins; G4R_ENV passes extra podman flags,
# G4R_MEMORY the container's memory limit (31g). G4R_IOURING=1 allows io_uring in the container (tools/iouring_profile.py).
set -eu
. "$(dirname "$0")/../tools/g4r_env.sh"     # old Q4G_* settings still count
here=$(cd "$(dirname "$0")/.." && pwd)
model=$(realpath "$1"); shift
config=$here/serve/coder.yaml
if [ $# -gt 0 ] && [ "$1" != --check ]; then config=$(realpath "$1"); shift; fi
mkdir -p "$here/build/cache" "$here/build/tune"
# Podman without root can't raise this shell's limit, and doesn't say so. Experts kept in RAM then stay swappable, and each swap stops the card for seconds.
l=$(ulimit -Hl)
[ "$l" = unlimited ] || cat >&2 <<EOF
serve.sh: this shell may lock only $((l / 1024)) MiB of memory. A pack larger than the card keeps experts in RAM: unlocked, they can be swapped out, and replies freeze for
seconds, or the server stops after a minute. To lift it for this shell: sudo prlimit --pid \$\$ --memlock=unlimited:unlimited    (docs/SERVE.md, If replies freeze)
EOF
io=(); [ -z "${G4R_IOURING:-}" ] || { python3 "$here/tools/iouring_profile.py" "$here/build/iouring.json"; io=(--security-opt "seccomp=$here/build/iouring.json"); }
exec podman run "${io[@]}" --rm --replace --user 0:0 --name g4r-serve --memory "${G4R_MEMORY:-31g}" \
    --device /dev/kfd --device /dev/dri --group-add keep-groups --ulimit memlock=-1:-1 --ipc=host \
    -p 127.0.0.1:5810:5810 \
    -v "${G4R_HOME:-$here/build/cmake/radiance_home}:/plugins:ro" -v "$(dirname "$model"):/model:ro" \
    -v "$here/build/cache:/cache" -v "$here/build/tune:/opt/radiance/share/radiance/tune" \
    -v "$config:/config.yaml:ro" \
    -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance ${RAD_R4D_TRACE:+-e RAD_R4D_TRACE=1} ${G4R_ENV:-} \
    docker.io/stilldeadcode/radiance:2.14.0 --config /config.yaml "$@"
