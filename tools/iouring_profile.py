#!/usr/bin/env python3
"""tools/iouring_profile.py OUT.json: podman's own seccomp profile plus the three io_uring calls, for `--security-opt seccomp=OUT.json`.
Containers refuse io_uring by default because of past kernel holes, so give this to a test server, not to one that others can reach.
Hy4.1-flash's lookup table is read one row at a time without it (docs/attempts/2026-12-28-hy41-flash.md)."""
import json, sys
p = json.load(open("/usr/share/containers/seccomp.json"))
p["syscalls"].append({"names": ["io_uring_setup", "io_uring_enter", "io_uring_register"], "action": "SCMP_ACT_ALLOW"})
json.dump(p, open(sys.argv[1], "w"))
