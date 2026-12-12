#!/bin/sh
set -eu

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
case "${1:-}" in
    ""|--check) ;;
    *) echo "Usage: ./stop.sh [--check]" >&2; exit 2 ;;
esac
listener=$(ss -Hltnp 'sport = :8888')
if [ -z "$listener" ]; then
    printf 'TensorFold port 8888 is idle.\n'
    exit 0
fi

pid=$(printf '%s\n' "$listener" | awk '
    {
        line = $0
        while (match(line, /pid=[0-9]+/)) {
            pids[substr(line, RSTART + 4, RLENGTH - 4)] = 1
            line = substr(line, RSTART + RLENGTH)
        }
    }
    END { for (pid in pids) print pid }
')
case "$pid" in
    ''|*[!0-9]*) printf 'Could not identify one owned listener on port 8888.\n' >&2; exit 1 ;;
esac

python3 - "$here" "$pid" "${1:-}" <<'PY'
import os
import select
import signal
import sys
from pathlib import Path

root = Path(sys.argv[1])
pid = int(sys.argv[2])
process = Path(f"/proc/{pid}")
try:
    handle = os.pidfd_open(pid)
    arguments = (process / "cmdline").read_bytes().split(b"\0")
    environment = (process / "environ").read_bytes().split(b"\0")
    executable = Path(os.readlink(process / "exe"))
    marker = b"QWEN4_TFQ_RECIPE_ROOT=" + os.fsencode(root)
    bundled = executable.parent == root / "bin" and executable.name in {
        "tensorfold-native", "tensorfold-native-tuned", "tensorfold-native-prefill",
        "tensorfold-native-tfp6",
    }
    if arguments[1:2] != [b"serve"] or (marker not in environment and not bundled):
        sys.exit("Port 8888 is owned by another launcher.")
    if sys.argv[3] == "--check":
        print(f"TensorFold is listening on port 8888 (PID {pid}).")
        sys.exit(0)
    signal.pidfd_send_signal(handle, signal.SIGTERM)
    exited = select.poll()
    exited.register(handle, select.POLLIN)
    if not exited.poll(45_000):
        sys.exit("TensorFold is still draining. Check port 8888 before restarting.")
except (FileNotFoundError, ProcessLookupError):
    pass
except PermissionError:
    sys.exit("Port 8888 is owned by another user.")
PY

[ "${1:-}" != --check ] || exit 0
if [ -n "$(ss -Hltn 'sport = :8888')" ]; then
    printf 'Port 8888 is now owned by another listener.\n' >&2
    exit 1
fi
printf 'TensorFold stopped. Port 8888 is idle.\n'
