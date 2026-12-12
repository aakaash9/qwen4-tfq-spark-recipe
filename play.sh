#!/bin/sh
set -eu

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
. "$here/recipe.sh"
profile=${TENSORFOLD_MODEL:-auto}
case "${1:-}" in
    auto|balanced|ultra|exl3|tfp6) profile=$1; shift ;;
    --tfp6) profile=tfp6; shift ;;
esac
require_profile "$profile"
case "${1:-}" in
    -h|--help) require_binary "$profile"; exec "$binary" chat --help ;;
esac

healthy_model() {
    curl --noproxy '*' -fsS --max-time 2 "$url/health" 2>/dev/null |
        python3 -c '
import json
import sys
health = json.load(sys.stdin)
model = health.get("model")
if health.get("status") != "ok" or not isinstance(model, str) or not model:
    sys.exit(1)
print(model)
' 2>/dev/null
}

if running=$(healthy_model); then
    if variant=$(model_profile "$running"); then
        if [ "$profile" = auto ] || [ "$profile" = "$variant" ]; then
            require_binary "$variant"
            exec "$binary" chat "$running" --url "$url" "$@"
        fi
    fi
    printf 'Port 8888 is already serving %s.\n' "$running" >&2
    exit 1
fi
if port_in_use; then
    printf 'Port 8888 is already in use.\n' >&2
    exit 1
fi

resolve_model "$profile"
variant=$(model_profile "$model")
require_binary "$variant"
log=$(mktemp "${TMPDIR:-/tmp}/qwen4-tfq-chat.XXXXXXXX")
"$here/start.sh" "$variant" >"$log" 2>&1 &
server=$!
cleanup() {
    kill -TERM "$server" 2>/dev/null || :
    wait "$server" 2>/dev/null || :
    rm -f "$log"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

printf 'Starting %s on port 8888…\n' "$model" >&2
while kill -0 "$server" 2>/dev/null; do
    if running=$(healthy_model) && [ "$running" = "$model" ]; then
        "$binary" chat "$model" --url "$url" "$@"
        exit 0
    fi
    sleep 1
done
cat "$log" >&2
exit 1
