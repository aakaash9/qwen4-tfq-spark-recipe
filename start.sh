#!/bin/sh
set -eu

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
. "$here/recipe.sh"
profile=${TENSORFOLD_MODEL:-auto}
case "${1:-}" in auto|balanced|ultra) profile=$1; shift ;; esac
require_profile "$profile"

case "${1:-}" in
    -h|--help)
        printf '%s\n' 'Usage: ./start.sh [auto|balanced|ultra] [TensorFold serve flags]' \
            '       ./start.sh [auto|balanced|ultra] --resolve' \
            'Auto prefers a complete cached Balanced snapshot, then Ultra.'
        exit 0 ;;
    --resolve)
        resolve_model "$profile"
        printf '%s\n%s\n' "$model" "$snapshot"
        exit 0 ;;
esac

require_binary
resolve_model "$profile"
if port_in_use; then
    printf 'Port 8888 is already in use. Use ./play.sh to connect to a running Qwen4 TFQ server.\n' >&2
    exit 1
fi

exec "$binary" serve "$snapshot" \
    --name "$model" --host "${TENSORFOLD_HOST:-0.0.0.0}" --port 8888 \
    --context 1048576 --parallel 1 --chat-template "$snapshot/tokenizer-compat/chat_template.jinja" \
    --no-update-check "$@"
