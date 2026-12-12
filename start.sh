#!/bin/sh
set -eu

here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
. "$here/recipe.sh"
profile=${TENSORFOLD_MODEL:-auto}
case "${1:-}" in
    auto|balanced|ultra|exl3|tfp6) profile=$1; shift ;;
    --tfp6) profile=tfp6; shift ;;
esac
require_profile "$profile"

case "${1:-}" in
    -h|--help)
        printf '%s\n' 'Usage: ./start.sh [auto|balanced|ultra|exl3|--tfp6] [TensorFold serve flags]' \
            '       ./start.sh [auto|balanced|ultra|exl3|--tfp6] --resolve' \
            'Auto tries cached TFP5 Balanced, then TFP5 Ultra. --tfp6 selects Cyber-Frost Ultra.'
        exit 0 ;;
    --resolve)
        resolve_model "$profile"
        printf '%s\n%s\n' "$model" "$snapshot"
        exit 0 ;;
esac

resolve_model "$profile"
profile=$(model_profile "$model")
require_binary "$profile"
if port_in_use; then
    printf 'Port 8888 is already in use. Use ./play.sh to connect to a running Qwen4 TFQ server.\n' >&2
    exit 1
fi

if [ "$profile" = tfp6 ]; then
    require_tfp6_assets
elif [ "$profile" = exl3 ]; then
    set -- --backend cuda --no-drafts "$@"
else
    set -- --chat-template "$snapshot/tokenizer-compat/chat_template.jinja" "$@"
fi

export QWEN4_TFQ_RECIPE_ROOT="$here"
exec "$binary" serve "$snapshot" \
    --name "$model" --host "${TENSORFOLD_HOST:-0.0.0.0}" --port 8888 \
    --context 1048576 --parallel 1 --no-update-check "$@"
