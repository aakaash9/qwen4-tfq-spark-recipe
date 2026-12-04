#!/bin/sh
# Shared model selection and runtime paths for the two launchers.

hub=${HF_HUB_CACHE:-${HF_HOME:-"${XDG_CACHE_HOME:-"$HOME/.cache"}/huggingface"}/hub}
binary=${TENSORFOLD_BIN:-"$here/bin/tensorfold-native"}
url=http://127.0.0.1:8888

require_profile() {
    case "$1" in
        auto|balanced|ultra) ;;
        *) printf 'Choose auto, balanced, or ultra for TENSORFOLD_MODEL.\n' >&2; exit 2 ;;
    esac
}

require_binary() {
    if [ ! -x "$binary" ]; then
        printf 'Missing TensorFold binary at %s. See the build instructions in README.md.\n' "$binary" >&2
        exit 1
    fi
}

resolve_model() {
    snapshot=$(python3 "$here/resolve_snapshot.py" "$hub" "$1") || exit 1
    repo=$(basename "$(dirname "$(dirname "$snapshot")")")
    model=${repo#models--aakaashj--}
}

model_profile() {
    case "$1" in
        Qwen4-35B-A3B-TFQ-Balanced) printf '%s\n' balanced ;;
        Qwen4-35B-A3B-TFQ-Ultra) printf '%s\n' ultra ;;
        *) return 1 ;;
    esac
}

port_in_use() {
    command -v ss >/dev/null 2>&1 && [ -n "$(ss -Hltn 'sport = :8888')" ]
}
