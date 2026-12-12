#!/bin/sh
# Shared model selection and runtime paths for the two launchers.

hub=${HF_HUB_CACHE:-${HF_HOME:-"${XDG_CACHE_HOME:-"$HOME/.cache"}/huggingface"}/hub}
url=http://127.0.0.1:8888

require_profile() {
    case "$1" in
        auto|balanced|ultra|exl3|tfp6) ;;
        *) printf 'Choose auto, balanced, ultra, exl3, or tfp6 for TENSORFOLD_MODEL.\n' >&2; exit 2 ;;
    esac
}

require_binary() {
    case "$1" in
        tfp6) binary=${TENSORFOLD_TFP6_BIN:-${TENSORFOLD_BIN:-"$here/bin/tensorfold-native-tfp6"}} ;;
        *) binary=${TENSORFOLD_BIN:-"$here/bin/tensorfold-native"} ;;
    esac
    if [ "$1" = exl3 ]; then
        export TF_QWEN4_CUDA_EXL3=1
    fi
    fast="$here/bin/tensorfold-native-768"
    if [ "$1" != tfp6 ] && [ -x "$fast" ] && [ -z "${TENSORFOLD_BIN+x}" ] &&
       [ "${TENSORFOLD_STOCK:-0}" != 1 ] && [ -z "${TF_Q4_FILL_ROWS+x}" ]; then
        binary=$fast
        export TF_QWEN4_FAST_PROJ=1 TF_QWEN4_CUDA_PREFILL_ROWS=768
        case "$1" in
            exl3) export TF_QWEN4_CUDA_EXL3_ITEMS=16 ;;
            *) export TF_QWEN4_CUDA_GROUPED_EXPERTS=2 ;;
        esac
        return
    fi
    if [ "${TENSORFOLD_STOCK:-0}" != 1 ] && [ -z "${TENSORFOLD_BIN+x}" ]; then
        case "$1" in
            balanced)
                case "${TF_Q4_FILL_ROWS:-16}" in
                    16) [ ! -x "$here/bin/tensorfold-native-tuned" ] || binary="$here/bin/tensorfold-native-tuned" ;;
                    32|64) binary="$here/bin/tensorfold-native-prefill" ;;
                    *) printf 'TF_Q4_FILL_ROWS accepts 16, 32 or 64 for Balanced.\n' >&2; exit 2 ;;
                esac ;;
            ultra)
                [ ! -x "$here/bin/tensorfold-native-tuned" ] || binary="$here/bin/tensorfold-native-tuned" ;;
        esac
    fi
    if [ ! -x "$binary" ]; then
        printf 'Missing TensorFold binary at %s. See the build instructions in README.md.\n' "$binary" >&2
        exit 1
    fi
    case "$binary" in
        "$here/bin/tensorfold-native-tuned"|"$here/bin/tensorfold-native-prefill")
            export TF_Q4_STOCK_EXPERT_PRECISION="${TF_Q4_STOCK_EXPERT_PRECISION:-1}"
            export TF_Q4_BF16_TILE="${TF_Q4_BF16_TILE:-8}"
            export TF_Q4_PREFILL_LAST_HEAD="${TF_Q4_PREFILL_LAST_HEAD:-1}"
            export TF_Q4_BF16_SPLIT_SMALL="${TF_Q4_BF16_SPLIT_SMALL:-1}"
            export TF_Q4_BF16_SPLIT_MEDIUM="${TF_Q4_BF16_SPLIT_MEDIUM:-1}"
            export TF_Q4_WARP_ROUTER="${TF_Q4_WARP_ROUTER:-1}"
            export TF_Q4_PACK_PROJECTIONS="${TF_Q4_PACK_PROJECTIONS:-1}"
            export TF_Q4_BF16_SPLIT_PROMPT="${TF_Q4_BF16_SPLIT_PROMPT:-1}" ;;
    esac
}

require_tfp6_assets() {
    if [ -r "$snapshot/tokenizer.json" ] || [ -r "$snapshot/tokenizer/tokenizer.json" ]; then
        return
    fi
    native=$(realpath -- "$binary")
    assets="$(dirname "$(dirname "$native")")/share/tensorfold/tokenizers/qwen4-ultra"
    if [ ! -r "$assets/tokenizer.json" ] || [ ! -r "$assets/chat_template.jinja" ]; then
        printf 'Missing Qwen4 Ultra tokenizer assets at %s. See the TFP6 setup in README.md.\n' "$assets" >&2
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
        Qwen4-35B-A3B-EXL3-5.05bpw) printf '%s\n' exl3 ;;
        Qwen4-35B-A3B-TFQ-Ultra) printf '%s\n' ultra ;;
        Cyber-Frost-35B-TFQ6-Ultra-4.50bpw) printf '%s\n' tfp6 ;;
        *) return 1 ;;
    esac
}

port_in_use() {
    command -v ss >/dev/null 2>&1 && [ -n "$(ss -Hltn 'sport = :8888')" ]
}
