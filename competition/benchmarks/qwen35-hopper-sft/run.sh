#!/usr/bin/env bash
# Run from the Halo checkout being measured, using these same assets for both arms.
set -euo pipefail

assets=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
checkout=$(pwd -P)
if [[ ! -f scripts/benchmarks/reference/recording.py || ! -f scripts/training/sft.py ]]; then
    echo "Run this script from the root of the Halo checkout to measure." >&2
    exit 2
fi
scratch=${HF_SFT_SCRATCH:-${HALO_DATA_ROOT:-}}
if [[ -z "$scratch" || ! -d "$scratch" ]]; then
    echo "Set HF_SFT_SCRATCH to an existing large scratch directory." >&2
    exit 2
fi
scratch=$(cd -- "$scratch" && pwd -P)
if [[ "$scratch/" == "$checkout/"* ]]; then
    echo "Use scratch outside the Halo checkout." >&2
    exit 2
fi

input="$scratch/qwen35-hopper-sft-4k-200-input"
config="$assets/qwen35-4b-native-lora-4k-cold-200.yaml"
if [[ -n ${HF_SFT_OUTPUT:-} ]]; then
    output=$(cd -- "$HF_SFT_OUTPUT" && pwd -P)
else
    output=$(mktemp -d "$scratch/qwen35-hopper-sft-run.XXXXXXXX")
fi
if [[ "$output/" == "$checkout/"* || -e "$output/metrics.json" ]]; then
    echo "Use a fresh output directory outside the Halo checkout." >&2
    exit 2
fi

export PYTHONPATH="$checkout"
export HF_HOME="${HF_SFT_HF_HOME:-$scratch/qwen35-hopper-sft-hf}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ETAG_TIMEOUT=30 HF_HUB_DOWNLOAD_TIMEOUT=300

case ${1:-run} in
    prepare)
        if [[ -e "$input/prepare.json" ]]; then
            echo "Use an empty input directory for an explicit preparation run." >&2
            exit 2
        fi
        prepare_receipt="$output/metrics.json"
        ;;
    run)
        prepare_receipt="$output/prepare.json"
        ;;
    *)
        echo "Usage: bash run.sh [prepare|run]" >&2
        exit 2
        ;;
esac

if [[ ! -e "$input/prepare.json" ]]; then
    python "$assets/qwen35-native-lora.py" prepare "$input" "$config" "$prepare_receipt" --seq 4096 --gpu H100
fi
if [[ ${1:-run} == run ]]; then
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
    python "$assets/qwen35-native-lora.py" measure "$input" "$config" "$output/metrics.json" \
        --seq 4096 --measure-from 9 --fresh-compiler-cache
    printf 'Receipt directory %s\n' "$output"
fi
