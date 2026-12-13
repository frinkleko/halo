#!/usr/bin/env bash
set -euo pipefail
umask 077

base=db5cca3f2f529557a50dc9c76d116469dfbbdb32
probe_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
probe="$probe_dir/mistral-full-weight-load.py"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_IB_DISABLE=1 NCCL_NET=Socket

check_checkout() {
    local checkout=$1 scratch=$2
    if [[ $(git -C "$checkout" rev-parse --show-toplevel) != "$checkout" || -n $(git -C "$checkout" status --porcelain) ]]; then
        printf 'Start from a clean Halo checkout root.\n' >&2
        exit 2
    fi
    if [[ "$scratch/" == "$checkout/"* ]]; then
        printf 'Replay files must be outside the checkout.\n' >&2
        exit 2
    fi
}

load_checkpoint() (
    cd "$1"
    HF_HOME="$2/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 \
        PYTHONPATH="$1" OMP_NUM_THREADS=8 torchrun --standalone --nproc-per-node=2 "$probe" load "$3" "$4"
)

if [[ ${1:-} == --measure ]]; then
    if [[ $# != 2 || $2 != /* ]]; then
        printf 'Usage: bash reproduce.sh --measure ABSOLUTE_STAGED_RUN\n' >&2
        exit 2
    fi
    checkout=$(pwd -P)
    run=$(cd -- "$2" && pwd -P)
    check_checkout "$checkout" "$run"
    git -C "$checkout" merge-base --is-ancestor "$base" HEAD
    if [[ ! -s "$run/public-input.json" || ! -s "$run/bf16/model.safetensors.index.json" || ! -s "$run/fp8/model.safetensors.index.json" ]]; then
        printf 'Prepare both checkpoint formats with reproduce.sh --prepare-only.\n' >&2
        exit 2
    fi
    checkpoint="$run/fp8"
    if [[ $(git -C "$checkout" rev-parse HEAD) == "$base" ]]; then
        checkpoint="$run/bf16"
    fi
    output=$(mktemp "$run/measure-XXXXXXXX")
    load_checkpoint "$checkout" "$run" "$output" "$checkpoint" >&2
    cat -- "$output"
    exit 0
fi

prepare_only=false
cuda_conversion=false
case ${1:-} in
    --prepare-only) prepare_only=true; shift ;;
    --prepare-cuda) prepare_only=true; cuda_conversion=true; shift ;;
esac
if [[ $# != 3 || $3 != /* ]]; then
    printf 'Usage: bash reproduce.sh [--prepare-only|--prepare-cuda] STOCK_CHECKOUT CANDIDATE_CHECKOUT ABSOLUTE_SCRATCH\n' >&2
    exit 2
fi
stock=$(cd -- "$1" && pwd -P)
candidate=$(cd -- "$2" && pwd -P)
scratch=$(cd -- "$3" && pwd -P)
[[ $stock != "$candidate" && $(git -C "$stock" rev-parse HEAD) == "$base" ]]
git -C "$candidate" merge-base --is-ancestor "$base" HEAD
check_checkout "$stock" "$scratch"
check_checkout "$candidate" "$scratch"

run=$(mktemp -d "$scratch/mistral-load-repro-XXXXXXXX")
export HF_HOME="$run/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
stage_checkpoints() (
    cd "$stock"
    export PYTHONPATH="$stock" OMP_NUM_THREADS=32
    python "$probe" download "$run/fp8" "$run/public-input.json" --indexed-only
    if [[ $cuda_conversion == true ]]; then
        OMP_NUM_THREADS=16 python "$probe_dir/mistral-cuda-replay-conversion.py" "$run/fp8" "$run/bf16"
    else
        python scripts/before_training/convert_mistral4_bf16.py --model_id "$run/fp8" --output_dir "$run/bf16"
    fi
)
if [[ $prepare_only == true ]]; then
    stage_checkpoints >&2
    printf '%s\n' "$run"
    exit 0
fi
printf 'Reproduction output %s\n' "$run"
stage_checkpoints

for launch in stock-1 candidate-1 candidate-2 stock-2; do
    checkout=$stock
    checkpoint=$run/bf16
    if [[ "$launch" == candidate-* ]]; then
        checkout=$candidate
        checkpoint=$run/fp8
    fi
    load_checkpoint "$checkout" "$run" "$run/$launch.json" "$checkpoint"
done
