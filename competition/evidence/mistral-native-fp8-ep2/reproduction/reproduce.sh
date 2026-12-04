#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 3 || $3 != /* ]]; then
    printf 'Usage: bash reproduce.sh STOCK_CHECKOUT CANDIDATE_CHECKOUT ABSOLUTE_SCRATCH\n' >&2
    exit 2
fi
stock=$(cd -- "$1" && pwd -P)
candidate=$(cd -- "$2" && pwd -P)
scratch=$(cd -- "$3" && pwd -P)
base=db5cca3f2f529557a50dc9c76d116469dfbbdb32
probe_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
probe="$probe_dir/mistral-full-weight-load.py"

[[ $stock != "$candidate" && $(git -C "$stock" rev-parse HEAD) == "$base" ]]
git -C "$candidate" merge-base --is-ancestor "$base" HEAD
for checkout in "$stock" "$candidate"; do
    [[ -z $(git -C "$checkout" status --porcelain) ]]
    if [[ "$scratch/" == "$checkout/"* ]]; then
        printf 'Scratch must be outside both checkouts.\n' >&2
        exit 2
    fi
done

run=$(mktemp -d "$scratch/mistral-load-repro-XXXXXXXX")
export HF_HOME="$run/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_IB_DISABLE=1 NCCL_NET=Socket
printf 'Reproduction output %s\n' "$run"

(
    cd "$stock"
    PYTHONPATH="$stock" OMP_NUM_THREADS=32 python "$probe" download "$run/fp8" "$run/public-input.json" --indexed-only
    PYTHONPATH="$stock" OMP_NUM_THREADS=32 python scripts/before_training/convert_mistral4_bf16.py \
        --model_id "$run/fp8" --output_dir "$run/bf16"
)

for launch in stock-1 candidate-1 candidate-2 stock-2; do
    checkout=$stock
    checkpoint=$run/bf16
    if [[ "$launch" == candidate-* ]]; then
        checkout=$candidate
        checkpoint=$run/fp8
    fi
    (
        cd "$checkout"
        PYTHONPATH="$checkout" OMP_NUM_THREADS=8 torchrun --standalone --nproc-per-node=2 \
            "$probe" load "$run/$launch.json" "$checkpoint"
    )
done
