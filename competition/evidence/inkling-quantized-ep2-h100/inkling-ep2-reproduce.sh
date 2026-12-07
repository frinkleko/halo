#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || $1 != /* ]]; then
    printf 'Usage: bash inkling-ep2-reproduce.sh ABSOLUTE_OUTPUT_DIRECTORY\n' >&2
    exit 2
fi
mkdir -p "$1"
output=$(cd -- "$1" && pwd -P)
checkout=$(pwd -P)
if [[ "$output/" == "$checkout/"* ]]; then
    printf 'Choose an output directory outside the checkout.\n' >&2
    exit 2
fi
probe=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/inkling-frozen-bank-routing.py
parent=${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}
mkdir -p "$parent"
scratch=$(mktemp -d "$parent/inkling-ep2-cold-XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
if [[ $(df -Pk "$scratch" | awk 'END {print $4}') -lt 45000000 ]]; then
    printf 'The node-local scratch volume needs 45 GB available.\n' >&2
    exit 2
fi
export PYTHONPATH="$checkout" HF_HOME="$scratch/hf" HF_HUB_CACHE="$scratch/hf/hub"
export HF_DATASETS_CACHE="$scratch/hf/datasets" HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export EP_JIT_CACHE_DIR="$scratch/deepep" TRITON_CACHE_DIR="$scratch/triton"
export TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
python scripts/benchmarks/reference/compare.py data inkling2-mini-sft-lora-1gpu --root "$scratch" --seq 4096
python "$probe" measure "$output/metrics.json" --root "$scratch" --sequence 4096 --batch 1 --no-trace
