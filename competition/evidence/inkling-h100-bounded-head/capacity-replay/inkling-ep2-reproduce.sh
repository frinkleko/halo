#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 || $1 != /* ]]; then
    printf 'Usage: bash inkling-ep2-reproduce.sh ABSOLUTE_OUTPUT_DIRECTORY [SEQUENCE [UPDATES]]\n' >&2
    exit 2
fi
sequence=${2:-4096}
updates=${3:-8}
if [[ ! "$sequence" =~ ^[1-9][0-9]*$ || ! "$updates" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Sequence length and updates must be positive integers.\n' >&2
    exit 2
fi
capacity=()
if [[ $# -gt 1 ]]; then capacity+=(--allow-oom); fi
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
python scripts/benchmarks/reference/compare.py data inkling2-mini-sft-lora-1gpu --root "$scratch" --seq "$sequence"
python "$probe" measure "$output/metrics.json" --root "$scratch" --sequence "$sequence" --batch 1 --steps "$updates" \
    --no-trace "${capacity[@]}"
