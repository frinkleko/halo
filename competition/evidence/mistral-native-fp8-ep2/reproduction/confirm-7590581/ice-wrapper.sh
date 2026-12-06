#!/usr/bin/env bash
set -euo pipefail

baseline=${1:?official baseline SHA}
candidate=${2:?candidate SHA}
receipt=${3:?receipt path}
scratch=/pilot/input/mistral-repro
stock=/pilot/mistral-stock
head=/pilot/mistral-candidate
helper=competition/evidence/mistral-native-fp8-ep2/reproduction/reproduce.sh

mkdir -- "$scratch"
git -C /pilot/git worktree add --detach "$stock" "$baseline"
git -C /pilot/git worktree add --detach "$head" "$candidate"
cmp -- "$head/${helper%/*}/mistral-full-weight-load.py" /assets/mistral-full-weight-load.py

status=0
start=$SECONDS
bash "$head/$helper" "$stock" "$head" "$scratch" || status=$?
elapsed=$((SECONDS - start))
printf '{"shared_shell_wall_seconds": %d, "exit_status": %d}\n' "$elapsed" "$status" > "$receipt"

shopt -s nullglob
runs=("$scratch"/mistral-load-repro-*)
if (( ${#runs[@]} == 1 )); then
    for measurement in "${runs[0]}"/*.json; do
        cp -- "$measurement" "${receipt%/*}/"
    done
fi
(( status == 0 && ${#runs[@]} == 1 ))
for measurement in public-input stock-1 candidate-1 candidate-2 stock-2; do
    test -s "${runs[0]}/$measurement.json"
done
ln -s -- "${runs[0]}/bf16" /pilot/input/mistral-bf16
ln -s -- "${runs[0]}/fp8" /pilot/input/mistral-fp8
