#!/usr/bin/env bash
set -euo pipefail

stock=/pilot/mistral-stock
candidate=/pilot/mistral-candidate
scratch=/pilot/input/mistral-replay-contract
export MISTRAL_REPLAY_SCRIPT=/assets/reproduce.sh

case ${1:?expected prepare or measure} in
    prepare)
        baseline=${2:?baseline SHA}
        head=${3:?candidate SHA}
        receipt=${4:?receipt path}
        mkdir -- "$scratch"
        git -C /pilot/git worktree add --detach "$stock" "$baseline"
        git -C /pilot/git worktree add --detach "$candidate" "$head"
        evidence="competition/evidence/mistral-native-fp8-ep2/reproduction"
        cmp -- "$candidate/$evidence/reproduce.sh" "$MISTRAL_REPLAY_SCRIPT"
        cmp -- "$candidate/$evidence/mistral-full-weight-load.py" /assets/mistral-full-weight-load.py
        start=$SECONDS
        MISTRAL_REPLAY_STATE=$(bash "$MISTRAL_REPLAY_SCRIPT" --prepare-only "$stock" "$candidate" "$scratch")
        printf '%s\n' "$MISTRAL_REPLAY_STATE" > "$scratch/staged.path"
        python - "$MISTRAL_REPLAY_STATE/public-input.json" "$receipt" "$((SECONDS - start))" <<'PY'
import json
import sys
from pathlib import Path

source, receipt, elapsed = sys.argv[1:]
data = json.loads(Path(source).read_text())
data["prepare_command_wall_seconds"] = int(elapsed)
Path(receipt).write_text(json.dumps(data, indent=2) + "\n")
PY
        ;;
    measure)
        receipt=${2:?receipt path}
        arm=${3:?baseline or candidate}
        case "$arm" in
            baseline) cd "$stock" ;;
            candidate) cd "$candidate" ;;
            *) exit 2 ;;
        esac
        MISTRAL_REPLAY_STATE=$(<"$scratch/staged.path")
        export MISTRAL_REPLAY_STATE
        bash "$MISTRAL_REPLAY_SCRIPT" --measure "$MISTRAL_REPLAY_STATE" > "$receipt"
        ;;
    *) exit 2 ;;
esac
