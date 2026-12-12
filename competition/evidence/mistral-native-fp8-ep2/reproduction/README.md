# Mistral Small 4 checkpoint-loading replay

Use two H200s on one node in the published Halo 1.3.0 Hopper image (`sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`). The cold proof used 32 host CPUs and 180 GiB host RAM. The download and stock BF16 conversion require at least 450 GiB free on node-local scratch. Mount that scratch and both clean checkouts inside the image.

Set `STOCK_CHECKOUT` to the clean checkout of `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and `CANDIDATE_CHECKOUT` to the clean submission checkout. Set `HALO_SCRATCH` to the absolute scratch mount. Stage the launcher and common probe there so each checkout can run the same command.

```bash
replay_files=$(mktemp -d "$HALO_SCRATCH/mistral-replay-XXXXXXXX")
source_dir="$CANDIDATE_CHECKOUT/competition/evidence/mistral-native-fp8-ep2/reproduction"
cp -- "$source_dir/reproduce.sh" "$source_dir/mistral-full-weight-load.py" "$replay_files/"
export MISTRAL_REPLAY_SCRIPT="$replay_files/reproduce.sh"
MISTRAL_REPLAY_STATE=$(bash "$MISTRAL_REPLAY_SCRIPT" --prepare-only \
    "$STOCK_CHECKOUT" "$CANDIDATE_CHECKOUT" "$HALO_SCRATCH")
export MISTRAL_REPLAY_STATE
```

Run this command from either checkout root. Keep the two environment values above for all launches on the node. The script selects stock BF16 at the pinned baseline and native FP8 at the submission. Each launch writes a separate receipt to the staged run directory and prints that JSON. Compare `max_rank_seconds`. The clock covers the loader after process-group synchronization and a request to evict the checkpoint's file pages.

```bash
bash "$MISTRAL_REPLAY_SCRIPT" --measure "$MISTRAL_REPLAY_STATE"
```

For the full cold proof, run the helper directly from the submission directory. It creates a separate scratch run, downloads the indexed public checkpoint once, runs stock's BF16 converter once, then measures stock, candidate, candidate and stock. Include that preparation in the wall-time budget. [Shared command receipt](confirm-7590581/reproduction-audit.json)

```bash
bash "$MISTRAL_REPLAY_SCRIPT" "$STOCK_CHECKOUT" "$CANDIDATE_CHECKOUT" "$HALO_SCRATCH"
```

The literal manifest command ran twice per clean checkout in the released image on two H200s. The first pair took 58.84 s and 32.25 s inside the loader. The second pair took 51.60 s and 24.60 s. Each rank's tokenizer digest matched every run. Staging and four commands took 23m57.41s, with 24m35s including allocation setup. The earlier run on a different node took 28m50s through the same stages. The submitted 1.8000× comes from the original three-pair comparison. [Literal command audit](confirm-7658517/reproduction-contract-audit.json) · [Primary score](../summary.json)

The manifest's cold duration is 20.84285 minutes. It is the elapsed time from the preparation start to the first stock command's completion in the literal replay's `attempts.jsonl` (1,250.571 s). That interval includes the indexed download and stock BF16 conversion. The slowest staged command took 86.7224 s. The primary score uses only synchronized loader time. [Attempt timestamps](confirm-7658517/launch-receipts.tar.gz) · [Timing audit](confirm-7658517/reproduction-contract-audit.json)

## Verify complete parameter and vocabulary hashes

With the same staged directories, run a separate untimed correctness launch for each checkout. The original correctness job ran the common Python probe with `load OUTPUT CHECKPOINT --hash` on both checkouts. [Recorded probe arguments](confirm-7590581/plan.json) · [Full-rank correctness receipts](confirm-7590581/shared-shell-and-load-receipts.tar.gz)

```bash
(
    set -e
    probe="${MISTRAL_REPLAY_SCRIPT%/*}/mistral-full-weight-load.py"
    hashes=$(mktemp -d "$HALO_SCRATCH/mistral-hashes-XXXXXXXX")
    export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
    export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_IB_DISABLE=1 NCCL_NET=Socket OMP_NUM_THREADS=8
    export HF_HOME="$MISTRAL_REPLAY_STATE/hf" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1

    (cd "$STOCK_CHECKOUT" && PYTHONPATH="$STOCK_CHECKOUT" torchrun --standalone --nproc-per-node=2 \
        "$probe" load "$hashes/stock.json" "$MISTRAL_REPLAY_STATE/bf16" --hash)
    (cd "$CANDIDATE_CHECKOUT" && PYTHONPATH="$CANDIDATE_CHECKOUT" torchrun --standalone --nproc-per-node=2 \
        "$probe" load "$hashes/candidate.json" "$MISTRAL_REPLAY_STATE/fp8" --hash)

    python - "$hashes" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
keys = ("parameter_bytes", "weight_sha256", "tokenizer")

def read_proof(name):
    ranks = json.loads((root / name).read_text())["ranks"]
    if len(ranks) != 2:
        raise SystemExit(f"{name}: expected two rank receipts")
    return [tuple(rank[key] for key in keys) for rank in ranks]

if read_proof("stock.json") != read_proof("candidate.json"):
    raise SystemExit("Full parameter or tokenizer hashes differ")
print(f"Both ranks matched. Receipts: {root}")
PY
)
```
