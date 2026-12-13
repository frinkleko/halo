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

The packed commit `fbb78044` has the same `halo/` tree as the score's measured `df568bde` runtime. The literal manifest command ran twice per clean checkout in ICE job 7710918 on two H200s. Staging through the four commands took **1723.471 s**, with **1763 s** including allocation setup. The manifest's **25.43645 minutes** is the interval from initial staging to exit of the first stock command, **1526.187 s**. This includes the indexed download and stock BF16 conversion. All four tokenizer digests match across ranks. [Integrated audit](integrated-runtime-audit.json) · [Cold attempt timestamps](confirm-7710918/attempts.jsonl) · [Allocation receipt](confirm-7710918/slurm.txt)

The separate three-pair qualification 7709797 measured **57.96355 → 28.94195 s** at the arm medians and **2.0027×** median paired. Both arms materialized BF16, and the frozen-expert and tiled-loss flags were disabled. Its input snapshot included an unused alternate shard, with the same pinned model index and config as the indexed cold replay. Staging and parameter hashing are outside the score clock. [Primary score](qualify-7709797/summary.json) · [Complete qualification receipts](qualify-7709797/pilot-receipts.tar.gz)

## Prepare the stock BF16 checkpoint on CUDA

The optional CUDA preparation uses the stock checkout's static FP8 conversion arithmetic, scale validation and shard writer. One GPU performs the dequantization. Stage the additional Python helper beside the replay assets and use the same per-checkout measurement command above.

```bash
cp -- "$source_dir/mistral-cuda-replay-conversion.py" "$replay_files/"
MISTRAL_REPLAY_STATE=$(bash "$MISTRAL_REPLAY_SCRIPT" --prepare-cuda \
    "$STOCK_CHECKOUT" "$CANDIDATE_CHECKOUT" "$HALO_SCRATCH")
export MISTRAL_REPLAY_STATE
```

Job 7717243 used the same conversion helper in an external cold replay of package `260ee5fa`. Conversion took **258 s**. Preparation plus the four separate measurement commands took **802.51 s**. A separate full-load check matched both ranks' parameter byte counts, full weight hashes and vocabulary hashes from the original CPU-prepared checkpoint. [Audit](cuda-prepare-7717243/cuda-preparation-verdict.json) · [Raw receipts](cuda-prepare-7717243/pilot-receipts.tar.gz)

Job 7719242 repeats the proof from clean checkouts using the bundled `--prepare-cuda` entry point at `c3d091e6`. Preparation plus four separate measurement commands took **759.62 s**. The allocation took **17m17s** including a separate full hash check. Both ranks' parameter bytes and weight and vocabulary hashes again match the CPU-prepared baseline. [Bundled command audit](cuda-prepare-7719242/bundled-cuda-prepare-verdict.json) · [Raw receipts](cuda-prepare-7719242/pilot-receipts.tar.gz)

## Historical measurements

The original runtime measured **1.8000×** in its three-pair loader comparison and **1.7002×** in an independent comparison. Its literal indexed cold replay completed in **24m35s** including setup. The first-logits, first-update and ten-update receipts record earlier source pins. [Original scores](../summary.json) · [Independent load and hashes](confirm-7590581/reproduction-audit.json) · [Historical cold replay](confirm-7658517/reproduction-contract-audit.json) · [First logits](../first-forward/first-forward-audit.json) · [First SFT update](../first-update/README.md) · [Ten SFT updates](../ten-updates/README.md)

## Verify complete parameter and vocabulary hashes

With the same staged directories, run a separate untimed correctness launch for each checkout. The integrated qualification used the common Python probe with `load OUTPUT CHECKPOINT --hash` on both checkouts. Both ranks' full SHA-256, parameter byte counts and vocabulary digests agree with stock and the earlier independent check. [Recorded probe arguments](qualify-7709797/plan.json) · [Stock rank checksums](qualify-7709797/baseline-checksums.json) · [Candidate rank checksums](qualify-7709797/candidate-checksums.json) · [Earlier independent check](confirm-7590581/reproduction-audit.json)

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
