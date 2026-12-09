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
