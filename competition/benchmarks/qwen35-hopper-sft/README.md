# Qwen3.5-4B Hopper SFT benchmark

The cold replay uses a public Qwen3.5-4B snapshot at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` and public UltraChat `train_sft` at `8049631c405ae6576f93f445c6b8166f76f5505a`. Both arms use the reference kit's unchanged canonical data builder and recorder. The supplied configs select dense text-only rank-16 LoRA, seed 42, sequential labelled rows, reentrant decoder checkpointing, fused AdamW, and one update per batch. [Model](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) · [Dataset](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a)

## Cold 4K proof

Run on an available H100 80GB in the official Hopper Halo 1.3.0 image `public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5`. Mount a scratch directory with at least 32 GiB available, the two clean source trees, and the assets exported from the candidate. No install, model token, or external experiment service is needed.

From the checked-out candidate on the host, stage the same benchmark assets for both arms. The paths below must be visible inside the image. Keep HF and compiler caches on scratch.

```bash
export HF_SFT_SCRATCH=/scratch/hf-qwen35
mkdir -p "$HF_SFT_SCRATCH"
export HF_SFT_ASSETS="$HF_SFT_SCRATCH/assets"
mkdir "$HF_SFT_ASSETS"
git archive HEAD:competition/benchmarks/qwen35-hopper-sft | tar -xf - -C "$HF_SFT_ASSETS"
```

Inside the image, run from the root of each checkout:

```bash
bash "${HF_SFT_ASSETS:?stage the benchmark assets}/run.sh"
```

Run interleaved base/head, head/base, base/head on the same GPU. Use the same scratch input directory across all six commands. The first invocation downloads the pinned sources and builds canonical rows. Each invocation writes a fresh receipt directory and uses private Triton, Inductor, XDG and driver compiler caches. Export `HF_SFT_OUTPUT` to an existing empty directory to name a receipt explicitly. For the paired audit, name those directories `measure-qwen35-4b-native-lora-4096x1-01-baseline`, `...-01-candidate`, and so on through pair 03.

```bash
python "$HF_SFT_ASSETS/audit-qwen35-native-lora.py" "$RECEIPTS" \
  --repo "$HALO_GIT_REPO" --point 4096x1 --metric screen_tokens_per_second_per_gpu \
  --require-fresh-compiler-cache --required-head-marker 'Warmed Hopper device-masked BF16 gated backward stores.'
```

Use Python 3.12 or newer for the audit. The audit requires the baseline commit in the local Git object database. It verifies canonical identity and update participation before rate and checks each candidate's first, stepwise and average losses against the baseline repetitions. Report steps 9–200 for the custom comparison. The released step-six recorder figures and full subprocess wall times are retained in `metrics.json` and `recording.json`.

## Matrix replay

The six lengths are 1024–32768. The shared stock-fit batches are 41, 21, 10, 5, 2 and 1 in order. Each reported point has one prime per arm, followed by three alternating 32-update pairs, with steps 9–32 used for the custom rate. For each measurement point replace `SEQ`, `BATCH` and `POINT_OUTPUT` in the commands below. Run the two 32K points separately, both at batch one.

```bash
export PYTHONPATH="$PWD"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false
matrix="$HF_SFT_SCRATCH/matrix"
config="$HF_SFT_ASSETS/qwen35-4b-native-lora-4k-repeat.yaml"
# Prepare once. Use the baseline checkout and an online empty scratch input directory.
python "$HF_SFT_ASSETS/qwen35-native-lora.py" prepare "$matrix" "$config" "$matrix-prepare.json" \
  --prepare-lengths 1024 2048 4096 8192 16384 32768 --max-batch-tokens 98304 --gpu H100
mkdir "${matrix}-stock-fit"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python "$HF_SFT_ASSETS/qwen35-native-lora.py" \
  probe-max "$matrix" "$config" "${matrix}-stock-fit/metrics.json" --max-probes 16 --probe-steps 6

# Run for each arm and point, from its own checkout. Keep each arm's compiler cache across launches.
export PYTHONPATH="$PWD"
export TRITON_CACHE_DIR="$HF_SFT_SCRATCH/$ARM/triton"
export TORCHINDUCTOR_CACHE_DIR="$HF_SFT_SCRATCH/$ARM/inductor"
export XDG_CACHE_HOME="$HF_SFT_SCRATCH/$ARM/xdg"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python "$HF_SFT_ASSETS/qwen35-native-lora.py" \
  measure "$matrix" "$config" "$POINT_OUTPUT/metrics.json" --seq "$SEQ" --batch "$BATCH" --measure-from 9
```

The [packaged entry replay](../../evidence/qwen35-hopper-sft/7611263/) verifies the same command on two clean source trees. The [matrix receipts](../../evidence/qwen35-hopper-sft/7611265/) contain the resolved twelve-point schedule and each launch's original recording. The [stock fit search](../../evidence/qwen35-hopper-sft/7518474/) records the original six-step fitting probes. The [earlier capacity contrast](../../evidence/qwen35-hopper-sft/7590807/) checked the next larger batch on the five-part source and the release. The [state reduction GPU test](../../evidence/qwen35-hopper-sft/7607029/gpu-oracle.log) covers the added backward and online model path. The [kernel and optimizer tests](../../evidence/qwen35-hopper-sft/7592522/) and [Ring replay assets](../../evidence/qwen35-hopper-sft/7591299/replay-assets.tar.gz) record earlier five-part evidence.

These are custom dense LoRA measurements. The official Qwen3.5 reference workload uses a 35B MoE model, full fine-tuning, and eight GPUs. The matrix quantifies the isolated SFT-step gain on the specified model and hardware. An end-to-end normalization also needs the organizer's measured baseline phase share on the corresponding workload.

## Supplemental 32K batch-two capacity check

This check runs the same five-part source with Halo's built-in checkpoint-input host offload and PyTorch expandable allocator segments. Both arms get those settings. A 128 GiB host allocation was used with one H100. The base ran out of GPU memory in all three attempts and the candidate completed all 32 updates in each of its three attempts. The main SFT score comes from the ordinary recipe above.

With the same assets and clean checkouts staged as above, prepare once from the baseline checkout. The scratch directory should have room for the public model and generated rows.

```bash
export PYTHONPATH="$PWD"
export HF_HOME="$HF_SFT_SCRATCH/qwen35-capacity-hf"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
capacity="$HF_SFT_SCRATCH/32k-capacity"
config="$HF_SFT_ASSETS/hf-qwen35-hopper-offload-32k.yaml"
python "$HF_SFT_ASSETS/qwen35-native-lora.py" prepare "$capacity" "$config" \
  "$HF_SFT_SCRATCH/capacity-prepare.json" --prepare-lengths 32768 --max-batch-tokens 65536 --gpu H100

# Run in each measured checkout, with a new POINT_OUTPUT directory per invocation.
export PYTHONPATH="$PWD"
mkdir "$POINT_OUTPUT"
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python "$HF_SFT_ASSETS/hf-qwen35-boundary-fit.py" \
  "$capacity" "$config" "$POINT_OUTPUT/metrics.json" 32768 2 --steps 32
```

`metrics.json` classifies fit or OOM. On success, `training-metrics.json` contains the exact canonical check, all 32 losses, gradients and timing. Preserve the training logs and raw recorder contents. The exact same candidate and processed input digest were checked in three fitting pairs on one H200. Under the offload recipe, median paired throughput improved **13.76%**, memory **99.87 → 69.25 GiB**, and all first, stepwise and mean loss checks passed. [H100 capacity receipts](../../evidence/qwen35-hopper-sft/7594282/) · [H200 paired audit](../../evidence/qwen35-hopper-sft/7595527/hf-capacity-audit.json)
