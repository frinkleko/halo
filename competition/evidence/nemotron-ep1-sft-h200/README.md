# Nemotron Lightning LoRA SFT on one H200

The combined Nemotron code reduces Mamba-2 scan time during training. Head-major contractions avoid layout copies, a linear recurrence carries state from chunk to chunk, and a guarded wide prefix computes diagonal decay. This package records the supplementary single-H200 SFT comparison. The [official CPU data-processing row](../nemotron-combined-db5/cpu/report.txt) remains the nominated result.

## Workload and source

Both arms use the public `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`. One H200 runs EP1, FA3, checkpointing, and rank-16 attention and Mamba LoRA. The data comes from `HuggingFaceH4/ultrachat_200k` revision `8049631c405ae6576f93f445c6b8166f76f5505a`, split `train_sft`, to exercise the public checkpoint's supervised conversation recipe. The twelve comparisons use seed 42 and identical ordered token and label rows within each point. Each comparison has three interleaved pairs of sixteen optimizer updates. The recorded rate covers updates 6 through 16. [Recipe](nemotron-lightning-native-lora.yaml)

Each point compares base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` in the pinned Halo Hopper 1.3.0 image. Ten points use scan source `212dcb17e3fc5f2344d639a5ec072f122c895c37`. The `1K × 106` and `8K × 14` rows use combined Git source `8dfefd91ced72c78122eac536f2d42858b8a75c4`. The three runtime files that differ between the two heads belong to text preparation. Every timed job prepares both arms' canonical training inputs once in the stock checkout. The Mamba kernels and Lightning integration are byte-identical across the two heads. Complete stock and candidate launches match data, layout, and optimizer-step records and pass the base's loss checks. The cold proof also runs the combined source with independent data preparation per arm. [Matrix provenance and full-precision arithmetic](matrix.json) · [Combined-source cold audit](receipts/7657722/cold-proof-audit.json)

## SFT comparison

The geometric mean of the twelve ratios is **1.18140×** after applying the pinned reference kit's noise rule. The raw arm-median geometric mean is **1.18269×**. The `1K × 1` result is neutral under the measured 2.93% noise margin. The `8K × 14` comparison has no separate warm-up launch. Each timed launch still discards its first five updates from the rate. The SFT rates describe GPU training and the startup time stays in the separate cold receipt.

| Point | Stock → candidate tokens/s/GPU | Raw ratio | Noise margin | Adjusted ratio | Stock → candidate peak GiB allocated | Receipt |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1K × 1 | 3,753.62 → 3,803.13 | 1.01319 | 2.93% | 1.00000 | 59.602 → 59.595 | [7528829](receipts/7528829/paired-audit.json) |
| 1K × 106 | 9,220.80 → 11,045.70 | 1.19791 | 1.00% | 1.19791 | 129.053 → 122.917 | [7647159](receipts/7647159/paired-audit.json) |
| 2K × 1 | 6,512.58 → 7,420.52 | 1.13941 | 1.11% | 1.13941 | 60.262 → 60.113 | [7528829](receipts/7528829/paired-audit.json) |
| 2K × 54 | 9,429.23 → 11,219.51 | 1.18987 | 1.00% | 1.18987 | 130.273 → 124.021 | [7548564](receipts/7548564/paired-audit.json) |
| 4K × 1 | 8,042.94 → 9,597.32 | 1.19326 | 1.00% | 1.19326 | 61.587 → 61.287 | [7522277](receipts/7522277/paired-audit.json) |
| 4K × 27 | 9,314.50 → 11,129.56 | 1.19486 | 1.00% | 1.19486 | 130.223 → 123.966 | [7549114](receipts/7549114/paired-audit.json) |
| 8K × 1 | 8,551.61 → 10,249.20 | 1.19851 | 1.00% | 1.19851 | 64.218 → 63.627 | [7522277](receipts/7522277/paired-audit.json) |
| 8K × 14 | 8,920.48 → 10,729.27 | 1.20277 | 1.00% | 1.20277 | 132.842 → 126.347 | [7648981](receipts/7648981/paired-audit.json) |
| 16K × 1 | 8,530.54 → 10,365.34 | 1.21509 | 1.00% | 1.21509 | 69.498 → 68.316 | [7522277](receipts/7522277/paired-audit.json) |
| 16K × 6 | 8,566.00 → 10,435.20 | 1.21821 | 1.00% | 1.21821 | 122.284 → 116.706 | [7545842](receipts/7545842/paired-audit.json) |
| 32K × 1 | 8,119.20 → 9,971.26 | 1.22811 | 1.00% | 1.22811 | 80.060 → 77.693 | [7522277](receipts/7522277/paired-audit.json) |
| 32K × 3 | 8,122.38 → 9,895.14 | 1.21826 | 1.00% | 1.21826 | 122.300 → 116.699 | [7544353](receipts/7544353/paired-audit.json) |

The larger batch in each pair is the largest observed batch with three completed repeats on both arms. Stock previously OOMed in one timed launch each at `1K × 106` and `8K × 14`, and in the `8K × 14` warm-up attached to `7647159`. Later allocations both completed all three timed pairs. The adjacent `1K × 105` and `8K × 13` comparisons also completed three pairs. Track batch capacity per allocation where the stock fit is intermittent. [1K earlier OOM](receipts/7548563/intermittent-capacity-audit.json) · [8K earlier OOM](receipts/7548382/intermittent-capacity-audit.json) · [8K stock warm-up failure](receipts/7647159/attempts.jsonl) · [1K × 105](receipts/7553753/paired-audit.json) · [8K × 13](receipts/7553466/paired-audit.json)

Capacity discovery observed stock maximum batches 106, 54, 27, 14, 6, 3 and candidate maxima 116, 57, 29, 14, 7, 3 at 1K through 32K. Each arm reported a CUDA OOM one batch above its maximum. The common-batch measurements control for identical optimizer workloads. Candidate-only higher batches establish observed fit in the discovery runs. [1K](receipts/7548563/intermittent-capacity-audit.json) · [2K](receipts/7548564/paired-audit.json) · [4K](receipts/7549114/paired-audit.json) · [8K](receipts/7548382/intermittent-capacity-audit.json) · [16K](receipts/7545842/paired-audit.json) · [32K](receipts/7544353/paired-audit.json)

## Reproduce 16K × 1

Copy the recipe, `nemotron-native-lora.py`, and `nemotron-native-reproduce.py` into the same scratch-mounted directory. Set `NEMOTRON_BENCHMARK` to that absolute directory and `NEMOTRON_SCRATCH` to an existing disk with at least 90 GiB available. Expose one H200 in the pinned public image and run from the root of each clean checkout. Use the stock base and the combined tree. This command creates fresh public-model, canonical-data and compilation caches for each launch and keeps the result JSON outside either checkout.

```bash
RUN_DIR=$(mktemp -d "$NEMOTRON_SCRATCH/nemotron-16k.XXXXXX")
PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false HF_XET_HIGH_PERFORMANCE=1 \
  HF_HUB_ETAG_TIMEOUT=30 HF_HUB_DOWNLOAD_TIMEOUT=300 \
  python "$NEMOTRON_BENCHMARK/nemotron-native-reproduce.py" \
  "$NEMOTRON_SCRATCH" "$NEMOTRON_BENCHMARK/nemotron-lightning-native-lora.yaml" \
  "$RUN_DIR/metrics.json" 16384 \
  3873f19abcbf9736e933c394986f6fe8cafc566584db0bad6d8a0b76607257d4 \
  --canonical-batch-cap 2
cat "$RUN_DIR/metrics.json"
```

Job `7657722` ran two launches per arm in 12 minutes 12 seconds of Slurm elapsed time. The individual cold commands took 178.22 and 174.51 seconds on stock. They took 171.26 and 171.50 seconds on combined. The paired trained-throughput ratios were 1.20911× and 1.21080×. Cold and warm fixtures match in the canonical hash, row and layout digests, and optimizer records. [Job pins](receipts/7657722/pins.txt) · [Cold audit](receipts/7657722/cold-proof-audit.json)

Run `python competition/evidence/nemotron-ep1-sft-h200/audit-matrix.py --repo .` in the combined checkout to rebuild `matrix.json` from the archived reports. The audit checks the combined runtime tree against the [recorded scan tree](scan-runtime-git-tree.txt). `receipts/<job>/launches.tar.gz` preserves per-launch logs and recordings. `launcher-revisions` holds the other launchers named by hash in each job's `input-sha256.txt`. Restore the original asset filenames when replaying a job's archived plan.

## Competition scope

This package measures native EP1 attention and Mamba LoRA over the public checkpoint on a single H200. The [official SFT LoRA row](https://github.com/whitecircle/halo/blob/db5cca3f2f529557a50dc9c76d116469dfbbdb32/scripts/benchmarks/reference/rows.yaml#L499-L520) uses eight GPUs, routed-expert adapters and router bias updates. The [competition guide](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/README.md#measuring-an-optimization) allows a supplied benchmark for a change the reference rows cannot show. Any switch from the official CPU primary should confirm how organizers accept the custom single-GPU training workload and weight data preparation against SFT. With the documented phase model and our measured speedups, the crossover occurs when the measured SFT share is about 2.59 times the data-processing share. The awarded score comes from the organizer's rerun and ranking.
