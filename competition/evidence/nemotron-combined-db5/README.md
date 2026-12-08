# Combined Nemotron data preparation and Hopper Mamba scan

All three experiments used Halo source `64b822aa`. ICE `7592097` and `7592100` used base `db5cca3f`. The incremental training comparison `7591555` used the CPU submission at `8890639f`, which already contains the data preparation changes. The archived [earlier H100-host result](../nemotron-data-processing-h100/report.txt) is a separate measurement.

The full CPU reference measured **1.6600×** across five interleaved pairs on 16 cores of a CPU-only Intel Xeon Gold 6226 node. Throughput rose from **2,405.8 to 3,993.5 rows/s**. Separate clean measure commands took 114 seconds on stock and 102 seconds on the candidate. Their ordered batch, sample, tokenizer and kit digests agreed. The earlier CPU result on the H100 host with Intel Xeon Platinum 8462Y+ processors was **1.4694×**. [CPU reference](cpu/report.txt) · [Cold stock](cpu/measure-base.json) · [Cold candidate](cpu/measure-head.json)

Native EP1 attention and Mamba LoRA at 4,096 tokens and batch one on a single H200 gained **1.19038×** median paired step throughput against `db5cca3f` across three 200-update pairs. Median trainer process time fell from 141.07 to 124.41 seconds and allocated peak from 61.588 to 61.286 GiB. Median time to the first update rose from 33.62 to 33.79 seconds. Token and label digests, batch layout and optimizer update records agreed on every update. The stock loss checks passed. Paired absolute differences stayed below 0.005055 in loss and 4.140406 in logged gradient norm. The largest gradient-norm span among the three stock launches was 4.140759. [Supplementary timings](sft/summary.json) · [Supplementary audit](sft/paired-audit.json)

Against the CPU-only optimization tree, the same training recipe gained **1.1872×** with all three pairs faster. Maximum paired absolute loss and gradient-norm differences were 0.006035 and 3.260211. [Incremental timings](incremental/summary.json) · [Incremental audit](incremental/paired-audit.json)

The single-H100 run at `f828b946` repeated the same 4K×1 training comparison against `db5cca3f2`. The three 200-update pairs measured **1.18708×** median trained throughput, with arm medians **7,069.95 → 8,393.78 tokens/s/GPU** and **61.589 → 61.287 GiB** allocated. The median process ran **152.97 → 135.60 seconds**. The first update took **34.88 → 35.77 seconds**. Data, layout and optimizer-step records matched, and all pinned loss checks passed. Maximum paired differences were 0.004729 in loss and 1.614798 in logged gradient norm. [H100 audit](sft-h100/paired-audit.json) · [Execution plan](sft-h100/plan.json)

For the supplementary experiment, mount the included probe and recipe at one path visible to both clean checkouts in the pinned Hopper image. On one H200 with sufficient node-local disk, prepare the checkpoint and canonical data once through the stock checkout. Run the same `measure` command in both checkouts while interleaving three pairs. [Execution plan](sft/plan.json)

```bash
python "$PROBE" prepare "$SCRATCH" "$RECIPE" "$PREP_RECEIPT" --lengths 4096
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  python "$PROBE" measure "$SCRATCH" "$RECIPE" "$RESULT_DIR/metrics.json" --seq 4096
```
