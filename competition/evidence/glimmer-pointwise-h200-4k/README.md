# Glimmer frozen residual pointwise fusion on H200

The measured source is `cc67b401914aab9b2061ded581c793e6533b4308` against official `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. The unmodified reference kit ran three interleaved 25-step pairs at 4,096 tokens, batch one, on a single H200, with the stock model revision, UltraChat data, LoRA config and seed.

Median throughput rose from 2,171.081 to 2,280.648 tokens/s/GPU. Every pair improved and the median gain was above the 1% noise threshold. Peak allocated memory was 71.202977 GiB on both arms. All seven reference checks passed. First-step gradient norm was 1.21875 in every measured launch. The kit withholds the submission result block until the complete reference matrix is measured. [Reference report](reference/report.txt) · [Raw launches](reference/launch-receipts.tar.gz)

The released-image test passed both exact isolated operand widths and four targeted decoder checks. Forward and gradient relative errors were zero in those fixtures. The image's separate CPU run passed 817 tests plus 4,154 subtests, with ten tokenizer-cache skips. [Decoder parity](reference/gpu-parity.txt.gz) · [CPU gates](conventions/gates.tsv)

The standalone operator control uses the preceding compact-tape source `46e7dfcd`. Three H200 pairs per shape agreed bitwise with the original eager residual, normalized output and two input gradients. The isolated forward-plus-backward median changed from 2.2841 to 0.9165 ms for 4,096×6,656 and from 4.3128 to 1.6591 ms for 8,192×6,656. Incremental peak allocation fell from 468.05 to 260.05 MiB and from 936.09 to 520.09 MiB, respectively. [Operator results](operator/summary.json)

Run the two trees in the released Halo Hopper image from their clean checkout roots. The fixed-point reference command is `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1`. The complete matrix and a separate cold reproduction are unmeasured on this source.
