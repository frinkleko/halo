# Glimmer post-MLP residual qualification

The candidate `70009acb` extends the existing pointwise fusion to Glimmer's frozen post-MLP norm and residual addition. It uses the stock FP32 reductions and the same BF16 boundaries. The memory-pressure cross entropy stays active in the qualifying build.

One H200 allocation ran three pairs at each of 2K×8 and 4K×1. Against `5c0cf869`, the incremental gains were **1.022×** and **1.025×**, with unchanged reported peak allocated memory. Against `db5cca3f2` in the same allocation, the gains were **1.077×** and **1.075×**. All checks passed. The stock kit's `report` omits the manifest block for this partial row. [Incremental report](7660544/incremental-report.txt) · [Stock comparison](7660544/report.txt) · [Source parity](7660544/gpu-parity.txt)

An independent H200 produced **1.078×** in three pairs at the official 4K×1 point. Both clean commands ran in about 200 seconds, and the separate releases each completed 200 training updates. [Paired replay](7662022/paired-report.txt) · [Launch archive](7662022/launch-receipts.tar.gz)

On canonical 2K×8 data, two stock repeats and two candidate repeats had identical initial adapter bytes, dropout RNG, and first loss. Stock/candidate gradient relative L2 was **0.00718–0.00824**, within the measured stock repeat envelope. [Gradient comparison](7663274/gradient-comparisons.json)

The full official single-H200 row for `70009acb` measured **1.0694×** against `db5cca3f2`. All nine shared-fitting points gained **2.5%–8.0%** and passed the official correctness checks on all three repeats. The candidate completed 32K×1 in all three runs at a median peak of **119.6 GiB**. The base ran out of memory on that point. [Official report](7662023/report.txt) · [Per-run results](7662023/result.json) · [Immutable pins](7662023/pins.txt)

The original launch archive is split to keep each Git file under 10 MB. From `7662023/`, concatenate `launch-receipts.tar.gz.part-00` and `launch-receipts.tar.gz.part-01` into `launch-receipts.tar.gz` and verify the restored archive with `sha256sum -c launch-receipts.sha256`.
