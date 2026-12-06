# Glimmer single-H200 official SFT

ICE 7588665 paired `db5cca3f2f529557a50dc9c76d116469dfbbdb32` with `cc67b401914aab9b2061ded581c793e6533b4308` on the official `muse-glimmer-30b-sft-lora-1gpu` row. It used a single H200, the pinned Glimmer and UltraChat revisions, rank-64 LoRA, seed 42, a discarded warm-up and three 25-step repeats per arm and point. The kit reported 1.0483× across nine shared points. Both arms failed all three 32K launches with CUDA out-of-memory errors. [Official report](report.txt) · [Run audit](evidence-audit.json)

All 27 paired steady-state rates improved. Median allocated peaks matched at all nine shared points. Median reserved memory rose at six points, by up to 0.566 GiB at 4K×5. Time to the first step rose at 2K×1, 4K×1 and 8K×1, by up to 1.255 seconds at 8K×1. The audit includes the recorded medians and paired rates for each point. [Point data](evidence-audit.json)

In ICE 7548394, the 2K×8 comparison used identical initial adapter weights, dropout RNG, canonical inputs and first-step loss. Candidate-to-stock gradient cosine was 0.9999722–0.9999732 and relative L2 was 0.00747–0.00770. The same-node stock pair measured 0.9999747 and 0.00719. The candidate passed the archived stock-derived thresholds. [Gradient audit](../glimmer-pointwise-h200-4k/gradient-2k/gradient-comparisons.json)

ICE 7590970 passed all 21 cold and 200-step checks. The cold command took 198 seconds on stock and 199 on the candidate. In the 200-step pair the maximum absolute loss delta was 0.01493 and every step was within 5%. Two early stock runs reached lower gradient peaks than the candidate in that allocation. [Proof](cold-and-200-step/proof-verdict.json) · [Archival stock](archival-stock/proof-base.json)

ICE 7591347 repeated the complete 200-step 4K×1 comparison three times per arm on the same H200. All six launches reproduced ordered data, layouts, first loss and gradient norm, and every optimizer update count. All nine cross-arm loss comparisons passed. The maximum relative mean loss difference was 0.0854%. Cross-arm absolute gradient-norm deltas at p95/p99 were 1.625/5.564, and stock-repeat deltas were 1.635/5.601. The maximum stock/candidate norms were 24.0/34.25, and clipping-threshold events were 63/76 out of 600 steps per arm. [Repeat audit](long-numerics/long-numerics-audit.json)

The unmodified official launch archive is stored in two byte segments. Concatenate them in order and verify the recovered archive from a scratch directory.

```bash
scratch=$(mktemp -d)
cat launch-receipts.tar.gz.part-00 launch-receipts.tar.gz.part-01 > "$scratch/launch-receipts.tar.gz"
shasum -a 256 "$scratch/launch-receipts.tar.gz"
```

Compare the printed hash with [the original archive digest](original-archive.sha256).
