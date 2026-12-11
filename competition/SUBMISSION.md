# Submission

- Track `opt-meta`
- Model `meta-models/Muse-Glimmer-30B`
- Category `sft-step-time`
- Reference row `muse-glimmer-30b-sft-lora-1gpu`
- Team lead @frinkleko
- Candidate branch `opt-meta/glimmer-pointwise-full-report`

## Change

Fuse the frozen centered norms and residual additions on single-rank Hopper, including the pre-attention norm. For the qualified release width, compute squares and derivative products in the original FP32 reduction order, without a full intermediate tensor. Process logits in row tiles when BF16 training loss would exceed allocator headroom.

## Result

The complete official single-H200 SFT row measures **1.1292×**. All nine common-fitting points improved outside noise in three paired repetitions and passed the official checks. The candidate runs 32K×1 at **119.6 GiB** allocated, where the baseline runs out of memory. The source passes a real first-gradient audit, clean replay and separate 200-update proof. [Official report](evidence/glimmer-ordered-reduction/7685486/report.txt) · [Ordered reduction evidence](evidence/glimmer-ordered-reduction/README.md)

## Reproduce

Run on one H200 in the released Hopper image from each clean checkout.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Run the unchanged reference kit's full row to recover the scored matrix. Both clean commands and the separate training proof passed on the ordered-reduction source. [Cold replay and training proof](evidence/glimmer-ordered-reduction/7685485/proof-verdict.json)

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
