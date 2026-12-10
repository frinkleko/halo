# Submission

- Track `opt-meta`
- Model `meta-models/Muse-Glimmer-30B`
- Category `sft-step-time`
- Reference row `muse-glimmer-30b-sft-lora-1gpu`
- Team lead @frinkleko
- Candidate branch `opt-meta/glimmer-pointwise-full-report`

## Change

Fuse pointwise work around the frozen centered norms and the post-MLP residual addition on single-rank Hopper. Retain the stock PyTorch FP32 reductions and their operation order. When a BF16 training loss would require more workspace than the CUDA allocator reports available, process existing logits in row tiles to bound the cross-entropy workspace.

## Result

The official row measured **1.0694×** on one H200. All nine shapes that fit on both versions were faster, and all official checks passed across three paired repetitions. The candidate completed 32K×1, where the baseline ran out of memory. [Official report](evidence/glimmer-tail-over-pointwise/7662023/report.txt) · [First-gradient and training checks](evidence/glimmer-tail-over-pointwise/README.md)

## Reproduce

Run on one H200 in the released Hopper image from each clean checkout.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

The independent cold command reproduced the canonical 4K×1 point on both checkouts. Run the unchanged reference kit's full row to recover the scored matrix. [Cold and training proof](evidence/glimmer-tail-over-pointwise/7662022)

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
