# Submission

- Track `opt-meta`
- Model `meta-models/Muse-Glimmer-30B`
- Category `sft-step-time`
- Reference row `muse-glimmer-30b-sft-lora-1gpu`
- Team lead @frinkleko
- Candidate branch `opt-meta/glimmer-pointwise-full-report`

## Change

Fuse pointwise work around the frozen centered norms and residual additions on single-rank Hopper, including the pre-attention norm. Retain the stock PyTorch FP32 reductions and their operation order. When a BF16 training loss would require more workspace than the CUDA allocator reports available, process existing logits in row tiles to bound the cross-entropy workspace.

## Result

The full official row measured **1.0953×** on one H200. All nine shapes that fit in both runs gained throughput across the three paired repetitions. The candidate completed 32K×1 at **119.6 GiB** allocated, where the baseline ran out of memory. [Official report](evidence/glimmer-pre-attention-norm/7683404/report.txt) · [Qualification](evidence/glimmer-pre-attention-norm/README.md)

## Reproduce

Run on one H200 in the released Hopper image from each clean checkout.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Run the unchanged reference kit's full row to recover the scored matrix. Both clean commands and the separate training proof passed on this source. [Cold replay and proof](evidence/glimmer-pre-attention-norm/7680417/proof-verdict.json)

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
