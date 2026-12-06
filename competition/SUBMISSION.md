# Submission

- Track `opt-meta`
- Model `meta-models/Muse-Glimmer-30B`
- Category `sft-step-time`
- Reference row `muse-glimmer-30b-sft-lora-1gpu`
- Team lead @frinkleko

## Change

Fuse pointwise work around the frozen centered norms on single-rank Hopper. Retain the stock PyTorch FP32 reductions and their operation order. Save the BF16 residual inputs and inverse RMS values for backward.

## Result

On one H200, the complete SFT LoRA reference result is **1.0483×**, with gains at all nine shared points. Both arms ran out of memory at 32K. The first-step gradient comparison passed the stock-derived envelope. The 200-step follow-up matched first loss, input and update records, and passed every checked loss bound. Gradient-norm tails vary in repeated runs of both arms. [Official report](evidence/glimmer-pointwise-h200-full/report.txt) · [Evidence audit](evidence/glimmer-pointwise-h200-full/evidence-audit.json) · [Long-run audit](evidence/glimmer-pointwise-h200-full/long-numerics/long-numerics-audit.json)

## Reproduce

Run on one H200 in the released Hopper image from each clean checkout.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

The independent cold command reproduced the canonical 4K×1 point on both checkouts. [Cold and training proof](evidence/glimmer-pointwise-h200-full/cold-and-200-step/proof-verdict.json)

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
