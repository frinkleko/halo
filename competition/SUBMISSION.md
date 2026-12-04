# Submission

- Track `opt-meta`
- Model `meta-models/Muse-Glimmer-30B`
- Category `sft-step-time`
- Reference row `muse-glimmer-30b-sft-lora-1gpu`
- Team lead @frinkleko

## Change

Use a compact autograd tape for the frozen centered norms around the attention residual on single-rank Hopper. The forward keeps the stock eager reductions. The backward keeps their FP32 operation order and reuses temporary buffers.

## Result

The separate residual normalization candidate awaits full-model gradient and throughput validation.

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
