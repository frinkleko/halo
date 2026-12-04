# Submission

- Track `opt-meta`
- Model `meta-models/Muse-Glimmer-30B`
- Category `sft-step-time`
- Reference row `muse-glimmer-30b-sft-lora-1gpu`
- Team lead @frinkleko

## Change

Fuse the frozen centered norm after attention, its residual addition and the centered norm before the MLP on single-rank Hopper. The kernel preserves the FP32 reductions and the original BF16 boundaries.

## Result

The separate residual normalization candidate awaits full-model gradient and throughput validation.

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
