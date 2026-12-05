# Submission

- Track `opt-meta`
- Model `meta-models/Muse-Glimmer-30B`
- Category `sft-step-time`
- Reference row `muse-glimmer-30b-sft-lora-1gpu`
- Team lead @frinkleko

## Change

Fuse pointwise work around the frozen centered norms on single-rank Hopper. Retain the stock PyTorch FP32 reductions and their operation order. Save the BF16 residual inputs and inverse RMS values for backward.

## Result

Both measured points passed the official training checks. The implementation passed the released-image tests, and an independent first-step gradient comparison stayed within the stock repeat envelope. A separate external diagnostic tested tiled Torch loss capacity on canonical data. The complete reference matrix and cold reproduction remain open. [Paired evidence](evidence/glimmer-pointwise-h200-4k/README.md) · [Capacity diagnostic](evidence/glimmer-tiled-ce-h200/README.md)

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
