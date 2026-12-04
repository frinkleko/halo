# Submission

- Track `opt-mistral`
- Model `mistralai/Mistral-Small-4-119B-2603`
- Category `sft-step-time`
- Team lead @frinkleko

## Change

Keep the full BF16 logits for the model's metrics and bound the FP32 workspace used by Liger causal cross-entropy. The loss keeps the original causal targets, reduction and trainer denominator. Backward replays one row tile at a time.

## Result

The full model completed longer packed LoRA on two H100s. The isolated loss and logits gradient are bitwise equal. The full H200 comparison preserved data and update records and passed the pinned loss checks. The complete SFT matrix is pending. [Capacity and correctness](evidence/mistral-tiled-liger-ce/README.md)

## Reproduction

The evidence directory contains the pinned training adapter, configuration and job receipts. [Execution evidence](evidence/mistral-tiled-liger-ce/README.md)

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
