# Faster Qwen3.5 SFT on Hopper

- Track `opt-hf`, category `sft-step-time`
- Model `Qwen/Qwen3.5-4B`, one NVIDIA H100 80GB HBM3
- Main benchmark `qwen35-4b-hopper-sft-custom`, public UltraChat, text-only LoRA
- Team lead @frinkleko
- Candidate branch `opt-hf/qwen35-hopper-state-dot-screen`

The Hopper gated backward writes valid token gradients with prewarmed device masks. Its tensor-core matmuls use BF16 operands and FP32 outputs, with valid tokens gathered directly into GEMM layout. A tiled FP32 state inner product avoids a widened product temporary in the GatedDeltaNet backward. Wide causal cross-entropy uses FlashAttention to avoid an FP32 logits plane and retains the original logits for accuracy and entropy. AdamWBF16 groups compatible small tensors and dispatches large tensors directly.

Across the custom twelve-point matrix, the geometric means of the arm medians were **7,586.68 → 9,228.75 tokens/s/GPU**. The geometric mean of the median paired ratios was **+21.58%**. All twelve points exceeded their noise thresholds. At 32K batch one, peak allocated memory fell **58.77 → 43.46 GiB**. The packaged 4K batch-one command from an empty cache gained **+31.42%** over three 200-update pairs and completed in **24m36s**. The five-part ancestor improved the independent Ring-mini-linear-2.0 H100 LoRA point at 4K batch one by **+19.93%**.

The released recorder verified token IDs, labels, order and optimizer participation. All matrix and long-check launches passed the pinned initial, stepwise and mean loss checks. Tensor-core, cross-entropy and state reduction arithmetic can change loss and gradient rounding. The receipts retain the deltas and log-metric comparisons.

## Reproduce

Stage the candidate's common assets into scratch and use the same command from both clean checkouts in Halo's official Hopper image. [Full replay instructions](benchmarks/qwen35-hopper-sft/README.md)

```bash
bash "${HF_SFT_ASSETS:?stage the benchmark assets}/run.sh"
```

[Matrix](evidence/qwen35-hopper-sft/7611265/paired-audit.json) · [Cold proof](evidence/qwen35-hopper-sft/7611263/paired-audit.json) · [Five-part Ring](evidence/qwen35-hopper-sft/7591299/ring-paired-audit.json)

The five-part ancestor also completed the supplemental **32K batch-two** H100 case with host checkpoint-input offload and expandable allocator segments on both arms. The H200 companion fit both implementations and passed the paired numerical checks. [Capacity and replay details](benchmarks/qwen35-hopper-sft/README.md#supplemental-32k-batch-two-capacity-check)

## Scope

The custom main row exercises single-GPU text LoRA. Halo's official Qwen3.5 row uses 35B MoE full fine-tuning with eight GPUs. The gate and grouped optimizer use Hopper hardware paths. The implementation builds on [FLA](https://github.com/fla-org/flash-linear-attention/tree/v0.6.0), its [Hopper backward issue](https://github.com/fla-org/flash-linear-attention/issues/640), and the released [FlashAttention causal loss kernel](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post1/flash_attn/ops/triton/cross_entropy.py).

[Public writeup and benchmark overview](https://frinkleko-halo-competition-2026.static.hf.space/hf.html).

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
