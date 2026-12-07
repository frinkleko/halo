# Submission

- Track `opt-meta`
- Model `meta-models/Muse-Glimmer-30B`
- Category `sft-step-time`
- Reference row `muse-glimmer-30b-sft-lora-1gpu`
- Team lead @frinkleko
- Candidate branch `opt-meta/glimmer-pointwise-full-report`

## Change

Fuse pointwise work around the frozen centered norms on single-rank Hopper. Retain the stock PyTorch FP32 reductions and their operation order. When a BF16 training loss would require more workspace than the CUDA allocator reports available, process existing logits in row tiles to bound the cross-entropy workspace.

## Result

On one H200, the official SFT LoRA row improved **1.0458×** over its nine shared points. The candidate completed every 32K×1 launch at **119.6 GiB** peak allocated, and the base ran out of memory. The independent long run met all checked loss bounds. The deterministic 16K pressure test matched complete first-step adapter gradient hashes, losses and gradient norms. An earlier nondeterministic pressure pair exceeded the first-gradient bound and remains in the record. [Official report](evidence/glimmer-pressure-h200/7592716/report.txt) · [Correctness evidence](evidence/glimmer-pressure-h200/README.md)

## Reproduce

Run on one H200 in the released Hopper image from each clean checkout.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

The independent cold command reproduced the canonical 4K×1 point on both checkouts. Run the unchanged reference kit's full row to recover the scored matrix. [Cold and training proof](evidence/glimmer-pressure-h200/7597421/proof-verdict.json)

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
