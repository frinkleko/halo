# Submission

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Mini`
- Category `sft-step-time`
- Team lead @frinkleko
- Candidate branch `opt-inkling/frozen-bank-row-tiles`

## Change

The Hopper decoder groups rows from frozen NVFP4 and MXFP8 banks and keeps each row's original scale. The packed expert activation fuses Mini's softcapped SwiGLU and replays its factors in backward. Large checkpointed FP32 message blends use a fused kernel that preserves their operation order.

## Result

The combined source measured **1.89844×** steady SFT throughput on two H100s across seven shared-fitting shapes. All 21 pairs of 25 updates matched the training trace and the first gradients and parameter updates on both ranks. Both arms peaked at **73.09 GiB** and ran out of memory at 16K×1 and 32K×1. A separate 1K×1 pair matched **200 updates**. [Primary EP2 matrix](evidence/inkling-hopper-message-mix/production-matrix.json) · [Same-source official EP1 result](evidence/inkling-hopper-message-mix/7687807/report.txt)

## Reproduce

Stage `inkling-ep2-reproduce.sh` and `inkling-frozen-bank-routing.py` outside both checkouts. Run the same command from each clean checkout in the released Halo Hopper image. The harness renders frozen EP2 settings over the pinned single-GPU recipe. On one node with two H100s, the four independent cold 4K×1 launches took **805.6 seconds** in total. The command prepares its canonical data, model and compiler caches. [Benchmark assets](evidence/inkling-quantized-ep2-h100) · [Cold replay](evidence/inkling-hopper-message-mix/7686175/paired-exactness.json) · [Rendered configuration](evidence/inkling-frozen-ep2-swiglu/resolved-4096x1.yaml)

```bash
bash "${INKLING_BENCHMARK_DIR:?stage the benchmark assets}/inkling-ep2-reproduce.sh" \
  "$(mktemp -d "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/inkling-results-XXXXXXXX")"
```

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
