# Submission

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Mini`
- Category `sft-step-time`
- Team lead @frinkleko
- Candidate branch `opt-inkling/frozen-bank-row-tiles`

## Change

The Hopper decoder groups rows from the frozen NVFP4 and MXFP8 banks and keeps each row's original scale. The packed expert activation fuses Mini's softcapped SwiGLU and replays its factors in backward during EP2 checkpointed training.

## Result

The combined source measured **1.87783×** steady SFT throughput on two H100s across the seven shared fitting shapes. All 21 pairs of 25 updates matched the training trace and the first gradients and parameter updates on both ranks. Both arms peaked at **73.09 GiB** at the largest fitting batch and ran out of memory at 16K×1 and 32K×1. An independent 1K×1 pair matched **200 updates**. [Combined matrix](evidence/inkling-frozen-ep2-swiglu/production-matrix.json) · [Supporting evidence](evidence/inkling-frozen-ep2-swiglu/README.md)

## Reproduce

Stage `inkling-ep2-reproduce.sh` and `inkling-frozen-bank-routing.py` outside both checkouts. Run the same command from each clean checkout in the released Halo Hopper image. The harness renders frozen EP2 settings over the pinned single-GPU recipe. On one node with two H100s, the four independent cold 4K×1 launches took **787.7 seconds** in total. The command prepares its own canonical data, model and compiler caches. [Benchmark assets](evidence/inkling-quantized-ep2-h100) · [Cold replay](evidence/inkling-frozen-ep2-swiglu/7657359/paired-exactness.json) · [Rendered configuration](evidence/inkling-frozen-ep2-swiglu/resolved-4096x1.yaml)

```bash
bash "${INKLING_BENCHMARK_DIR:?stage the benchmark assets}/inkling-ep2-reproduce.sh" \
  "$(mktemp -d "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/inkling-results-XXXXXXXX")"
```

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
