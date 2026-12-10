# Submission

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Mini`
- Category `sft-step-time`
- Team lead @frinkleko
- Candidate branch `opt-inkling/frozen-bank-row-tiles`

## Change

The Hopper decoder groups rows from the frozen NVFP4 and MXFP8 banks and keeps each row's original scale. The packed expert activation fuses Mini's softcapped SwiGLU and replays its factors in backward. Both the single-GPU BF16 layout and the dual-GPU quantized layout use the same activation kernel.

## Result

The combined source measured **1.85139×** steady SFT throughput on two H100s across seven shared-fitting shapes. All 21 pairs of 25 updates matched the recorded training trace and first gradients and parameter updates on both ranks. Both arms peaked at **73.09 GiB** and ran out of memory at 16K×1 and 32K×1. A separate 1K×1 pair matched **200 updates**. [Primary EP2 matrix](evidence/inkling-hopper-ep1-and-ep2/production-matrix.json) · [Supplemental official EP1 row](evidence/inkling-hopper-ep1-and-ep2/7663181/report.txt)

## Reproduce

Stage `inkling-ep2-reproduce.sh` and `inkling-frozen-bank-routing.py` outside both checkouts. Run the same command from each clean checkout in the released Halo Hopper image. The harness renders frozen EP2 settings over the pinned single-GPU recipe. On one node with two H100s, the four independent cold 4K×1 launches took **800.1 seconds** in total. The command prepares its canonical data, model and compiler caches. [Benchmark assets](evidence/inkling-quantized-ep2-h100) · [Cold replay](evidence/inkling-hopper-ep1-and-ep2/7671151/paired-exactness.json) · [Rendered configuration](evidence/inkling-frozen-ep2-swiglu/resolved-4096x1.yaml)

```bash
bash "${INKLING_BENCHMARK_DIR:?stage the benchmark assets}/inkling-ep2-reproduce.sh" \
  "$(mktemp -d "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/inkling-results-XXXXXXXX")"
```

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
