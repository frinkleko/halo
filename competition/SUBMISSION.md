# Submission

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Mini`
- Category `sft-step-time`
- Team lead @frinkleko
- Candidate branch `opt-inkling/frozen-bank-short-tile`

## Change

The Mini checkpoint uses 1,152-wide down projections in its frozen NVFP4 and MXFP8 expert banks. These projections used eager decode because they do not divide into 256-column tiles. The fused decoder now selects a 128-column tile when the input width requires it, which produces the same BF16 weights.

## Result

On two H100s, median paired speedups across seven fitting shapes have a geometric mean of **1.6270×**, with three pairs per shape. All training recordings matched inputs, order, losses, gradient norms and optimizer participation. The largest fitting batches at 1K, 2K and 4K gained **28.6%, 29.8% and 30.0%**. Both arms exhausted memory at 16K×1 and 32K×1 in three runs per arm. This benchmark uses the quantized EP2 recipe to exercise frozen expert decoding. [Matrix and correctness](evidence/inkling-quantized-ep2-h100/matrix-audit.json)

## Reproduce

Stage the [benchmark assets](evidence/inkling-quantized-ep2-h100) outside both clean checkouts and set `INKLING_BENCHMARK_DIR` to that directory. Run in the released Halo Hopper image on one node with two H100s and a writable node-local `HALO_DATA_ROOT`. This measures 4K×1 and prepares a separate dataset, model and compiler cache for each command. The clean launches took 205 seconds and 186 seconds. [Cold check](evidence/inkling-quantized-ep2-h100/7605822/paired-exactness.json)

```bash
bash "${INKLING_BENCHMARK_DIR:?stage the benchmark assets}/inkling-ep2-reproduce.sh" \
  "$(mktemp -d "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/inkling-results-XXXXXXXX")"
```

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
