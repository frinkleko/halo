# Submission

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Mini`
- Category `sft-step-time`
- Team lead @frinkleko
- Candidate branch `opt-inkling/frozen-bank-row-tiles`

## Change

Inkling Mini's frozen NVFP4 and MXFP8 down projections are 1,152 columns wide. The fused Triton decoder now handles those projections with 128-column tiles and groups several rows into one thread block on Hopper. Each row still uses its own scale and produces the same BF16 bits.

## Result

On two H100s, native-head quantized EP2 SFT measured **1.68446×** geometric mean of paired medians over seven fitting shapes, with three pairs of 25 updates at each point. All 21 pairs matched training traces and the first gradients and updated parameters on both ranks. The largest fitting batches used **73.09 GiB** of peak allocated memory in both arms. Both arms ran out of memory at 16K×1 and 32K×1 in three attempts per arm. A separate 1K×1 proof matched 200 updates. [Whole matrix](evidence/inkling-frozen-bank-row-tiles/production-matrix.json) · [Fit audit](evidence/inkling-frozen-bank-row-tiles/7634948/fit-audit.json) · [200-update proof](evidence/inkling-frozen-bank-row-tiles/7635798/1024x1-audit.json)

## Reproduce

Stage the benchmark assets outside both clean checkouts and set `INKLING_BENCHMARK_DIR` to that directory. Run in the released Halo Hopper image on one node with two H100s and a writable node-local `HALO_DATA_ROOT`. The 4K×1 command prepares a separate dataset, model and compiler cache per launch. Stock and candidate took **209.41** and **187.93** seconds. [Benchmark assets](evidence/inkling-quantized-ep2-h100) · [Cold check](evidence/inkling-frozen-bank-row-tiles/7634308/paired-exactness.json)

```bash
bash "${INKLING_BENCHMARK_DIR:?stage the benchmark assets}/inkling-ep2-reproduce.sh" \
  "$(mktemp -d "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/inkling-results-XXXXXXXX")"
```

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
