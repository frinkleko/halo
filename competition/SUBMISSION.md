# Submission

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Mini`
- Category `sft-step-time`
- Team lead @frinkleko
- Candidate branch `opt-inkling/frozen-bank-row-tiles`

## Change

The Hopper decoder groups rows from the frozen NVFP4 and MXFP8 banks and keeps each row's original scale. The packed expert activation fuses Mini's softcapped SwiGLU and replays its factors in backward during EP2 checkpointed training.

## Result

The candidate passes an exact two-rank training witness and the paired comparison against the previous decoder on two shapes. The full comparison of the combined source against the competition base is in progress. [Incremental and correctness evidence](evidence/inkling-frozen-ep2-swiglu/README.md)

## Reproduce

Stage the benchmark assets outside both clean checkouts and set `INKLING_BENCHMARK_DIR` to that directory. Run in the released Halo Hopper image with two H100s on one node and a writable node-local `HALO_DATA_ROOT`. The command measures 4K batch one and prepares its own data, model and compiler caches. [Benchmark assets](evidence/inkling-quantized-ep2-h100)

```bash
bash "${INKLING_BENCHMARK_DIR:?stage the benchmark assets}/inkling-ep2-reproduce.sh" \
  "$(mktemp -d "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/inkling-results-XXXXXXXX")"
```

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
