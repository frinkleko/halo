# Submission

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Mini`
- Category `sft-step-time`
- Team lead @frinkleko
- Candidate branch `opt-inkling/frozen-bank-row-tiles`

## Change

The Hopper decoder groups rows from frozen NVFP4 and MXFP8 banks and keeps each row's original scale. Fused kernels handle Mini's softcapped SwiGLU and large checkpointed FP32 message blends. On two H100s under memory pressure, the frozen SFT output head scores bounded FP32 tiles with Liger CE while keeping the original BF16 projection, loss normalization, metrics and input-gradient GEMM.

## Result

The combined source measured **1.90875×** steady SFT throughput on two H100s across seven shared-fitting shapes. All 21 pairs of 25 updates matched the training trace and the first gradients and parameter updates on both ranks. A separate 1K×1 pair matched **200 updates**. The largest fitting batches rise from 12 to 18 at 1K, 6 to 9 at 2K, 3 to 4 at 4K and 1 to 2 at 8K. The candidate completed three 25-update runs at 16K×1 at **69.446 GiB** and matched the same-allocation literal Liger reference. Stock OOMed at 16K×1, and both arms OOMed at 16K×2 and 32K×1. [EP2 matrix](evidence/inkling-h100-bounded-head/production-matrix.json) · [Capacity and exactness](evidence/inkling-h100-bounded-head)

The same runtime measured **1.0975×** on the official single-H100 BF16 EP1 row, with all five common points passing. [Official EP1 report](evidence/inkling-h100-bounded-head/7701719/report.txt)

On two H200s, the same runtime completes three 25-update 32K×1 launches at **125.244 GiB** per rank without host activation offload. The stock trainer hits CUDA OOM in all three. Four fresh-cache capacity replays take **23m39s** including allocation setup. [H200 capacity](evidence/inkling-h100-bounded-head/7703410) · [H200 cold replay](evidence/inkling-h100-bounded-head/7703603)

## Reproduce

Stage `inkling-ep2-reproduce.sh` and `inkling-frozen-bank-routing.py` outside both checkouts. Run the same command from each clean checkout in the released Halo 1.3.0 Hopper image. The harness renders frozen EP2 settings over the pinned single-GPU recipe and prepares its canonical data, model and compiler caches. The four cold 4K×1 launches took **852.39 seconds**. A separate 16K×1 capacity replay took **1645.90 seconds** across four launches. [Benchmark assets](evidence/inkling-quantized-ep2-h100) · [Cold replay receipts](evidence/inkling-h100-bounded-head)

```bash
bash "${INKLING_BENCHMARK_DIR:?stage the benchmark assets}/inkling-ep2-reproduce.sh" \
  "$(mktemp -d "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/inkling-results-XXXXXXXX")"
```

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
