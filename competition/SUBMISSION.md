# Submission

- Track `opt-inkling`
- Model `thinkingmachines/Inkling-2-Mini`
- Category `sft-step-time`
- Team lead @frinkleko
- Candidate branch `opt-inkling/frozen-bank-row-tiles`

## Change

The Hopper decoder groups rows from frozen NVFP4 and MXFP8 banks and keeps each row's scale. Fused kernels handle Mini's softcapped SwiGLU, large FP32 message blends, attention sinks and large BF16 output gates. Under memory pressure on two H100s, the frozen SFT head scores bounded FP32 Liger tiles with its original BF16 matmuls, normalization and metrics.

## Result

The combined source measured **1.92860×** steady SFT throughput on two H100s across seven shared-fitting shapes. All 21 pairs of 25 updates matched the training trace and first gradients and parameter updates on both ranks. A separate 1K×1 pair matched **200 updates**. The largest fitting batches rise from 12 to 18 at 1K, 6 to 9 at 2K, 3 to 4 at 4K and 1 to 2 at 8K. The candidate completes three 25-update runs at 16K×1 at **69.446 GiB**, where stock hits CUDA OOM. Both arms run out of memory at 16K×2 and 32K×1. [EP2 matrix and capacity](evidence/inkling-attention-output-gate/output-gate-production-matrix.json)

The official single-H100 BF16 EP1 row measured **1.1073×** on the same runtime, with all checks passing and equal peak allocation at the five common points. [Official EP1](evidence/inkling-attention-output-gate/7703914/report.txt)

On two H200s, the fused attention patch improves 32K×1 throughput **1.01451×** over the earlier bounded-head runtime. The three 12-update pairs are exact at **125.244 GiB** in both arms. The earlier runtime has its own stock capacity and cold-replay proof. [H200 incremental test](evidence/inkling-attention-output-gate/7704037) · [Earlier cold replay](evidence/inkling-h100-bounded-head/7703603)

## Reproduce

Stage `inkling-ep2-reproduce.sh` and `inkling-frozen-bank-routing.py` outside both checkouts. Run the same command from each clean checkout in the released Halo 1.3.0 Hopper image. The harness renders frozen EP2 settings over the pinned single-GPU recipe and prepares its canonical data, model and compiler caches. The four cold 4K×1 launches took **768.29 seconds**. [Benchmark assets](evidence/inkling-quantized-ep2-h100) · [Cold replay receipts](evidence/inkling-attention-output-gate/7703710)

```bash
bash "${INKLING_BENCHMARK_DIR:?stage the benchmark assets}/inkling-ep2-reproduce.sh" \
  "$(mktemp -d "${HALO_DATA_ROOT:-${TMPDIR:-/tmp}}/inkling-results-XXXXXXXX")"
```

[Public writeup and benchmark overview](https://frinkleko-halo-competition-2026.static.hf.space/inkling.html).

Reused public sources are listed in the manifest. [Source 1](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py) · [Source 2](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cuda/BinaryMiscBackwardOpsKernels.cu) · [Source 3](https://github.com/linkedin/Liger-Kernel/blob/v0.8.4/src/liger_kernel/ops/cross_entropy.py)

## Acknowledgment

- Rules read and accepted by @frinkleko, 2026-12-01
