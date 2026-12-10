# Glimmer frozen pre-attention norm

Source `2067e40e340c30782c5cebd7b3c2cf3a0a16d030` reuses the existing exact-order residual normalization kernel for Glimmer's pre-attention norm, without the residual argument. The kernel retains the PyTorch FP32 reduction and BF16 output cast. The runtime requires the existing single-rank Hopper BF16 path and a frozen norm weight. The GPU tests cover exact norm and input gradients at the release width, checkpointed LoRA, eval and a trainable input norm. [GPU checks](7675219/gpu-parity.txt) · [CPU conventions](7675219/cpu-tests.txt)

On one H200, three interleaved pairs at 2K×8 and 4K×1 against `85971df4` gained **2.9%** and **2.6%**, respectively. Both points cleared the kit's noise margin and passed all checks. Allocated peaks were unchanged at **111.8 GiB** and **71.2 GiB**. The partial report preserves these incremental timings. [Direct comparison](7679799/incremental-report.txt) · [Per-run result](7679799/incremental-result.json)

An earlier allocation collected two official-base preview points and expired before the direct comparison. Its throughput and status remain archived. The full official row, literal cold replay and independent first-step training gradient check are scheduled separately. [Earlier preview](7675219/report.txt) · [Allocation receipt](7675219/slurm.txt)
