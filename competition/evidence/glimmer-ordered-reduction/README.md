# Glimmer ordered FP32 reduction integration

The isolated candidate starts at `25cc7ace`. The frozen normalization fuse forms FP32 squares and derivative products inside the four-accumulator ATen reduction tree for the released 6,656-wide layout. Dispatch requires the tested PyTorch `2.11.0+cu130` build (`70d99e998b4955e0049d13a98d77ae1b14db1f45`), Hopper, native allocator, contiguous aligned BF16 operands, at least 16 rows, and an FP32 temporary representable with 32-bit byte indexing. The existing pointwise kernels and Torch reductions serve other layouts. Model startup warms both ordered reductions at 16 rows and keeps the original two-row fallback warmup.

ICE `7683742` passed 19 bitwise checks on the precursor operator, including FP32 intermediates and BF16 outputs and gradients. The three warm paired 4K reduction-launch medians were **0.22143→0.04239 ms**, with **104 MiB→16 KiB** incremental allocation. [Operator result](7683742/summary.json) · [ATen reduction source](https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cuda/Reduce.cuh)

Integrated runtime `ce19e945` gained **3.3% at 2K×8** and **2.7% at 4K×1** against `25cc7ace`, across three same-H200 pairs. All checks passed and both peaks were unchanged. An independent deterministic 2K×8 first step matched full adapter gradients bitwise in both pairs. Each optimized repetition recorded 417 ordered square and 209 ordered derivative reductions. [Incremental report](7684536/incremental-report.txt) · [GPU integration tests](7684536/gpu-parity.txt) · [Real first gradient](7684833/gradient-comparisons.json)

Against the official `db5cca3f2` baseline, the independent 4K×1 training check measured **1.134×** in three pairs at the same peak allocation. Cold replay commands took **202 s stock / 195 s candidate**. The separate 200-update proof passed all 21 input, order, count and loss checks. [Partial official report](7685485/paired-report.txt) · [Cold and 200-update proof](7685485/proof-verdict.json)

The complete official SFT row `7685486` measured **1.1292×** on one H200. All nine common-fitting points improved outside noise and passed their checks in three pairs per shape. The candidate completed 32K×1 at **119.6 GiB** and the baseline ran out of memory. High-utilization samples stayed at or below **67°C**. Concatenate `launch-receipts.tar.gz.part-00` and `launch-receipts.tar.gz.part-01` in `7685486/` and use `sha256sum -c launch-receipts.sha256` to verify the original archive. [Complete result](7685486/report.txt) · [Raw result](7685486/result.json) · [Telemetry](7685486/gpu-telemetry.csv)

Use the public Halo Hopper 1.3.0 image for source lint, CPU conventions, and `torchrun --standalone --nproc-per-node=1 tests/gpu/kernels/test_muse_glimmer_sandwich_norm.py`. The GPU gate verifies prewarm geometry, direct and reentrant bitwise parity, and ordered versus ordinary dispatch at 16 and 15 rows respectively. Then use three same-node pairs at 2K×8 and 4K×1 against `25cc7ace`, with the immutable reference row and cold setup controls. The partial comparison measures only the incremental change. Use the full row against `db5cca3f2` and a real first-update parity audit before nominating a new score.

```bash
# Run from the private preparation directory after authorizing an allocation.
glimmer_ordered_tree=worktrees/glimmer-aten-rms-production
glimmer_ordered_head=$(git -C "$glimmer_ordered_tree" rev-parse HEAD)
python3 ice/submit-reference.py "$glimmer_ordered_tree" db5cca3f2 "$glimmer_ordered_head" \
  muse-glimmer-30b-sft-lora-1gpu \
  public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5 \
  --gpu h200:1 --repeats 3 --points 2048x8,4096x1 --time 01:20:00 \
  --gpu-test tests/gpu/kernels/test_muse_glimmer_sandwich_norm.py \
  --cpu-test tests/cpu/conventions --incremental-base 25cc7ace --incremental-only
```
