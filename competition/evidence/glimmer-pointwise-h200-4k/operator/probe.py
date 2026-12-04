"""Fuse residual-norm pointwise passes while retaining PyTorch's FP32 reductions."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import triton
import triton.language as tl

from halo.kernels.frozen_sandwich_norm import frozen_sandwich_norm


@triton.jit(do_not_specialize=["count"])
def pointwise(X, GRAD, WEIGHT, INVERSE, DMEAN, OUT, count, width: tl.constexpr, op: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = index < count
    x = tl.load(X + index, valid, 0).to(tl.float32)
    if op == "square":
        result = x * x
    else:
        row, col = index // width, index % width
        scale = 1.0 + tl.load(WEIGHT + col, valid, 0).to(tl.float32)
        if op == "normalize":
            inverse = tl.load(INVERSE + row, valid, 0)
            result = (x * inverse) * scale
        else:
            weighted = tl.load(GRAD + index, valid, 0).to(tl.float32) * scale
            if op == "inner":
                result = x * weighted
            else:
                inverse = tl.load(INVERSE + row, valid, 0)
                dmean = tl.load(DMEAN + row, valid, 0)
                result = weighted * inverse + (x * 2.0) * dmean
    tl.store(OUT + index, result, valid)


def apply_pointwise(x, grad, weight, inverse, dmean, dtype, op):
    output = torch.empty_like(x, dtype=dtype)
    block = 2048
    pointwise[(triton.cdiv(x.numel(), block),)](
        x, grad, weight, inverse, dmean, output, x.numel(), x.shape[-1], op, block,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return output


def ordered_norm(x, weight, eps):
    squared = apply_pointwise(x, x, weight, x, x, torch.float32, "square")
    inverse = torch.rsqrt(squared.mean(-1, keepdim=True) + eps)
    del squared
    return apply_pointwise(x, x, weight, inverse, inverse, torch.bfloat16, "normalize"), inverse


def ordered_gradient(x, grad, weight, inverse):
    grad = grad.contiguous()
    products = apply_pointwise(x, grad, weight, inverse, inverse, torch.float32, "inner")
    d_inverse = products.sum(-1, keepdim=True)
    del products
    dmean = ((-0.5 * d_inverse) * inverse.pow(3)) / x.shape[-1]
    return apply_pointwise(x, grad, weight, inverse, dmean, torch.bfloat16, "gradient")


class PointwiseSandwich(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, post_weight, pre_weight, post_eps, pre_eps):
        post, post_inverse = ordered_norm(x, post_weight, post_eps)
        summed = residual + post
        normalized, pre_inverse = ordered_norm(summed, pre_weight, pre_eps)
        ctx.save_for_backward(x, summed, post_weight, pre_weight, post_inverse, pre_inverse)
        return summed, normalized

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, summed_grad, normalized_grad):
        x, summed, post_weight, pre_weight, post_inverse, pre_inverse = ctx.saved_tensors
        residual_grad = summed_grad + ordered_gradient(summed, normalized_grad, pre_weight, pre_inverse)
        dx = ordered_gradient(x, residual_grad, post_weight, post_inverse)
        return dx, residual_grad, None, None, None, None


def stock_eager(x, residual, post_weight, pre_weight, post_eps, pre_eps):
    def norm(values, weight, eps):
        values = values.float()
        inverse = torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + eps)
        return ((values * inverse) * (1.0 + weight.float())).bfloat16()

    summed = residual + norm(x, post_weight, post_eps)
    return summed, norm(summed, pre_weight, pre_eps)


def run(op, inputs, grads):
    outputs = op(*inputs)
    return *outputs, *torch.autograd.grad(outputs, inputs[:2], grads)


def fixture(rows, width, name):
    generator = torch.Generator(device="cuda").manual_seed(541)
    value, residual, dsummed, dy = [
        torch.randn((rows, width), device="cuda", generator=generator).bfloat16() for _ in range(4)
    ]
    if name == "small":
        value, residual = value / 256, residual / 256
    if name == "view":
        dy = dy.T.contiguous().T
    post, pre = [
        (torch.randn(width, device="cuda", generator=generator) * 0.17).bfloat16() for _ in range(2)
    ]
    if name == "radial":
        expected_sum, _ = stock_eager(value, residual, post, pre, 1e-6, 1e-6)
        dy = (expected_sum.float() / (1 + pre.float())).bfloat16()
    return (value.requires_grad_(), residual.requires_grad_(), post, pre, 1e-6, 1e-6), (dsummed, dy)


def verdict(inputs, grads):
    oracle = run(stock_eager, inputs, grads)
    ordered = run(frozen_sandwich_norm, inputs, grads)
    fused = run(PointwiseSandwich.apply, inputs, grads)
    return {
        name: {
            "compact_changed_elements": int((expected.view(torch.int16) != compact.view(torch.int16)).sum()),
            "pointwise_changed_elements": int((expected.view(torch.int16) != actual.view(torch.int16)).sum()),
        }
        for name, expected, compact, actual in zip(("residual", "norm", "dx", "dresidual"), oracle, ordered, fused, strict=True)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--mode", choices=("compact", "pointwise"), default="compact")
    args = parser.parse_args()
    exact = {
        f"{width}/{name}": verdict(*fixture(53, width, name))
        for width in (512, 6656)
        for name in ("radial", "small", "view")
    }
    inputs, grads = fixture(args.rows, 6656, "regular")
    exact["measured_shape"] = verdict(inputs, grads)
    passed = not any(count for case in exact.values() for role in case.values() for count in role.values())
    op = frozen_sandwich_norm if args.mode == "compact" else PointwiseSandwich.apply
    for _ in range(3):
        run(op, inputs, grads)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    timings = []
    for _ in range(9):
        start.record()
        run(op, inputs, grads)
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end))
    args.output.write_text(
        json.dumps({
            "forward_backward_gpu_ms": statistics.median(timings),
            "sample_ms": timings,
            "incremental_peak_allocated_bytes": torch.cuda.max_memory_allocated() - initial,
            "passed": int(passed),
            "checks": exact,
        }, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
