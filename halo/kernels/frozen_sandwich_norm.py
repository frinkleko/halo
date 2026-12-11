"""Keep exact eager reductions with a compact tape for a frozen RMSNorm residual pair."""

from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_ATEN_RMS_WIDTH = 6656
_ATEN_RMS_MIN_ROWS = 16
_ATEN_REDUCE_BUILD = "70d99e998b4955e0049d13a98d77ae1b14db1f45"


@triton.jit
def _ordered_reduce(x, dy, weight, out, width: tl.constexpr, square: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    vector = 4 * lane[:, None] + tl.arange(0, 4)[None, :]
    accumulators = tl.full((32, 4), 0.0, tl.float32)
    # ATen's aligned FP32 reduction keeps one serial accumulator per vector component.
    for tile in range(width // 128):
        column = tile * 128 + vector
        values = tl.load(x + row * width + column).to(tl.float32)
        if square:
            product = values * values
        else:
            incoming = tl.load(dy + row * width + column).to(tl.float32)
            scale = 1.0 + tl.load(weight + column).to(tl.float32)
            product = values * (incoming * scale)
        accumulators = accumulators + product

    even, odd = tl.split(tl.reshape(accumulators, (32, 2, 2)))
    first, third = tl.split(even)
    second, fourth = tl.split(odd)
    reduced = ((first + second) + third) + fourth
    for level in tl.static_range(5):
        target = lane + (16 >> level)
        index = tl.where(target < 32, target, lane)
        reduced = reduced + tl.gather(reduced, index, axis=0)
    if square:
        reduced = reduced * (1.0 / width)
    tl.store(out + row + tl.full((32,), 0, tl.int32), reduced, lane == 0)


@cache
def _uses_pinned_aten_build(device: torch.device) -> bool:
    return (
        device.type == "cuda"
        and str(torch.__version__) == "2.11.0+cu130"
        and torch.version.git_version == _ATEN_REDUCE_BUILD
        and torch.cuda.get_device_capability(device) == (9, 0)
    )


def _supports_ordered_reduction(device: torch.device, width: int, elements: int) -> bool:
    # Sixteen output rows keep a single warp per row. The FP32 input must use 32-bit byte indexing.
    return (
        width == _ATEN_RMS_WIDTH
        and _ATEN_RMS_MIN_ROWS * width <= elements < 1 << 29
        and _uses_pinned_aten_build(device)
        and torch.cuda.memory.get_allocator_backend() == "native"
    )


def _apply_ordered_reduction(values, dy, weight, *, square: bool):
    width = values.shape[-1]
    result = torch.empty((*values.shape[:-1], 1), dtype=torch.float32, device=values.device)
    _ordered_reduce[(values.numel() // width,)](
        values, dy, weight, result, width, square, num_warps=1, enable_fp_fusion=False
    )
    return result


@triton.jit(do_not_specialize=["count"])
def _pointwise(
    x, grad, weight, inverse, dmean, out, count, width: tl.constexpr, op: tl.constexpr, block: tl.constexpr
):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = index < count
    values = tl.load(x + index, valid, 0).to(tl.float32)
    if op == "square":
        result = values * values
    else:
        row, col = index // width, index % width
        scale = 1.0 + tl.load(weight + col, valid, 0).to(tl.float32)
        if op == "normalize" or op == "normalize_add":
            result = (values * tl.load(inverse + row, valid, 0)) * scale
            if op == "normalize_add":
                residual = tl.load(grad + index, valid, 0).to(tl.float32)
                result = residual + result.to(tl.bfloat16).to(tl.float32)
        else:
            weighted = tl.load(grad + index, valid, 0).to(tl.float32) * scale
            if op == "inner":
                result = values * weighted
            else:
                result = weighted * tl.load(inverse + row, valid, 0) + (values * 2.0) * tl.load(dmean + row, valid, 0)
    tl.store(out + index, result, valid)


def _apply_pointwise(x, grad, weight, inverse, dmean, dtype, op):
    result = torch.empty_like(x, dtype=dtype)
    block = 2048
    _pointwise[(triton.cdiv(x.numel(), block),)](
        x, grad, weight, inverse, dmean, result, x.numel(), x.shape[-1], op, block, num_warps=4, enable_fp_fusion=False
    )
    return result


def _is_aligned_cuda(*tensors):
    return all(
        t.is_cuda and t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in tensors
    )


def _norm(values, weight, eps, residual=None):
    if values.numel() < 2**31 and _is_aligned_cuda(values, weight):
        if _supports_ordered_reduction(values.device, values.shape[-1], values.numel()):
            mean = _apply_ordered_reduction(values, values, weight, square=True)
        else:
            squared = _apply_pointwise(values, values, weight, values, values, torch.float32, "square")
            mean = squared.mean(-1, keepdim=True)
            del squared
        inverse = torch.rsqrt(mean + eps)
        if residual is not None and residual.shape == values.shape and _is_aligned_cuda(residual):
            return _apply_pointwise(
                values, residual, weight, inverse, inverse, torch.bfloat16, "normalize_add"
            ), inverse
        normalized = _apply_pointwise(values, values, weight, inverse, inverse, torch.bfloat16, "normalize")
    else:
        fp32 = values.to(torch.float32, copy=True)
        inverse = torch.rsqrt(fp32.pow(2).mean(-1, keepdim=True) + eps)
        fp32.mul_(inverse).mul_(1.0 + weight.float())
        normalized = fp32.to(values.dtype)
    return (normalized if residual is None else residual + normalized), inverse


def _norm_backward(values, dy, weight, inverse):
    if values.numel() < 2**31 and _is_aligned_cuda(values, weight):
        dy = dy.contiguous()
        if _is_aligned_cuda(dy):
            if _supports_ordered_reduction(values.device, values.shape[-1], values.numel()):
                d_inverse = _apply_ordered_reduction(values, dy, weight, square=False)
            else:
                products = _apply_pointwise(values, dy, weight, inverse, inverse, torch.float32, "inner")
                d_inverse = products.sum(-1, keepdim=True)
                del products
            d_mean = ((-0.5 * d_inverse) * inverse.pow(3)) / values.shape[-1]
            return _apply_pointwise(values, dy, weight, inverse, d_mean, torch.bfloat16, "gradient")
    fp32 = values.to(torch.float32, copy=True)
    weighted = dy.to(torch.float32, copy=True).mul_(1.0 + weight.float())
    d_inverse = (fp32 * weighted).sum(-1, keepdim=True)
    # Keep the eager rsqrt, mean and square gradient expressions as separate FP32 operations.
    d_mean = ((-0.5 * d_inverse) * inverse.pow(3)) / values.shape[-1]
    fp32.mul_(2.0).mul_(d_mean)
    return weighted.mul_(inverse).add_(fp32).to(values.dtype)


class _SandwichNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, post_weight, pre_weight, post_eps, pre_eps):
        summed, post_inverse = _norm(x, post_weight, post_eps, residual)
        normalized, pre_inverse = _norm(summed, pre_weight, pre_eps)
        ctx.save_for_backward(x, summed, post_weight, pre_weight, post_inverse, pre_inverse)
        return summed, normalized

    @staticmethod
    @once_differentiable
    def backward(ctx, summed_grad, normalized_grad):
        x, summed, post_weight, pre_weight, post_inverse, pre_inverse = ctx.saved_tensors
        dresidual = summed_grad + _norm_backward(summed, normalized_grad, pre_weight, pre_inverse)
        dx = _norm_backward(x, dresidual, post_weight, post_inverse)
        return dx, dresidual, None, None, None, None


def frozen_sandwich_norm(x, residual, post_weight, pre_weight, post_eps, pre_eps):
    """Return the BF16 residual sum and its pre-MLP normalization with a compact autograd tape."""
    return _SandwichNorm.apply(x, residual, post_weight, pre_weight, post_eps, pre_eps)


class _FrozenNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        output, inverse = _norm(x, weight, eps, residual)
        ctx.save_for_backward(x, weight, inverse)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, inverse = ctx.saved_tensors
        dx = _norm_backward(x, grad, weight, inverse) if ctx.needs_input_grad[0] else None
        return dx, grad if ctx.needs_input_grad[1] else None, None, None


def frozen_centered_norm(x, weight, eps):
    """Normalize with frozen centered weights and the eager FP32 reductions."""
    return _FrozenNorm.apply(x, None, weight, eps)


def frozen_residual_norm(x, residual, weight, eps):
    """Add a BF16 residual after a frozen centered RMSNorm with a compact tape."""
    return _FrozenNorm.apply(x, residual, weight, eps)


def warm_frozen_sandwich_norm(device: torch.device, width: int, post_eps: float, pre_eps: float) -> None:
    """Load pointwise and eligible reduction kernels for the decoder's hidden width."""
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.zeros((2, width), dtype=torch.bfloat16, device=device, requires_grad=True)
        residual = torch.zeros_like(x, requires_grad=True)
        weight = torch.zeros(width, dtype=torch.bfloat16, device=device)
        outputs = frozen_sandwich_norm(x, residual, weight, weight, post_eps, pre_eps)
        torch.autograd.grad(outputs, (x, residual), tuple(torch.ones_like(out) for out in outputs))
        if _supports_ordered_reduction(device, width, _ATEN_RMS_MIN_ROWS * width):
            rows = torch.zeros((_ATEN_RMS_MIN_ROWS, width), dtype=torch.bfloat16, device=device)
            _apply_ordered_reduction(rows, rows, weight, square=True)
            _apply_ordered_reduction(rows, rows, weight, square=False)
