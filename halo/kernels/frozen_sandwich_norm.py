"""Keep exact eager reductions with a compact tape for a frozen RMSNorm residual pair."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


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
        squared = _apply_pointwise(values, values, weight, values, values, torch.float32, "square")
        inverse = torch.rsqrt(squared.mean(-1, keepdim=True) + eps)
        del squared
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
    """Load pointwise kernels for the decoder's hidden width."""
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.zeros((2, width), dtype=torch.bfloat16, device=device, requires_grad=True)
        residual = torch.zeros_like(x, requires_grad=True)
        weight = torch.zeros(width, dtype=torch.bfloat16, device=device)
        outputs = frozen_sandwich_norm(x, residual, weight, weight, post_eps, pre_eps)
        torch.autograd.grad(outputs, (x, residual), tuple(torch.ones_like(out) for out in outputs))
