"""Keep exact eager reductions with a compact tape for a frozen RMSNorm residual pair."""

import torch
from torch.autograd.function import once_differentiable


def _norm(values, weight, eps):
    fp32 = values.to(torch.float32, copy=True)
    inverse = torch.rsqrt(fp32.pow(2).mean(-1, keepdim=True) + eps)
    fp32.mul_(inverse).mul_(1.0 + weight.float())
    return fp32.to(values.dtype), inverse


def _norm_backward(values, dy, weight, inverse):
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
        post, post_inverse = _norm(x, post_weight, post_eps)
        summed = residual + post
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
