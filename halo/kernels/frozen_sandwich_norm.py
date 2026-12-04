"""Fuse frozen, centered RMS norms on either side of a BF16 residual add."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit(do_not_specialize=["post_eps", "pre_eps"])
def _forward(
    X,
    RESIDUAL,
    W_POST,
    W_PRE,
    SUM,
    OUT,
    INV_POST,
    INV_PRE,
    post_eps,
    pre_eps,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, BLOCK)
    offset = row * WIDTH + column
    valid = column < WIDTH
    x = tl.load(X + offset, valid, 0).to(tl.float32)
    residual = tl.load(RESIDUAL + offset, valid, 0).to(tl.float32)
    post_scale = 1.0 + tl.load(W_POST + column, valid, 0).to(tl.float32)
    pre_scale = 1.0 + tl.load(W_PRE + column, valid, 0).to(tl.float32)

    post_inv = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + post_eps)
    post = ((x * post_inv) * post_scale).to(tl.bfloat16).to(tl.float32)
    summed = (residual + post).to(tl.bfloat16).to(tl.float32)
    pre_inv = tl.rsqrt(tl.sum(summed * summed, axis=0) / WIDTH + pre_eps)

    tl.store(SUM + offset, summed, valid)
    tl.store(OUT + offset, (summed * pre_inv) * pre_scale, valid)
    tl.store(INV_POST + row, post_inv)
    tl.store(INV_PRE + row, pre_inv)


@triton.jit
def _norm_grad(x, dy, scale, inv, WIDTH: tl.constexpr):
    weighted = dy * scale
    dot = tl.sum(x * weighted, axis=0) / WIDTH
    return inv * (weighted - x * (dot * inv * inv))


@triton.jit
def _backward(
    X, SUM, W_POST, W_PRE, INV_POST, INV_PRE, DSUM, DOUT, DX, DRESIDUAL, WIDTH: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, BLOCK)
    offset = row * WIDTH + column
    valid = column < WIDTH
    x = tl.load(X + offset, valid, 0).to(tl.float32)
    summed = tl.load(SUM + offset, valid, 0).to(tl.float32)
    ds = tl.load(DSUM + offset, valid, 0).to(tl.float32)
    dy = tl.load(DOUT + offset, valid, 0).to(tl.float32)
    post_scale = 1.0 + tl.load(W_POST + column, valid, 0).to(tl.float32)
    pre_scale = 1.0 + tl.load(W_PRE + column, valid, 0).to(tl.float32)
    post_inv = tl.load(INV_POST + row)
    pre_inv = tl.load(INV_PRE + row)

    # Stock autograd rounds each branch gradient before adding them in BF16.
    from_pre = _norm_grad(summed, dy, pre_scale, pre_inv, WIDTH).to(tl.bfloat16).to(tl.float32)
    dresidual = (ds + from_pre).to(tl.bfloat16).to(tl.float32)
    dx = _norm_grad(x, dresidual, post_scale, post_inv, WIDTH)
    tl.store(DX + offset, dx, valid)
    tl.store(DRESIDUAL + offset, dresidual, valid)


class _SandwichNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, post_weight, pre_weight, post_eps, pre_eps):
        summed, normalized = torch.empty_like(x), torch.empty_like(x)
        width = x.shape[-1]
        rows = x.numel() // width
        post_inv = torch.empty(rows, device=x.device, dtype=torch.float32)
        pre_inv = torch.empty_like(post_inv)
        _forward[(rows,)](
            x,
            residual,
            post_weight,
            pre_weight,
            summed,
            normalized,
            post_inv,
            pre_inv,
            post_eps,
            pre_eps,
            width,
            triton.next_power_of_2(width),
            num_warps=8,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, summed, post_weight, pre_weight, post_inv, pre_inv)
        return summed, normalized

    @staticmethod
    @once_differentiable
    def backward(ctx, summed_grad, normalized_grad):
        x, summed, post_weight, pre_weight, post_inv, pre_inv = ctx.saved_tensors
        width = x.shape[-1]
        rows = x.numel() // width
        dx, dresidual = torch.empty_like(x), torch.empty_like(x)
        _backward[(rows,)](
            x,
            summed,
            post_weight,
            pre_weight,
            post_inv,
            pre_inv,
            summed_grad.contiguous(),
            normalized_grad.contiguous(),
            dx,
            dresidual,
            width,
            triton.next_power_of_2(width),
            num_warps=8,
            enable_fp_fusion=False,
        )
        return dx, dresidual, None, None, None, None


def frozen_sandwich_norm(x, residual, post_weight, pre_weight, post_eps, pre_eps):
    """Return the BF16 residual sum and its pre-MLP normalization for contiguous tensors and frozen weights."""
    return _SandwichNorm.apply(x, residual, post_weight, pre_weight, post_eps, pre_eps)


def warm_frozen_sandwich_norm(device: torch.device, width: int, post_eps: float, pre_eps: float) -> None:
    """Load both kernels for this width before training."""
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.zeros((2, width), dtype=torch.bfloat16, device=device, requires_grad=True)
        residual = torch.zeros_like(x, requires_grad=True)
        weight = torch.zeros(width, dtype=torch.bfloat16, device=device)
        outputs = frozen_sandwich_norm(x, residual, weight, weight, post_eps, pre_eps)
        torch.autograd.grad(outputs, (x, residual), tuple(torch.ones_like(out) for out in outputs))
