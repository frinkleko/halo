"""Bound FP32 cross-entropy scratch while keeping native frozen-head GEMMs."""

from functools import cache

import torch
import triton
from liger_kernel.ops.cross_entropy import MAX_FUSED_SIZE, cross_entropy_backward, liger_cross_entropy_kernel
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from trl.trainer.utils import entropy_from_logits

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_FP32_TILE_BYTES = 200 * 1024**2


def _logit_tiles(raw: torch.Tensor):
    rows_per_tile = max(1, _FP32_TILE_BYTES // (raw.size(-1) * torch.float32.itemsize))
    return (slice(start, start + rows_per_tile) for start in range(0, len(raw), rows_per_tile))


def _cross_entropy_tile(logits: torch.Tensor, labels: torch.Tensor, token_count: int, reduction: str) -> torch.Tensor:
    """Return unreduced losses and leave Liger's unit gradients in the tile."""
    rows, vocab = logits.shape
    losses = torch.zeros(rows, dtype=logits.dtype, device=logits.device)
    liger_cross_entropy_kernel[(rows,)](
        X_ptr=logits,
        X_stride=logits.stride(-2),
        Y_ptr=labels,
        Y_stride=labels.stride(-1),
        weight_ptr=None,
        loss_ptr=losses,
        z_loss_ptr=None,
        loss_stride=losses.stride(-1),
        token_accuracy_ptr=None,
        token_accuracy_stride=0,
        predicted_tokens_ptr=None,
        predicted_tokens_stride=0,
        n_cols=vocab,
        n_non_ignore=token_count,
        sum_non_ignore_weight=token_count,
        ignore_index=LABEL_IGNORE_INDEX,
        weight_sum=0.0,
        lse_square_scale=0.0,
        label_smoothing=0.0,
        reduction=reduction,
        softcap=None,
        RETURN_Z_LOSS=False,
        RETURN_TOKEN_ACCURACY=False,
        RETURN_PREDICTED_TOKENS=False,
        BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab)),
        HAS_WEIGHT=False,
        HAS_SOFTCAPPING=False,
        HAS_GRADIENTS=True,
        num_warps=32,
    )
    return losses


@cache
def warm_frozen_liger_mean(device: torch.device, vocab_size: int) -> None:
    """Compile the mean-loss and scaled backward variants before a bounded head runs."""
    logits = torch.zeros((2, vocab_size), device=device, dtype=torch.float32)
    labels = torch.zeros(2, device=device, dtype=torch.long)
    for token_count in (1, 2, 16):
        logits.zero_()
        _cross_entropy_tile(logits, labels, token_count, "mean")
    cross_entropy_backward(logits, torch.full((), 0.5, device=device, dtype=torch.float32))


class FrozenLigerHead(torch.autograd.Function):
    """Score a frozen BF16 head with a native FP32 softcap and already-shifted targets.

    Return loss and the accuracy and entropy numerators. A supplied denominator scales the summed loss as in
    Transformers. Otherwise each token uses the full target count in Liger's mean reduction.
    """

    @staticmethod
    def forward(ctx, hidden, weight, shifted, denominator, softcap):
        if weight.requires_grad:
            raise ValueError("FrozenLigerHead requires a frozen projection weight")
        raw = F.linear(hidden, weight).flatten(0, 1)
        targets = shifted.flatten()
        valid = targets.ne(LABEL_IGNORE_INDEX)
        if not bool((~valid | ((targets >= 0) & (targets < raw.size(-1)))).all()):
            raise ValueError("FrozenLigerHead received an out-of-vocabulary target")
        token_count = int(valid.sum().item())
        reduction = "mean" if denominator is None else "sum"
        losses, accuracies, entropies = [], [], []
        for rows in _logit_tiles(raw):
            logits = softcap(raw[rows].float()).requires_grad_()
            labels = targets[rows]
            losses.append(_cross_entropy_tile(logits, labels, token_count, reduction))
            # The SFT metrics see the same buffer after Liger's in-place gradient write.
            mask = valid[rows]
            accuracies.append(((logits.argmax(dim=-1) == labels) & mask).sum())
            entropies.append(entropy_from_logits(logits) * mask)
        loss = torch.cat(losses).sum()
        if denominator is not None:
            loss = loss / denominator
        correct = torch.stack(accuracies).sum()
        entropy = torch.cat(entropies).view(shifted.shape)[:, :-1].sum()
        ctx.save_for_backward(raw, weight, targets)
        ctx.input_shape = hidden.shape
        ctx.denominator = denominator
        ctx.softcap = softcap
        ctx.token_count = token_count
        ctx.reduction = reduction
        ctx.mark_non_differentiable(correct, entropy)
        return loss, correct, entropy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss, _grad_correct, _grad_entropy):
        raw, weight, targets = ctx.saved_tensors
        dlogits = torch.empty_like(raw)
        for rows in _logit_tiles(raw):
            with torch.enable_grad():
                projected = raw[rows].detach().requires_grad_()
                logits = ctx.softcap(projected.float())
                _cross_entropy_tile(logits, targets[rows], ctx.token_count, ctx.reduction)
                scale = grad_loss if ctx.denominator is None else grad_loss / ctx.denominator
                capped_gradient = cross_entropy_backward(logits.detach(), scale)
                (gradient,) = torch.autograd.grad(logits, projected, grad_outputs=capped_gradient)
            dlogits[rows].copy_(gradient)
        return torch.mm(dlogits, weight).view(ctx.input_shape), None, None, None, None
