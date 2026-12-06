"""Run wide causal cross-entropy without an fp32 logits plane."""

import torch
import torch.nn.functional as F
from torch import nn
from torch.autograd.function import once_differentiable
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows
from halo.models.kernel_warmups import register_kernel_warmup

try:
    from flash_attn.ops.triton.cross_entropy import CrossEntropyLoss as FlashCrossEntropyLoss
except ImportError:
    FlashCrossEntropyLoss = None

_TRANSFORMERS_CAUSAL_LOSS = loss_utils.ForCausalLMLoss


class _CausalCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return FlashCrossEntropyLoss.forward(ctx, logits, labels, ignore_index=LABEL_IGNORE_INDEX)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_losses: torch.Tensor, grad_z_losses: torch.Tensor) -> tuple[torch.Tensor, None]:
        _, _, labels = ctx.saved_tensors
        gradient, *_ = FlashCrossEntropyLoss.backward(ctx, grad_losses, grad_z_losses)
        # Ignored rows have a zero derivative even when their logits are non-finite.
        ignored_gradient = (grad_losses * 0.0).to(gradient.dtype)
        torch.where(labels[:, None] == LABEL_IGNORE_INDEX, ignored_gradient[:, None], gradient, out=gradient)
        return gradient, None


def _flash_ce(logits: torch.Tensor, targets: torch.Tensor, normalizer: int | torch.Tensor | None) -> torch.Tensor:
    mask = targets.ne(LABEL_IGNORE_INDEX)
    bounds = targets.ge(0) & targets.lt(logits.size(-1))
    if not torch.all(bounds | ~mask):
        raise AssertionError("Target is out of bounds")
    losses, _ = _CausalCrossEntropy.apply(logits, targets)
    if normalizer is None:
        return (losses / mask.sum().clamp_min(1)).sum()
    if isinstance(normalizer, torch.Tensor):
        normalizer = normalizer.to(losses.device)
    return losses.sum() / normalizer


def flash_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor | None,
    vocab_size: int,
    num_items_in_batch: int | torch.Tensor | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    shift_labels: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Keep the original logits and score large causal cross-entropy in fp32 inside the kernel."""
    targets = labels if shift_labels is None else shift_labels
    if (
        FlashCrossEntropyLoss is None
        or type(logits) is not torch.Tensor
        or not logits.is_cuda
        or logits.dtype not in (torch.bfloat16, torch.float16)
        or logits.ndim not in (2, 3)
        or not logits.is_contiguous()
        or logits.size(-1) != vocab_size
        or logits.numel() <= logit_chunk_rows(vocab_size) * vocab_size
        or ignore_index != LABEL_IGNORE_INDEX
        or targets is None
        or targets.numel() != logits.numel() // vocab_size
        or targets.dtype != torch.long
    ):
        return _TRANSFORMERS_CAUSAL_LOSS(
            logits,
            labels,
            vocab_size,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            shift_labels=shift_labels,
            **kwargs,
        )
    if shift_labels is None:
        targets = F.pad(targets, (0, 1), value=ignore_index)[..., 1:].contiguous()
    targets = targets.view(-1).to(device=logits.device, copy=True, memory_format=torch.contiguous_format)
    return _flash_ce(logits.view(-1, vocab_size), targets, num_items_in_batch)


def _warm_causal_loss(model: nn.Module) -> None:
    if FlashCrossEntropyLoss is None or getattr(model, "loss_function", None) is not flash_causal_lm_loss:
        return
    head = model.get_output_embeddings()
    weight = getattr(head, "weight", None)
    if weight is None or not weight.is_cuda or weight.dtype not in (torch.bfloat16, torch.float16):
        return
    with torch.cuda.device(weight.device):
        logits = weight.new_zeros((2, weight.size(0)), requires_grad=True)
        labels = torch.zeros(2, dtype=torch.long, device=weight.device)
        torch.autograd.grad(_flash_ce(logits, labels, None), logits)


def patch_causal_loss_mapping() -> None:
    """Route Transformers' default causal-LM entry through the wide-logits path."""
    loss_utils.LOSS_MAPPING["ForCausalLM"] = flash_causal_lm_loss
    register_kernel_warmup(_warm_causal_loss)
