"""Compare the tiled frozen head with the pinned native Liger loss and metrics."""

from unittest.mock import patch

import torch
from torch.nn import functional as F
from trl.trainer.utils import entropy_from_logits

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, shift_labels_left
from halo.model_loading.liger import frozen_head
from halo.model_loading.liger.cross_entropy import liger_cross_entropy
from tests.common.harness import gpu_test_main


def _softcap(logits):
    return (logits / 30.0).tanh() * 30.0


def _native_head(hidden, weight, shifted, denominator):
    logits = _softcap(F.linear(hidden, weight).float())
    reduction = "mean" if denominator is None else "sum"
    loss = liger_cross_entropy(logits.flatten(0, 1), shifted.flatten(), reduction=reduction)
    if denominator is not None:
        loss = loss / denominator
    with torch.no_grad():
        logits, targets = logits[:, :-1], shifted[:, :-1]
        mask = targets.ne(LABEL_IGNORE_INDEX)
        correct = ((logits.argmax(dim=-1) == targets) & mask).sum()
        entropy = (entropy_from_logits(logits) * mask).sum()
    return loss, correct, entropy


@gpu_test_main(exact_world_size=1)
def run(ctx):
    ctx.broadcast_seed()
    vocab = 200_058
    hidden = torch.randn(2, 23, 64, dtype=torch.bfloat16, device=ctx.device, requires_grad=True)
    weight = torch.randn(vocab, hidden.size(-1), dtype=hidden.dtype, device=ctx.device)
    labels = torch.randint(vocab, hidden.shape[:-1], device=ctx.device)
    labels[0, :12] = LABEL_IGNORE_INDEX
    labels[:, 17] = LABEL_IGNORE_INDEX
    shifted = shift_labels_left(labels)
    grad_scale = torch.tensor(0.8125, device=ctx.device)
    checks = {}

    for case, denominator in (("mean", None), ("sum", torch.tensor(57, device=ctx.device))):
        reference = _native_head(hidden, weight, shifted, denominator)
        (reference_grad,) = torch.autograd.grad(reference[0], hidden, grad_outputs=grad_scale)
        with patch.object(frozen_head, "_FP32_TILE_BYTES", 7 * vocab * torch.float32.itemsize):
            bounded = frozen_head.FrozenLigerHead.apply(hidden, weight, shifted, denominator, _softcap)
            (bounded_grad,) = torch.autograd.grad(bounded[0], hidden, grad_outputs=grad_scale)
        checks[f"{case}_loss_accuracy_entropy"] = (
            torch.equal(reference[0].view(torch.int32), bounded[0].view(torch.int32))
            and torch.equal(reference[1], bounded[1])
            and torch.equal(reference[2].view(torch.int32), bounded[2].view(torch.int32))
        )
        checks[f"{case}_hidden_gradient"] = torch.equal(
            reference_grad.view(torch.int16), bounded_grad.view(torch.int16)
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
