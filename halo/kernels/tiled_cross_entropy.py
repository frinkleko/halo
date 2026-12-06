"""Bound the FP32 workspace for mean CUDA cross-entropy on BF16 logits."""

import torch
import torch.nn.functional as F

# The full Torch loss peaks at three FP32 planes. Tile replay retains its cast input,
# log-softmax and two gradient workspaces beside the full BF16 input gradient.
_FULL_WORKSPACE_PLANES = 3
_TILE_WORKSPACE_PLANES = 4
_MAX_TILE_WORKSPACE_BYTES = 3 * 2**30


def resolve_cross_entropy_tile_rows(logits: torch.Tensor, available_bytes: int) -> int:
    """Return a bounded tile row count, or zero when the full loss fits or neither path fits."""
    width = logits.size(-1)
    rows = logits.numel() // width
    fp32_row_bytes = width * torch.float32.itemsize
    if rows <= 1 or rows * fp32_row_bytes * _FULL_WORKSPACE_PLANES <= available_bytes:
        return 0
    workspace = min(_MAX_TILE_WORKSPACE_BYTES, available_bytes - logits.nbytes)
    return max(0, min(rows - 1, workspace // (fp32_row_bytes * _TILE_WORKSPACE_PLANES)))


class TiledCrossEntropy(torch.autograd.Function):
    """Recompute each row tile in backward and preserve the native global mean."""

    @staticmethod
    def forward(ctx, logits, targets, ignore_index, tile_rows):
        row_losses = logits.new_empty(targets.shape, dtype=torch.float32)
        for start in range(0, logits.size(0), tile_rows):
            stop = start + tile_rows
            row_losses[start:stop] = F.cross_entropy(
                logits[start:stop].float(), targets[start:stop], ignore_index=ignore_index, reduction="none"
            )
        # Use Torch's global NLL reduction in the original row order.
        reduced_targets = torch.zeros_like(targets).masked_fill_(targets == ignore_index, ignore_index)
        denominator = targets.ne(ignore_index).sum()
        ctx.save_for_backward(logits, targets, denominator)
        ctx.ignore_index = ignore_index
        ctx.tile_rows = tile_rows
        return F.nll_loss(-row_losses[:, None], reduced_targets, ignore_index=ignore_index, reduction="mean")

    @staticmethod
    def backward(ctx, upstream):
        logits, targets, denominator = ctx.saved_tensors
        output = torch.empty_like(logits)
        loss_grad = upstream / denominator
        create_graph = torch.is_grad_enabled()
        for start in range(0, logits.size(0), ctx.tile_rows):
            stop = start + ctx.tile_rows
            with torch.enable_grad():
                tile = logits[start:stop]
                tile = tile.float() if create_graph else tile.detach().float().requires_grad_()
                loss = F.cross_entropy(tile, targets[start:stop], ignore_index=ctx.ignore_index, reduction="sum")
            (tile_gradient,) = torch.autograd.grad(loss, tile, loss_grad, create_graph=create_graph)
            output[start:stop].copy_(tile_gradient)
            del tile_gradient, tile, loss
        return output, None, None, None
