"""Compare the pinned causal loss with the same Liger operations over bounded FP32 tiles."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, logit_chunk_rows
from halo.model_loading.liger.cross_entropy import (
    liger_cross_entropy,
    patch_loss_utils_cross_entropy,
)


class TiledCausalLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets, normalizer):
        tile = logit_chunk_rows(logits.size(1))
        losses = torch.empty_like(targets, dtype=torch.float32)
        for start in range(0, logits.size(0), tile):
            stop = start + tile
            losses[start:stop] = liger_cross_entropy(
                logits[start:stop].float(), targets[start:stop], reduction="none"
            )
        ctx.save_for_backward(logits, targets, normalizer)
        ctx.tile = tile
        return losses.sum() / normalizer

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        logits, targets, normalizer = ctx.saved_tensors
        grad = torch.empty_like(logits)
        per_token_scale = upstream / normalizer
        for start in range(0, logits.size(0), ctx.tile):
            stop = start + ctx.tile
            with torch.enable_grad():
                local = logits[start:stop].detach().float().requires_grad_()
                summed = liger_cross_entropy(
                    local, targets[start:stop], reduction="sum"
                )
            (local_grad,) = torch.autograd.grad(summed, local, per_token_scale)
            grad[start:stop].copy_(local_grad)
            del local, summed, local_grad
        return grad, None, None


def tiled_causal_lm_loss(
    logits,
    labels,
    vocab_size,
    num_items_in_batch=None,
    ignore_index=LABEL_IGNORE_INDEX,
    shift_labels=None,
    **kwargs,
):
    targets = labels if shift_labels is None else shift_labels
    if (
        num_items_in_batch is None
        or ignore_index != LABEL_IGNORE_INDEX
        or not logits.is_cuda
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
        or logits.size(-1) != vocab_size
        or logits.numel() <= logit_chunk_rows(vocab_size) * vocab_size
        or targets is None
        or targets.numel() != logits.numel() // vocab_size
        or targets.dtype != torch.long
    ):
        return ForCausalLMLoss(
            logits,
            labels,
            vocab_size,
            num_items_in_batch,
            ignore_index,
            shift_labels=shift_labels,
            **kwargs,
        )
    if shift_labels is None:
        targets = F.pad(targets, (0, 1), value=ignore_index)[..., 1:]
    normalizer = torch.as_tensor(
        num_items_in_batch, device=logits.device, dtype=torch.float32
    )
    return TiledCausalLoss.apply(
        logits.view(-1, vocab_size), targets.to(logits.device).reshape(-1), normalizer
    )


def run_loss(loss_fn, source, targets, normalizer, scale):
    logits = source.detach().requires_grad_()
    loss = loss_fn(
        logits,
        None,
        logits.size(-1),
        num_items_in_batch=normalizer,
        shift_labels=targets,
    )
    (gradient,) = torch.autograd.grad(loss, logits, scale)
    return loss.detach(), gradient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--mode", choices=("stock", "tiled"), default="stock")
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()
    patch_loss_utils_cross_entropy()
    tiled = tiled_causal_lm_loss
    if args.production:
        from halo.model_loading.liger.cross_entropy import install_tiled_causal_loss

        model = torch.nn.Module()
        model.loss_function = ForCausalLMLoss
        install_tiled_causal_loss(model)
        tiled = model.loss_function
    generator = torch.Generator(device="cuda").manual_seed(775)
    vocab = 131072
    logits = torch.randn(
        (args.rows, vocab), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    targets = torch.randint(vocab, (args.rows,), device="cuda", generator=generator)
    targets[::3] = LABEL_IGNORE_INDEX
    normalizer = torch.tensor(args.rows + 11, device="cuda")
    scale = torch.tensor(0.875, device="cuda")
    baseline_loss, baseline_grad = run_loss(
        ForCausalLMLoss, logits, targets, normalizer, scale
    )
    candidate_loss, candidate_grad = run_loss(
        tiled, logits, targets, normalizer, scale
    )
    delta = int(
        (baseline_grad.view(torch.int16) != candidate_grad.view(torch.int16)).sum()
    )
    exact_loss = bool(
        baseline_loss.view(torch.int32).equal(candidate_loss.view(torch.int32))
    )
    del baseline_grad, candidate_grad

    fn = tiled if args.mode == "tiled" else ForCausalLMLoss
    torch.cuda.synchronize()
    base_memory = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    samples = []
    for _ in range(5):
        start.record()
        run_loss(fn, logits, targets, normalizer, scale)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    args.output.write_text(
        json.dumps(
            {
                "fwd_bwd_ms": statistics.median(samples),
                "samples_ms": samples,
                "peak_increment_bytes": torch.cuda.max_memory_allocated() - base_memory,
                "baseline_loss": float(baseline_loss),
                "candidate_loss": float(candidate_loss),
                "differing_gradient_elements": delta,
                "correctness_pass": int(exact_loss and delta == 0),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
