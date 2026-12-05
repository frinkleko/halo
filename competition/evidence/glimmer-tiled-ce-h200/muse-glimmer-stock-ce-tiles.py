"""Bound Torch CE memory while retaining its row losses and global selected-score reduction."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

IGNORE_INDEX = -100


class TiledTorchLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, denominator, rows):
        per_row_loss = torch.empty_like(labels, dtype=torch.float32)
        for start in range(0, logits.size(0), rows):
            stop = start + rows
            local = F.cross_entropy(logits[start:stop].float(), labels[start:stop], reduction="none")
            per_row_loss[start:stop].copy_(local)
        # Use the original NLL sum kernel and ignored-row layout for the global reduction.
        selected = torch.zeros_like(labels).masked_fill_(labels == IGNORE_INDEX, IGNORE_INDEX)
        reduction = "mean" if denominator is None else "sum"
        reduced = F.nll_loss(-per_row_loss.unsqueeze(1), selected, reduction=reduction, ignore_index=IGNORE_INDEX)
        ctx.rows = rows
        gradient_denominator = labels.ne(IGNORE_INDEX).sum() if denominator is None else denominator
        ctx.save_for_backward(logits, labels, gradient_denominator)
        return reduced if denominator is None else reduced / denominator

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        logits, labels, denominator = ctx.saved_tensors
        output = torch.empty_like(logits)
        loss_grad = upstream / denominator
        for start in range(0, logits.size(0), ctx.rows):
            stop = start + ctx.rows
            with torch.enable_grad():
                local = logits[start:stop].detach().float().requires_grad_()
                loss = F.cross_entropy(local, labels[start:stop], reduction="sum", ignore_index=IGNORE_INDEX)
            (local_grad,) = torch.autograd.grad(loss, local, loss_grad)
            output[start:stop].copy_(local_grad)
            del local_grad, local, loss
        return output, None, None, None


def stock(logits, labels, denominator, _rows):
    return ForCausalLMLoss(logits, None, logits.shape[-1], num_items_in_batch=denominator, shift_labels=labels)


def run(loss_fn, logits, labels, denominator, rows, scale):
    loss = loss_fn(logits, labels, denominator, rows)
    (gradient,) = torch.autograd.grad(loss, logits, scale)
    return loss.detach(), gradient


def validate(logits, labels, rows):
    checks = []
    for scale, offset in ((1.0, 0), (0.5, 17), (1.7, -11), (256.0, 512), (1.0, None), (1.7, None)):
        denominator = None if offset is None else labels.ne(IGNORE_INDEX).sum() + offset
        upstream = torch.tensor(scale, device=logits.device, dtype=torch.float32)
        base = run(stock, logits, labels, denominator, rows, upstream)
        bounded = run(TiledTorchLoss.apply, logits, labels, denominator, rows, upstream)
        checks.append(
            {
                "upstream": scale,
                "denominator": None if denominator is None else int(denominator),
                "loss_bitwise": torch.equal(base[0].view(torch.int32), bounded[0].view(torch.int32)),
                "loss_max_abs": float((base[0] - bounded[0]).abs()),
                "gradient_bitwise": torch.equal(base[1].view(torch.int16), bounded[1].view(torch.int16)),
            }
        )
        del base, bounded
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--vocab", type=int, default=202048)
    parser.add_argument("--tile", type=int, default=1024)
    parser.add_argument("--mode", choices=("stock", "bounded"), default="stock")
    parser.add_argument("--native-mean", action="store_true")
    args = parser.parse_args()
    generator = torch.Generator(device="cuda").manual_seed(51283)
    logits = torch.randn((args.tokens, args.vocab), dtype=torch.bfloat16, device="cuda", generator=generator)
    logits.requires_grad_()
    labels = torch.randint(args.vocab, (args.tokens,), device="cuda", generator=generator)
    labels[::4] = IGNORE_INDEX
    labels[args.tile : args.tile * 2] = IGNORE_INDEX
    labels[-1] = IGNORE_INDEX
    checks = validate(logits, labels, args.tile)

    operation = stock if args.mode == "stock" else TiledTorchLoss.apply
    denominator = None if args.native_mean else labels.ne(IGNORE_INDEX).sum()
    upstream = torch.tensor(1.0, device=logits.device)
    for _ in range(2):
        run(operation, logits, labels, denominator, args.tile, upstream)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.Event(enable_timing=True)
    finish = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(7):
        start.record()
        run(operation, logits, labels, denominator, args.tile, upstream)
        finish.record()
        finish.synchronize()
        samples.append(start.elapsed_time(finish))
    args.output.write_text(
        json.dumps(
            {
                "forward_backward_gpu_ms": statistics.median(samples),
                "samples_ms": samples,
                "incremental_peak_allocated_bytes": torch.cuda.max_memory_allocated() - initial,
                "checks": checks,
                "exact": int(all(case["loss_bitwise"] and case["gradient_bitwise"] for case in checks)),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
