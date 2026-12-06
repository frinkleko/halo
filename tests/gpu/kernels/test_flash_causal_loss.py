#!/usr/bin/env python
"""Check wide causal CE memory, loss, and immutable logits."""

import pytest
import torch
from transformers.loss import loss_utils

import halo.model_loading.liger.causal_loss as causal_loss
from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy
from tests.common.harness import gpu_test_main


def _measure(loss_function, logits, labels, **kwargs):
    logits = logits.detach().clone().requires_grad_()
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()
    torch.cuda.reset_peak_memory_stats()
    value = loss_function(logits, labels, vocab_size=logits.size(-1), **kwargs)
    (gradient,) = torch.autograd.grad(value * 0.37, logits)
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()
    peaks = {
        key: after[f"{key}_bytes.all.peak"] - before[f"{key}_bytes.all.current"]
        for key in ("allocated", "requested")
    }
    return value.detach(), gradient, logits.detach(), peaks


def _verify_row_scratch(logits, peaks):
    # One source-dtype gradient, plus per-row labels, masks, loss/LSE/z-loss, and gradient scale.
    # Requested bytes exclude allocator rounding. Allow 64 bytes per row and fixed scalar reduction scratch.
    rows = logits.numel() // logits.size(-1)
    limit = logits.nbytes + 64 * rows + 4096
    assert logits.nbytes <= peaks["requested"] <= limit, (peaks, limit)


@gpu_test_main(exact_world_size=1, prefix="flash_causal_loss")
def run(ctx):
    ctx.broadcast_seed()
    assert causal_loss.FlashCrossEntropyLoss is not None
    patch_loss_utils_cross_entropy()
    reference = loss_utils.ForCausalLMLoss
    candidate = loss_utils.LOSS_MAPPING["ForCausalLM"]
    logits = torch.randn((2, 29, 251), dtype=torch.bfloat16, device=ctx.device)
    labels = torch.randint(logits.size(-1), logits.shape[:-1], device=ctx.device)
    labels[:, ::3] = -100
    masked = torch.full_like(labels, -100)
    shifted = torch.empty_like(labels)
    shifted[:, :-1] = labels[:, 1:]
    shifted[:, -1] = -100
    cases = (
        (labels, {}),
        (labels, {"num_items_in_batch": 121}),
        (None, {"shift_labels": shifted, "num_items_in_batch": torch.tensor(121)}),
        (masked, {}),
        (masked, {"num_items_in_batch": 0}),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(causal_loss, "logit_chunk_rows", lambda _vocab_size: 16)
        for target, kwargs in cases:
            wanted, wanted_grad, _, _ = _measure(reference, logits, target, **kwargs)
            got, got_grad, unchanged, _ = _measure(candidate, logits, target, **kwargs)
            torch.testing.assert_close(got, wanted, rtol=2e-6, atol=2e-6, equal_nan=True)
            torch.testing.assert_close(got_grad, wanted_grad, rtol=8e-3, atol=1e-8, equal_nan=True)
            assert torch.equal(unchanged, logits)
        strided_logits = logits.flatten(0, 1).t()
        strided_rows = torch.zeros((strided_logits.size(0), 2), dtype=torch.long, device=ctx.device)[:, 1]
        assert not strided_logits.is_contiguous() and not strided_rows.is_contiguous()
        fallback = {"shift_labels": strided_rows}
        wanted, wanted_grad, _, _ = _measure(reference, strided_logits, None, **fallback)
        got, got_grad, unchanged, _ = _measure(candidate, strided_logits, None, **fallback)
        torch.testing.assert_close(got, wanted, rtol=0, atol=0)
        torch.testing.assert_close(got_grad, wanted_grad, rtol=0, atol=0)
        assert torch.equal(unchanged, strided_logits)
        strided_shift = shifted.unsqueeze(-1).repeat(1, 1, 2)[..., 0]
        assert not strided_shift.is_contiguous()
        wanted, wanted_grad, _, _ = _measure(reference, logits, None, shift_labels=strided_shift)
        got, got_grad, _, _ = _measure(candidate, logits, None, shift_labels=strided_shift)
        torch.testing.assert_close(got, wanted, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(got_grad, wanted_grad, rtol=8e-3, atol=1e-8)
        invalid = labels.clone()
        invalid[-1, -1] = logits.size(-1)
        with pytest.raises(AssertionError, match="out of bounds"):
            _measure(candidate, logits, invalid)
        nonfinite_logits = logits.clone()
        nonfinite_logits[0, 0] = float("nan")
        first_ignored = shifted.clone()
        first_ignored[0, 0] = -100
        wanted, wanted_grad, _, _ = _measure(reference, nonfinite_logits, None, shift_labels=first_ignored)
        got, got_grad, unchanged, _ = _measure(candidate, nonfinite_logits, None, shift_labels=first_ignored)
        torch.testing.assert_close(got, wanted, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(got_grad, wanted_grad, rtol=8e-3, atol=1e-8)
        torch.testing.assert_close(unchanged, nonfinite_logits, rtol=0, atol=0, equal_nan=True)

    wide_logits = torch.randn((1, 2048, 151936), dtype=torch.bfloat16, device=ctx.device)
    wide_labels = torch.randint(wide_logits.size(-1), wide_logits.shape[:-1], device=ctx.device)
    wide_labels[:, 1024:] = -100
    expected, expected_grad, _, original_peak = _measure(reference, wide_logits, wide_labels, num_items_in_batch=1024)
    actual, actual_grad, unchanged_logits, bounded_peak = _measure(
        candidate, wide_logits, wide_labels, num_items_in_batch=1024
    )
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=8e-3, atol=1e-8)
    assert torch.equal(unchanged_logits, wide_logits)
    _verify_row_scratch(wide_logits, bounded_peak)
    assert bounded_peak["allocated"] < original_peak["allocated"], (bounded_peak, original_peak)

    capacity_logits = torch.zeros((1, 16384, wide_logits.size(-1)), dtype=torch.bfloat16, device=ctx.device)
    capacity_labels = torch.zeros(capacity_logits.shape[:-1], dtype=torch.long, device=ctx.device)
    loss, gradient, original, capacity_peak = _measure(candidate, capacity_logits, capacity_labels)
    expected_mean = torch.full_like(loss, capacity_logits.size(-1)).log()
    torch.testing.assert_close(loss, expected_mean, rtol=2e-6, atol=2e-6)
    assert torch.count_nonzero(original) == 0
    assert torch.count_nonzero(gradient[:, -1]) == 0
    _verify_row_scratch(capacity_logits, capacity_peak)
    return {
        "checks": {"loss_and_gradient": True, "preserves_logits": True, "no_fp32_scratch_plane": True},
        "metrics": {
            "original_peak_bytes": original_peak["allocated"],
            "bounded_peak_bytes": bounded_peak["allocated"],
            "capacity_peak_bytes": capacity_peak["allocated"],
            "original_peak_requested_bytes": original_peak["requested"],
            "bounded_peak_requested_bytes": bounded_peak["requested"],
            "capacity_peak_requested_bytes": capacity_peak["requested"],
        },
    }


if __name__ == "__main__":
    run()
