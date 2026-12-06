#!/usr/bin/env python
"""Check native-mean CE math and Glimmer's pressure-aware model loss dispatch."""

from unittest.mock import patch

import torch
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.kernels.tiled_cross_entropy import TiledCrossEntropy, resolve_cross_entropy_tile_rows
from halo.models.families import muse_glimmer
from tests.common.harness import gpu_test_main
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model


def _compare_tensors(base, head):
    torch.testing.assert_close(base, head, atol=0, rtol=0, equal_nan=True)


def _check_loss(device):
    vocab = 202048
    logits = torch.randn((49, vocab), device=device, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(vocab, (49,), device=device)
    targets[11:22] = -100
    ignore_all = torch.full_like(targets, -100)
    for labels in (targets, ignore_all):
        for tile_rows in (1, 11, 24):
            stock = ForCausalLMLoss(logits, None, vocab, shift_labels=labels)
            tiled = TiledCrossEntropy.apply(logits, labels, -100, tile_rows)
            _compare_tensors(stock, tiled)
            for scale in (0.5, 1.7):
                upstream = logits.new_tensor(scale, dtype=torch.float32)
                stock_grad = torch.autograd.grad(stock, logits, upstream, retain_graph=True)[0]
                tiled_grad = torch.autograd.grad(tiled, logits, upstream, retain_graph=True)[0]
                assert torch.equal(stock_grad.view(torch.int16), tiled_grad.view(torch.int16))


def _check_model(device):
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device=device, dtype=torch.bfloat16).train()
    vocab = model.config.text_config.vocab_size
    inputs = torch.randint(vocab, (2, 37), device=device)
    labels = inputs.clone()
    labels[:, 2:18] = -100
    state_keys = set(model.state_dict())
    expected = model(input_ids=inputs, labels=labels, use_cache=False)
    expected_grad = torch.autograd.grad(expected.loss, expected.logits)[0]
    assert model.loss_function is ForCausalLMLoss
    muse_glimmer.install_muse_glimmer_tiled_cross_entropy(model)
    assert set(model.state_dict()) == state_keys
    bounded_bytes = expected.logits.nbytes + 7 * vocab * torch.float32.itemsize * 4
    assert resolve_cross_entropy_tile_rows(expected.logits, bounded_bytes) == 7
    for available_bytes, expected_dispatch in ((bounded_bytes, 1), (2**50, 0)):
        with (
            patch.object(muse_glimmer, "_available_torch_cuda_bytes", return_value=available_bytes),
            patch.object(TiledCrossEntropy, "apply", wraps=TiledCrossEntropy.apply) as dispatch,
        ):
            found = model(input_ids=inputs, labels=labels, use_cache=False)
            found_grad = torch.autograd.grad(found.loss, found.logits)[0]
            assert dispatch.call_count == expected_dispatch
        _compare_tensors(expected.logits, found.logits)
        _compare_tensors(expected.loss, found.loss)
        assert torch.equal(expected_grad.view(torch.int16), found_grad.view(torch.int16))

    model.eval()
    with patch.object(muse_glimmer, "_available_torch_cuda_bytes") as pressure:
        model(input_ids=inputs, labels=labels, use_cache=False)
        pressure.assert_not_called()

    custom = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
    custom_loss = custom.loss_function = torch.nn.functional.cross_entropy
    muse_glimmer.install_muse_glimmer_tiled_cross_entropy(custom)
    assert custom.loss_function is custom_loss


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_tiled_cross_entropy", partial_state=False)
def run(ctx):
    ctx.broadcast_seed()
    _check_loss(ctx.device)
    _check_model(ctx.device)
    return {"checks": {"native_loss_and_bf16_gradient": True, "gated_model_dispatch": True}}


if __name__ == "__main__":
    run()
