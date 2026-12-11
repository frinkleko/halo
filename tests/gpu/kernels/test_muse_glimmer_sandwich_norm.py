#!/usr/bin/env python
"""Exercise the frozen Glimmer sandwich norm through checkpointed decoder LoRA."""

from copy import deepcopy
from functools import partial
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import MuseGlimmerTextConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextDecoderLayer,
)

import halo.kernels.frozen_sandwich_norm as frozen_norm_kernels
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.families import muse_glimmer
from tests.common.harness import gpu_test_main, record_check


def _compare(expected, actual, *, exact=False):
    if exact:
        assert torch.equal(expected, actual)
        return 0.0
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.003)
    wanted = expected.float()
    relative_l2 = float((actual.float() - wanted).norm() / wanted.norm().clamp_min(1e-12))
    assert relative_l2 < 2e-4, relative_l2
    return relative_l2


def _exercise_exact_pair(device, width):
    torch.manual_seed(42131)
    post, pre = (
        MuseGlimmerTextCenteredRMSNorm(width).to(device=device, dtype=torch.bfloat16).requires_grad_(False)
        for _ in range(2)
    )
    for norm in (post, pre):
        norm.weight.copy_(torch.randn_like(norm.weight) * 0.17)
    values, residual = (
        torch.randn((142, width), dtype=torch.bfloat16, device=device, requires_grad=True) for _ in range(2)
    )
    summed = residual + post(values)
    expected = summed, pre(summed)
    actual = muse_glimmer.frozen_sandwich_norm(values, residual, post.weight, pre.weight, post.eps, pre.eps)
    dy = torch.randn_like(summed), (summed.detach().float() / (1.0 + pre.weight.float())).bfloat16()
    expected_grads = torch.autograd.grad(expected, (values, residual), dy)
    actual_grads = torch.autograd.grad(actual, (values, residual), dy)
    for a, b in zip((*expected, *expected_grads), (*actual, *actual_grads), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def _exercise_exact_norm(device, width, add_residual):
    torch.manual_seed(71511)
    norm = MuseGlimmerTextCenteredRMSNorm(width).to(device=device, dtype=torch.bfloat16).requires_grad_(False)
    norm.weight.copy_(torch.randn_like(norm.weight) * 0.17)
    values, residual = (
        torch.randn((142, width), dtype=torch.bfloat16, device=device, requires_grad=True) for _ in range(2)
    )
    if add_residual:
        expected = residual + norm(values)
        actual = muse_glimmer.frozen_residual_norm(values, residual, norm.weight, norm.eps)
    else:
        expected = norm(values)
        actual = muse_glimmer.frozen_centered_norm(values, norm.weight, norm.eps)
    inputs = (values, residual) if add_residual else (values,)
    dy = (values.detach().float() / (1.0 + norm.weight.float())).bfloat16()
    expected_grads = torch.autograd.grad(expected, inputs, dy)
    actual_grads = torch.autograd.grad(actual, inputs, dy)
    for want, got in zip((expected, *expected_grads), (actual, *actual_grads), strict=True):
        assert torch.equal(want.view(torch.int16), got.view(torch.int16))


def _pinned_reduction_runtime():
    return (
        str(torch.__version__) == "2.11.0+cu130"
        and torch.version.git_version == "70d99e998b4955e0049d13a98d77ae1b14db1f45"
        and torch.cuda.memory.get_allocator_backend() == "native"
    )


def _check_ordered_reduction_warmup(device):
    apply = frozen_norm_kernels._apply_ordered_reduction
    with patch.object(frozen_norm_kernels, "_apply_ordered_reduction", wraps=apply) as reduction:
        frozen_norm_kernels.warm_frozen_sandwich_norm(device, 6656, 1e-6, 1e-6)
    expected = [((16, 6656), True), ((16, 6656), False)] if _pinned_reduction_runtime() else []
    assert [(tuple(call.args[0].shape), call.kwargs["square"]) for call in reduction.call_args_list] == expected


def _exercise_ordered_reduction(device, rows, reentrant):
    torch.manual_seed(6656)
    norm = MuseGlimmerTextCenteredRMSNorm(6656).to(device=device, dtype=torch.bfloat16).requires_grad_(False)
    norm.weight.copy_(torch.randn_like(norm.weight) * 0.17)
    values, residual = (torch.randn((rows, 6656), dtype=torch.bfloat16, device=device) for _ in range(2))
    dy = (values.float() / (1.0 + norm.weight.float())).bfloat16()

    def run(forward):
        inputs = tuple(tensor.detach().requires_grad_() for tensor in (values, residual))
        output = checkpoint(forward, *inputs, use_reentrant=True) if reentrant else forward(*inputs)
        output.backward(dy)
        return output.detach(), *(tensor.grad for tensor in inputs)

    expected = run(lambda inp, res: res + norm(inp))
    apply_reduce = frozen_norm_kernels._apply_ordered_reduction
    apply_pointwise = frozen_norm_kernels._apply_pointwise
    with (
        patch.object(frozen_norm_kernels, "_apply_ordered_reduction", wraps=apply_reduce) as reduction,
        patch.object(frozen_norm_kernels, "_apply_pointwise", wraps=apply_pointwise) as pointwise,
    ):
        actual = run(lambda inp, res: muse_glimmer.frozen_residual_norm(inp, res, norm.weight, norm.eps))
    for want, got in zip(expected, actual, strict=True):
        assert torch.equal(want.view(torch.int16), got.view(torch.int16))
    forwards = 2 if reentrant else 1
    fused = rows >= 16 and _pinned_reduction_runtime()
    assert [call.kwargs["square"] for call in reduction.call_args_list] == (
        [True] * forwards + [False] if fused else []
    )
    stock_reductions = [call.args[-1] for call in pointwise.call_args_list if call.args[-1] in ("square", "inner")]
    assert stock_reductions == ([] if fused else ["square"] * forwards + ["inner"])


def _exercise(device, metrics, layer_idx, reentrant, freeze, train_tail, train_input):
    torch.manual_seed(33749)
    config = MuseGlimmerTextConfig(
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        sliding_window=31,
        layer_types=["sliding_attention", "full_attention"],
    )
    config._attn_implementation = "sdpa"
    base = MuseGlimmerTextDecoderLayer(config, layer_idx).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for norm in (base.input_layernorm, base.post_attention_layernorm, base.pre_feedforward_layernorm):
            norm.weight.copy_(torch.randn_like(norm.weight) * 0.17)
    candidate = deepcopy(base)
    for layer in (base, candidate):
        finalize_loaded_model(layer)
        assert layer._halo_fused_sandwich_norm
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=reentrant)
    base._halo_fused_sandwich_norm = False
    assert set(base.state_dict()) == set(candidate.state_dict())
    adapters = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        init_lora_weights=False,
    )
    stock = get_peft_model(base, adapters)
    optimized = get_peft_model(candidate, adapters)
    optimized.load_state_dict(stock.state_dict())
    if not freeze:
        for layer in (base, candidate):
            layer.post_attention_layernorm.weight.requires_grad_(True)
    if train_tail:
        for layer in (base, candidate):
            layer.post_feedforward_layernorm.weight.requires_grad_(True)
    if train_input:
        for layer in (base, candidate):
            layer.input_layernorm.weight.requires_grad_(True)
    index = torch.arange(71, device=device)
    offsets = index[:, None] - index[None, :]
    allowed = (index[:, None] // 35 == index[None, :] // 35) & (offsets >= 0)
    if layer_idx == 0:
        allowed &= offsets < 31
    mask = torch.zeros_like(allowed, dtype=torch.bfloat16).masked_fill_(~allowed, float("-inf"))[None, None]
    phase = (index % 35).float()[:, None] * torch.logspace(0, -4, 64, device=device)[None, :]
    phase = torch.cat((phase, phase), dim=-1)[None].expand(2, -1, -1)
    rotary = (phase.cos().bfloat16(), phase.sin().bfloat16()) if layer_idx == 0 else None
    hidden = torch.randn((2, len(index), 512), dtype=torch.bfloat16, device=device, requires_grad=True)
    upstream = torch.randn_like(hidden)
    outputs, gradients = [], []
    with (
        patch.object(muse_glimmer, "frozen_sandwich_norm", wraps=muse_glimmer.frozen_sandwich_norm) as operation,
        patch.object(muse_glimmer, "frozen_residual_norm", wraps=muse_glimmer.frozen_residual_norm) as tail,
        patch.object(muse_glimmer, "frozen_centered_norm", wraps=muse_glimmer.frozen_centered_norm) as input_norm,
    ):
        for model in (stock, optimized):
            output = model(hidden, position_embeddings=rotary, attention_mask=mask)
            output.backward(upstream)
            outputs.append(output.detach())
            gradients.append([hidden.grad, *(p.grad for p in model.parameters() if p.requires_grad)])
            hidden.grad = None
        assert operation.call_count == (2 if freeze else 0), operation.call_count
        assert tail.call_count == (2 if freeze and not train_tail else 0), tail.call_count
        assert input_norm.call_count == (2 if freeze and not train_input else 0), input_norm.call_count
        with torch.no_grad():
            torch.testing.assert_close(
                stock.eval()(hidden, position_embeddings=rotary, attention_mask=mask),
                optimized.eval()(hidden, position_embeddings=rotary, attention_mask=mask),
                rtol=0,
                atol=0,
            )
        assert operation.call_count == (2 if freeze else 0), operation.call_count
        assert tail.call_count == (2 if freeze and not train_tail else 0), tail.call_count
        assert input_norm.call_count == (2 if freeze and not train_input else 0), input_norm.call_count
    label = f"{layer_idx}_{reentrant}_{freeze}_{train_tail}_{train_input}"
    metrics[f"out_relative_l2_{label}"] = _compare(*outputs, exact=not freeze)
    assert all(grad is not None for row in gradients for grad in row)
    metrics[f"max_gradient_relative_l2_{label}"] = max(
        _compare(expected, actual, exact=not freeze) for expected, actual in zip(*gradients, strict=True)
    )


@gpu_test_main(exact_world_size=1)
def run(ctx):
    if torch.cuda.get_device_capability(ctx.device) != (9, 0):
        return {"checks": {"hopper_kernel_not_applicable": True}}
    checks, metrics = {}, {}
    record_check(
        checks,
        "warm both ordered reductions at the release width",
        partial(_check_ordered_reduction_warmup, ctx.device),
    )
    for rows in (15, 16):
        for reentrant in (False, True):
            record_check(
                checks,
                f"release-width reduction dispatch rows={rows} reentrant={reentrant}",
                partial(_exercise_ordered_reduction, ctx.device, rows, reentrant),
            )
    for width in (512, 6656):
        record_check(checks, f"exact eager residual width={width}", partial(_exercise_exact_pair, ctx.device, width))
        for add_residual in (False, True):
            record_check(
                checks,
                f"exact eager norm width={width} add_residual={add_residual}",
                partial(_exercise_exact_norm, ctx.device, width, add_residual),
            )
    for layer, reentrant, freeze, train_tail, train_input in (
        (0, False, True, False, False),
        (1, False, True, False, False),
        (0, True, True, False, False),
        (0, False, False, False, False),
        (0, False, True, True, False),
        (0, False, True, False, True),
    ):
        record_check(
            checks,
            f"layer={layer} reentrant={reentrant} frozen_norms={freeze} train_tail={train_tail} train_input={train_input}",
            partial(_exercise, ctx.device, metrics, layer, reentrant, freeze, train_tail, train_input),
        )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
