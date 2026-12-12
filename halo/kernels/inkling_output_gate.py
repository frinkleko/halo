"""Apply Inkling Mini's attention output gate using bounded BF16 storage."""

from functools import cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_MIN_ELEMENTS = 16 * 2**20
_BLOCK = 1024
_warmed: set[torch.device] = set()


@triton.jit(do_not_specialize=["elements"])
def _output_gate(
    attention, projected, gradient, output, grad_projected, elements, BLOCK: tl.constexpr, BACKWARD: tl.constexpr
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < elements
    value = tl.load(attention + index, valid, other=0).to(tl.float32)
    logits = tl.load(projected + index, valid, other=0).to(tl.float32)
    weight = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits))
    if BACKWARD:
        upstream = tl.load(gradient + index, valid, other=0).to(tl.float32)
        gate_gradient = upstream * value
        tl.store(output + index, upstream * weight, valid)
        tl.store(grad_projected + index, (gate_gradient * (1.0 - weight)) * weight, valid)
    else:
        tl.store(output + index, value * weight, valid)


class InklingOutputGate(torch.autograd.Function):
    """Scale attention by sigmoid of the projected gate in FP32 and return BF16."""

    @staticmethod
    def forward(ctx, attention, projected):
        ctx.save_for_backward(attention, projected)
        output = torch.empty_like(attention)
        elements = attention.numel()
        _output_gate[(triton.cdiv(elements, _BLOCK),)](
            attention,
            projected,
            attention,
            output,
            projected,
            elements,
            BLOCK=_BLOCK,
            BACKWARD=False,
            enable_fp_fusion=False,
        )
        return output

    @staticmethod
    def backward(ctx, gradient):
        attention, projected = ctx.saved_tensors
        if torch.is_grad_enabled():
            weight = torch.sigmoid(projected.float())
            upstream = gradient.float()
            grad_projected = torch.ops.aten.sigmoid_backward(upstream * attention.float(), weight)
            return (upstream * weight).to(attention.dtype), grad_projected.to(projected.dtype)
        grad_attention, grad_projected = torch.empty_like(attention), torch.empty_like(projected)
        elements = attention.numel()
        _output_gate[(triton.cdiv(elements, _BLOCK),)](
            attention,
            projected,
            gradient.contiguous(),
            grad_attention,
            grad_projected,
            elements,
            BLOCK=_BLOCK,
            BACKWARD=True,
            enable_fp_fusion=False,
        )
        return grad_attention, grad_projected


def supports_inkling_output_gate(attention: torch.Tensor, projected: torch.Tensor) -> bool:
    """Whether the warmed operator accepts these dense BF16 inputs."""
    return (
        attention.device in _warmed
        and not torch.compiler.is_compiling()
        and attention.device == projected.device
        and attention.dtype == projected.dtype == torch.bfloat16
        and attention.shape == projected.shape
        and attention.numel() >= _MIN_ELEMENTS
        and attention.is_contiguous()
        and projected.is_contiguous()
        and attention.storage_offset() % 16 == projected.storage_offset() % 16 == 0
    )


@cache
def warm_inkling_output_gate(device: torch.device) -> None:
    """Load the BF16 forward and backward variants before the model can dispatch them."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        return
    attention = torch.zeros((2, _BLOCK), device=device, dtype=torch.bfloat16, requires_grad=True)
    projected = torch.zeros_like(attention, requires_grad=True)
    out = InklingOutputGate.apply(attention, projected)
    torch.autograd.grad(out, (attention, projected), torch.ones_like(out))
    _warmed.add(device)
