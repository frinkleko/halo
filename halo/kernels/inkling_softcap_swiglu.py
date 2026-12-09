"""Fuse Mini's FP32 softcapped SwiGLU and replay its factors in backward."""

from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

_LAYOUT = (1152, 4.0, 25.0)


@triton.jit
def _softcap_factors(gate, up, INV_GATE: tl.constexpr, INV_UP: tl.constexpr):
    g = libdevice.tanh(gate * INV_GATE)
    u = libdevice.tanh(up * INV_UP)
    s = tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    return g, u, s


@triton.jit(do_not_specialize=["elements"])
def _swiglu(
    input_ptr,
    output_ptr,
    grad_ptr,
    elements,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    INV_GATE: tl.constexpr,
    INV_UP: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = i % WIDTH
    pair = (i // WIDTH) * (2 * WIDTH) + col
    valid = i < elements
    gate = tl.load(input_ptr + pair, mask=valid, other=0).to(tl.float32)
    up = tl.load(input_ptr + pair + WIDTH, mask=valid, other=0).to(tl.float32)
    g, u, s = _softcap_factors(gate, up, INV_GATE, INV_UP)
    gate_cap, up_cap = g * GATE_CAP, u * UP_CAP
    gate_value = gate_cap * s
    if BACKWARD:
        incoming = tl.load(grad_ptr + i, mask=valid, other=0).to(tl.float32)
        grad_gate_value = incoming * up_cap
        grad_up = incoming * gate_value
        grad_sigmoid = grad_gate_value * gate_cap
        grad_gate = grad_gate_value * s
        # ATen contracts the derivative's multiply and subtraction.
        tanh_dg = tl.fma(-g, g, 1.0)
        tanh_du = tl.fma(-u, u, 1.0)
        grad_gate = ((grad_gate * GATE_CAP) * tanh_dg) * INV_GATE
        grad_up = ((grad_up * UP_CAP) * tanh_du) * INV_UP
        grad_gate += (grad_sigmoid * (1.0 - s)) * s
        tl.store(output_ptr + pair, grad_gate, mask=valid)
        tl.store(output_ptr + pair + WIDTH, grad_up, mask=valid)
    else:
        tl.store(output_ptr + i, gate_value * up_cap, mask=valid)


def supports_inkling_softcap_swiglu(width: int, gate_cap: float, up_cap: float) -> bool:
    return (width, gate_cap, up_cap) == _LAYOUT


def _launch_swiglu(projected, output, gradient, elements, *, backward):
    width, gate_cap, up_cap = _LAYOUT
    block = 1024
    _swiglu[(triton.cdiv(elements, block),)](
        projected,
        output,
        gradient,
        elements,
        WIDTH=width,
        BLOCK=block,
        GATE_CAP=gate_cap,
        UP_CAP=up_cap,
        INV_GATE=1 / gate_cap,
        INV_UP=1 / up_cap,
        BACKWARD=backward,
        enable_fp_fusion=False,
    )


class InklingSoftcapSwiGLU(torch.autograd.Function):
    """Apply the native BF16 gated projection using a bounded FP32 workspace."""

    @staticmethod
    def forward(ctx, projected):
        projected = projected.contiguous()
        output = projected.new_empty((len(projected), _LAYOUT[0]))
        _launch_swiglu(projected, output, projected, output.numel(), backward=False)
        ctx.save_for_backward(projected)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        (projected,) = ctx.saved_tensors
        result = torch.empty_like(projected)
        _launch_swiglu(projected, result, gradient.contiguous(), gradient.numel(), backward=True)
        return result


@cache
def warm_inkling_softcap_swiglu(device: torch.device) -> None:
    """Compile the native Mini BF16 activation and its backward on this device."""
    projected = torch.zeros((2, 2 * _LAYOUT[0]), device=device, dtype=torch.bfloat16, requires_grad=True)
    torch.autograd.grad(InklingSoftcapSwiGLU.apply(projected).sum(), projected)
