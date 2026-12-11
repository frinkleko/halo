"""Fuse the FP32 loop message blend and its pointwise gradients."""

from functools import cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_BLOCK = 512
_NEGATIVE_SIGN_BIT = tl.constexpr(0x80000000)
_MAX_INDEX = 2**31 - 1


@triton.jit(do_not_specialize=["count", "message_stride"], do_not_specialize_on_alignment=["gradient"])
def _message_mix(
    hidden,
    message,
    forget,
    gain,
    gradient,
    output,
    d_hidden,
    d_message,
    d_forget,
    d_gain,
    count,
    message_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    hidden_value = tl.load(hidden + index, valid, other=0)
    message_index = (index // WIDTH) * message_stride + index % WIDTH
    message_value = tl.load(message + message_index, valid, other=0)
    forget_value = libdevice.tanh(tl.load(forget + index, valid, other=0))
    gain_value = libdevice.tanh(tl.load(gain + index, valid, other=0))
    keep = 1.0 - forget_value
    if BACKWARD:
        incoming = tl.load(gradient + index, valid, other=0)
        # Reverse subtraction negates positive zero in the native gradient.
        weighted = (incoming * hidden_value).to(tl.uint32, bitcast=True)
        negated = (weighted ^ _NEGATIVE_SIGN_BIT).to(tl.float32, bitcast=True)
        forget_grad = negated * tl.fma(-forget_value, forget_value, 1.0)
        gain_grad = (incoming * message_value) * tl.fma(-gain_value, gain_value, 1.0)
        tl.store(d_hidden + index, incoming * keep, valid)
        tl.store(d_message + index, incoming * gain_value, valid)
        tl.store(d_forget + index, forget_grad, valid)
        tl.store(d_gain + index, gain_grad, valid)
    else:
        tl.store(output + index, keep * hidden_value + gain_value * message_value, valid)


class InklingMessageMix(torch.autograd.Function):
    """Apply the two gate logits to independent FP32 hidden and message tensors."""

    @staticmethod
    def forward(ctx, hidden, message, forget, gain):
        ctx.save_for_backward(hidden, message, forget, gain)
        output = torch.empty_like(hidden)
        _message_mix[(triton.cdiv(output.numel(), _BLOCK),)](
            hidden,
            message,
            forget,
            gain,
            output,
            output,
            output,
            output,
            output,
            output,
            output.numel(),
            message.stride(-2),
            hidden.size(-1),
            _BLOCK,
            False,
            enable_fp_fusion=False,
        )
        return output

    @staticmethod
    def backward(ctx, gradient):
        hidden, message, forget, gain = ctx.saved_tensors
        if torch.is_grad_enabled() or type(gradient) is not torch.Tensor:
            forget_value, gain_value = forget.tanh(), gain.tanh()
            return (
                gradient * (1.0 - forget_value),
                gradient * gain_value,
                torch.ops.aten.tanh_backward.default((gradient * hidden).neg(), forget_value),
                torch.ops.aten.tanh_backward.default(gradient * message, gain_value),
            )

        outputs = tuple(torch.empty_like(hidden) for _ in range(4))
        _message_mix[(triton.cdiv(gradient.numel(), _BLOCK),)](
            hidden,
            message,
            forget,
            gain,
            gradient.resolve_neg().contiguous(),
            hidden,
            *outputs,
            gradient.numel(),
            message.stride(-2),
            hidden.size(-1),
            _BLOCK,
            True,
            enable_fp_fusion=False,
        )
        return outputs


def supports_inkling_message_mix(
    hidden: torch.Tensor, message: torch.Tensor, forget: torch.Tensor, gain: torch.Tensor
) -> bool:
    """Whether the operands have independent buffers and the fused kernel's row layout."""
    tensors = (hidden, message, forget, gain)
    if (
        hidden.ndim not in (2, 3)
        or hidden.device.type != "cuda"
        or not 0 < hidden.numel() <= _MAX_INDEX
        or not all(t.is_contiguous() for t in (hidden, forget, gain))
        or any(
            type(t) is not torch.Tensor
            or t.dtype != torch.float32
            or t.shape != hidden.shape
            or t.device != hidden.device
            or t.data_ptr() % 16
            or t.is_neg()
            for t in tensors
        )
    ):
        return False
    width = hidden.size(-1)
    row_stride = message.stride(-2)
    return (
        message.stride(-1) == 1
        and width <= row_stride <= _MAX_INDEX
        and (hidden.ndim == 2 or hidden.size(0) == 1 or message.stride(0) == message.size(1) * row_stride)
        and (hidden.numel() // width - 1) * row_stride + width - 1 <= _MAX_INDEX
        and len({t.untyped_storage().data_ptr() for t in tensors}) == len(tensors)
    )


@cache
def warm_inkling_message_mix(device: torch.device, width: int) -> None:
    """Compile both directions for the gate width with dynamic row counts and strides."""
    inputs = tuple(torch.zeros((2, width), device=device, dtype=torch.float32, requires_grad=True) for _ in range(4))
    with torch.enable_grad():
        result = InklingMessageMix.apply(*inputs)
        torch.autograd.grad(result, inputs, torch.zeros_like(result))
