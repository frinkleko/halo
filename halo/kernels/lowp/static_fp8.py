"""Decode static E4M3 weights into bf16 without materializing fp32 banks."""

import torch
import triton
import triton.language as tl

STATIC_ACTIVATION_SCALE_SUFFIXES = ("_activation_scale", ".activation_scale")


def dequantize_static_fp8(weight: torch.Tensor, scale: torch.Tensor, name: str) -> torch.Tensor:
    """Use the same FP32 multiplication and BF16 rounding for a scalar or a scale per expert."""
    scale = scale.squeeze().float()
    if scale.numel() == 1:
        return (weight.float() * scale).to(torch.bfloat16)
    if scale.dim() == 1 and weight.dim() == 3 and scale.shape[0] == weight.shape[0]:
        return (weight.float() * scale.view(-1, 1, 1)).to(torch.bfloat16)
    raise ValueError(
        f"Unsupported FP8 scale layout for {name}: weight={tuple(weight.shape)}, scale={tuple(scale.shape)}"
    )


@triton.jit(do_not_specialize=["count"])
def _decode_static_fp8(
    encoding,
    scale,
    output,
    count,
    matrix_elements: tl.constexpr,
    per_expert: tl.constexpr,
    block: tl.constexpr,
):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < count
    raw = tl.load(encoding + offsets, valid, other=0)
    value = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    if per_expert:
        factor = tl.load(scale + offsets // matrix_elements, valid, other=0).to(tl.float32)
    else:
        factor = tl.load(scale).to(tl.float32)
    tl.store(output + offsets, value * factor, valid)


def decode_static_fp8_cuda(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Convert contiguous E4M3 weights with a scalar or one contiguous scale per expert."""
    result = torch.empty_like(weight, dtype=torch.bfloat16)
    if weight.numel() == 0:
        return result
    block = 2048
    with torch.cuda.device(weight.device):
        _decode_static_fp8[(triton.cdiv(weight.numel(), block),)](
            weight.view(torch.uint8),
            scale,
            result,
            weight.numel(),
            weight.shape[-2:].numel(),
            scale.numel() > 1,
            block,
        )
    return result
