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


@triton.jit(do_not_specialize_on_alignment=["scale"])
def _decode_static_fp8_transposed(encoding, scale, output, rows: tl.constexpr, cols: tl.constexpr):
    expert = tl.program_id(2)
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 64 + tl.arange(0, 64)
    raw = tl.load(encoding + expert * rows * cols + row[:, None] * cols + col[None, :])
    factor = tl.load(scale + expert).to(tl.float32)
    value = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32) * factor
    tl.store(output + expert * rows * cols + col[:, None] * rows + row[None, :], tl.trans(value))


def supports_static_fp8_matmul_decode(weight: torch.Tensor) -> bool:
    return weight.is_cuda and weight.shape[-2] % 32 == 0 and weight.shape[-1] % 64 == 0


def decode_static_fp8_matmul(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Emit the stock contiguous ``[experts, in, out]`` grouped-matmul layout from FP8 linear matrices."""
    weight, scale = weight.contiguous(), scale.contiguous()
    if not supports_static_fp8_matmul_decode(weight):
        decoded = (
            decode_static_fp8_cuda(weight, scale) if weight.is_cuda else dequantize_static_fp8(weight, scale, "expert")
        )
        return decoded.transpose(1, 2).contiguous()
    experts, rows, cols = weight.shape
    result = torch.empty((experts, cols, rows), dtype=torch.bfloat16, device=weight.device)
    with torch.cuda.device(weight.device):
        _decode_static_fp8_transposed[(rows // 32, cols // 64, experts)](
            weight.view(torch.uint8), scale, result, rows, cols
        )
    return result
