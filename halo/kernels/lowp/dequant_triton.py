"""Fused Triton dequantization of a block-scaled expert bank (NVFP4 or MXFP8) to bf16: one kernel reads the packed
weights and their block scales once and writes the bf16 weights, bit-identical to the eager
:func:`~halo.kernels.lowp.quantization.dequantize`."""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN, _device_capability

# Both output tiles divide evenly into scale blocks for both formats.
FUSED_DEQUANT_BLOCK = 128
_WIDE_FUSED_DEQUANT_BLOCK = 256
# A kernel reads a module-level value only as a constexpr.
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)


@triton.jit
def _e2m1(code):
    """fp32 value of each e2m1 code (bit 3 the sign): 0, 0.5, 1, 1.5, 2, 3, 4, 6."""
    magnitude = code & 7
    exponent = magnitude >> 1
    mantissa = (magnitude & 1).to(tl.float32)
    value = tl.where(exponent == 0, mantissa * 0.5, (1.0 + mantissa * 0.5) * pow2(exponent - 1))
    # A multiply by the sign, as eager applies it: code 8 is -0.
    return value * tl.where(code >= 8, -1.0, 1.0)


# One binary per ``K``: a one-expert slice hands in a 1-row count or a global scale off 16-byte alignment, and
# neither compiles another.
@triton.jit(do_not_specialize=["rows", "rows_per_scale"], do_not_specialize_on_alignment=["global_ptr"])
def _nvfp4_bank_kernel(
    data_ptr,
    scales_ptr,
    global_ptr,
    out_ptr,
    rows_per_scale,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_ROWS: tl.constexpr = 1,
    rows=0,
):
    """Decode the low nibble first, applying each row's NVFP4 global scale before the element multiply."""
    row = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
    valid_row = tl.full((BLOCK_ROWS,), True, tl.int1) if BLOCK_ROWS == 1 else row < rows
    col0 = tl.program_id(1) * BLOCK_K
    packed_col = col0 // 2 + tl.arange(0, BLOCK_K // 2)
    packed = tl.load(data_ptr + row[:, None] * (K // 2) + packed_col[None, :], valid_row[:, None], other=0).to(
        tl.int32
    )
    elements = tl.reshape(tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)), [BLOCK_ROWS, BLOCK_K // 16, 16])
    scale_col = col0 // 16 + tl.arange(0, BLOCK_K // 16)
    scale_bytes = scales_ptr.to(tl.pointer_type(tl.uint8))
    scale_bits = tl.load(scale_bytes + row[:, None] * (K // 16) + scale_col[None, :], valid_row[:, None], other=0)
    scales = scale_bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scales = mul_rn(scales, tl.load(global_ptr + row // rows_per_scale, valid_row, other=0)[:, None])
    out = tl.reshape(mul_rn(elements, scales[:, :, None]), [BLOCK_ROWS, BLOCK_K])
    col = col0 + tl.arange(0, BLOCK_K)
    tl.store(out_ptr + row[:, None] * K + col[None, :], out.to(tl.bfloat16), valid_row[:, None])


# A one-expert slice's scales start at a multiple of 8 bytes, off 16-byte alignment at an odd row count.
@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["scales_ptr"])
def _mxfp8_bank_kernel(
    data_ptr, scales_ptr, out_ptr, K: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_ROWS: tl.constexpr = 1, rows=0
):
    """Row ``row`` of ``[E * N, K]``: e4m3 elements times an e8m0 power-of-two scale per 32, NaN for code 255."""
    row = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
    valid_row = tl.full((BLOCK_ROWS,), True, tl.int1) if BLOCK_ROWS == 1 else row < rows
    col0 = tl.program_id(1) * BLOCK_K
    col = col0 + tl.arange(0, BLOCK_K)
    data_bytes = data_ptr.to(tl.pointer_type(tl.uint8))
    bits = tl.load(data_bytes + row[:, None] * K + col[None, :], valid_row[:, None], other=0)
    elements = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scale_col = col0 // 32 + tl.arange(0, BLOCK_K // 32)
    codes = tl.load(scales_ptr + row[:, None] * (K // 32) + scale_col[None, :], valid_row[:, None], other=0).to(
        tl.int32
    )
    scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
    elements = tl.reshape(elements, [BLOCK_ROWS, BLOCK_K // 32, 32])
    out = tl.reshape(mul_rn(elements, scales[:, :, None]), [BLOCK_ROWS, BLOCK_K])
    tl.store(out_ptr + row[:, None] * K + col[None, :], out.to(tl.bfloat16), valid_row[:, None])


def supports_fused_dequant(data: torch.Tensor, in_features: int) -> bool:
    """Whether :func:`dequantize_bank_triton` takes a bank of packed ``data`` and ``in_features`` (``K``) columns:
    on CUDA, at ``K`` a multiple of :data:`FUSED_DEQUANT_BLOCK`."""
    return data.is_cuda and in_features % FUSED_DEQUANT_BLOCK == 0


def dequantize_bank_triton(
    data: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor | None, quant_format: str
) -> torch.Tensor:
    """bf16 ``[E, N, K]`` of a bank's contiguous CUDA ``data`` (``[E, N, K/2]`` nibbles or ``[E, N, K]`` e4m3) and
    ``scales`` (one per block along ``K``); NVFP4 takes its ``global_scale``, ``[E]`` or ``[E, G]`` over ``G`` equal
    row groups. Raises off :func:`supports_fused_dequant`."""
    num_experts, rows_per_expert = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if not supports_fused_dequant(data, in_features):
        raise ValueError(
            f"the fused dequant takes a CUDA bank at K a multiple of {FUSED_DEQUANT_BLOCK}, got K={in_features} on "
            f"{data.device}"
        )
    out = torch.empty((num_experts, rows_per_expert, in_features), dtype=torch.bfloat16, device=data.device)
    block_k = _WIDE_FUSED_DEQUANT_BLOCK if in_features % _WIDE_FUSED_DEQUANT_BLOCK == 0 else FUSED_DEQUANT_BLOCK
    rows = num_experts * rows_per_expert
    block_rows = 1
    if _device_capability(data.device.index) == (9, 0):
        # Batch short row segments into a program to avoid one CTA per segment.
        block_rows = 16 if quant_format == "nvfp4" and block_k == FUSED_DEQUANT_BLOCK else 8
    grid = (triton.cdiv(rows, block_rows), in_features // block_k)
    if quant_format == "nvfp4":
        scale_groups = global_scale.shape[1] if global_scale.dim() == 2 else 1
        _nvfp4_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous(),
            out,
            rows_per_expert // scale_groups,
            K=in_features,
            BLOCK_K=block_k,
            BLOCK_ROWS=block_rows,
            rows=rows,
        )
    else:
        _mxfp8_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            out,
            K=in_features,
            BLOCK_K=block_k,
            BLOCK_ROWS=block_rows,
            rows=rows,
        )
    return out
