"""Apply Inkling's sink mass in a single BF16 output-layout write."""

from functools import cache

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

_HEAD_DIM = 128
_TILE_ROWS = 4
_warmed: set[tuple[torch.device, int]] = set()


@triton.jit(
    do_not_specialize=[
        "positions",
        "rows",
        "a_batch",
        "a_head",
        "a_query",
        "l_batch",
        "l_head",
        "l_query",
        "s_batch",
        "s_head",
        "s_query",
    ],
    do_not_specialize_on_alignment=["lse", "sinks"],
)
def _sink_epilogue(
    attention,
    lse,
    sinks,
    output,
    share,
    positions,
    rows,
    a_batch,
    a_head,
    a_query,
    l_batch,
    l_head,
    l_query,
    s_batch,
    s_head,
    s_query,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * TILE_ROWS + tl.arange(0, TILE_ROWS)
    column = tl.arange(0, WIDTH)
    batch = row // (positions * HEADS)
    head = row % HEADS
    query = (row // HEADS) % positions
    valid = row < rows
    normalizer = tl.load(lse + batch * l_batch + head * l_head + query * l_query, valid, other=0)
    sink = tl.load(sinks + batch * s_batch + head * s_head + query * s_query, valid, other=0).to(tl.float32)
    weight = tl.div_rn(1.0, 1.0 + libdevice.exp(-(normalizer - sink)))
    tl.store(share + (batch * HEADS + head) * positions + query, weight, valid)
    offset = tl.multiple_of(batch * a_batch + head * a_head + query * a_query, WIDTH)
    value = tl.load(attention + offset[:, None] + column[None, :], valid[:, None], other=0)
    tl.store(output + row[:, None] * WIDTH + column[None, :], value.to(tl.float32) * weight[:, None], valid[:, None])


class InklingSinkEpilogue(torch.autograd.Function):
    """Scale per-query attention by the sink-free mass and return contiguous token-major output."""

    @staticmethod
    def forward(ctx, attention, lse, sinks):
        batch, heads, positions, width = attention.shape
        output = attention.new_empty((batch, positions, heads, width))
        share = lse.new_empty((batch, heads, positions))
        rows = share.numel()
        _sink_epilogue[(triton.cdiv(rows, _TILE_ROWS),)](
            attention,
            lse,
            sinks,
            output,
            share,
            positions,
            rows,
            *attention.stride()[:3],
            *lse.stride(),
            *sinks.stride()[:3],
            HEADS=heads,
            WIDTH=width,
            TILE_ROWS=_TILE_ROWS,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(attention, lse, sinks, share)
        return output

    @staticmethod
    def backward(ctx, gradient):
        attention, lse, sinks, share = ctx.saved_tensors
        if torch.is_grad_enabled():
            share = torch.sigmoid(lse - sinks.squeeze(-1).float())
        gradient = gradient.transpose(1, 2).float()
        grad_attention = (gradient * share.unsqueeze(-1)).to(attention.dtype)
        grad_share = (gradient * attention.float()).sum(dim=-1)
        grad_lse = torch.ops.aten.sigmoid_backward(grad_share, share)
        grad_sinks = (-grad_lse).to(sinks.dtype).unsqueeze(-1)
        return grad_attention, grad_lse, grad_sinks


def supports_inkling_sink_epilogue(attention: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor) -> bool:
    """Check the warmed Hopper shape and the strides of the attention tile."""
    return (
        (attention.device, attention.shape[1]) in _warmed
        and not torch.compiler.is_compiling()
        and attention.dtype == torch.bfloat16
        and lse.dtype == torch.float32
        and sinks.dtype in (torch.bfloat16, torch.float32)
        and attention.shape[-1] == _HEAD_DIM
        and attention.stride(-1) == 1
        and attention.storage_offset() % _HEAD_DIM == 0
        and all(stride % _HEAD_DIM == 0 for stride in attention.stride()[:-1])
    )


@cache
def warm_inkling_sink_epilogue(device: torch.device, heads: int, head_dim: int) -> None:
    """Compile the two sink dtypes before the attention path can dispatch this kernel."""
    if device.type != "cuda" or head_dim != _HEAD_DIM or torch.cuda.get_device_capability(device) != (9, 0):
        return
    with torch.no_grad():
        attention = torch.zeros((1, heads, 2, head_dim), device=device, dtype=torch.bfloat16)
        lse = torch.zeros((1, heads, 2), device=device, dtype=torch.float32)
        for dtype in (torch.bfloat16, torch.float32):
            sinks = torch.zeros((1, heads, 2, 1), device=device, dtype=dtype)
            InklingSinkEpilogue.apply(attention, lse, sinks)
    _warmed.add((attention.device, heads))
