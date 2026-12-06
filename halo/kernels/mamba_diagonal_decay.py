"""Build Mamba's diagonal decay from one wide prefix scan per head."""

from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Above this magnitude a float64 prefix difference can round by more than 2**-26.
_MAX_PREFIX_MAGNITUDE = 2**26


@triton.jit
def _decay(Prefix, Values, use_prefix, rows, columns):
    if use_prefix:
        delta = (tl.load(Prefix + rows) - tl.load(Prefix + columns)).to(tl.float32)
    else:
        values = tl.load(Values + rows)
        delta = tl.cumsum(tl.where(rows > columns, values, 0.0), axis=0)
    return tl.where(rows >= columns, tl.exp(delta), 0.0)


@triton.jit(do_not_specialize_on_alignment=["P", "A", "Fast", "G", "Out"])
def _build_product(
    P, A, Fast, G, Out, HEADS: tl.constexpr, GROUPS: tl.constexpr, SIZE: tl.constexpr, TILE: tl.constexpr
):
    block = tl.program_id(0)
    chunk, head = block // HEADS, block % HEADS
    group = head // (HEADS // GROUPS)
    rows = tl.arange(0, SIZE)[:, None]
    columns = tl.program_id(1) * TILE + tl.arange(0, TILE)[None, :]
    offset = block * SIZE
    use_prefix = tl.load(Fast + chunk * GROUPS + group)
    factors = _decay(P + offset, A + offset, use_prefix, rows, columns)
    tile = rows * SIZE + columns
    groups = tl.load(G + (chunk * GROUPS + group) * SIZE * SIZE + tile)
    tl.store(Out + block * SIZE * SIZE + tile, factors * groups)


@triton.jit(do_not_specialize_on_alignment=["P", "A", "Fast", "G", "DY", "Row", "Column"])
def _grad_prefix(
    P, A, Fast, G, DY, Row, Column, HEADS: tl.constexpr, GROUPS: tl.constexpr, SIZE: tl.constexpr, TILE: tl.constexpr
):
    block = tl.program_id(0)
    group = (block // HEADS) * GROUPS + (block % HEADS) // (HEADS // GROUPS)
    column_tile = tl.program_id(1)
    rows = tl.arange(0, SIZE)[:, None]
    columns = column_tile * TILE + tl.arange(0, TILE)[None, :]
    offset = block * SIZE
    factors = _decay(P + offset, A + offset, tl.load(Fast + group), rows, columns)
    tile = rows * SIZE + columns
    groups = tl.load(G + group * SIZE * SIZE + tile)
    upstream = tl.load(DY + block * SIZE * SIZE + tile)
    delta_grad = tl.where(rows > columns, upstream * groups * factors, 0.0).to(tl.float64)
    row_sum = tl.sum(delta_grad, axis=1)
    column_sum = tl.sum(delta_grad, axis=0)
    tl.store(Row + (block * SIZE + tl.arange(0, SIZE)) * (SIZE // TILE) + column_tile, row_sum)
    tl.store(Column + block * SIZE + column_tile * TILE + tl.arange(0, TILE), column_sum)


@triton.jit(do_not_specialize_on_alignment=["P", "A", "Fast", "DY", "DG"])
def _grad_group(
    P,
    A,
    Fast,
    DY,
    DG,
    HEADS: tl.constexpr,
    GROUPS: tl.constexpr,
    SIZE: tl.constexpr,
    TILE: tl.constexpr,
    PER_GROUP: tl.constexpr,
):
    block = tl.program_id(0)
    chunk, group = block // GROUPS, block % GROUPS
    head = group * PER_GROUP + tl.arange(0, PER_GROUP)[None, None, :]
    rows = tl.arange(0, SIZE)[:, None, None]
    columns = tl.program_id(1) * TILE + tl.arange(0, TILE)[None, :, None]
    matrix = chunk * HEADS + head
    offset = matrix * SIZE
    factors = _decay(P + offset, A + offset, tl.load(Fast + block), rows, columns)
    upstream = tl.load(DY + matrix * SIZE * SIZE + rows * SIZE + columns)
    total = tl.sum(factors * upstream, axis=2)
    coord = tl.arange(0, SIZE)[:, None] * SIZE + tl.program_id(1) * TILE + tl.arange(0, TILE)[None, :]
    tl.store(DG + block * SIZE * SIZE + coord, total)


class _PrefixDecay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, decay, groups):
        chunks, heads, size = decay.shape
        count = groups.shape[1]
        decay = decay.contiguous()
        prefix = decay.cumsum(-1, dtype=torch.float64)
        peak = prefix.abs().amax(dim=-1).reshape(chunks, count, heads // count)
        use_prefix = peak.amax(dim=-1) <= _MAX_PREFIX_MAGNITUDE
        groups = groups.contiguous()
        product = decay.new_empty((chunks, count, heads // count, size, size))
        _build_product[(chunks * heads, size // 8)](prefix, decay, use_prefix, groups, product, heads, count, size, 8)
        ctx.save_for_backward(prefix, decay, use_prefix, groups)
        return product

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        prefix, decay, use_prefix, groups = ctx.saved_tensors
        chunks, heads, size = prefix.shape
        count = groups.shape[1]
        upstream = gradient.contiguous()
        rows = prefix.new_empty((*prefix.shape, size // 8))
        columns = torch.empty_like(prefix)
        dg = torch.empty_like(groups)
        _grad_prefix[(chunks * heads, size // 8)](
            prefix, decay, use_prefix, groups, upstream, rows, columns, heads, count, size, 8
        )
        _grad_group[(chunks * count, size // 4)](
            prefix, decay, use_prefix, upstream, dg, heads, count, size, 4, heads // count
        )
        # Each lower-triangular pair adds to its row prefix and subtracts from its column prefix.
        per_prefix = rows.sum(-1) - columns
        da = per_prefix.flip(-1).cumsum(-1).flip(-1).float()
        return da, dg


def supports_diagonal_decay(device: torch.device, heads: int, groups: int, size: int) -> bool:
    """Whether the Hopper kernel covers the chunk and head-group geometry."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 9:
        return False
    per_group = heads // groups
    return size >= 8 and size.bit_count() == 1 and per_group.bit_count() == 1


def prefix_decay_product(decay: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Accumulate prefixes in FP64 and carry the original FP32 elementwise product."""
    if decay.dtype != torch.float32 or groups.dtype != torch.float32:
        raise ValueError("The diagonal decay product requires FP32 input operands")
    return _PrefixDecay.apply(decay, groups)


@cache
def warm_diagonal_decay(device: torch.device, heads: int, groups: int, size: int) -> None:
    """Compile the diagonal product and adjoints for the loaded Hopper layout."""
    with torch.cuda.device(device):
        decay = torch.zeros(1, heads, size, device=device, dtype=torch.float32, requires_grad=True)
        contractions = torch.ones(1, groups, size, size, device=device, dtype=torch.float32, requires_grad=True)
        prefix_decay_product(decay, contractions).sum().backward()
