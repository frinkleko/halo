"""Carry Mamba-2 state across chunks using a fused FP32 recurrence."""

from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_STATE_TILE = 256


@triton.jit(do_not_specialize=["chunks"], do_not_specialize_on_alignment=["X", "Decay", "Initial", "Out"])
def _carry_forward(X, Decay, Initial, Out, chunks, HEADS: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr):
    batch, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lanes = tile * TILE + tl.arange(0, TILE)
    active = lanes < WIDTH
    state = tl.load(Initial + (batch * HEADS + head) * WIDTH + lanes, active, 0)
    output = Out + (batch * (chunks + 1) * HEADS + head) * WIDTH + lanes
    additions = X + (batch * chunks * HEADS + head) * WIDTH + lanes
    decay = Decay + (batch * HEADS + head) * chunks
    tl.store(output, state, active)
    for step in range(chunks):
        weight = tl.load(decay + step)
        addition = tl.load(additions + step * HEADS * WIDTH, active, 0)
        state = tl.fma(weight, state, addition)
        tl.store(output + (step + 1) * HEADS * WIDTH, state, active)


@triton.jit(
    do_not_specialize=["chunks"], do_not_specialize_on_alignment=["Decay", "States", "DY", "DX", "DInitial", "DDecay"]
)
def _carry_backward(
    Decay,
    States,
    DY,
    DX,
    DInitial,
    DDecay,
    chunks,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
):
    batch, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    lanes = tile * TILE + tl.arange(0, TILE)
    active = lanes < WIDTH
    chunk_stride = HEADS * WIDTH
    source = (batch * (chunks + 1) * HEADS + head) * WIDTH + lanes
    target = (batch * chunks * HEADS + head) * WIDTH + lanes
    decay = Decay + (batch * HEADS + head) * chunks
    partials = DDecay + (batch * HEADS + head) * chunks * TILES + tile
    grad = tl.load(DY + source + chunks * chunk_stride, active, 0)
    for reverse_step in range(chunks):
        step = chunks - 1 - reverse_step
        weight = tl.load(decay + step)
        before = tl.load(States + source + step * chunk_stride, active, 0)
        upstream = tl.load(DY + source + step * chunk_stride, active, 0)
        tl.store(DX + target + step * chunk_stride, grad, active)
        tl.store(partials + step * TILES, tl.sum(grad * before, 0))
        # The previous state receives its local gradient plus what survives the next chunk.
        grad = tl.fma(weight, grad, upstream)
    tl.store(DInitial + (batch * HEADS + head) * WIDTH + lanes, grad, active)


class _ChunkCarry(torch.autograd.Function):
    @staticmethod
    def forward(ctx, additions, decay, initial):
        batch, chunks, heads, head_width, state_width = additions.shape
        width = head_width * state_width
        tile = _STATE_TILE
        additions = additions.contiguous()
        factor = decay.exp().contiguous()
        initial = initial.contiguous()
        output = additions.new_empty((batch, chunks + 1, heads, head_width, state_width))
        _carry_forward[(batch, heads, triton.cdiv(width, tile))](
            additions, factor, initial, output, chunks, heads, width, tile, num_warps=4
        )
        ctx.save_for_backward(factor, output)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        factor, output = ctx.saved_tensors
        batch, length, heads, head_width, state_width = output.shape
        chunks = length - 1
        width = head_width * state_width
        tile = _STATE_TILE
        tiles = triton.cdiv(width, tile)
        grad_add = output.new_empty((batch, chunks, heads, head_width, state_width))
        grad_initial = output.new_empty((batch, heads, head_width, state_width))
        partials = output.new_empty((batch, heads, chunks, tiles))
        _carry_backward[(batch, heads, tiles)](
            factor,
            output,
            gradient.contiguous(),
            grad_add,
            grad_initial,
            partials,
            chunks,
            heads,
            width,
            tiles,
            tile,
            num_warps=4,
        )
        # Backpropagate through the exponential after summing over the state coordinates.
        return grad_add, partials.sum(-1) * factor, grad_initial


def supports_chunk_state_carry(device: torch.device) -> bool:
    """Whether the Hopper state carry is available on this device."""
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 9


def carry_chunk_states(additions: torch.Tensor, decay: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
    """Return the initial state and each post-chunk state in FP32."""
    return _ChunkCarry.apply(additions, decay, initial)


@cache
def warm_chunk_state_carry(device: torch.device, heads: int, head_width: int, state_width: int) -> None:
    """Compile the forward and backward for the model's state geometry before training."""
    with torch.cuda.device(device):
        additions = torch.zeros((1, 2, heads, head_width, state_width), device=device, dtype=torch.float32)
        decay = torch.zeros((1, heads, 2), device=device, dtype=torch.float32, requires_grad=True)
        carry_chunk_states(additions, decay, torch.zeros_like(additions[:, 0])).sum().backward()
