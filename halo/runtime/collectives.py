"""Hand-built collectives over the default group."""

import functools
import itertools
import logging
import pickle
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from halo.env import nccl_timeout
from halo.hardware import current_device
from halo.runtime.ranks import has_process_group, is_multi_rank_run

# NCCL has no 16-bit-integer type; such tensors ride the wire as a lossless uint8 bit view.
_NCCL_UNSUPPORTED_DTYPES = (torch.int16, torch.uint16)
# Per-round bytes :func:`gather_on_rank0` holds on each rank's collective device; a larger gather takes more rounds.
_GATHER_WINDOW_BYTES = 64 * 1024 * 1024

logger = logging.getLogger(__name__)

_Combined = TypeVar("_Combined")


def collective_device(group: dist.ProcessGroup | None = None) -> torch.device:
    """Device for a hand-built collective tensor on ``group``'s backend; CPU for gloo even on a GPU host."""
    backend = dist.get_backend(group) if has_process_group() else None
    if backend is not None and backend.lower() == dist.Backend.NCCL and torch.cuda.is_available():
        return current_device()
    return torch.device("cpu")


@functools.cache
def _side_stream(device_index: int) -> torch.cuda.Stream:
    """One stream per device for the process, since the caching allocator keeps a pool per stream."""
    return torch.cuda.Stream(device=device_index)


def collective_side_stream() -> torch.cuda.Stream | None:
    """The stream a collective runs on beside the caller's, so later work on the caller's stream does not wait for
    it; None without CUDA."""
    return _side_stream(torch.cuda.current_device()) if torch.cuda.is_available() else None


def barrier(group: dist.ProcessGroup | None = None):
    if has_process_group():
        dist.barrier(group=group)


def nccl_safe_broadcast(tensor: torch.Tensor, src: int, group: dist.ProcessGroup | None = None) -> None:
    """In-place ``dist.broadcast``; NCCL-unsupported dtypes go as a uint8 view of the same storage, so a non-contiguous
    one fails in ``Tensor.view``."""
    wire = tensor.view(torch.uint8) if tensor.dtype in _NCCL_UNSUPPORTED_DTYPES else tensor
    dist.broadcast(wire, src=src, group=group)


def broadcast_from_rank0(value):
    """Rank 0's ``value`` on every rank (COLLECTIVE); ``value`` itself without a multi-rank group."""
    if is_multi_rank_run():
        box = [value]
        dist.broadcast_object_list(box, src=0)
        return box[0]
    return value


def _splits_default_group() -> bool:
    """Whether the default group is NCCL on a bound device, the check ``DeviceMesh`` makes before ``split_group``."""
    return (
        dist.get_backend() == dist.Backend.NCCL
        and getattr(dist.distributed_c10d._get_default_group(), "bound_device_id", None) is not None
    )


def build_groups(rank_lists: list[list[int]], *, mine: int, what: str) -> dist.ProcessGroup:
    """COLLECTIVE: create a group per rank list and return the ``mine``-th. Every rank passes identical, disjoint
    ``rank_lists``. On a bound NCCL default group this is one ``split_group``; a ``new_group`` per list splits the
    world communicator once per list, each split blocking every rank of the job at startup."""
    members = [rank for ranks in rank_lists for rank in ranks]
    if len(members) != len(set(members)):
        raise ValueError(f"The {what} rank lists overlap, so no split of the world holds them: {rank_lists}")
    rank = dist.get_rank()
    if _splits_default_group():
        my_group = dist.split_group(split_ranks=rank_lists, timeout=nccl_timeout(), group_desc=what)
    else:
        my_group = None
        # One rank skipping or reordering a creation deadlocks the job.
        for index, ranks in enumerate(rank_lists):
            group = dist.new_group(ranks, timeout=nccl_timeout())
            if index == mine:
                my_group = group
    if my_group is None or not 0 <= mine < len(rank_lists) or rank not in rank_lists[mine]:
        raise RuntimeError(f"Rank {rank} was not assigned a {what} (index {mine} of {len(rank_lists)}).")
    return my_group


def _gather_windows(
    source: torch.Tensor,
    begin: int,
    end: int,
    total: int,
    *,
    dst: int,
    group: dist.ProcessGroup | None,
    window_of: Callable[[int, int], torch.Tensor],
) -> Iterator[tuple[int, torch.Tensor]]:
    """COLLECTIVE per step: SUM-reduce the ``total`` bytes to ``dst`` in windows, this rank contributing ``source``
    (uint8) at ``[begin, end)`` and zeros elsewhere. ``window_of(start, stop)`` supplies the buffer of a window, which
    is zeroed first and yielded with its start after each reduce."""
    for start in range(0, total, _GATHER_WINDOW_BYTES):
        stop = min(start + _GATHER_WINDOW_BYTES, total)
        window = window_of(start, stop).zero_()
        low, high = max(begin, start), min(end, stop)
        if low < high:
            window[low - start : high - start].copy_(source[low - begin : high - begin])
        dist.reduce(window, dst=dst, group=group)
        yield start, window


def gather_on_rank0(payload: Any) -> list[Any] | None:
    """COLLECTIVE: every rank's ``payload`` in rank order on rank 0, None on the others. SUM-reduces the pickles laid
    end to end over the communicator's existing ring; ``gather_object`` under NCCL connects every peer to rank 0 point
    to point, holding about 0.3 GiB per NVLink peer for the communicator's lifetime."""
    if not has_process_group():
        return [payload]
    rank, world = dist.get_rank(), dist.get_world_size()
    device = collective_device()
    mine = torch.frombuffer(bytearray(pickle.dumps(payload)), dtype=torch.uint8)
    sizes = torch.empty(world, dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(sizes, torch.tensor([mine.numel()], dtype=torch.int64, device=device))
    offsets = list(itertools.accumulate(sizes.tolist(), initial=0))
    begin, end, total = offsets[rank], offsets[rank + 1], offsets[-1]
    received = memoryview(bytearray(total)) if rank == 0 else None
    buffer = torch.empty(min(total, _GATHER_WINDOW_BYTES), dtype=torch.uint8, device=device)
    for start, window in _gather_windows(
        mine, begin, end, total, dst=0, group=None, window_of=lambda start, stop: buffer[: stop - start]
    ):
        if received is not None:
            received[start : start + window.numel()] = window.cpu().numpy()
    if received is None:
        return None
    return [pickle.loads(received[offsets[peer] : offsets[peer + 1]]) for peer in range(world)]


def group_holds_rank(group: dist.ProcessGroup | None, rank: int) -> bool:
    """Whether global ``rank`` is a member of ``group`` (``None`` is the world)."""
    return group is None or rank in dist.get_process_group_ranks(group)


def combine_across_ranks(payload: Any, combine: Callable[[list[Any]], _Combined], *, what: str) -> _Combined:
    """COLLECTIVE: ``combine`` every rank's ``payload`` on rank 0 and return the result on every rank; its failure
    raises on every rank. An all-gather would leave every rank holding one payload per rank."""
    if not has_process_group():
        return combine([payload])

    gathered = gather_on_rank0(payload)

    # Any exception: one escaping rank 0 here leaves every peer in the next collective until the watchdog fires.
    outcome: list[Any] = [None]
    if gathered is not None:
        try:
            outcome[0] = combine(gathered)
        except Exception as failure:
            # Re-boxed since it travels by pickle and only its message matters.
            outcome[0] = (
                failure
                if type(failure) is RuntimeError
                else RuntimeError(f"merging {what} failed on rank 0: {type(failure).__name__}: {failure}")
            )
    dist.broadcast_object_list(outcome, src=0)

    combined = outcome[0]
    if isinstance(combined, RuntimeError):
        raise combined
    if combined is None:
        raise RuntimeError(f"the merge of {what} never reached this rank: rank 0 broadcast no verdict.")
    return combined


def all_gather_cat(tensor: torch.Tensor, dim: int, group, world_size: int) -> torch.Tensor:
    """COLLECTIVE over ``group``: every rank's equal-shaped ``tensor`` concatenated along ``dim`` in rank order. Its one
    allocation comes before the collective, so a raise out of it means this rank never entered, and a caller can free
    memory and call again in step with its peers. ``dim == 0`` receives in place, since shards plus a ``cat`` would hold
    twice an expert-axis gather, which carries most of a fine-grained MoE's parameters."""
    if world_size <= 1:
        return tensor
    tensor = tensor.contiguous()
    shape = list(tensor.shape)
    shape[dim] *= world_size
    gathered = torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
    if dim == 0:
        dist.all_gather_into_tensor(gathered, tensor, group=group)
    else:
        dist.all_gather(list(gathered.split(tensor.shape[dim], dim=dim)), tensor, group=group)
    return gathered


def _broadcast_remote_shard(
    source: torch.Tensor,
    result: torch.Tensor | None,
    *,
    dst: int,
    group: dist.ProcessGroup | None,
) -> None:
    group = dist.group.WORLD if group is None else group
    dst_position = dist.get_group_rank(group, dst)
    src = dist.get_global_rank(group, 1 - dst_position)
    size = source.numel()
    discarding = dist.get_rank() == dst and result is None
    if result is not None:
        result.narrow(0, dst_position * size, size).copy_(source)
        wire = result.narrow(0, (1 - dst_position) * size, size)
    elif discarding:
        wire = torch.empty(min(size, _GATHER_WINDOW_BYTES), dtype=torch.uint8, device=source.device)
    else:
        wire = source
    # The receiving rank can switch to scratch after an OOM without changing the sender's collective sequence.
    for start in range(0, size, _GATHER_WINDOW_BYTES):
        count = min(size - start, _GATHER_WINDOW_BYTES)
        dist.broadcast(wire.narrow(0, 0 if discarding else start, count), src=src, group=group)


@triton.jit(
    do_not_specialize=["length"],
    do_not_specialize_on_alignment=["gate", "up", "target"],
)
def _interleave_bf16(gate, up, target, length, block: tl.constexpr):
    lane = tl.program_id(0) * block + tl.arange(0, block)
    present = lane < length
    gate_bits = tl.load(gate + lane, present, other=0).to(tl.uint32)
    up_bits = tl.load(up + lane, present, other=0).to(tl.uint32)
    tl.store(target + lane, gate_bits | (up_bits << 16), present)


def _write_interleave(gate: torch.Tensor, up: torch.Tensor, target: torch.Tensor) -> None:
    block = 4096
    length = target.numel()
    _interleave_bf16[(triton.cdiv(length, block),)](gate, up, target, length, block, num_warps=8)


def warm_interleaved_gather(device: torch.device) -> None:
    """Load the device's interleaving kernel before any gather can be issued."""
    source = torch.empty(32, dtype=torch.uint16, device=device)
    target = torch.empty(source.shape, dtype=torch.uint32, device=device)
    _write_interleave(source, source, target)


def _interleave_buffers(pairs, device, window, retain):
    if retain:
        outputs = tuple(
            gate.new_empty((gate.shape[0] * 2, *gate.shape[1:-1], gate.shape[-1] * 2)) for gate, _ in pairs
        )
        return outputs, None
    return (), torch.empty(window, dtype=torch.uint32, device=device)


@functools.cache
def _warn_interleave_fallback() -> None:
    logger.warning("A rank could not prepare its bounded interleave buffers. Using the ordinary EP2 gather.")


def gather_interleaved_pairs_to_rank(
    pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    group: dist.ProcessGroup | None,
    *,
    dst: int,
    receive: bool,
    vote: torch.Tensor,
) -> tuple[torch.Tensor, ...] | None:
    """COLLECTIVE on a two-rank NCCL group. Interleave BF16 pairs into the receiver's final tensors in group-rank
    order. Both ranks supply the same pair count and shapes. The peer reuses one byte window across pairs.
    A preallocated scalar `vote` lets both ranks return None before sending if either cannot prepare its buffers.
    On success only the retaining rank gets the tensors."""
    group = dist.group.WORLD if group is None else group
    position = dist.get_group_rank(group, dst)
    src = dist.get_global_rank(group, 1 - position)
    rank = dist.get_rank()
    retain = receive and rank == dst
    fits = bool(pairs) and all(
        gate.ndim >= 2
        and gate.shape == up.shape
        and gate.numel() > 0
        and all(t.dtype == torch.bfloat16 and t.device == vote.device and t.is_contiguous() for t in (gate, up))
        for gate, up in pairs
    )
    outputs: tuple[torch.Tensor, ...] = ()
    scratch = None
    if fits:
        window = min(_GATHER_WINDOW_BYTES // 4, max(gate.numel() for gate, _ in pairs))
        try:
            outputs, scratch = _interleave_buffers(pairs, vote.device, window, retain)
        except torch.cuda.OutOfMemoryError:
            fits = False
    vote.fill_(not fits)
    dist.all_reduce(vote, op=dist.ReduceOp.MAX, group=group)
    if vote.item():
        _warn_interleave_fallback()
        return None

    for i, (gate, up) in enumerate(pairs):
        gate = gate.view(torch.uint16).view(-1)
        up = up.view(torch.uint16).view(-1)
        length = gate.numel()
        if retain:
            slots = outputs[i].view(torch.uint32).view(2, length)
            _write_interleave(gate, up, slots[position])
            wire = slots[1 - position]
        else:
            wire = scratch
        for start in range(0, length, window):
            stop = min(start + window, length)
            piece = wire[start:stop] if retain else wire[: stop - start]
            if rank == src:
                _write_interleave(gate[start:stop], up[start:stop], piece)
            dist.broadcast(piece.view(torch.uint8), src=src, group=group)
    return outputs


def gather_cat_to_rank(
    tensor: torch.Tensor, group: dist.ProcessGroup | None, world_size: int, *, dst: int, receive: bool = True
) -> torch.Tensor | None:
    """COLLECTIVE over ``group``, which must hold global rank ``dst``: every rank's equal-shaped ``tensor`` concatenated
    along dim 0 in group-rank order, on ``dst`` only (None elsewhere, and on ``dst`` without ``receive``). Two NCCL
    ranks broadcast the other rank's shard into ``dst``. Other groups SUM-reduce byte windows as
    :func:`gather_on_rank0` does. Both operate on bytes and use the existing communicator.
    ``dst`` allocates its result before the collective, so a raise out of it means it never entered and a caller can
    free memory and call again with ``receive=False`` in step with its peers, which discards the result."""
    if world_size <= 1:
        return tensor
    tensor = tensor.contiguous()
    sends = tensor.view(-1).view(torch.uint8)
    result = None
    wire = None
    if receive and dist.get_rank() == dst:
        result = torch.empty(
            (tensor.shape[0] * world_size, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device
        )
        wire = result.view(-1).view(torch.uint8)

    if world_size == 2 and sends.is_cuda and dist.get_backend(group) == dist.Backend.NCCL:
        _broadcast_remote_shard(sends, wire, dst=dst, group=group)
        return result

    position = dist.get_rank(group)
    total = sends.numel() * world_size
    begin, end = position * sends.numel(), (position + 1) * sends.numel()
    if wire is None:
        scratch = torch.empty(min(total, _GATHER_WINDOW_BYTES), dtype=torch.uint8, device=tensor.device)
    for _ in _gather_windows(
        sends,
        begin,
        end,
        total,
        dst=dst,
        group=group,
        window_of=lambda start, stop: wire[start:stop] if wire is not None else scratch[: stop - start],
    ):
        pass
    return result
