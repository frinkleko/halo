#!/usr/bin/env python
"""The weight sync's expert gather on real NCCL groups: the forwarding rank receives the all-gather's bytes (negative
zeros and NaN payloads included) with a layer issued ahead on the side stream and strictly in turn, over one EP group of
four and over two EP groups of two, whose second group joins no collective."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.models.kernel_warmups import warm_registered_kernels
from halo.models.moe.expert_layout import ExpertLayout, ExpertLayoutKind
from halo.models.moe.family_specs import MoEFamilySpec
from halo.runtime import collectives
from halo.runtime.collectives import all_gather_cat, build_groups, gather_cat_to_rank
from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout.weight_push import _send_ep_expert_weights
from tests.common.ep_stubs import GatherStubLayer, RecordingForwarder, bare_ep_layer, signed_zero_nan
from tests.common.harness import gpu_test_main

LAYERS = 4
_SPEC = MoEFamilySpec(model_types=("gather_to_forwarder",), expert_layout=ExpertLayout(ExpertLayoutKind.FUSED))


def _fill(rank: int, layer: int, shape, device) -> torch.Tensor:
    values = torch.randn(shape, generator=torch.Generator().manual_seed(1000 * layer + rank)).to(device)
    return signed_zero_nan(values)


def _layer(rank, index, group, ep_size, device) -> GatherStubLayer:
    return GatherStubLayer(
        _SPEC,
        _fill(rank, index, (4, 64, 96), device),
        _fill(rank, index, (4, 96, 64), device),
        process_group=group,
        dispatch_ep_group=group,
        ep_size=ep_size,
    )


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and a.view(torch.int16).equal(b.view(torch.int16))


def _row(ctx, group_lists, ahead: int) -> bool:
    os.environ["HALO_WEIGHT_SYNC_GATHER_AHEAD"] = str(ahead)
    mine = next(i for i, ranks in enumerate(group_lists) if ctx.rank in ranks)
    group = build_groups(group_lists, mine=mine, what="gather test group")
    ep_size = len(group_lists[mine])
    layers = {f"layers.{i}": _layer(ctx.rank, i, group, ep_size, ctx.device) for i in range(LAYERS)}
    forwarder = RecordingForwarder() if ctx.rank == 0 else None
    guard = DeferredRankFailure("gather test")
    _send_ep_expert_weights(layers, forwarder, guard)
    guard.reject()
    torch.cuda.synchronize()
    # The old path over this rank's group, every rank of a group entering it.
    reference = {
        f"layers.{i}.{name}": tensor
        for i, layer in enumerate(layers.values())
        for name, tensor in layer.gather_expert_state_dict(device=ctx.device).items()
    }
    if ctx.rank != 0:
        return not forwarder
    return set(forwarder.sent) == set(reference) and all(
        _bitwise_equal(forwarder.sent[k], v) for k, v in reference.items()
    )


def _pair_wire(ctx) -> bool:
    groups = [[0, 1]] if ctx.world_size == 2 else [[0, 2], [1, 3]]
    mine = next(i for i, ranks in enumerate(groups) if ctx.rank in ranks)
    group = build_groups(groups, mine=mine, what="gather pair")
    ranks = groups[mine]
    bits = torch.arange(2**16, dtype=torch.int32, device=ctx.device) + 71 * ctx.rank
    local = bits.to(torch.int16).view(torch.bfloat16).reshape(256, 256).T
    reference = all_gather_cat(local, 0, group, 2)
    before = local.clone()
    window_bytes = 29_131
    windows = [min(window_bytes, local.nbytes - start) for start in range(0, local.nbytes, window_bytes)]
    broadcast = dist.broadcast
    passed = True
    for position, dst in enumerate(ranks):
        calls: list[tuple[int, int]] = []

        def observed(tensor, src, group):
            calls.append((src, tensor.nbytes))
            return broadcast(tensor, src=src, group=group)

        with (
            patch.object(collectives, "_GATHER_WINDOW_BYTES", window_bytes),
            patch.object(dist, "broadcast", observed),
        ):
            drained = gather_cat_to_rank(local, group, 2, dst=dst, receive=False)
            result = gather_cat_to_rank(local, group, 2, dst=dst, receive=ctx.rank == dst)
        expected = [(ranks[1 - position], size) for size in windows] * 2
        passed &= drained is None and calls == expected
        if ctx.rank == dst:
            passed &= result is not None and _bitwise_equal(result, reference)
        else:
            passed &= result is None
    return passed and _bitwise_equal(local.contiguous(), before.contiguous())


def _gptoss_interleaved_wire(ctx) -> dict[str, bool]:
    ranks = [0, 1] if ctx.world_size == 2 else [ctx.rank % 2, ctx.rank % 2 + 2]
    group = (
        dist.group.WORLD
        if ctx.world_size == 2
        else build_groups([[0, 2], [1, 3]], mine=ctx.rank % 2, what="interleaved gather")
    )
    bits = (torch.arange(2**16, dtype=torch.int32, device=ctx.device) + 71 * ctx.rank).to(torch.int16)
    gate = bits.view(torch.bfloat16).reshape(2, 128, 256)
    up = bits.flip(0).view(torch.bfloat16).reshape_as(gate)
    layer = bare_ep_layer(
        EPGptOssMoELayer,
        gate_proj_gmm=gate,
        up_proj_gmm=up,
        down_proj=gate.transpose(-1, -2).contiguous(),
        gate_proj_gmm_bias=gate[:, 0].contiguous(),
        up_proj_gmm_bias=up[:, 0].contiguous(),
        down_proj_bias=gate[:, 1].contiguous(),
    )
    layer.ep_config = SimpleNamespace(process_group=group, dispatch_ep_group=group, ep_size=2)
    warm_registered_kernels(layer)
    reference = layer.gather_expert_state_dict(device=ctx.device)
    writer, allocate = collectives._write_interleave, collectives._interleave_buffers
    stream = torch.cuda.Stream(device=ctx.device)
    checks = {"warmed": layer._gate_up_gather_vote is not None, "windowed": True, "agreed_fallback": True}
    for dst in ranks:
        for wanted, rejected_rank in ((True, None), (False, None), (True, ranks[0]), (True, ranks[1])):
            retain = wanted and ctx.rank == dst

            def checked_allocate(*args):
                if ctx.rank == rejected_rank:
                    raise torch.cuda.OutOfMemoryError("injected interleave allocation failure")
                return allocate(*args)

            with (
                patch.object(collectives, "_GATHER_WINDOW_BYTES", 29_120),
                patch.object(collectives, "_interleave_buffers", checked_allocate),
                patch.object(collectives, "_write_interleave", wraps=writer) as writes,
            ):
                issued = layer.start_gather_expert_state_dict(device=ctx.device, dst=dst, retain=retain, stream=stream)
                actual = issued.finish()
            correct = set(actual) == (set(reference) if retain else set()) and all(
                _bitwise_equal(tensor, reference[key]) for key, tensor in actual.items()
            )
            if rejected_rank is None:
                checks["windowed"] &= correct and (bool(writes.call_count) == (retain or ctx.rank != dst))
            else:
                checks["agreed_fallback"] &= correct and writes.call_count == 0
    return checks


def run(ctx):
    if ctx.world_size == 2:
        groupings = {"one_group_of_two": [[0, 1]]}
    elif ctx.world_size == 4:
        groupings = {"one_group_of_four": [[0, 1, 2, 3]], "two_groups_of_two": [[0, 1], [2, 3]]}
    else:
        raise ValueError("Run the expert gather test with two or four GPUs")
    checks = {
        f"{name}_ahead_{ahead}": _row(ctx, ranks, ahead) for name, ranks in groupings.items() for ahead in (0, 1)
    }
    checks["pair_wire_bytes_retained_or_drained"] = _pair_wire(ctx)
    checks.update(_gptoss_interleaved_wire(ctx))
    local = torch.tensor([all(checks.values())], device=ctx.device, dtype=torch.int32)
    dist.all_reduce(local, op=dist.ReduceOp.MIN)
    checks["every_rank_agrees"] = bool(local.item())
    return {"checks": checks}


main = gpu_test_main(min_world_size=2, prefix="ep_gather_forwarder")(run)

if __name__ == "__main__":
    main()
