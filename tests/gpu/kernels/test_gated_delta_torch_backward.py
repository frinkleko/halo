#!/usr/bin/env python
"""Halo's torch gated chunk backward against fla's Triton kernel and an fp32 recurrence, at Qwen3.5's GatedDeltaNet
shapes on a packed row.

Where fla refuses its Triton kernel (SM90 under Triton 3.4.0 to 3.7.0, fla #640), the op must train through the torch
backward and match the recurrence. Elsewhere the torch backward, forced, must match fla's kernel and the recurrence.
"""

import os
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F
from fla.ops.common import chunk_o
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule

from halo.kernels import gated_delta_backward
from halo.kernels.fla_launch import apply_fla_launch_options
from halo.kernels.gated_delta_backward import (
    TorchGatedBackwardBackend,
    chunk_bwd_dqkwg_torch,
    uses_torch_gated_backward,
    warm_gated_gradient_stores,
    warm_gated_state_dot,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, max_abs_rel_err, worst_relative_l2
from tests.common.rank_log import log

SEED = 1234
# Qwen3.5-9B's GatedDeltaNet: 16 query/key heads for 32 value heads, head dim 128.
HEADS, VALUE_HEADS, HEAD_DIM = 16, 32, 128
# One packed row of four documents, the layout the padding-free collators emit.
CU_SEQLENS = (0, 896, 2048, 3584, 4096)
OP_INPUTS = ("q", "k", "v", "beta", "g")
GRADS = tuple(f"d{name}" for name in OP_INPUTS)
# fla's restricted Blackwell op scores above 0.9999 against this recurrence (test_fla_blackwell_autotune).
TOL_GRAD_COS = 0.9999
TOL_GRAD_REL = 2e-2
TOL_KERNEL_MAXREL = 2e-2


def _inputs(device) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    total = CU_SEQLENS[-1]
    rand = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    a_log = torch.empty(VALUE_HEADS).uniform_(0.01, 16, generator=gen).log()
    leaves = {
        "q": rand(1, total, HEADS, HEAD_DIM).to(torch.bfloat16),
        "k": rand(1, total, HEADS, HEAD_DIM).to(torch.bfloat16),
        "v": rand(1, total, VALUE_HEADS, HEAD_DIM).to(torch.bfloat16),
        "beta": rand(1, total, VALUE_HEADS).sigmoid().to(torch.bfloat16),
        "g": -a_log.exp() * F.softplus(rand(1, total, VALUE_HEADS) + 1.0),
        "do": rand(1, total, VALUE_HEADS, HEAD_DIM),
    }
    return {name: tensor.to(device) for name, tensor in leaves.items()}


def _fresh(leaves, dtype=None) -> dict[str, torch.Tensor]:
    return {name: leaves[name].detach().to(dtype or leaves[name].dtype).clone().requires_grad_() for name in OP_INPUTS}


def _run(leaves) -> dict[str, torch.Tensor]:
    inputs = _fresh(leaves)
    cu_seqlens = torch.tensor(CU_SEQLENS, device=leaves["q"].device, dtype=torch.long)
    o, _ = chunk_gated_delta_rule(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        g=inputs["g"],
        beta=inputs["beta"],
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=True,
    )
    (o.float() * leaves["do"]).sum().backward()
    return {"o": o.detach(), **{f"d{name}": inputs[name].grad for name in OP_INPUTS}}


def _reference(leaves) -> dict[str, torch.Tensor]:
    """fla's naive recurrence in fp32, one document at a time from a zero state, query/key heads repeated per group."""
    inputs = _fresh(leaves, torch.float32)
    group = VALUE_HEADS // HEADS
    q, k = (F.normalize(inputs[name], dim=-1, eps=1e-6).repeat_interleave(group, dim=2) for name in ("q", "k"))
    outputs = [
        naive_recurrent_gated_delta_rule(
            q[:, s:e], k[:, s:e], inputs["v"][:, s:e], inputs["beta"][:, s:e], inputs["g"][:, s:e]
        )[0]
        for s, e in zip(CU_SEQLENS[:-1], CU_SEQLENS[1:], strict=True)
    ]
    o = torch.cat(outputs, dim=1)
    (o * leaves["do"]).sum().backward()
    return {"o": o.detach(), **{f"d{name}": inputs[name].grad for name in OP_INPUTS}}


def _check_op_against_recurrence(leaves, reference) -> None:
    """The op's gradients through the torch backward alone, in direction and in size: fla's TileLang backend, where
    one is installed, would take the call first."""
    calls = []
    kernel = TorchGatedBackwardBackend.chunk_bwd_dqkwg
    counted = lambda *args, **kwargs: calls.append(1) or kernel(*args, **kwargs)  # noqa: E731
    TorchGatedBackwardBackend.chunk_bwd_dqkwg = staticmethod(counted)
    os.environ["FLA_TILELANG"] = "0"
    result = _run(leaves)
    assert calls, "fla dispatched the gated chunk backward elsewhere: the torch backward never ran"
    worst = min(cos_sim(result[name], reference[name], label=name) for name in GRADS)
    error, name = worst_relative_l2({name: result[name] for name in GRADS}, {name: reference[name] for name in GRADS})
    log(f"  torch backward: worst gradient cosine vs recurrence {worst:.6f}, worst relative L2 {error:.2e} ({name})")
    assert worst > TOL_GRAD_COS, f"worst gradient cosine {worst:.6f} under {TOL_GRAD_COS}"
    assert error < TOL_GRAD_REL, f"{name} is {error:.2e} from the recurrence in relative L2, over {TOL_GRAD_REL:.0e}"


def _kernel_call(device) -> dict[str, torch.Tensor]:
    """A ``chunk_bwd_dqkwg`` call at the op's shapes: bf16 q/k/v/do/w/dv, fp32 log2 gates, bf16 states."""
    gen = torch.Generator(device="cpu").manual_seed(SEED + 1)
    total, chunks = (
        CU_SEQLENS[-1],
        sum(-(-(e - s) // 64) for s, e in zip(CU_SEQLENS[:-1], CU_SEQLENS[1:], strict=True)),
    )
    rand = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    lengths = [e - s for s, e in zip(CU_SEQLENS[:-1], CU_SEQLENS[1:], strict=True)]
    gates = torch.cat(
        [-F.softplus(rand(1, n, VALUE_HEADS)).view(1, -1, 64, VALUE_HEADS).cumsum(2).flatten(1, 2) for n in lengths], 1
    )
    call = {
        "q": F.normalize(rand(1, total, HEADS, HEAD_DIM), dim=-1),
        "k": F.normalize(rand(1, total, HEADS, HEAD_DIM), dim=-1),
        "v": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "do": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "w": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "dv": rand(1, total, VALUE_HEADS, HEAD_DIM),
        "h": rand(1, chunks, VALUE_HEADS, HEAD_DIM, HEAD_DIM) * 0.1,
        "dh": rand(1, chunks, VALUE_HEADS, HEAD_DIM, HEAD_DIM) * 0.1,
    }
    call = {name: tensor.to(device, torch.bfloat16) for name, tensor in call.items()}
    call["g"] = (gates / torch.log(torch.tensor(2.0))).to(device)
    call["cu_seqlens"] = torch.tensor(CU_SEQLENS, device=device, dtype=torch.long)
    # fla's Triton kernel compiles only with the scale passed; the layers pass their own.
    call["scale"] = HEAD_DIM**-0.5
    return call


def _check_against_kernel(device) -> None:
    call = _kernel_call(device)
    expected = chunk_o.chunk_bwd_dqkwg(**call)
    got = chunk_bwd_dqkwg_torch(**call)
    for name, want, have in zip(("dq", "dk", "dw", "dg"), expected, got, strict=True):
        error = max_abs_rel_err(have.float(), want.float())
        log(f"  {name}: max-rel vs fla's Triton kernel {error:.2e}")
        assert error < TOL_KERNEL_MAXREL, f"{name} max-rel {error:.2e} vs fla's kernel exceeds {TOL_KERNEL_MAXREL:.0e}"


def _check_autocast_is_ignored(device) -> None:
    """fla's backward restores the forward's autocast, under which a matmul of fp32 operands returns bf16."""
    call = _kernel_call(device)
    expected = chunk_bwd_dqkwg_torch(**call)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        got = chunk_bwd_dqkwg_torch(**call)
    for name, want, have in zip(("dq", "dk", "dw", "dg"), expected, got, strict=True):
        assert have.dtype == want.dtype, f"{name} came back {have.dtype} under autocast, {want.dtype} without"
        assert torch.equal(have, want), f"{name} differs under bf16 autocast"


def _check_warmed_device_stores(device) -> None:
    call = _kernel_call(device)
    # Exercise partial chunks with and without dw; the group and both layouts match the live FLA calls.
    call["cu_seqlens"] = torch.tensor([0, 895, 2048, 3584, 4096], device=device)
    for name in ("h", "dh"):
        call[name] = torch.cat((call[name], call[name][:, :1]), dim=1)
    layouts = (dict(call, state_v_first=False), dict(call, state_v_first=True, w=None, dv=None))
    expected = [chunk_bwd_dqkwg_torch(**inputs) for inputs in layouts]
    warm_gated_gradient_stores(device)
    with (
        patch.object(torch, "get_float32_matmul_precision", return_value="high"),
        patch.object(gated_delta_backward, "_store_gradient", wraps=gated_delta_backward._store_gradient) as store,
    ):
        actual = [chunk_bwd_dqkwg_torch(**inputs) for inputs in layouts]
    assert store.call_count == 14, (
        f"expected all gradients from both slices to use device stores, got {store.call_count}"
    )
    for stock, warmed in zip(expected, actual, strict=True):
        for a, b in zip(stock, warmed, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def _check_tensor_core_matmuls(device) -> None:
    call = _kernel_call(device)
    with patch.object(torch, "get_float32_matmul_precision", return_value="high"):
        expected = chunk_bwd_dqkwg_torch(**call)
    with patch.object(
        gated_delta_backward, "_batched_tensor_core_fp32", wraps=gated_delta_backward._batched_tensor_core_fp32
    ) as matmul:
        actual = chunk_bwd_dqkwg_torch(**call)
    assert matmul.call_count > 0, "the BF16 tensor-core matmul did not execute"
    error, name = worst_relative_l2(
        dict(zip(("dq", "dk", "dw", "dg"), actual, strict=True)),
        dict(zip(("dq", "dk", "dw", "dg"), expected, strict=True)),
    )
    log(f"  tensor-core GEMM: worst relative L2 vs widened operands {error:.2e} ({name})")
    assert error < 2e-3, f"{name} differs from widened-operand matmul by {error:.2e} relative L2"


def _check_packed_gradient_inputs(device) -> None:
    call = _kernel_call(device)
    # Start the second document inside a chunk and give its state an additional slot.
    call["cu_seqlens"] = torch.tensor([0, 895, 2048, 3584, 4096], device=device)
    for name in ("h", "dh"):
        call[name] = torch.cat((call[name], call[name][:, :1]), dim=1)
    with patch.object(gated_delta_backward, "_PACK_GROUPS", ()):
        expected = chunk_bwd_dqkwg_torch(**call)
    with patch.object(
        gated_delta_backward, "_pack_gradient_input", wraps=gated_delta_backward._pack_gradient_input
    ) as pack:
        actual = chunk_bwd_dqkwg_torch(**call)
    assert pack.call_count == 12, f"expected six packed operands from each slice, got {pack.call_count}"
    for name, left, right in zip(("dq", "dk", "dw", "dg"), expected, actual, strict=True):
        assert torch.equal(left, right), f"{name} differs with packed gradient inputs"


def _check_state_dot(device) -> None:
    call = _kernel_call(device)
    gla_call = dict(call, w=None, dv=None)
    expected = chunk_bwd_dqkwg_torch(**call)
    expected_gla = chunk_bwd_dqkwg_torch(**gla_call)
    warm_gated_state_dot(device)
    with patch.object(
        gated_delta_backward, "_state_inner_product", wraps=gated_delta_backward._state_inner_product
    ) as dot:
        actual = chunk_bwd_dqkwg_torch(**call)
        assert dot.call_count > 0, "the GatedDeltaNet reduction did not run"
        dot.reset_mock()
        actual_gla = chunk_bwd_dqkwg_torch(**gla_call)
        assert not dot.called, "simple GLA used the GatedDeltaNet reduction"
    for old, new in zip(expected[:3], actual[:3], strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)
    torch.testing.assert_close(expected[3], actual[3], rtol=2e-5, atol=1e-4)
    for old, new in zip(expected_gla, actual_gla, strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="test_gated_delta_torch_backward")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    apply_fla_launch_options()
    leaves = _inputs(ctx.device)
    reference = _reference(leaves)
    log("\n--- torch backward under bf16 autocast ---")
    record_check(checks, "torch_backward_ignores_autocast", lambda: _check_autocast_is_ignored(ctx.device))
    if uses_torch_gated_backward():
        log("\n--- fla refuses its Triton kernel here: the op trains through the torch backward ---")
        record_check(checks, "warmed_stores_match_torch", lambda: _check_warmed_device_stores(ctx.device))
        record_check(checks, "tensor_core_matmuls_match_widened", lambda: _check_tensor_core_matmuls(ctx.device))
        record_check(checks, "packed_gradient_inputs_match_torch", lambda: _check_packed_gradient_inputs(ctx.device))
        record_check(checks, "gated_state_dot_matches_torch", lambda: _check_state_dot(ctx.device))
        record_check(checks, "refused_op_matches_recurrence", lambda: _check_op_against_recurrence(leaves, reference))
        return {"checks": checks}
    log("\n--- torch backward vs fla's Triton kernel ---")
    record_check(checks, "torch_backward_matches_kernel", lambda: _check_against_kernel(ctx.device))
    log("\n--- forced torch backward through the op ---")
    gated_delta_backward.uses_torch_gated_backward = lambda: True
    record_check(checks, "forced_op_matches_recurrence", lambda: _check_op_against_recurrence(leaves, reference))
    return {"checks": checks}


if __name__ == "__main__":
    if not torch.cuda.is_available():
        log("SKIP: needs a CUDA device")
        sys.exit(0)
    run()
