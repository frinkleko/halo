"""Check both sides of the checkpointed Inkling Mini message blend's size cutoff."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.kernels.inkling_message_mix import InklingMessageMix
from halo.models.families import inkling2
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.harness import gpu_test_main


@gpu_test_main(exact_world_size=2)
def run(ctx):
    ctx.broadcast_seed()
    width = 2304
    config = SimpleNamespace(hidden_size=width, loop_gate_rank=64, rms_norm_eps=1e-6)
    inkling2.apply_inkling2_patches()
    gate = Inkling2LoopMessageGate(config).to(ctx.device).train()
    warm_registered_kernels(gate)
    has_kernel = torch.cuda.get_device_capability(ctx.device) == (9, 0) and (
        torch.__version__.split("+", 1)[0] == "2.11.0"
    )
    scoped_checkpoint = scoped_checkpoint_func(checkpoint)
    rows_below = inkling2._MESSAGE_MIX_MIN_BYTES // (width * 4)

    def values(hidden, message, incoming):
        gate.zero_grad(set_to_none=True)
        hidden.grad = message.grad = None
        output = scoped_checkpoint(gate, hidden, message, use_reentrant=True)
        output.backward(incoming)
        return output.detach(), hidden.grad, message.grad, *(parameter.grad for parameter in gate.parameters())

    for rows in (rows_below, rows_below + 1):
        hidden = torch.randn(1, rows, width, device=ctx.device, requires_grad=True)
        message = torch.randn(1, rows, 4, width, device=ctx.device)[:, :, 2].detach().requires_grad_()
        incoming = torch.randn_like(hidden)

        with patch.object(inkling2, "supports_inkling_message_mix", return_value=False):
            expected = values(hidden, message, incoming)
        with patch.object(InklingMessageMix, "apply", wraps=InklingMessageMix.apply) as fused:
            actual = values(hidden, message, incoming)
        assert fused.call_count == (2 if has_kernel and rows > rows_below else 0)
        for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
            assert torch.equal(
                actual_tensor.contiguous().view(torch.int32), expected_tensor.contiguous().view(torch.int32)
            )

    return {"checks": {"cutoff_dispatch_and_gradients": True}, "metrics": {"hopper_kernel": has_kernel}}


if __name__ == "__main__":
    run()
