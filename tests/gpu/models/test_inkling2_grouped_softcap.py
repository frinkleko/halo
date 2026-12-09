"""Bitwise exact softcapped SwiGLU through the wrapped single-rank Mini EP layer."""

from unittest.mock import patch

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSparseMoeBlock, Inkling2LoopTextConfig

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.inkling_softcap_swiglu import InklingSoftcapSwiGLU
from tests.common.harness import gpu_test_main
from tests.common.parallelism import single_process_ep_config


@gpu_test_main(exact_world_size=1)
def run(ctx):
    ctx.broadcast_seed()
    config = Inkling2LoopTextConfig(
        hidden_size=2304,
        moe_intermediate_size=1152,
        n_routed_experts=16,
        num_experts_per_tok=8,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
    )
    native = Inkling2LoopSparseMoeBlock(config).to(device=ctx.device, dtype=torch.bfloat16)
    with torch.no_grad():
        for parameter in native.parameters():
            parameter.normal_(std=0.02)
        native.gate.e_score_correction_bias.zero_()
    layer = EPInkling2LoopMoELayer(native, single_process_ep_config(16, use_grouped_gemm=True)).train()
    inputs = torch.randn((1, 4096, config.hidden_size), device=ctx.device, dtype=torch.bfloat16, requires_grad=True)
    gradient = torch.randn_like(inputs)
    parameters = (inputs, layer.gate.weight, layer.gate_up_proj, layer.down_proj)

    layer._warm_expert_kernels(ctx.device, inputs.dtype, config.hidden_size, config.num_experts_per_tok)
    expect_fused = (
        fused_glu_enabled()
        and torch.__version__.split("+", 1)[0] == "2.11.0"
        and torch.cuda.get_device_capability(ctx.device) == (9, 0)
    )

    def values():
        output = layer(inputs)
        gradients = torch.autograd.grad(output, parameters, gradient)
        return output.detach(), *gradients

    with patch.object(layer, "_fused_loop_swiglu_device", None):
        baseline = values()
    with patch.object(InklingSoftcapSwiGLU, "apply", wraps=InklingSoftcapSwiGLU.apply) as fused:
        optimized = values()
        assert (fused.call_count != 0) == expect_fused
    for actual, expected in zip(optimized, baseline, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return {"checks": {"softcap_output_and_gradients_bitwise": True}, "metrics": {"ep1_fusion": expect_fused}}


if __name__ == "__main__":
    run()
