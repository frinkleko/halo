#!/usr/bin/env python
"""The two-rank Mistral EP loader preserves logits and attention-adapter gradients over its static FP8 release."""

from pathlib import Path

import torch
import torch.distributed as dist
from peft import get_peft_model
from safetensors.torch import save_file
from transformers import Mistral4Config, Mistral4ForCausalLM

from halo.configs.script_arguments import ModelArguments
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.ep import load_ep_model
from halo.model_loading.parallel.model_source import ModelSource
from halo.model_loading.parallel.peft_setup import build_peft_config
from halo.model_loading.parallel.whole_model import warm_attention_kernels
from tests.common.distributed import cleanup_dirs, pin_deterministic_ep_dispatch, shared_scratch_dir
from tests.common.harness import gpu_test_main
from tests.common.models import TINY_MISTRAL4_CONFIG


def _write_release(path: Path) -> None:
    torch.manual_seed(4114)
    config = Mistral4Config(**TINY_MISTRAL4_CONFIG)
    model = Mistral4ForCausalLM(config)
    weights = {}
    for name, value in model.state_dict().items():
        if name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
            scales = torch.linspace(0.125, 0.625, value.shape[0], dtype=torch.bfloat16).view(-1, 1, 1)
            weights[name] = (value.float() / scales.float()).to(torch.float8_e4m3fn).contiguous()
            weights[name + "_scale_inv"] = scales
        else:
            weights[name] = value.to(torch.bfloat16).contiguous().clone()
    config.quantization_config = {"quant_method": "fp8", "activation_scheme": "static", "weight_block_size": None}
    config.save_pretrained(path)
    save_file(weights, path / "model.safetensors")


def _lora_update(source, ids, frozen):
    config = Mistral4Config.from_pretrained(source.local_dir)
    config._attn_implementation = "eager"
    options = ParallelismConfig(ep_size=2, ep_scope="node", frozen_quantized_experts=frozen)
    model = load_ep_model(
        source,
        options,
        Mistral4ForCausalLM,
        {"config": config, "dtype": torch.bfloat16, "trust_remote_code": False},
        preserve_checkpoint_precision=False,
    )
    layers = [child for child in model.modules() if isinstance(child, EPMistral4MoELayer)]
    assert layers and all(layer.has_frozen_banks == frozen for layer in layers)
    warm_attention_kernels(model, dtype=torch.bfloat16)
    torch.manual_seed(345)
    args = ModelArguments(
        model_name_or_path=source.local_dir, use_peft=True, lora_r=8, lora_alpha=16, lora_target_modules=["q_a_proj"]
    )
    model = get_peft_model(model, build_peft_config(model, args))
    model.train()
    output = model(input_ids=ids, labels=ids, use_cache=False)
    output.loss.backward()
    grads = {
        name: p.grad.detach().cpu() for name, p in model.named_parameters() if p.requires_grad and p.grad is not None
    }
    return output.logits.detach().cpu(), output.loss.detach().cpu(), grads


def run(ctx):
    pin_deterministic_ep_dispatch()
    directory = shared_scratch_dir("mistral_frozen_static_fp8")
    if ctx.rank == 0:
        ctx.on_teardown(lambda: cleanup_dirs(directory))
        _write_release(Path(directory))
    ctx.barrier()
    source = ModelSource(directory, None, directory)
    ids = (torch.arange(1, 65, device=ctx.device).view(1, -1) + 71 * ctx.rank).remainder(512)
    baseline_logits, baseline_loss, baseline_grads = _lora_update(source, ids, False)
    frozen_logits, frozen_loss, frozen_grads = _lora_update(source, ids, True)
    checks = {
        "logits_equal": torch.equal(baseline_logits, frozen_logits),
        "loss_equal": torch.equal(baseline_loss, frozen_loss),
        "nonzero_adapter_gradients_equal": bool(baseline_grads)
        and baseline_grads.keys() == frozen_grads.keys()
        and any(bool(grad.abs().max()) for grad in baseline_grads.values())
        and all(torch.equal(grad, frozen_grads[name]) for name, grad in baseline_grads.items()),
    }
    verdicts = torch.tensor(list(checks.values()), device=ctx.device, dtype=torch.int32)
    dist.all_reduce(verdicts, op=dist.ReduceOp.MIN)
    return {"checks": dict(zip(checks, map(bool, verdicts.tolist()), strict=True))}


main = gpu_test_main(exact_world_size=2, prefix="mistral_static_fp8_frozen_lora")(run)

if __name__ == "__main__":
    main()
