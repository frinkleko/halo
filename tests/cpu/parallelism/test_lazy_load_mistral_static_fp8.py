#!/usr/bin/env python
"""Mistral EP lazy loads the release's paired FP8 weights and BF16 scales."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import Mistral4Config, Mistral4ForCausalLM

from halo.checkpoint.tools.fp8_dequant import static_fp8_rules
from halo.kernels.lowp.frozen_bank import build_frozen_banks
from halo.model_loading.lazy_safetensors.materialization import SafetensorsWeightLoader
from halo.model_loading.parallel import ep as ep_loading
from halo.model_loading.parallel.frozen_experts import (
    apply_frozen_bank_slots,
    reject_packed_release_without_frozen_experts,
)
from halo.model_loading.parallel.lazy_plan import LAZY_QUANTIZED, lazy_load_blocker, lazy_load_prologue
from halo.model_loading.parallel.model_source import ModelSource
from halo.models.moe.family_specs import MISTRAL4
from tests.common.models import TINY_MISTRAL4_CONFIG

_EXPERT = "model.layers.0.mlp.experts.gate_up_proj"
_DENSE = "model.layers.0.self_attn.q_a_proj.weight"
_PLAIN = "model.norm.weight"
_ACTIVATION = "model.layers.0.self_attn.q_a_proj.activation_scale"
_QUANTIZATION = {"quant_method": "fp8", "activation_scheme": "static", "weight_block_size": None}


def _shell(config):
    with torch.device("meta"):
        return Mistral4ForCausalLM(config)


@pytest.fixture
def checkpoint(tmp_path):
    config = Mistral4Config(**TINY_MISTRAL4_CONFIG)
    config.quantization_config = dict(_QUANTIZATION)
    config.save_pretrained(tmp_path)
    live = _shell(config).state_dict()
    weights = {}
    for key in (_EXPERT, _DENSE):
        shape = live[key].shape
        weights[key] = ((torch.arange(shape.numel()).reshape(shape) % 31 - 15) / 8).to(torch.float8_e4m3fn)
    experts = live[_EXPERT].shape[0]
    weights[_EXPERT + "_scale_inv"] = torch.linspace(0.125, 0.875, experts, dtype=torch.bfloat16).view(-1, 1, 1)
    weights[_DENSE + "_scale_inv"] = torch.tensor(0.35, dtype=torch.bfloat16)
    weights[_PLAIN] = torch.full(live[_PLAIN].shape, 0.125, dtype=torch.bfloat16)
    weights[_ACTIVATION] = torch.tensor([2.0], dtype=torch.bfloat16)
    save_file(weights, str(tmp_path / "model.safetensors"))
    return tmp_path, weights


def _plan(path, config, ep_config):
    return lazy_load_prologue(
        str(path),
        config,
        ep_config,
        dtype=torch.bfloat16,
        meta_init_phase="test_mistral_static_fp8",
        build_meta_shell=lambda _: _shell(config),
    )


def test_only_enabled_mistral_static_fp8_passes_the_quantized_gate(checkpoint):
    path, _ = checkpoint
    assert lazy_load_blocker(str(path)) == LAZY_QUANTIZED
    assert lazy_load_blocker(str(path), allow_mistral_static_fp8=True) is None
    config_file = path / "config.json"
    config = json.loads(config_file.read_text())
    config["quantization_config"]["weight_block_size"] = [128, 128]
    config_file.write_text(json.dumps(config))
    assert lazy_load_blocker(str(path), allow_mistral_static_fp8=True) == LAZY_QUANTIZED


@pytest.mark.parametrize("rank", (0, 1))
def test_lazy_load_matches_the_shipped_bf16_converter_on_each_rank(checkpoint, rank):
    path, weights = checkpoint
    config = Mistral4Config.from_pretrained(path)
    experts = TINY_MISTRAL4_CONFIG["n_routed_experts"]
    start, end = rank * experts // 2, (rank + 1) * experts // 2
    ep_config = SimpleNamespace(
        ep_size=2,
        expert_tp_size=1,
        num_rank_blocks=1,
        num_experts=experts,
        expert_start_idx=start,
        expert_end_idx=end,
    )
    plan = _plan(path, config, ep_config)
    assert not hasattr(plan.model.config, "quantization_config")
    assert _ACTIVATION not in plan.weight_map
    assert {weight.model_key for weight in plan.plans} == {_EXPERT, _DENSE, _PLAIN}
    SafetensorsWeightLoader(str(path), plan.weight_map).load_into_model(plan.model, plan.plans, plan.dtype)
    materialized = plan.model.state_dict()
    oracle = static_fp8_rules(str(path))
    for key in (_EXPERT, _DENSE, _PLAIN):
        expected = oracle.convert(key, weights[key], weights.get(key + "_scale_inv"))
        if key == _EXPERT:
            expected = expected[start:end]
        assert materialized[key].dtype == torch.bfloat16
        assert torch.equal(materialized[key].view(torch.int16), expected.view(torch.int16)), key


def test_other_parallel_paths_refuse_native_static_fp8(checkpoint):
    path, _ = checkpoint
    config = Mistral4Config.from_pretrained(path)
    with pytest.raises(ValueError, match="without expert tensor or pipeline"):
        _plan(path, config, None)


def test_static_release_still_loads_without_frozen_experts(checkpoint):
    path, _ = checkpoint
    reject_packed_release_without_frozen_experts(Mistral4Config.from_pretrained(path))


@pytest.mark.parametrize("frozen", (False, True))
def test_ep_entry_dispatches_static_fp8_to_the_lazy_loader(checkpoint, monkeypatch, frozen):
    path, _ = checkpoint
    ep_config = SimpleNamespace(ep_size=2)
    source = ModelSource(str(path), None, str(path))
    pc = SimpleNamespace(
        ep_config=lambda: ep_config,
        ep_lazy_loading=True,
        fp32_non_ep_params=False,
        frozen_quantized_experts=frozen,
        is_expert_tp_mode=False,
        is_tp_mode=False,
        is_cp_mode=False,
    )
    result = object()

    def lazy_load(location, layout, *, frozen_quantized_experts, **_):
        assert location == str(path) and layout is ep_config
        assert frozen_quantized_experts is frozen
        return result

    monkeypatch.setattr(ep_loading, "load_ep_model_lazy", lazy_load)
    monkeypatch.setattr(ep_loading, "timed_global_load", lambda family, mode, fn: fn())
    assert ep_loading.load_ep_model(source, pc, None, {}, preserve_checkpoint_precision=False) is result


@pytest.mark.parametrize("rank", (0, 1))
def test_frozen_static_fp8_keeps_local_bank_bytes_and_decodes_the_other_weights(checkpoint, rank):
    path, weights = checkpoint
    config = Mistral4Config.from_pretrained(path)
    model_keys = _shell(config).state_dict()
    for name, tensor in model_keys.items():
        if not name.endswith((".experts.gate_up_proj", ".experts.down_proj")) or name in weights:
            continue
        weights[name] = torch.full(tensor.shape, 0.5).to(torch.float8_e4m3fn)
        weights[name + "_scale_inv"] = torch.linspace(0.125, 0.875, tensor.shape[0], dtype=torch.bfloat16).view(
            -1, 1, 1
        )
    save_file(weights, str(path / "model.safetensors"))

    experts = TINY_MISTRAL4_CONFIG["n_routed_experts"]
    start, end = rank * experts // 2, (rank + 1) * experts // 2
    ep_config = SimpleNamespace(
        ep_size=2,
        expert_tp_size=1,
        num_rank_blocks=1,
        num_experts=experts,
        expert_start_idx=start,
        expert_end_idx=end,
        grouped_gemm_enabled=True,
    )

    def frozen_shell(_):
        shell = _shell(config)
        apply_frozen_bank_slots(shell, str(path))
        return shell

    plan = lazy_load_prologue(
        str(path),
        config,
        ep_config,
        dtype=torch.bfloat16,
        meta_init_phase="test_mistral_frozen_static_fp8",
        build_meta_shell=frozen_shell,
        frozen_quantized_experts=True,
    )
    SafetensorsWeightLoader(str(path), plan.weight_map).load_into_model(plan.model, plan.plans, plan.dtype)
    module_path = _EXPERT.rpartition(".")[0]
    local_experts = plan.model.get_submodule(module_path)
    banks = build_frozen_banks(local_experts, MISTRAL4.frozen_expert_slots, start, end, already_sharded=True)
    oracle = static_fp8_rules(str(path))
    for name, bank in banks.items():
        key = f"{module_path}.{name}"
        raw = weights[key][start:end]
        scales = weights[key + "_scale_inv"][start:end]
        assert bank.data.dtype == torch.float8_e4m3fn
        assert torch.equal(bank.data.view(torch.uint8), raw.view(torch.uint8))
        assert torch.equal(bank.scales, scales)
        assert torch.equal(bank.dequantize_linear(), oracle.convert(key, raw, scales))
    assert not tuple(local_experts.parameters())
    actual_dense = plan.model.state_dict()[_DENSE]
    assert torch.equal(actual_dense, oracle.convert(_DENSE, weights[_DENSE], weights[_DENSE + "_scale_inv"]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
