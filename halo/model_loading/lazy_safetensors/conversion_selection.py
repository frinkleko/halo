"""Which transformers checkpoint conversions a lazy load plans its keys with: the family's whole mapping, as
``from_pretrained`` applies it, or for an fp32-master reread the ones the eager load recorded.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.core_model_loading import PrefixChange, WeightConverter
from transformers.integrations.bitsandbytes import Bnb4bitDeserialize

from halo.kernels.lowp.block_fp8 import SCALE_SUFFIX
from halo.kernels.lowp.static_fp8 import (
    STATIC_ACTIVATION_SCALE_SUFFIXES,
    decode_static_fp8_cuda,
    dequantize_static_fp8,
)
from halo.model_loading.checkpoint_keys import build_key_plan, resolve_model_conversions
from halo.model_loading.dtype import is_packed_4bit_parameter
from halo.model_loading.lazy_safetensors.conversion import (
    ConvertTargets,
    FanIn,
    dequantizes_loop_experts,
    lazy_key_mapping,
    mxfp4_dequantize_conversions,
)
from halo.models.introspection.config_access import text_config
from halo.models.moe.family_specs import find_moe_family_spec


def static_fp8_activation_scale(key: str) -> bool:
    """A quantization sidecar used by FP8 inference, with no BF16 tensor to populate."""
    return key.endswith(STATIC_ACTIVATION_SCALE_SUFFIXES)


def is_mistral_static_fp8(config: dict) -> bool:
    """Whether this is a Mistral4 text tower with per-matrix and per-expert static FP8 scales."""
    model_type = config.get("model_type")
    if model_type == "mistral3":
        model_type = (config.get("text_config") or {}).get("model_type")
    quantization = config.get("quantization_config") or {}
    return (
        model_type == "mistral4"
        and quantization.get("quant_method") == "fp8"
        and quantization.get("activation_scheme") == "static"
        and quantization.get("weight_block_size") is None
    )


@dataclass(frozen=True)
class MistralStaticFp8Decode:
    """Combine a static weight with its paired scale after both keys were read with the same expert slice."""

    siblings: tuple[str, ...]

    @property
    def dim(self) -> int:
        return 1

    def combine(self, first: torch.Tensor, siblings: Sequence[torch.Tensor]) -> torch.Tensor:
        (scale,) = siblings
        name = self.siblings[0].removesuffix(SCALE_SUFFIX)
        matrix = first.ndim == 2 and scale.numel() == 1
        expert_bank = first.ndim == 3 and scale.shape == (first.shape[0], 1, 1)
        if first.dtype != torch.float8_e4m3fn or scale.dtype != torch.bfloat16 or not (matrix or expert_bank):
            raise ValueError(
                f"{name}: expected an E4M3 matrix and scalar BF16 scale, or an E4M3 expert bank with BF16 "
                f"scales [E, 1, 1]; got {first.dtype} {tuple(first.shape)} and {scale.dtype} {tuple(scale.shape)}."
            )
        if first.is_cuda:
            return decode_static_fp8_cuda(first.contiguous(), scale.contiguous())
        return dequantize_static_fp8(first, scale, name)


def _add_static_fp8_scales(
    disk_keys: list[str], mapping: dict[str, str], converted: dict[str, ConvertTargets], packed: frozenset[str]
) -> None:
    """Pair the on-disk weights with their scale keys, after the family's usual checkpoint renames."""
    for scale in disk_keys:
        if not scale.endswith(SCALE_SUFFIX):
            continue
        weight = scale.removesuffix(SCALE_SUFFIX)
        if weight not in mapping:
            raise ValueError(f"Mistral static FP8 scale {scale!r} has no checkpoint weight {weight!r}.")
        targets = converted.get(weight) or ((mapping[weight], ()),)
        if all(target in packed for target, _ in targets):
            # The frozen shell has a distinct buffer for each scale. The lazy planner shards it with the weight.
            continue
        if any(isinstance(op, FanIn) for _, ops in targets for op in ops):
            raise ValueError(f"Mistral static FP8 weight {weight!r} also needs to combine other source weights.")
        decode = MistralStaticFp8Decode((scale,))
        converted[weight] = tuple((target, (decode, *ops)) for target, ops in targets)


def _keep_packed_loop_experts(conversions: list) -> list:
    """transformers dequantizes Inkling-2-Mini's NVFP4/MXFP8 experts to bf16 inside ``from_pretrained``
    (``Inkling2LoopDequantizeExperts``, four sources into one weight). The lazy loaders read them under Inkling 2's own
    entries instead, which keep the packed weight and its block scales apart for ``frozen_quantized_experts`` and read
    a bf16 checkpoint's experts, stored under the same keys, as Inkling 2's."""
    if not any(dequantizes_loop_experts(entry) for entry in conversions):
        return conversions
    packed = [
        copy.deepcopy(entry)
        for entry in get_checkpoint_conversion_mapping("inkling2_text")
        if getattr(entry, "_original_source_patterns", entry.source_patterns)[0].startswith(r"mlp\.experts\.w")
    ]
    if not packed:
        raise ValueError(
            "transformers' inkling2_text mapping names no expert entry, which Inkling-2-Mini's lazy load reads its "
            "packed experts with."
        )
    first = next(i for i, entry in enumerate(conversions) if dequantizes_loop_experts(entry))
    kept = [entry for entry in conversions if not dequantizes_loop_experts(entry)]
    return [*kept[:first], *packed, *kept[first:]]


def _registry_conversions(model: nn.Module) -> list:
    """The whole conversion mapping, as ``from_pretrained`` applies it. Each ``hub_conversion_keys`` entry must
    resolve, or its vendor-namespace checkpoint reads unconverted, which the planner skips, leaving the model at its
    meta-device init."""
    model_type = getattr(text_config(model.config), "model_type", "")
    spec = find_moe_family_spec(model_type)
    declared = []
    for key in spec.hub_conversion_keys if spec else ():
        entries = get_checkpoint_conversion_mapping(key)
        if not entries:
            raise ValueError(
                f"model_type {model_type!r} declares hub-conversion key {key!r}, but this transformers "
                f"build resolves no entries for it — its checkpoints are in a vendor namespace that "
                f"the lazy loader would then read unconverted. Drop the declaration if the family's "
                f"checkpoint became canonical, or pin a transformers that ships the mapping."
            )
        declared += entries
    conversions = resolve_model_conversions(model, add_legacy=True)
    if declared and not resolve_model_conversions(model, add_legacy=False):
        # A text model reading its composite's checkpoint where transformers keys the mapping under the composite
        # alone (Inkling): the composite's entries, then its text level dropped as ``qwen3_5_text``'s mapping does.
        text_level = PrefixChange(prefix_to_remove="language_model", model_prefix=model.base_model_prefix)
        conversions = [*declared, text_level, *conversions]
    return _keep_packed_loop_experts(conversions)


def family_key_mapping(
    model: nn.Module,
    disk_keys: list[str],
    *,
    replay_loaded: bool = False,
    native_mxfp4: bool = False,
    native_static_fp8: bool = False,
) -> tuple[dict[str, str], dict[str, ConvertTargets]]:
    """:func:`.conversion.lazy_key_mapping` planned through the family's whole mapping, or with ``replay_loaded`` the
    conversions an eager load recorded. ``native_mxfp4`` adds the dequantize entries ``from_pretrained`` takes for a
    native MXFP4 release, which a shell built without its ``quantization_config`` does not carry.
    ``native_static_fp8`` adds the Mistral static scale pairs after those conversions are planned."""
    if replay_loaded:
        # transformers records the broad Bnb4bitDeserialize template (target "weight"), which also matches
        # ordinary norms and embeddings as an identity; packed Params4bit are never masters, so it is skipped.
        conversions = [
            entry
            for entry in getattr(model, "_weight_conversions", None) or ()
            if not (
                isinstance(entry, WeightConverter)
                and entry.target_patterns == ["weight"]
                and "weight" in entry.source_patterns
                and len(entry.operations) == 1
                and type(entry.operations[0]) is Bnb4bitDeserialize
                and any(is_packed_4bit_parameter(param) for param in model.parameters())
            )
        ]
    else:
        conversions = _registry_conversions(model)
    if native_mxfp4:
        conversions = [*mxfp4_dequantize_conversions(), *conversions]
    plan = build_key_plan(
        disk_keys, model.state_dict(), conversions, getattr(model, "base_model_prefix", None) or None
    )
    mapping, converted = lazy_key_mapping(plan, model.config)
    if native_static_fp8:
        packed = frozenset(name for name, value in model.named_buffers() if value.dtype == torch.float8_e4m3fn)
        _add_static_fp8_scales(disk_keys, mapping, converted, packed)
    return mapping, converted
