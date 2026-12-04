"""Fused frozen residual normalization for the Muse Glimmer text decoder."""

import functools

import torch
from torch import nn
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextDecoderLayer,
)

from halo.kernels.frozen_sandwich_norm import frozen_sandwich_norm, warm_frozen_sandwich_norm
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import launcher_global_world_size


def _frozen_centered_norm(norm: nn.Module, device: torch.device) -> bool:
    return (
        type(norm) is MuseGlimmerTextCenteredRMSNorm
        and type(norm.weight) is nn.Parameter
        and norm.weight.device == device
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.is_contiguous()
        and not norm.weight.requires_grad
        and not (norm._forward_pre_hooks or norm._forward_hooks or norm._backward_pre_hooks or norm._backward_hooks)
    )


def _sandwich_layer_forward(upstream):
    @functools.wraps(upstream)
    @takes_legacy_cache_names
    def forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
    ):
        residual = hidden_states
        post = self.post_attention_layernorm
        pre = self.pre_feedforward_layernorm
        if (
            not getattr(self, "_halo_fused_sandwich_norm", False)
            or not self.training
            or cache is not None
            or not residual.is_cuda
            or residual.dtype != torch.bfloat16
            or not residual.is_contiguous()
            or residual.numel() == 0
            or not _frozen_centered_norm(post, residual.device)
            or not _frozen_centered_norm(pre, residual.device)
        ):
            return upstream(self, hidden_states, position_embeddings, attention_mask, position_ids, cache, **kwargs)

        attention, _ = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        if attention.dtype == residual.dtype and attention.is_contiguous():
            residual, hidden_states = frozen_sandwich_norm(
                attention, residual, post.weight, pre.weight, post.eps, pre.eps
            )
        else:
            residual = residual + post(attention)
            hidden_states = pre(residual)
        return residual + self.post_feedforward_layernorm(self.mlp(hidden_states))

    forward._halo_fused_sandwich_norm = True
    return forward


def install_muse_glimmer_sandwich_norm(model: nn.Module) -> None:
    """Install the compact residual pair on eligible single-rank Hopper text decoders."""
    if launcher_global_world_size() != 1 or not torch.cuda.is_available():
        return
    installed = False
    warmed = set()
    for module in model.modules():
        if type(module) is not MuseGlimmerTextDecoderLayer or not 0 < module.hidden_size <= 8192:
            continue
        core_weight = module.input_layernorm.weight
        device = core_weight.device
        if device.type == "cpu":
            device = torch.device("cuda", torch.cuda.current_device())
        if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
            continue
        post, pre = module.post_attention_layernorm, module.pre_feedforward_layernorm
        if type(post) is not MuseGlimmerTextCenteredRMSNorm or type(pre) is not MuseGlimmerTextCenteredRMSNorm:
            continue
        key = (device, module.hidden_size)
        if key not in warmed:
            warm_frozen_sandwich_norm(device, module.hidden_size, post.eps, pre.eps)
            warmed.add(key)
        module._halo_fused_sandwich_norm = True
        installed = True
    owner = MuseGlimmerTextDecoderLayer
    if installed and not getattr(owner.forward, "_halo_fused_sandwich_norm", False):
        verify_upstream_parameters(
            owner.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
            "MuseGlimmerTextDecoderLayer fused sandwich norm",
        )
        patch_layer_forward(owner, _sandwich_layer_forward(owner.forward))
