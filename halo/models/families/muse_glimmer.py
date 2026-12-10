"""Frozen residual normalization and memory-bounded loss for Muse Glimmer."""

import functools
import logging
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerForConditionalGeneration,
    MuseGlimmerTextCenteredRMSNorm,
    MuseGlimmerTextDecoderLayer,
)

from halo.kernels.frozen_sandwich_norm import (
    frozen_centered_norm,
    frozen_residual_norm,
    frozen_sandwich_norm,
    warm_frozen_sandwich_norm,
)
from halo.kernels.tiled_cross_entropy import TiledCrossEntropy, resolve_cross_entropy_tile_rows
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import launcher_global_world_size

logger = logging.getLogger(__name__)


def _available_torch_cuda_bytes(device: torch.device) -> int:
    free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    active = stats["active_bytes.all.current"]
    cached = max(0, stats["reserved_bytes.all.current"] - active - stats["inactive_split_bytes.all.current"])
    limit = int(total * torch.cuda.memory.get_per_process_memory_fraction(device))
    return min(free + cached, max(0, limit - active))


def _muse_glimmer_causal_loss(
    self, logits, labels, vocab_size, num_items_in_batch=None, ignore_index=-100, shift_labels=None, **kwargs
):
    targets = labels if shift_labels is None else shift_labels
    if (
        self.training
        and torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and type(logits) is torch.Tensor
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.requires_grad
        and logits.ndim >= 2
        and logits.is_contiguous()
        and not logits.is_neg()
        and logits.size(-1) == vocab_size > 0
        and type(targets) is torch.Tensor
        and targets.ndim > 0
        and targets.device == logits.device
        and targets.dtype == torch.long
        and targets.is_contiguous()
        and targets.numel() * vocab_size == logits.numel()
        and ignore_index == -100
        and num_items_in_batch is None
        and logits.device.index == torch.cuda.current_device()
        and torch.cuda.get_allocator_backend() == "native"
        and not torch.cuda.is_current_stream_capturing()
    ):
        available = _available_torch_cuda_bytes(logits.device)
        tile_rows = resolve_cross_entropy_tile_rows(logits, available)
        if tile_rows and torch.autograd.forward_ad.unpack_dual(logits).tangent is None:
            if not getattr(self, "_halo_tiled_cross_entropy_logged", False):
                logger.info(
                    "Muse Glimmer uses %d-row Torch cross-entropy tiles with %d CUDA bytes available "
                    "for %d logits at vocabulary width %d",
                    tile_rows,
                    available,
                    logits.numel(),
                    vocab_size,
                )
                self._halo_tiled_cross_entropy_logged = True
            if shift_labels is None:
                targets = F.pad(targets, (0, 1), value=ignore_index)[..., 1:].contiguous()
            return TiledCrossEntropy.apply(logits.view(-1, vocab_size), targets.view(-1), ignore_index, tile_rows)
    return ForCausalLMLoss(logits, labels, vocab_size, num_items_in_batch, ignore_index, shift_labels, **kwargs)


def install_muse_glimmer_tiled_cross_entropy(model: nn.Module) -> None:
    """Install the pressure-aware loss on single-rank Glimmer models with the stock loss."""
    if launcher_global_world_size() != 1 or not torch.cuda.is_available():
        return
    if torch.__version__.split("+", 1)[0] != "2.11.0":
        return
    for module in model.modules():
        if type(module) is MuseGlimmerForConditionalGeneration and module.loss_function is ForCausalLMLoss:
            verify_upstream_parameters(
                ForCausalLMLoss,
                ("logits", "labels", "vocab_size", "num_items_in_batch", "ignore_index", "shift_labels", "kwargs"),
                "Muse Glimmer tiled causal loss",
            )
            module.loss_function = MethodType(_muse_glimmer_causal_loss, module)


def _is_frozen_centered_norm(norm: nn.Module, device: torch.device) -> bool:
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
            or not _is_frozen_centered_norm(post, residual.device)
            or not _is_frozen_centered_norm(pre, residual.device)
        ):
            return upstream(self, hidden_states, position_embeddings, attention_mask, position_ids, cache, **kwargs)

        input_norm = self.input_layernorm
        if _is_frozen_centered_norm(input_norm, residual.device):
            hidden_states = frozen_centered_norm(residual, input_norm.weight, input_norm.eps)
        else:
            hidden_states = input_norm(residual)
        attention, _ = self.self_attn(
            hidden_states=hidden_states,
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
        mlp = self.mlp(hidden_states)
        tail = self.post_feedforward_layernorm
        if mlp.dtype == residual.dtype and mlp.is_contiguous() and _is_frozen_centered_norm(tail, residual.device):
            return frozen_residual_norm(mlp, residual, tail.weight, tail.eps)
        return residual + tail(mlp)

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
