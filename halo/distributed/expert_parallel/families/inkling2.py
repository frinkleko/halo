"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.inkling_softcap_swiglu import (
    InklingSoftcapSwiGLU,
    supports_inkling_softcap_swiglu,
    warm_inkling_softcap_swiglu,
)
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP
from halo.runtime.ranks import launcher_global_world_size

_NATIVE_LOOP_SWIGLU_FORWARD = Inkling2LoopSoftcappedSwiGLU.forward


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = experts.act_fn.forward


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
    _fused_loop_swiglu_device: torch.device | None = None

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        fuse = not self._expert_kernels_warmed and self._supports_loop_swiglu(device, dtype)
        if fuse:
            with (
                torch.inference_mode(False),
                torch.enable_grad(),
                torch.autograd.graph.saved_tensors_hooks(lambda value: value, lambda value: value),
            ):
                warm_inkling_softcap_swiglu(device)
        super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if fuse:
            self._fused_loop_swiglu_device = device

    def _glu_combine_packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if (
            self.training
            and self._fused_loop_swiglu_device == gate_up.device
            and gate_up.dtype == torch.bfloat16
            and gate_up.ndim == 2
            and gate_up.shape[0] > 0
            and gate_up.shape[1] % 2 == 0
            and gate_up.is_contiguous()
            and getattr(self, "_hf_hook", None) is None
        ):
            # The original pass of a reentrant training checkpoint runs under no_grad.
            scope = None if self.ep_size == 1 else active_recompute_scope()
            applies = (
                (self._lowp is None or not self._lowp.enabled)
                if self.ep_size == 1
                else scope is not None and scope.grad_enabled
            )
            if applies and self._has_native_loop_swiglu(gate_up.shape[1] // 2):
                return InklingSoftcapSwiGLU.apply(gate_up)
        return super()._glu_combine_packed(gate_up)

    def _supports_loop_swiglu(self, device: torch.device, dtype: torch.dtype) -> bool:
        layout = (
            self.ep_size == 2
            if self.has_frozen_banks
            else self.ep_size == 1 and (self._lowp is None or not self._lowp.enabled)
        )
        return (
            fused_glu_enabled()
            and layout
            and launcher_global_world_size() == self.ep_size
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and self._stores_fused_glu
            and getattr(self, "_hf_hook", None) is None
            and device.type == "cuda"
            and dtype == torch.bfloat16
            and torch.__version__.split("+", 1)[0] == "2.11.0"
            and torch.cuda.get_device_capability(device) == (9, 0)
            and self._has_native_loop_swiglu(self._expert_intermediate_width())
        )

    def _has_native_loop_swiglu(self, width: int) -> bool:
        activation = self.act_fn
        return (
            type(activation) is Inkling2LoopSoftcappedSwiGLU
            and getattr(self._fused_glu_mul, "__func__", None) is _NATIVE_LOOP_SWIGLU_FORWARD
            and supports_inkling_softcap_swiglu(width, activation.gate_softcap.softcap, activation.up_softcap.softcap)
            and all(
                not (
                    part._forward_pre_hooks or part._forward_hooks or part._backward_hooks or part._backward_pre_hooks
                )
                for part in activation.modules()
            )
        )
