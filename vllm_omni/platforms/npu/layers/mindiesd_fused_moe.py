# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""MindIE-SD routed experts for callers supplying logits and stage-local groups."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


class MindIESDRoutedExperts(nn.Module):
    """Store local experts in GMM order. Quantize each incoming floating-point shard."""

    def __init__(self, num_experts, hidden_size, intermediate_size, tp_rank, tp_size, ep_rank, ep_size, online_quant):
        super().__init__()
        if num_experts % ep_size or intermediate_size % tp_size:
            raise ValueError("MindIE-SD requires equally sized expert and tensor-parallel shards")
        self.local_experts = num_experts // ep_size
        self.first_expert = ep_rank * self.local_experts
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.local_width = intermediate_size // tp_size
        self.online_quant = online_quant
        self.has_nz_weights = False
        model_dtype = torch.get_default_dtype()
        for name, k, n in (("w13", hidden_size, 2 * self.local_width), ("w2", self.local_width, hidden_size)):
            scale = None
            dtype = model_dtype
            if online_quant == "w8a8_dynamic":
                dtype = torch.int8
                scale_dtype = torch.float32 if name == "w13" else model_dtype
                scale = torch.empty(self.local_experts, n, dtype=scale_dtype)
            elif online_quant == "w8a8_mxfp8":
                if k % 64:
                    raise ValueError(f"MindIE-SD MXFP8 requires a shard input width divisible by 64, got {k}")
                dtype = torch.float8_e4m3fn
                scale = torch.empty(self.local_experts, k // 64, n, 2, dtype=torch.uint8)
            weight = nn.Parameter(torch.empty(self.local_experts, k, n, dtype=dtype), requires_grad=False)
            weight.weight_loader = self.weight_loader
            self.register_parameter(f"{name}_weight", weight)
            self.register_buffer(f"{name}_weight_scale", scale)

    @torch.no_grad()
    def weight_loader(self, param, loaded_weight, weight_name, *, shard_id, expert_id, return_success=False):
        expert = expert_id - self.first_expert
        if not 0 <= expert < self.local_experts:
            return False if return_success else None
        if shard_id not in ("w1", "w2", "w3") or loaded_weight.ndim != 2:
            raise ValueError(f"Invalid expert projection {shard_id} for {weight_name}")
        if loaded_weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(f"MindIE-SD expects floating-point expert weights, got {loaded_weight.dtype}")
        width = self.local_width
        shard_dim = 1 if shard_id == "w2" else 0
        if loaded_weight.size(shard_dim) != width * self.tp_size:
            raise ValueError(f"Unexpected checkpoint shape for {weight_name}: {loaded_weight.shape}")
        source = loaded_weight.narrow(shard_dim, self.tp_rank * width, width)
        start = width if shard_id == "w3" else 0
        if param is not (self.w2_weight if shard_id == "w2" else self.w13_weight):
            raise ValueError(f"Projection {shard_id} does not match {weight_name}")
        n = param.shape[-1] if shard_id == "w2" else width
        if source.shape != (n, param.shape[1]):
            raise ValueError(f"Unexpected expert shard for {weight_name}: {source.shape}")
        scale = self.w2_weight_scale if shard_id == "w2" else self.w13_weight_scale
        if scale is not None:
            import torch_npu

            if param.device.type != "npu":
                raise ValueError("MindIE-SD online quantization requires loading expert weights on the NPU")
            source = source.to(device=param.device).contiguous()
            if self.online_quant == "w8a8_dynamic":
                # A partial reload writes logical slices, then re-packs the two GMM weights.
                if self.has_nz_weights:
                    for weight in (self.w13_weight, self.w2_weight):
                        weight.data = torch_npu.npu_format_cast(weight.data, 2)
                    self.has_nz_weights = False
                source, scales = torch_npu.npu_dynamic_quant(source, dst_type=torch.int8)
                scale[expert].narrow(0, start, n).copy_(scales.reshape(n))
            else:
                source, scales = torch_npu.npu_dynamic_mx_quant(source, dst_type=torch.float8_e4m3fn)
                scale[expert].narrow(1, start, n).copy_(scales.view(torch.uint8).reshape(n, -1, 2).transpose(0, 1))
        param[expert].narrow(1, start, n).copy_(source.T)
        return True if return_success else None

    def prepare_for_forward(self):
        # Pack on first use after loading. Checkpoint iterators can deliver a
        # layer in multiple batches, including partial weight updates.
        if self.online_quant == "w8a8_dynamic" and not self.has_nz_weights:
            import torch_npu

            for weight in (self.w13_weight, self.w2_weight):
                weight.data = torch_npu.npu_format_cast(weight.data, 29)
            self.has_nz_weights = True


class MindIESDFusedMoE(nn.Module):
    def __init__(
        self,
        *,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        shared_experts: nn.Module | None,
        renormalize: bool,
        tp_group,
        ep_group,
        online_quant: str,
        custom_routing_function: Callable | None = None,
    ):
        super().__init__()
        from mindiesd import fused_moe

        self.fused_moe = fused_moe
        self.tp_group = tp_group
        self.ep_group = ep_group if ep_group is not None and ep_group.world_size > 1 else None
        self.shared_experts = shared_experts
        self.num_experts = num_experts
        self.top_k = top_k
        self.renormalize = renormalize
        self.custom_routing_function = custom_routing_function
        self.quant_config = None
        if online_quant != "none":
            from mindiesd.quantization.config import QuantConfig
            from mindiesd.quantization.mode import QuantAlgorithm
            from mindiesd.utils.get_platform import get_npu_device

            devices = {"w8a8_dynamic": ("A2", "A3"), "w8a8_mxfp8": ("A5",)}
            device = get_npu_device().name
            if device not in devices.get(online_quant, ()):
                raise ValueError(f"Unsupported MindIE-SD online_quant={online_quant!r} on {device}")
            self.quant_config = QuantConfig(quant_algo=QuantAlgorithm[online_quant.upper()])

        self.routed_experts = MindIESDRoutedExperts(
            num_experts,
            hidden_size,
            intermediate_size,
            tp_group.rank_in_group if self.ep_group is None else 0,
            tp_group.world_size if self.ep_group is None else 1,
            self.ep_group.rank_in_group if self.ep_group else 0,
            self.ep_group.world_size if self.ep_group else 1,
            online_quant,
        )

    def forward(self, hidden_states, router_logits, *, inputs_sharded=False):
        """inputs_sharded describes tokens within the EP group, not the global SP degree."""
        weights = self.routed_experts
        weights.prepare_for_forward()
        use_ep = self.ep_group is not None
        routed = self.fused_moe(
            hidden_states=hidden_states,
            router_logits=router_logits,
            num_experts=self.num_experts,
            top_k=self.top_k,
            w13_weight=weights.w13_weight,
            w2_weight=weights.w2_weight,
            w13_weight_scale=weights.w13_weight_scale,
            w2_weight_scale=weights.w2_weight_scale,
            quant_config=self.quant_config,
            renormalize=self.renormalize,
            custom_routing_function=self.custom_routing_function,
            tp_group=self.tp_group.device_group if not use_ep and self.tp_group.world_size > 1 else None,
            ep_group=self.ep_group.device_group if use_ep else None,
            inputs_sharded=inputs_sharded,
            dispatcher_type="dynamic" if use_ep and inputs_sharded else None,
            reduce_routed_out=use_ep,
        )
        if self.shared_experts is not None:
            shared = self.shared_experts(hidden_states)
            if use_ep and self.tp_group.world_size > 1:
                shared = self.tp_group.all_reduce(shared)
            routed = routed + shared
        if not use_ep and self.tp_group.world_size > 1:
            routed = self.tp_group.all_reduce(routed)
        return routed
