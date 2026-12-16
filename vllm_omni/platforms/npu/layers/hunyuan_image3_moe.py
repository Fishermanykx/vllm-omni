# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""HunyuanImage 3 optimized AllGather MoE for Ascend SP8/EP8."""

from dataclasses import replace
from functools import lru_cache

import torch
import torch_npu
from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl
from vllm_ascend.ops.fused_moe.moe_mlp import _as_grouped_matmul_weights, _maybe_transpose_moe_weights

from vllm_omni.diffusion.hunyuan_image3_sp8 import DYNAMIC, expert_route


class HunyuanAllGather(AllGatherCommImpl):
    def prepare(self, hidden_states, router_logits, **kwargs):
        # Allow the shared expert stream to start before the routed-expert AllGather.
        self._early = torch.npu.current_stream().record_event()
        return super().prepare(hidden_states, router_logits, **kwargs)

    def fused_experts(self, fused_experts_input):
        mapping = expert_route.get()
        if mapping is None or fused_experts_input.routing.log2phy is not None:
            raise RuntimeError("Expected a single HunyuanImage 3 expert mapping")
        if DYNAMIC:
            eplb, layer = mapping
            inputs = eplb.route(layer, self, fused_experts_input)
        else:
            routing = replace(fused_experts_input.routing, log2phy=mapping)
            inputs = replace(fused_experts_input, routing=routing)
        result = super().fused_experts(inputs)
        result.before_dispatch_evt = self._early
        return result

    def _apply_mlp(self, mlp_compute_input):
        a = mlp_compute_input
        w = a.weights
        x = a.hidden_states
        g = a.group_list
        if DYNAMIC:
            if a.group_list_type != 1:
                raise ValueError("Dynamic EPLB requires per-expert token counts")
            expert_route.get()[0].record(g)
        if (
            a.quant.is_quant
            or a.group_list_type != 1
            or x.dtype != torch.bfloat16
            or g.numel() != (9 if DYNAMIC else 8)
            or w.w1_bias is not None
            or w.w2_bias is not None
            or a.topk_scales is not None
            or a.swiglu_limit
            or a.lora_context is not None
            or "silu" not in str(a.activation).lower()
        ):
            return super()._apply_mlp(a)

        def gmm(inp, wt):
            if a.need_trans:
                wt = _maybe_transpose_moe_weights(wt)
            return torch_npu.npu_grouped_matmul(
                x=[inp],
                weight=_as_grouped_matmul_weights(wt),
                bias=None,
                split_item=2,
                group_list_type=1,
                group_type=0,
                group_list=g,
            )[0]

        h = gmm(x, w.w1)
        y = torch_npu.npu_clipped_swiglu(
            h,
            group_index=g,
            dim=-1,
            alpha=1.0,
            bias=0.0,
            limit=float(torch.finfo(torch.bfloat16).max),
            interleaved=False,
        )
        # Release GMM1 output before allocating GMM2 output on the same stream.
        del h
        return gmm(y, w.w2), None


@lru_cache(maxsize=8)
def optimized_method(method):
    if type(method) is not AllGatherCommImpl:
        raise RuntimeError("HY3_SP8_EP8 expert placement requires Ascend AllGather")
    # Reuse initialized Ascend prepare/finalize state without modifying its registry.
    obj = HunyuanAllGather.__new__(HunyuanAllGather)
    obj.__dict__.update(vars(method))
    return obj
