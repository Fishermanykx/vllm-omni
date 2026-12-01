# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_omni.platforms.npu.layers.mindiesd_fused_moe import MindIESDFusedMoE, MindIESDRoutedExperts

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.mark.cpu
@pytest.mark.parametrize("rank", [0, 1])
def test_tp_weight_loader(rank):
    experts = MindIESDRoutedExperts(2, 4, 6, rank, 2, 0, 1, "none")
    w = torch.arange(24, dtype=torch.float32).view(6, 4)
    gate, up, down = w, w + 100, w.T.contiguous() + 200
    for idx in range(2):
        for shard, source in (("w3", up), ("w1", gate), ("w2", down)):
            param = experts.w2_weight if shard == "w2" else experts.w13_weight
            assert param.weight_loader(
                param, source + idx, "expert", shard_id=shard, expert_id=idx, return_success=True
            )
        start = rank * 3
        expected = torch.cat([gate[start : start + 3], up[start : start + 3]])
        torch.testing.assert_close(experts.w13_weight[idx], expected.T + idx)
        torch.testing.assert_close(experts.w2_weight[idx], down[:, start : start + 3].T + idx)


@pytest.mark.cpu
def test_ep_weight_loader_and_partial_reload():
    experts = MindIESDRoutedExperts(4, 4, 6, 0, 1, 1, 2, "none")
    w = torch.arange(24, dtype=torch.float32).view(6, 4)
    param = experts.w13_weight
    assert not param.weight_loader(param, w, "expert", shard_id="w1", expert_id=1, return_success=True)
    for shard in ("w1", "w3"):
        param.weight_loader(param, w, "expert", shard_id=shard, expert_id=2)
    param.weight_loader(param, w + 17, "expert", shard_id="w3", expert_id=2)
    torch.testing.assert_close(param[0], torch.cat([w, w + 17]).T)
    with pytest.raises(ValueError, match="shape"):
        param.weight_loader(param, w[:1], "expert", shard_id="w1", expert_id=2)


@pytest.mark.cpu
@pytest.mark.parametrize(("tp", "ep", "sharded"), [(1, 1, False), (2, 1, False), (2, 2, False), (2, 4, True)])
def test_communication_and_custom_router(monkeypatch, tp, ep, sharded):
    x = torch.ones(3, 4)
    fused = Mock(return_value=x * 5)
    monkeypatch.setitem(sys.modules, "mindiesd", SimpleNamespace(fused_moe=fused))
    tp_group = SimpleNamespace(
        world_size=tp, rank_in_group=0, device_group=object(), all_reduce=Mock(side_effect=lambda t: 2 * t)
    )
    ep_group = SimpleNamespace(world_size=ep, rank_in_group=0, device_group=object())
    router = Mock()
    layer = MindIESDFusedMoE(
        num_experts=4,
        top_k=2,
        hidden_size=4,
        intermediate_size=6,
        tp_group=tp_group,
        ep_group=ep_group,
        online_quant="none",
        custom_routing_function=router,
        shared_experts=nn.Identity(),
        renormalize=False,
    )
    logits = torch.randn(3, 4)
    result = layer(x, logits, inputs_sharded=sharded)
    args = fused.call_args.kwargs
    assert args["router_logits"] is logits
    assert args["custom_routing_function"] is router
    assert args["inputs_sharded"] == sharded
    assert args["reduce_routed_out"] == (ep > 1)
    assert args["ep_group"] is (ep_group.device_group if ep > 1 else None)
    assert args["tp_group"] is (tp_group.device_group if tp > 1 and ep == 1 else None)
    assert args["dispatcher_type"] == ("dynamic" if sharded else None)
    assert tp_group.all_reduce.call_count == (tp > 1)
    expected = 6 if tp == 1 else (7 if ep > 1 else 12)
    torch.testing.assert_close(result, x * expected)


@pytest.mark.cpu
def test_stage_moe_options(monkeypatch):
    from vllm_omni.platforms.interface import OmniPlatform

    assert OmniPlatform.resolve_fused_moe_factory({}) is None
    assert OmniPlatform.resolve_fused_moe_factory(object()) is None
    with pytest.raises(ValueError, match="fused_moe expects"):
        OmniPlatform.resolve_fused_moe_factory({"fused_moe": {"online_quantization": "fp8"}})

    factory = Mock()
    monkeypatch.setattr(OmniPlatform, "get_fused_moe_factory", factory)
    result = OmniPlatform.resolve_fused_moe_factory({"fused_moe": {"backend": "mindiesd", "online_quant": "none"}})
    assert result is factory.return_value
    factory.assert_called_once_with("mindiesd", "none")


@pytest.mark.cpu
def test_ar_expert_backends_preserve_fp32_routes():
    from vllm_omni.model_executor.models.hunyuan_image3.hunyuan_image3 import (
        HunyuanImage3SparseMoeBlock,
        _hunyuan_image3_topk,
        _hunyuan_image3_unpack_packed_topk,
    )

    # The first three logits round to the same BF16 value. Selecting top-k
    # after that cast would lose the distinction between these experts.
    logits = torch.tensor([[1.0, 1.002, 1.001, -1.0, 0.0, -2.0]])
    hidden = torch.zeros(1, 3, dtype=torch.bfloat16)
    block = SimpleNamespace(
        gate=Mock(return_value=(logits, None)),
        experts=Mock(return_value=hidden),
        top_k=2,
        use_native_experts=True,
        inputs_sharded_across_ep=True,
    )
    HunyuanImage3SparseMoeBlock.forward(block, hidden)
    packed = block.experts.call_args.kwargs["router_logits"]
    native = _hunyuan_image3_unpack_packed_topk(hidden, packed, 2, False)
    block.use_native_experts = False
    HunyuanImage3SparseMoeBlock.forward(block, hidden)
    args, kwargs = block.experts.call_args
    assert args[1] is logits
    assert kwargs == {"inputs_sharded": True}
    weights, ids = _hunyuan_image3_topk(*args, topk=2, renormalize=False)
    assert ids.tolist() == [[1, 2]]
    torch.testing.assert_close(weights, logits[:, [1, 2]].softmax(-1).bfloat16().float())
    torch.testing.assert_close(weights, native[0])
    torch.testing.assert_close(ids, native[1])


@pytest.mark.parametrize("mode", ["none", "w8a8_dynamic", "w8a8_mxfp8"])
def test_mindiesd_kernel_matches_dense_experts(mode):
    pytest.importorskip("torch_npu")
    pytest.importorskip("mindiesd")
    from mindiesd.utils.get_platform import get_npu_device

    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    required = {"w8a8_dynamic": ("A2", "A3"), "w8a8_mxfp8": ("A5",)}
    if mode in required and get_npu_device().name not in required[mode]:
        pytest.skip(f"{mode} requires {required[mode]}")
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    prev = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("npu"):
            layer = MindIESDFusedMoE(
                num_experts=2,
                top_k=1,
                hidden_size=128,
                intermediate_size=256,
                tp_group=group,
                ep_group=None,
                online_quant=mode,
                shared_experts=None,
                renormalize=False,
            )
    finally:
        torch.set_default_dtype(prev)
    x = torch.randn(8, 128, generator=torch.Generator().manual_seed(10)).bfloat16()
    logits = torch.tensor([[12.0, -12.0], [-12.0, 12.0]] * 4)
    experts = layer.routed_experts
    gen = torch.Generator().manual_seed(11)
    expected = torch.empty_like(x)
    for idx in range(2):
        gate, up = (torch.randn(256, 128, generator=gen).bfloat16() / 12 for _ in range(2))
        down = torch.randn(128, 256, generator=gen).bfloat16() / 16
        for name, w in (("w1", gate), ("w3", up), ("w2", down)):
            p = experts.w2_weight if name == "w2" else experts.w13_weight
            p.weight_loader(p, w, "expert", shard_id=name, expert_id=idx)
        rows = x[idx::2].float()
        expected[idx::2] = (
            (torch.nn.functional.silu(rows @ gate.float().T) * (rows @ up.float().T)) @ down.float().T
        ).bfloat16()
    actual = layer(x.npu(), logits.npu()).cpu()
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    tolerance = {"none": 0.03, "w8a8_dynamic": 0.08, "w8a8_mxfp8": 0.16}[mode]
    assert error.item() < tolerance

    # Reload just the last expert's down projection after its first inference.
    p = experts.w2_weight
    p.weight_loader(p, -down, "expert", shard_id="w2", expert_id=1)
    reloaded = layer(x.npu(), logits.npu()).cpu()
    expected[1::2].neg_()
    error = (reloaded.float() - expected.float()).norm() / expected.float().norm()
    assert error.item() < tolerance
