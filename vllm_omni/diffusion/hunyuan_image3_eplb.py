# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""HunyuanImage 3 Distil, 32 layers on a single eight-rank EP group."""

from dataclasses import replace

import torch
import torch.distributed as dist

from vllm_omni.diffusion.hunyuan_image3_placement import DESTINATION, PRIMARY, SOURCE


class DynamicEPLB:
    """One state per model. The eager DiT stage runs one complete batch at a time."""

    def __init__(self):
        self.step = 0
        self.samples = []
        self.offsets = {}
        self.ready = set()
        self.table = None

    def initialize(self, device, rank):
        # Build constant indices on CPU once, before the first routed layer.
        layers = torch.arange(32)[:, None]
        ranks = torch.arange(8)[None, :]
        dest = torch.tensor(DESTINATION)
        primary = torch.tensor(PRIMARY)
        src = torch.tensor(SOURCE)
        hot = primary.argsort(1).view(32, 8, 8)[layers, ranks, src]
        base = primary + primary // 8
        alt = base.clone()
        alt[layers, hot] = dest * 9 + 8

        def index(tensor):
            return tensor.flatten().to(device=device, dtype=torch.int32)

        self.edge = index(layers * 8 + dest)
        self.back = index(layers * 8 + dest.argsort(1))
        self.slot = index((layers * 8 + ranks) * 9 + src)
        self.threshold = index(torch.arange(32) * 13 % 32).view(1, 32, 1)
        self.owner = index(layers * 8 + primary // 8)
        self.replica = index(alt).view(32, 1, 64)
        self.primary = index(base).view(32, 64)
        physical = torch.arange(72)
        self.expert_map = index(torch.where(physical // 9 == rank, physical % 9, -1))

    def device_plan(self, counts):
        # Restore replica traffic to its owner before estimating the next split.
        extra = counts[:, :, 8].contiguous().view(-1)
        restored = extra.index_select(0, self.edge)
        cap = counts.view(-1).index_select(0, self.slot) + restored
        load = counts.sum(-1).view(-1) - extra + restored
        moved = torch.zeros_like(cap)
        for _ in range(5):
            new = torch.minimum(torch.relu(moved + (load - load.index_select(0, self.edge)) * 0.25), cap)
            inc = new - moved
            moved = new
            load = load - inc + inc.index_select(0, self.back)
        frac = torch.round((moved * 32) / cap.clamp_min(1)).to(torch.int32)
        per_expert = frac.index_select(0, self.owner).view(32, 1, 64)
        return torch.where(self.threshold < per_expert, self.replica, self.primary[:, None, :]).reshape(32, -1)

    def begin(self, first):
        if first:
            self.samples.clear()
            self.table = None
        self.step = 1 if first else self.step + 1
        if 3 <= self.step <= 7:
            if len(self.samples) != 32:
                raise RuntimeError("Expected one group count vector for each of 32 layers")
            local = torch.stack(self.samples).contiguous()
            gathered = local.new_empty((256, 9))
            dist.all_gather_into_tensor(gathered, local)
            counts = gathered.view(8, 32, 9).transpose(0, 1).contiguous().float()
            self.table = self.device_plan(counts)
            self.samples.clear()

    def record(self, counts):
        if counts.numel() != 9:
            raise RuntimeError("Expected eight primary experts and one replica per rank")
        if 2 <= self.step <= 6:
            self.samples.append(counts.clone())

    def install(self, layer, weights, device):
        if dist.get_world_size() != 8:
            raise RuntimeError("Dynamic EPLB requires exactly eight ranks")
        rank = dist.get_rank()
        if not self.ready:
            self.initialize(device, rank)
        other = DESTINATION[layer].index(rank)
        slot = SOURCE[layer][rank]
        for weight in (weights.w1, weights.w2):
            if weight.shape[0] != 8 or not weight.is_contiguous() or weight.dtype != torch.bfloat16:
                raise ValueError("Dynamic EPLB requires eight contiguous BF16 expert weights")
            buf = torch.empty_like(weight)
            dist.all_gather_into_tensor(buf, weight[slot : slot + 1])
            # Retain the Parameter identity held by the Ascend weight wrapper.
            weight.data = torch.cat((weight.data, buf[other : other + 1]), 0)
        self.ready.add(layer)
        if layer % 4 == 3:
            torch.npu.current_stream().synchronize()

    def route(self, layer, method, inputs):
        ids = inputs.topk_ids
        if layer not in self.ready:
            self.install(layer, inputs.weights, ids.device)
        if inputs.weights.w1.size(0) != 9 or inputs.weights.w2.size(0) != 9:
            raise RuntimeError("Missing HunyuanImage 3 replica weights")
        method.token_dispatcher.num_experts_local = 9
        if 3 <= self.step <= 7:
            n = ids.shape[0]
            if n not in self.offsets:
                self.offsets[n] = ((torch.arange(n, device=ids.device, dtype=ids.dtype) % 32) * 64).view(-1, 1)
            mapped = self.table[layer][ids + self.offsets[n]]
        else:
            mapped = self.primary[layer][ids]
        routing = replace(inputs.routing, expert_map=self.expert_map, log2phy=None, global_redundant_expert_num=0)
        return replace(inputs, topk_ids=mapped, routing=routing)
