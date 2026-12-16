# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU checks for the fixed EP8 layout and the on-device split planner."""

import torch

from vllm_omni.diffusion.hunyuan_image3_eplb import DynamicEPLB
from vllm_omni.diffusion.hunyuan_image3_placement import DESTINATION, PRIMARY, SOURCE


def test_replica_plan_preserves_logical_experts():
    state = DynamicEPLB()
    state.initialize("cpu", 0)
    counts = torch.zeros(32, 8, 9)
    for layer in range(32):
        assert sorted(PRIMARY[layer]) == list(range(64))
        assert sorted(DESTINATION[layer]) == list(range(8))
        counts[layer, 0, SOURCE[layer][0]] = 320
    table = state.device_plan(counts).view(32, 32, 64)
    assert (table % 9 == 8).any()
    for layer in range(32):
        logical = torch.full((8, 9), -1)
        logical[:, :8] = torch.tensor(PRIMARY[layer]).argsort().view(8, 8)
        for src, dst in enumerate(DESTINATION[layer]):
            logical[dst, 8] = logical[src, SOURCE[layer][src]]
        assert torch.equal(logical.flatten()[table[layer]], torch.arange(64).expand(32, 64))


def test_restore_replica_counts_and_reset():
    state = DynamicEPLB()
    state.initialize("cpu", 0)
    counts = torch.zeros(32, 8, 9)
    for layer in range(32):
        counts[layer, 0, SOURCE[layer][0]] = 192
    expected = state.device_plan(counts)
    for layer in range(32):
        counts[layer, 0, SOURCE[layer][0]] -= 64
        counts[layer, DESTINATION[layer][0], 8] += 64
    assert torch.equal(expected, state.device_plan(counts))
    state.step = 4
    state.table = expected
    state.record(counts[0, 0])
    state.begin(first=True)
    assert state.step == 1 and not state.samples and state.table is None
