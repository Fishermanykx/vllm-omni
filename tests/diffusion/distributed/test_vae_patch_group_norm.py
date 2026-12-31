# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from vllm_omni.diffusion.distributed.autoencoders import distributed_vae_executor as executor
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl import DistributedAutoencoderKL

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion, pytest.mark.parallel]


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.GroupNorm(2, 4)
        self.out_norm = nn.GroupNorm(2, 4)

    def forward(self, x):
        normalized = self.attn_norm(x.flatten(2)).reshape_as(x)
        return self.out_norm(nn.functional.interpolate(x + normalized, scale_factor=2))


def _raise_oom(x):
    raise torch.OutOfMemoryError("simulated decoder failure")


def _worker(rank, init_method):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        group = SimpleNamespace(device_group=dist.group.WORLD, cpu_group=dist.group.WORLD)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(executor, "get_world_group", lambda: group)
            vae = DistributedAutoencoderKL.__new__(DistributedAutoencoderKL)
            nn.Module.__init__(vae)
            vae.register_to_config(use_post_quant_conv=False, block_out_channels=(4, 4))
            vae.decoder = _Decoder()
            vae.decoder.out_norm.weight = nn.Parameter(torch.tensor([1.0, -0.5, 0.25, 2.0]))
            vae.tile_latent_min_size = 32
            vae.tile_overlap_factor = 0.25
            vae.use_tiling = True
            vae.init_distributed()
            vae.set_parallel_size(2)
            # Unequal cores, asymmetric contrast and distinct batch statistics.
            z = torch.randn(2, 4, 11, 19, generator=torch.Generator().manual_seed(42))
            z[0, :, :, :5] -= 8
            with torch.no_grad():
                actual = vae.decode(z, return_dict=False)[0]
                if rank == 0:
                    torch.testing.assert_close(actual, vae.decoder(z), atol=2e-5, rtol=1e-5)
                # A peer failing before the next normalization must not strand a rank in all-gather.
                if rank == 1:
                    patch.setattr(vae.decoder.out_norm, "forward", _raise_oom)
                with pytest.raises(torch.OutOfMemoryError):
                    vae.decode(z, return_dict=False)
    finally:
        dist.destroy_process_group()


def test_patch_group_norm_matches_full_frame(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "init").as_uri(),), nprocs=2)
