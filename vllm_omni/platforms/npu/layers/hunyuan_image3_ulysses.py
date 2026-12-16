# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Two-chunk Ulysses schedule for the BS12 HunyuanImage 3 replay."""

import torch
import torch.distributed as dist
import torch_npu


def _exchange(tensor, reverse=False):
    batch, length, heads, dim = tensor.shape
    if reverse:
        send = tensor.reshape(batch, 8, length // 8, heads, dim).permute(1, 2, 0, 3, 4).contiguous()
    else:
        send = tensor.reshape(batch, length, 8, heads // 8, dim).permute(2, 1, 0, 3, 4).contiguous()
    recv = torch.empty_like(send)
    work = dist.all_to_all_single(recv, send, async_op=True)

    def finish():
        work.wait()
        if reverse:
            return recv.permute(2, 1, 0, 3, 4).contiguous().view(batch, length // 8, heads * 8, dim)
        return recv.permute(2, 0, 1, 3, 4).contiguous().view(batch, length * 8, heads // 8, dim)

    # Retain send buffers until the collective completes.
    return finish, send


def pipeline(layer, hidden, mask, emb, kwargs, shared):
    batch, length, width = hidden.shape
    first = kwargs["first_step"]
    if first and layer.layer_id % 4 == 0:
        torch.npu.current_stream().synchronize()
    parts = []
    for j, x in enumerate(hidden.chunk(2)):
        b = len(x)
        h = x.reshape(-1, width)
        packed = layer.qkv_proj(h)[0].reshape(b, length, -1)
        q, k, v = packed.split([4096, 1024, 1024], -1)
        sub = tuple(z.chunk(2)[j] if z.size(0) == batch else z for z in emb)
        q, k = layer.image_rope2d_emb(q, k, h, sub, **dict(kwargs, query_lens=[length] * b))
        q = layer.query_layernorm(q.view(-1, 32, 128).contiguous()).reshape(b, length, 32, 128)
        k = layer.key_layernorm(k.view(-1, 8, 128).contiguous()).reshape(b, length, 8, 128)
        v = v.reshape(b, length, 8, 128)
        parts.append([_exchange(t) for t in (q, k, v)])
    parts = [[finish() for finish, _ in chunk] for chunk in parts]
    q, k, v = [torch.cat(t, 0) for t in zip(*parts)]
    if first:
        prefix = kwargs["sp_prefix"]
        layer._v1_prefix = tuple(t[:, :prefix].contiguous() for t in (k, v))
    else:
        k, v = [torch.cat([p, t], 1) for p, t in zip(layer._v1_prefix, (k, v))]
    if "mask" not in shared:
        shared["mask"] = ~mask.bool().contiguous()
    result = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        atten_mask=shared["mask"],
        input_layout="BSND",
        scale=128**-0.5,
        pre_tockens=2147483647,
        next_tockens=2147483647,
        head_num=q.size(2),
    )[0]
    pending = [_exchange(t, reverse=True) for t in result.chunk(2)]
    outputs = [layer.o_proj(finish().reshape(-1, 4096))[0] for finish, _ in pending]
    return torch.cat(outputs).view(batch, length, width), None, None
