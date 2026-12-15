import os, json
import torch
import torch.nn.functional as F
import torch_npu
from vllm.config import VllmConfig, set_current_vllm_config
from vllm_omni.diffusion.distributed import parallel_state as ps
from vllm_omni.platforms.npu.layers.moe.mindiesd_moe import MindIESDFusedMoE
rank=int(os.environ["RANK"])
torch.npu.set_device(rank)
cfg=VllmConfig()
cfg.parallel_config.enable_expert_parallel=True
from vllm_ascend.ascend_config import init_ascend_config
init_ascend_config(cfg)
from types import SimpleNamespace
from vllm_omni.diffusion.forward_context import set_forward_context
with set_current_vllm_config(cfg), set_forward_context(vllm_config=cfg, omni_diffusion_config=SimpleNamespace(is_moe=True)):
    ps.init_distributed_environment(world_size=4,rank=rank,local_rank=rank,backend="hccl")
    ps.initialize_model_parallel(cfg_parallel_size=2,sequence_parallel_size=2,ulysses_degree=2,enable_expert_parallel=True,backend="hccl")
    sp=ps.get_sp_group().rank_in_group
    group=ps.get_cfg_group().rank_in_group
    torch.manual_seed(42)
    n=256
    weights=torch.randn(8,3,n,n,dtype=torch.bfloat16)*0.03
    runner=MindIESDFusedMoE(prefix="layers.0.experts",num_experts=8,top_k=2,hidden_size=n,intermediate_size=n,params_dtype=torch.bfloat16).npu()
    assert runner.independent_inputs and runner.ep.world_size==4
    experts=runner.routed_experts
    for i, mats in enumerate(weights):
        for shard,matrix in zip(("w1","w3","w2"),mats):
            experts.weight_loader(experts.w2_weight if shard=="w2" else experts.w13_weight,matrix.npu(),"weight",shard_id=shard,expert_id=i)
    experts.quant_method.process_weights_after_loading(experts)
    torch.manual_seed(100+group)
    x=torch.randn(2,8,n,dtype=torch.bfloat16)
    logits=torch.randn(2,8,8)
    ids=logits.topk(2).indices
    probs=logits.topk(2).values.softmax(-1)
    ref=torch.zeros_like(x,dtype=torch.float32)
    for i,(gate,up,down) in enumerate(weights.float()):
        ref+=F.linear(F.silu(F.linear(x.float(),gate))*F.linear(x.float(),up),down)*((ids==i)*probs).sum(-1,keepdim=True)
    def local(t):
        return F.pad(torch.cat((t[:,:3],t[:,3+sp*3:6+sp*3]),dim=1),(0,0,0,sp)).flatten(0,1)
    layout=runner.make_token_layout(prefix_tokens=3,valid_tokens=6-sp,padded_tokens=6)
    out=runner(local(x).npu(),local(logits).npu(),layout=layout).cpu().float()
    assert not out.view(2,6,n)[:,6-sp:].count_nonzero()
    cos=F.cosine_similarity(out.flatten(),local(ref).flatten(),dim=0).item()
    assert cos>0.999,cos
    valid=out.view(2,6,n)[:,:6-sp]
    target=local(ref).view(2,6,n)[:,:6-sp]
    per_token=F.cosine_similarity(valid,target,dim=-1)
    assert per_token.min().item()>0.999
    with open(f"rank-{rank}.json","w") as f:
        json.dump(dict(rank=rank,sp_rank=sp,cfg_rank=group,ep_size=runner.ep.world_size,cosine=cos,min_token_cosine=per_token.min().item(),prefix=3,valid_image_rows=3-sp,padded_image_rows=sp,padding_nonzero=out.view(2,6,n)[:,6-sp:].count_nonzero().item()),f)
    print(f"PASS {rank} {sp} {group} {cos}",flush=True)
    torch.distributed.barrier()
    ps.destroy_model_parallel()
    torch.distributed.destroy_process_group()
