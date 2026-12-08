import torch
import torch_npu
from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import w4a8_linear
from vllm_omni.diffusion.models.vidu_s3.kernels.moe_gemm import dispatch, grouped_w4a8_linear
from vllm_omni.diffusion.models.vidu_s3.kernels.shuffle_weighted_sum import shuffle_weighted_sum
torch.manual_seed(42)
experts, n, k = 3, 128, 128
w = torch.randint(0,256,(experts,n,k//2),dtype=torch.uint8)
g = torch.randint(1,8,(experts,n,k//16),dtype=torch.uint8)
scale = torch.rand(experts,n)*0.001
smooth = torch.rand(experts,k)+0.2
x = torch.randn(128,k,dtype=torch.bfloat16)
indices = torch.randint(-1,experts,(128,2),dtype=torch.int64)
indices[0,0]=2**32+1
importance = torch.rand(128,2)
def reference(values,e):
    a = values.float()*smooth[e]
    a_scale=a.abs().amax(-1,keepdim=True).clamp_min(1e-8)*(1/127)
    q=(a/a_scale).round().clamp(-127,127).int()
    nibble=torch.cat((w[e].int()&15,w[e].int()>>4),-1)
    mag=(nibble&7)*g[e].int().repeat_interleave(16,dim=-1)
    b=torch.where(nibble&8!=0,-mag,mag)
    return (((q@b.T).float()*a_scale)*scale[e]).bfloat16()
kwargs=[z.npu() for z in (w,g,scale,smooth)]
y=w4a8_linear(x.npu(),*(z[0] for z in kwargs)).cpu()
torch.testing.assert_close(y,reference(x,0),rtol=0,atol=0)
r=dispatch(indices.npu(),experts)
assert r.reverse_indices[0,0].item()==-1
gathered=grouped_w4a8_linear(x.npu(),*kwargs,r,gather=True)
second=grouped_w4a8_linear(x.npu()[r.token_indices.long()],*kwargs,r)
torch.testing.assert_close(gathered,second,rtol=0,atol=0)
out=gathered.new_empty(128,n)
shuffle_weighted_sum(gathered,out,r.reverse_indices,importance.npu())
target=torch.zeros(128,n)
for slot in range(2):
    for e in range(experts):
        keep=indices[:,slot]==e
        target[keep]+=reference(x[keep],e).float()*importance[keep,slot,None]
torch.testing.assert_close(out.cpu(),target.bfloat16(),rtol=0,atol=0)
print("PASS packed W4A8, expert routing, gather and combine",flush=True)
