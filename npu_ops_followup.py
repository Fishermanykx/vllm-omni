import torch
import torch_npu
from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import int8_linear
from vllm_omni.diffusion.models.vidu_s3.kernels.rope import video_rotary, apply_rotary
torch.manual_seed(42)
x=torch.randn(2,5,32,dtype=torch.bfloat16)
w=torch.randint(-127,128,(24,32),dtype=torch.int8)
s=torch.rand(24,4)*0.01
flat=x.float().view(-1,4,8)
a=flat.abs().amax(-1).clamp_min(1e-6)/127
q=(flat/a[...,None]).round().clamp(-127,127).int()
dots=(q[:,None]*w.int().reshape(1,24,4,8)).sum(-1)
expected=(dots*a[:,None]*s[None]).sum(-1).reshape(2,5,24).bfloat16()
torch.set_default_dtype(torch.bfloat16)
torch.testing.assert_close(int8_linear(x.npu(),w.npu(),s.npu()).cpu(),expected,atol=0,rtol=0)
torch.set_default_dtype(torch.float32)
device=torch.device('npu:0')
p=video_rotary([(2,1,1),(1,1,2)],3,32,device,mode='exp')
torch.testing.assert_close(p.cos[:,0].cpu(),torch.arange(3,6).float()[[0,1,2,2]].cos(),atol=1e-6,rtol=1e-6)
z=torch.randn(4,2,36)
torch.testing.assert_close(apply_rotary(z.npu(),p).cpu()[...,32:],z[...,32:])
print('PASS INT8 grouped integer reference and multi-grid RoPE framing/tail')
