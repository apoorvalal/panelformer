"""Frozen rowwise INT8 storage, BF16 matmul and activation gradients."""
import torch, triton
from triton import language as tl

@triton.jit
def _decode(q,s,out,K:tl.constexpr,BLOCK:tl.constexpr):
    idx=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    scale=tl.load(s+idx//K).to(tl.float32)
    tl.store(out+idx,tl.load(q+idx).to(tl.float32)*scale)

def decode(q,s):
    assert q.is_contiguous() and q.numel()%2048==0
    out=torch.empty(q.shape,device=q.device,dtype=torch.bfloat16)
    _decode[(q.numel()//2048,)](q,s,out,q.shape[1],2048)
    return out

class Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,q,s):
        ctx.save_for_backward(q,s)
        return torch.nn.functional.linear(x,decode(q,s))
    @staticmethod
    def backward(ctx,dy):
        q,s=ctx.saved_tensors
        return dy@decode(q,s),None,None

class Fixed(torch.nn.Module):
    def __init__(self,w):
        super().__init__()
        self.in_features=w.shape[1]
        self.out_features=w.shape[0]
        s=(w.float().abs().amax(1)/127).clamp_min(1e-16).to(torch.bfloat16)
        q=(w.float()/s[:,None]).round().clamp(-127,127).to(torch.int8)
        self.register_buffer('codes',q)
        self.register_buffer('scale',s)
    def forward(self,x):
        return Project.apply(x.to(torch.bfloat16),self.codes,self.scale)

if __name__=='__main__':
    import time
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7291)
    bf=torch.bfloat16
    for i,o in ((5120,17408),(17408,5120),(5120,5120),(5120,1024)):
        w=torch.randn(o,i,device='xpu',dtype=bf)*.01
        layer=Fixed(w)
        ref=layer.codes.to(bf)*layer.scale[:,None]
        assert torch.equal(decode(layer.codes,layer.scale),ref)
        x=torch.randn(384,i,device='xpu',dtype=bf,requires_grad=True)
        y=torch.randn(384,o,device='xpu',dtype=bf)
        def step():
            d=layer(x)
            return d,torch.autograd.grad(d,x,y)[0]
        a,b=step()
        assert torch.equal(a,torch.nn.functional.linear(x,ref)) and torch.equal(b,y@ref)
        torch.xpu.synchronize()
        t=time.monotonic()
        for _ in range(20):step()
        torch.xpu.synchronize()
        print('pass',i,o,(time.monotonic()-t)/20,flush=True)
