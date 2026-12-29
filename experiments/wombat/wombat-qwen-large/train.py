"""Numeric Qwen optimizer and step used by run_qwen.py."""
import math
import hashlib
import numpy as np
import torch
from model import inputs
from panelformer.curriculum import mixed_batch, family_order, FAMILIES
from panelformer.training import _learning_rate


BASE_LR, HEAD_LR = 1e-4, 1e-4


def learning_rate(step, peak):
    return _learning_rate(step, peak, 12500, False)


def objective(err,lens,weight):
    parts=err.split(lens)
    cell=sum(p.square().mean() for p in parts)/4.
    att=sum(p.mean().square() for p in parts)/4.
    loss=att if weight=='ATT_only' else (cell+float(weight)*att)/(1+float(weight))
    return torch.stack([loss,cell,att])


def optimize(net,kind):
    adapter=[p for k,p in net.named_parameters() if not k.startswith('backbone.')]
    lora=[p for k,p in net.named_parameters() if k.startswith('backbone.') and p.requires_grad]
    assert len(lora)==160 and all(p.dtype==torch.float32 for p in adapter+lora)
    groups=[dict(params=adapter,peak=HEAD_LR,lr=HEAD_LR)]
    if kind=='fresh':groups.append(dict(params=lora,peak=BASE_LR,lr=BASE_LR))
    else:
        for p in lora:p.requires_grad_(False)
    return torch.optim.AdamW(groups,weight_decay=.02,betas=(.9,.999),eps=1e-8,fused=True)

def step(net,opt,i,seed,chain):
    for group in opt.param_groups:
        group['lr']=learning_rate(min(12500,i+1),group['peak'])
    y,w=mixed_batch(seed,i)
    # For comparisons with Wombat, restart the rolling digest at 50 epochs.
    if i==12500:chain=bytes(32)
    chain=hashlib.sha256(chain+hashlib.sha256(y.tobytes()+w.tobytes()).digest()).digest()
    args,mu,sd,gsd=inputs(y,w,'xpu')
    opt.zero_grad(set_to_none=True)
    with torch.autocast('xpu',dtype=torch.bfloat16):
        fit=net(*args)
    # Hidden responses are available only on the loss side, in visible SD units.
    target=torch.tensor((y-mu)/gsd,dtype=torch.float32,device='xpu')
    weight=torch.tensor(sd/gsd,dtype=torch.float32,device='xpu')
    idx=torch.as_tensor(np.flatnonzero(w),device='xpu')
    e=(target-fit*weight).flatten().index_select(0,idx)
    lens=w.sum((1,2)).tolist()
    vals=objective(e,lens,'0')
    vals[0].backward()
    if i<2:
        assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
        tested=[net.unit_map[0].weight,net.date_map[0].weight,net.unit_head.weight,net.date_head.weight]
        tested += [p for k,p in net.named_parameters() if k.startswith('backbone.') and p.requires_grad and (i==1 or k.endswith('b.weight'))]
        norms=torch.stack([p.grad.norm() for p in tested]).tolist()
        assert all(math.isfinite(v) and v>0 for v in norms),norms
        print('finite nonzero gradients',i+1,norms[:4],len(norms)-4,'LoRA tensors',min(norms))
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
    family=dict(zip(family_order(seed,i),[a.square().mean() for a in e.detach().split(lens)]))
    stats=torch.stack([*vals.detach(),norm,*[family[f] for f in FAMILIES]]).tolist()
    assert all(map(math.isfinite,stats)) and math.isclose(stats[1],sum(stats[4:])/4,rel_tol=2e-6)
    opt.step()
    return (i+1,4*(i+1),*y.shape[1:],opt.param_groups[-1]['lr'],*stats),chain
