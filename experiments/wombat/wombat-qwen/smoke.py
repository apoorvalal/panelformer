"""CPU or XPU numerical interface checks using generated outcomes only."""
import os,sys,argparse
from pathlib import Path
import torch,numpy as np
from model import PanelQwen,inputs,ROOT
sys.path.insert(0,str(ROOT.parent/'panel-ablation-plan'))
from panelformer.curriculum import mixed_batch
from train import objective
sys.path.append(str(ROOT.parent/"wombat-long"))
from guard import temp,sensors,safe

def run(device):
    torch.set_num_threads(2)
    torch.manual_seed(7291)
    safe(temp(sensors()))
    net=PanelQwen().to(device).eval()
    print('parameters',sum(p.numel() for p in net.parameters()),'backbone',sum(p.numel() for p in net.backbone.parameters()))
    tol=2e-4 if device=='cpu' else .05
    for i in (0,1,2,3,4):
        safe(temp(sensors()))
        if i<4:y,w=mixed_batch(7291,i)
        else:
            y=np.random.default_rng(53).normal(size=(2,17,103));w=np.zeros_like(y,bool)
            w[:,1,50:]=True;w[:,6,71:]=True;y[:,0,3:6]=np.nan
        pred=net.predict_numpy(y,w)
        assert pred.shape==y.shape
        ref=inputs(y,w,device)
        repeat=net.predict_numpy(y,w)
        print("repeated unchanged input",np.max(np.abs(repeat-pred)))
        for repl in (1e9,np.nan):
            other=inputs(np.where(w,repl,y),w,device)
            assert all(torch.equal(a,b) for a,b in zip(ref[0],other[0]))
            assert all(np.array_equal(a,b) for a,b in zip(ref[1:],other[1:]))
            alt=net.predict_numpy(np.where(w,repl,y),w)
            np.testing.assert_allclose(pred,alt,rtol=0,atol=1e-7 if device=='cpu' else 1e-5)
        order=np.random.default_rng(11).permutation(y.shape[1])
        v=net.predict_numpy(y[:,order],w[:,order])
        diff=np.max(np.abs(pred[:,order]-v))/np.nanstd(y)
        assert diff<tol,diff
        single=net.predict_numpy(y[0],w[0])
        assert np.max(abs(single-pred[0]))/np.nanstd(y)<tol
        print(y.shape,'permuted max',round(diff,7),'hidden changes 0','single ok')
        if i==0:
            # Training smoke on the actual observed-only loss and backend.
            opt=torch.optim.AdamW(net.parameters(),lr=1e-6,weight_decay=.02,fused=True)
            args,c,sd,g=inputs(y,w,device)
            with torch.autocast(device,dtype=torch.bfloat16,enabled=device!='cpu'):
                prediction=net(*args)
            truth=torch.tensor((y-c)/g,device=device,dtype=torch.float)
            err=truth-prediction*torch.tensor(sd/g,device=device,dtype=torch.float)
            vals=objective(err[torch.as_tensor(w,device=device)],w.sum((1,2)).tolist(),'0')
            vals[0].backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
            p=net.backbone.layers[0].mlp.down_proj.weight
            old=p.detach().clone()
            opt.step()
            assert not torch.equal(old,p) and torch.isfinite(p).all()
            opt.zero_grad(set_to_none=True)
            print('AdamW smoke',vals.detach().tolist(),norm.item())
            del opt
    with torch.inference_mode():
        # Test a reverse-direction dependency inside attention, separately from the numerical features.
        a=torch.randn(1,12,896,device=device)*.025
        b=a.clone()
        b[:,-1]*=-1
        delta=(net.contextualize(a,6)-net.contextualize(b,6))[0,0].abs().max().item()
        assert delta>1e-6,delta
        print('last token affects first token',delta)
        if device=='xpu':print('peak bytes',torch.xpu.max_memory_allocated())
    print('PASS',device)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','xpu'],default='cpu')
    run(p.parse_args().device)
