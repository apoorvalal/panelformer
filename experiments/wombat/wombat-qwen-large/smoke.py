"""XPU numerical interface checks using generated outcomes only."""
import os,sys,argparse
from pathlib import Path
import torch,numpy as np
from model import PanelQwen,inputs,ROOT
from train import step,optimize
from model import delta as adapter_state,restore
from panelformer.curriculum import mixed_batch
from train import objective
sys.path.append(str(ROOT.parent/"wombat-long"))
from guard import temp,sensors,safe

def run(device):
    torch.set_num_threads(2)
    torch.manual_seed(7291)
    safe(temp(sensors()))
    net=PanelQwen().to(device).eval()
    assert all(p.device.type=='xpu' for p in list(net.parameters())+list(net.buffers()))
    torch.xpu.empty_cache()
    print('parameters',net.original_count,'adapters',sum(p.numel() for p in net.parameters() if p.requires_grad),'mem',torch.xpu.mem_get_info())
    import tempfile,time
    opt=optimize(net,'fresh')
    chain=bytes(32)
    p=net.backbone.layers[0].self_attn.q_proj.b.weight
    init=p.detach().clone()
    for j in range(12):
        then=time.monotonic()
        row,chain=step(net,opt,j,7291,chain)
        torch.xpu.synchronize()
        print('step',j,row[2:4],row[5],time.monotonic()-then,'peak',torch.xpu.max_memory_allocated(),'reserved',torch.xpu.max_memory_reserved())
    assert not torch.equal(init,p) and torch.isfinite(p).all()
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        path=Path(d)/'weights.pt'
        torch.save(adapter_state(net),path)
        prior=p.detach().clone()
        with torch.no_grad():p.zero_()
        restore(net,path)
        assert torch.equal(prior,p)
        print('adapter reload pass')
    del opt
    net.zero_grad(set_to_none=True)
    torch.xpu.empty_cache()
    tol=2e-4 if device=='cpu' else .05
    for i in (0,1,2,3,4):
        safe(temp(sensors()))
        if i<4:y,w=mixed_batch(7291,i)
        else:
            y=np.random.default_rng(53).normal(size=(2,17,103));w=np.zeros_like(y,bool)
            w[:,1,50:]=True;w[:,6,71:]=True;y[:,0,3:6]=np.nan
        # Test the 4-panel training forward directly as well. Holding one
        # slot fixed, change all other panels and every hidden response.
        if i<4:
            with torch.no_grad(),torch.autocast('xpu',dtype=torch.bfloat16):
                fixed=net(*inputs(y,w,device)[0])[0]
                changed=np.where(w,1e9,y)
                changed[1:]=-changed[1:]+17
                other=net(*inputs(changed,w,device)[0])[0]
                assert torch.equal(fixed,other)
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
        print('single max',np.max(abs(single-pred[0]))/np.nanstd(y))
        np.testing.assert_array_equal(single,pred[0])
        mixed=net.predict_numpy(y[::-1],w[::-1])
        np.testing.assert_array_equal(mixed[::-1],pred)
        print(y.shape,'permuted max',round(diff,7),'hidden changes 0','single ok')
    with torch.inference_mode(),torch.autocast(device,dtype=torch.bfloat16):
        # Test a reverse-direction dependency inside attention, separately from the numerical features.
        a=torch.randn(1,12,5120,device=device)*.025
        b=a.clone()
        b[:,-1]*=-1
        delta=(net.contextualize(a,6)-net.contextualize(b,6))[0,0].abs().max().item()
        assert delta>1e-6,delta
        print('last token affects first token',delta)
        if device=='xpu':print('peak bytes',torch.xpu.max_memory_allocated())
    print('PASS',device,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','xpu'],default='cpu')
    run(p.parse_args().device)
