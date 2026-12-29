"""Paired Figure 3(c,d) rerun on fresh draws. Run in the private work directory as described in README.md."""
from pathlib import Path
import os, sys, time, csv, json, hashlib
import numpy as np
import torch
from torch.nn import functional as F
H = Path.cwd()
sys.path[:0] = [str(H/'upstream/src'), str(H/'upstream')]
W=H.parent/'weights'
METHODS={'parent': H/'matrixformer/impute/best_validation_checkpoint.pth'}
CHECKS=json.loads((Path(__file__).resolve().parents[1]/'learning/checkpoints.json').read_text())
CHECKS[METHODS['parent'].name]='c0ddf75274c8ff92ca5fd22c1263369ffa7e55eb7cb85fe80961b0afa101f7a9'
for start,src in [('warm','TabImpute'),('cold','scratch')]:
    for seed in (7201,7202,7203):
        METHODS[f'{start}{seed}']=W/f'{src}-0-{seed}-50000.pt'
SIZES={'california':(1000,38,31),'cps':(1800,50,40),'kansas':(200,50,105)}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def inputs(y,mask):
    # Match experiments.empirical.causal.run.complete followed by the public model's column scaling.
    visible=np.where(mask,np.nan,y)
    mu=np.nanmean(visible,1,keepdims=True)
    sd=np.nanstd(visible,1,keepdims=True)
    sd=np.where(sd==0,1.,sd)
    z=((visible-mu)/sd).astype(np.float64)
    m=np.nanmean(z,1,keepdims=True)
    s=np.nanstd(z,1,keepdims=True)+1e-16
    return ((z-m)/s).astype(np.float32),m,s,mu,sd

@torch.inference_mode()
def forward(expert,x):
    # Batch independent row/column sequences. Only decode the missing cells.
    model=expert.model
    k=model.feature_encoder.num_cls
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=model.feature_encoder(x)
        b,n,t,d=h.shape
        for layer in model.transformer_blocks:
            u=layer.norm1(h).reshape(b*n,t,d)
            h=h+layer.feature_residual_scale*layer.self_attention_between_features(u,k).view(b,n,t,d)
            u=layer.norm2(h).transpose(1,2).reshape(b*t,n,d)
            h=h+layer.datapoint_residual_scale*layer.self_attention_between_datapoints(u,k).view(b,t,n,d).transpose(1,2)
            u=layer.norm3(h)
            h=h+layer.ffn_residual_scale*layer.ff_out(F.silu(layer.ff_gate(u))*layer.ff_value(u))
        logits=model.decoder(h[:,k:,k:][x.isnan()])
    return (torch.softmax(logits.float(),-1) @ expert.bucket_means).cpu().numpy()

def evaluate(imputer,method,family,raw,bs):
    from experiments.empirical.causal.run import complete,compute_metrics
    y,mask,design=raw
    x,m,s,mu,sd=inputs(y,mask)
    # Hidden values can only affect scoring.
    check=inputs(np.where(mask,-12345.,y),mask)
    assert all(np.array_equal(u,v,equal_nan=True) for u,v in zip((x,m,s,mu,sd),check))
    pred=y.copy()
    for start in range(0,len(y),bs):
        sl=slice(start,start+bs)
        logits=forward(imputer._model,torch.tensor(x[sl],device='cuda'))
        ix=np.nonzero(mask[sl])
        scale_idx=ix[0],0,ix[2]
        raw_mean=(logits*s[sl][scale_idx]+m[sl][scale_idx]).astype(np.float32)
        pred[sl][ix]=(raw_mean*sd[sl][scale_idx]+mu[sl][scale_idx]).astype(np.float32)
    assert np.isfinite(pred).all()
    errors=[]
    for d in np.unique(design):
        i=np.flatnonzero(design==d)[0]
        ref=complete('matrixformer',np.where(mask[i],np.nan,y[i]),imputer)
        errors.append(float(abs(pred[i]-ref).max()/y[i].std()))
    rows=[dict(design=d,draw=i,**compute_metrics(y[i],pred[i],mask[i])) for i,d in enumerate(design)]
    assert all(r['observed_block_rmse']==0 for r in rows)
    return rows, max(errors)

def run(families,models,rerun=False):
    from matrixformer import MatrixFormer
    (H/'results').mkdir(exist_ok=True)
    if sha(METHODS['parent']) != CHECKS[METHODS['parent'].name]:
        raise ValueError("Frozen checkpoint mismatch")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    print(torch.cuda.get_device_name(),time.ctime())
    imputer=MatrixFormer.from_checkpoint(METHODS['parent'],device='cuda',max_rows=None,max_cols=None)
    for family in families:
        src=H/family/'draws.npz'
        sha_draws=sha(src)
        with np.load(src,allow_pickle=False) as f:
            y=f['y'].astype(np.float32)
            mask=f['mask'].astype(bool)
            design=f['design'].astype(str)
        assert y.shape==mask.shape==SIZES[family] and np.isfinite(y).all()
        assert mask.any(axis=(1,2)).all() and not mask.all(axis=1).any()
        assert (np.diff(mask.astype(int),axis=2)>=0).all()
        for method in models:
            dest=H/'results'/f'{family}-{method}.csv'
            meta=dest.with_suffix('.json')
            p=METHODS[method]
            sig=dict(weights=sha(p),draws=sha_draws,runner=sha(Path(__file__)))
            if not rerun and sig['weights'] != CHECKS[p.name]:
                raise ValueError(f"Checkpoint mismatch for {method}")
            if meta.exists() and dest.exists() and json.loads(meta.read_text())['sig']==sig:
                print('Reusing',dest.name);continue
            t=time.monotonic()
            state=torch.load(p,weights_only=True,map_location='cpu')
            imputer._model.model.load_state_dict(state.get('model',state),strict=True)
            del state
            print(time.ctime(),family,method, 'start')
            rows,parity=evaluate(imputer,method,family,(y,mask,design),{'california':16,'cps':10,'kansas':4}[family])
            with dest.open('w') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            meta.write_text(json.dumps(dict(sig=sig,parity_max_in_sd=parity,seconds=time.monotonic()-t),indent=2))
            print(method,'seconds',round(time.monotonic()-t,1),'max diff/SD',round(parity,6),'rmse,mae',
                  [np.mean([r[field] for r in rows]) for field in ['treated_block_rmse','tau_abs_error']])
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('device',choices=['cuda'])
    ap.add_argument('--families',nargs='+',choices=SIZES,default=list(SIZES))
    ap.add_argument('--models',nargs='+',choices=METHODS,default=list(METHODS))
    ap.add_argument('--rerun',action='store_true',help='allow new trained states, still require the original frozen parent')
    a=ap.parse_args()
    run(a.families,a.models,a.rerun)
