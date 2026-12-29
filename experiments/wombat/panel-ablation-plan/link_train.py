"""50-epoch cell-loss comparison, paired with the archived continuous-only runs."""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from common import ROOT, WORK, digest, lock, put, read
import cold_train as tr
from engine import batch, block_forward, predict
from link_data import mixed_batch, family_order, FAMILIES

BASE = WORK / "links"
CHECKS = (250, 500, 1250, 2500, 6250, 12500)
SEEDS = (7201, 7202, 7203)
STARTS = ('TabImpute','scratch')
HEADER = 'step,panels,units,periods,lr,loss,cell,att,grad,' + ','.join('cell_'+f for f in FAMILIES)


def identity():
    audit = read(tr.BASE/'audit.json')
    assert audit['complete'] and audit['manifest']==digest(tr.BASE/'manifest.json')
    assert audit['checkpoints']==digest(tr.BASE/'checkpoint-audit.json')
    for f, sha in read(tr.BASE/'manifest.json')['files'].items():
        assert digest(ROOT.parent/f)==sha, f
    return dict(original=audit['manifest'], weights=audit['checkpoints'], rates=audit['rates'],
                starts=list(STARTS), seeds=list(SEEDS), supports=list(FAMILIES), steps=tr.TOTAL,
                checkpoints=list(CHECKS), objective='cell', panels_per_step=4,
                files={f:digest(ROOT/f) for f in ['link_data.py','link_train.py']})


def prepare():
    for key in ('weights','resume','status','logs','results','real','sim'):
        (BASE/key).mkdir(parents=True,exist_ok=True)
    manifest=BASE/'manifest.json'
    version=identity()
    if manifest.exists():
        assert read(manifest)==version
    else:
        put(manifest,version)
    print('Ready',digest(manifest))


def low_memory_forward(model, means, x, idx):
    """Same forward/backward with per-layer activation recomputation on the shared RTX."""
    h=model.feature_encoder(x)
    k=model.feature_encoder.num_cls
    for layer in model.transformer_blocks:
        h=checkpoint(block_forward,layer,h,k,use_reentrant=False,preserve_rng_state=False)
    cells=h[:,k:,k:].reshape(-1,h.shape[-1]).index_select(0,idx)
    logits=model.decoder(cells)
    with torch.autocast(x.device.type,enabled=False):
        return torch.softmax(logits.float(),-1) @ means.float()


def update(model,means,device,opt,peak,seed,i,small):
    lr=tr.learning_rate(i+1,peak)
    for group in opt.param_groups:
        group['lr']=lr
    y,w=mixed_batch(seed,i)
    chunk=1 if small else (2 if y.shape[1:]==(100,54) else 4)
    forward=low_memory_forward if small else predict
    opt.zero_grad(set_to_none=True)
    losses=torch.zeros(3,device=device)
    individual=[]
    for j in range(0,4,chunk):
        x,idx,target,v,lens=batch(y[j:j+chunk],w[j:j+chunk],device)
        with torch.autocast(device,dtype=torch.bfloat16):
            err=target-forward(model,means,x,idx)*v
            values=tr.objective(err,lens,'0')
        values[0].backward()
        losses+=values.detach()
        individual.extend(p.square().mean() for p in err.detach().split(lens))
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
    stats=tuple(losses.tolist())+(norm.item(),)
    individual=dict(zip(family_order(seed,i),torch.stack(individual).tolist(),strict=True))
    assert math.isclose(stats[1],sum(individual.values())/4,rel_tol=2e-6)
    if not all(map(math.isfinite,stats)):
        raise FloatingPointError((seed,i,stats))
    opt.step()
    return (i+1,4*(i+1),*y.shape[1:],lr,*stats,*(individual[f] for f in FAMILIES))


def run(device,start,seed,end,small,probe=False):
    manifest=BASE/'manifest.json'
    assert read(manifest)==identity()
    fp=digest(manifest)
    assert start in STARTS and seed in SEEDS and (probe or end in CHECKS)
    peak=read(manifest)['rates'][start]
    name=f'{start}-0-{seed}'
    target=BASE/'status'/f'{name}.json'
    resume=BASE/'resume'/f'{name}.pt'
    log=BASE/'logs'/f'{name}.csv'
    old=read(target,{})
    if old and not probe:
        assert old['fp']==fp
        if old['step']>=end and old['phase'] in ('paused','complete'):
            return
    torch.set_num_threads(2)
    gpu=getattr(torch,device)
    assert gpu.is_available() and gpu.is_bf16_supported()
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        if small:
            torch.cuda.set_per_process_memory_fraction(.195)
    print(time.ctime(),gpu.get_device_name(),name,'through',end,'small',small, flush=True)
    zero=tr.WEIGHTS/(name+'-0.pt')
    assert digest(zero)==read(tr.BASE/'checkpoint-audit.json')[name+'-0']['sha256']
    model,means=tr.model_for(start,seed,'cpu')
    initial=torch.load(zero,map_location='cpu',weights_only=True,mmap=True)
    assert all(torch.equal(initial[k],v) for k,v in model.state_dict().items())
    del initial
    model=model.to(device)
    means=means.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=peak,weight_decay=.02,betas=(.9,.999),eps=1e-8,fused=True)
    first=0
    if not probe and resume.exists():
        state=torch.load(resume,map_location='cpu',mmap=True,weights_only=True)
        assert (state['fp'],state['name'])==(fp,name)
        first=state['step']
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        del state
    if probe:
        for step in range(8):
            print(update(model,means,device,opt,peak,seed,step,small)[:9],
                  'peak reserved MB',int(gpu.max_memory_reserved()/1e6))
        return
    if first:
        lines=log.read_text().splitlines()
        assert lines[0]==HEADER and len(lines)>first
        if len(lines)>first+1:
            tmp=log.with_suffix('.recover')
            tmp.write_text('\n'.join(lines[:first+1])+'\n')
            tmp.replace(log)
    else:
        log.write_text(HEADER+'\n')
    def save(step):
        assert all(torch.isfinite(p).all().item() for p in model.parameters())
        tr.save_atomic(dict(name=name,fp=fp,step=step,model=model.state_dict(),
                            optimizer=opt.state_dict()),resume)
    def publish(step):
        path=BASE/'weights'/f'{name}-{step*4}.pt'
        if step in CHECKS:
            if not path.exists():
                tr.save_atomic(model.state_dict(),path)
            info=path.with_suffix('.json')
            if not info.exists():
                put(info,dict(fp=fp,sha=digest(path),epoch=step/250,step=step,device=device,name=name))
            assert read(info)['sha']==digest(path)
    if first:
        publish(first)
    clock=time.monotonic()
    def progress(step,loss=None):
        phase='complete' if step==tr.TOTAL else 'paused' if step==end else 'training'
        rate=(time.monotonic()-clock)/(step-first) if step>first else old.get('seconds_per_step',0.)
        put(target,dict(job=name,fp=fp,peak=peak,phase=phase,device=device,small=small,
                        step=step,total=tr.TOTAL,epoch=step/250,loss=loss,
                        seconds_per_step=rate,done=(step==tr.TOTAL),updated=time.time()))
    progress(first)
    with log.open('a',buffering=1) as f:
        writer=csv.writer(f)
        for i in range(first,end):
            row=update(model,means,device,opt,peak,seed,i,small)
            writer.writerow(row)
            step=i+1
            if step%500==0 or step in CHECKS:
                save(step)
                publish(step)
            if step%25==0 or step==first+1:
                progress(step,row[5])
            if step%250==0 or step==first+1:
                print(time.ctime(),name,step,'loss',row[5],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('device',choices=['cpu','cuda','xpu'])
    p.add_argument('start',choices=STARTS,nargs='?')
    p.add_argument('seed',type=int,nargs='?')
    p.add_argument('end',type=int,nargs='?',default=tr.TOTAL)
    p.add_argument('--small',action='store_true')
    p.add_argument('--probe',action='store_true')
    a=p.parse_args()
    os.umask(0o077)
    if a.device=='cpu':
        prepare()
    else:
        with lock(f'links/{a.start}-{a.seed}'):
            run(a.device,a.start,a.seed,a.end,a.small,a.probe)
