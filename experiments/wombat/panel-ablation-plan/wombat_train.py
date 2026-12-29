"""Wombat fixed-panel-budget grid. Use recipe.sh for CUDA, recipe_xpu.sh for XPU."""
import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from common import WORK, ROOT, put, read, lock, digest
import cold_train as tr
from link_data import transform, FAMILIES
from link_train import update, HEADER, CHECKS, SEEDS
from scoring import _panel, _batch, score

BASE = WORK/'wombat/grid'
PARAMS = {48:766976,192:6342944,384:21454496,768:77998496}
WIDTHS = (48,192,384)
RATES = (3e-5, 1e-4, 2e-4)
TUNE = tr.BASE/'banks/tune.npz'
TOTAL = 12500
PILOT = 800

def config(width):
    assert width in PARAMS
    return dict(read(tr.CONFIG)['model'],embedding_size=width,
                num_attention_heads=width//48,mlp_hidden_size=2*width)

def setup():
    for d in ('weights','resume','status','logs','pilots','eval','bench','locks','rank'):
        (BASE/d).mkdir(exist_ok=True,parents=True)
    manifest = dict(widths=list(WIDTHS), seeds=list(SEEDS), steps=TOTAL,
        panels_per_update=4, objective='cell', pilot_steps=PILOT, rates=list(RATES),
        tune=digest(TUNE), pilot_seed=tr.PILOT_SEED, checkpoint_steps=list(CHECKS),
        configs=[config(w) for w in PARAMS], links=digest(WORK/'links/manifest.json'),
        files={f:digest(ROOT/f) for f in ('cold_train.py','cold_data.py','design.py',
                  'engine.py','link_train.py','link_data.py','scoring.py','wombat_train.py')})
    path=BASE/'manifest.json'
    if not path.exists():
        put(path,manifest)
    if read(path)!=manifest:
        raise ValueError('Training specification changed')
    return digest(path)

def model_for(width,seed,device):
    cfg=config(width)
    model=tr.FrozenModel(cfg)
    ctor=tr.source_class()
    torch.manual_seed(seed)
    initial=ctor(**cfg)
    model.load_state_dict(initial.state_dict(),strict=True)
    del initial
    assert sum(p.numel() for p in model.parameters())==PARAMS[width]
    return model.eval().to(device), tr.bucket_means('cpu').to(device)

def tune_bank():
    # Only the independent 64-panel tuning split. Hold calendars and latent
    # realizations fixed across the four conditional outcome distributions.
    seed,n=tr.BANKS['tune']
    assert n==64 and seed==920064
    groups,batches=defaultdict(list),[]
    pos=0
    with np.load(TUNE,allow_pickle=False) as data:
        meta=[json.loads(m) for m in data['metadata']]
        for idx in range(n):
            first=idx*4
            y=data[f'y{first}']
            masks=[data[f'm{first+j}'] for j in range(4)]
            for family in FAMILIES:
                z=transform(y,meta[first]['t0'],family,seed,idx)
                group=groups[z.shape]
                for j in range(4):
                    m=meta[first+j]
                    assert m['seed']==seed and m['idx']==idx
                    info=dict(m,scenario=family+'/'+m['scenario'],family=family)
                    group.append((pos,*_panel(z,masks[j],info)))
                    pos+=1
                    if len(group)>=max(1,11000//z.size):
                        batches.append(_batch(group))
                        group.clear()
    batches.extend(_batch(g) for g in groups.values() if g)
    assert pos==1024
    return sorted(batches,key=lambda b:b.x.shape[1:],reverse=True)

def optimizer(model,peak):
    return torch.optim.AdamW(model.parameters(),lr=peak,weight_decay=.02,
                             betas=(.9,.999),eps=1e-8,fused=True)

def profile(device):
    for w in (192,48,384):
        path=BASE/'bench'/f'train-{device}-{w}.json'
        if path.exists(): continue
        model,means=model_for(w,tr.PILOT_SEED,device)
        opt=optimizer(model,RATES[0])
        api=getattr(torch,device)
        api.reset_peak_memory_stats()
        for i in range(36):
            if i==4:
                api.synchronize()
                clock=time.perf_counter()
            update(model,means,device,opt,RATES[0],tr.PILOT_SEED,i,False)
        api.synchronize()
        timing=(time.perf_counter()-clock)/32
        info=dict(width=w,device=device,seconds_per_step=timing,
                  peak_bytes=api.max_memory_allocated(),updated=time.time())
        put(path,info)
        print(time.ctime(),'profile',info,flush=True)
        del model,opt,means
        api.empty_cache()

def key(width,seed):
    return f'w{width}-s{seed}'

def train(device,width,seed,peak,fp,trial=None,bank=None):
    pilot=trial is not None
    name=f'w{width}-{trial}' if pilot else key(width,seed)
    end=PILOT if pilot else TOTAL
    target=BASE/('pilots' if pilot else 'status')/(name+'.json')
    log=BASE/'logs'/(name+'.csv')
    resume=BASE/'resume'/(name+'.pt')
    previous=read(target,{})
    if previous:
        assert previous['fp']==fp and previous['peak']==peak
        if previous['done']:return previous
    model,means=model_for(width,seed,device)
    opt=optimizer(model,peak)
    first=0
    elapsed=0.
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True,mmap=True)
        assert state['fp']==fp and state['name']==name and state['peak']==peak
        model.load_state_dict(state['model'],strict=True)
        opt.load_state_dict(state['optimizer'])
        first=state['step']
        elapsed=state['seconds']
        del state
    if first:
        lines=log.read_text().splitlines()
        assert lines[0]==HEADER and len(lines)>first and int(lines[first].split(',')[0])==first
        if len(lines)>first+1:
            tmp=log.with_suffix('.recover')
            tmp.write_text('\n'.join(lines[:first+1])+'\n')
            tmp.replace(log)
    else:log.write_text(HEADER+'\n')
    print(time.ctime(),'starting',device,name,'rate',peak,'step',first,'of',end,flush=True)
    clock=time.monotonic()
    def status(step,phase,loss=None,**extra):
        seconds=elapsed+time.monotonic()-clock
        r=dict(job=name,device=device,seed=seed,width=width,parameters=PARAMS[width],
               peak=peak,fp=fp,phase=phase,step=step,total=end,epoch=step/250,
               done=phase in ('complete','rejected'),loss=loss,updated=time.time(),
               seconds=seconds,seconds_per_step=seconds/max(step,1),**extra)
        put(target,r)
        return r
    def publish(step):
        if pilot or step not in CHECKS:return
        output=BASE/'weights'/f'{name}-{step*4}.pt'
        if not output.with_suffix('.json').exists():
            tr.save_atomic(model.state_dict(),output)
            put(output.with_suffix('.json'),dict(name=name,step=step,epoch=step/250,device=device,
                width=width,seed=seed,fp=fp,peak=peak,sha=digest(output)))
        assert digest(output)==read(output.with_suffix('.json'))['sha']
    publish(first)
    phase='pilot' if pilot else 'training'
    status(first,phase)
    last=previous.get('loss')
    with log.open('a',buffering=1) as f:
        writer=csv.writer(f)
        for i in range(first,end):
            try:
                row=update(model,means,device,opt,peak,seed,i,False)
            except FloatingPointError:
                if not pilot: raise
                return status(i,'rejected',risk=None)
            writer.writerow(row)
            step=i+1
            last=row[5]
            if not pilot and (step%500==0 or step in CHECKS):
                if not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all().item():
                    raise FloatingPointError(name)
                tr.save_atomic(dict(name=name,fp=fp,step=step,peak=peak,model=model.state_dict(),
                    optimizer=opt.state_dict(),seconds=elapsed+time.monotonic()-clock),resume)
                publish(step)
            if step%25==0 or step==first+1:
                status(step,phase,last)
            if step%250==0 or step==first+1:
                print(time.ctime(),name,step,'loss',last,flush=True)
    rate=(elapsed+time.monotonic()-clock)/end
    if pilot:
        del opt
        model.zero_grad(set_to_none=True)
        result=score(model,means,device,bank,BASE/'pilots'/(name+'.csv'),None)
        assert len(result)==16
        risk=float(np.mean([v['att_mse'] for v in result.values()]))
        print(time.ctime(),name,'tune RMSE',math.sqrt(risk),flush=True)
        return status(end,'complete',last,risk=risk,train_sps=rate)
    return status(end,'complete',last,train_sps=rate)

def pilot_width(device,width,fp):
    path=BASE/'pilots'/f'w{width}.json'
    if path.exists():return
    bank=tune_bank()
    results=[]
    for j,peak in enumerate(RATES):
        state=train(device,width,tr.PILOT_SEED,peak,fp,j,bank)
        results.append(dict(peak=peak,risk=state['risk']))
    best=min((r for r in results if r['risk'] is not None),key=lambda r:(r['risk'],r['peak']))
    put(path,dict(width=width,peak=best['peak'],scores=results,fp=fp,updated=time.time()))
    print(time.ctime(),'chosen',width,best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('device',choices=['cuda','xpu','cpu'])
    p.add_argument('stage',choices=['profile','pilot','train','prepare'])
    p.add_argument('width',nargs='?',type=int,choices=WIDTHS)
    p.add_argument('seed',nargs='?',type=int,choices=SEEDS)
    args=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    fp=setup()
    if args.stage=='prepare':
        print('tuning batches',len(tune_bank()),'manifest',fp)
    else:
        device=args.device
        assert getattr(torch,device).is_available()
        if device=='cuda':torch.backends.cuda.matmul.allow_tf32=False
        with lock('wombat/grid/locks/'+args.stage+'-'+str(args.width)+'-'+str(args.seed)+'-'+(device if args.stage=='profile' else '')):
            if args.stage=='profile':
                profile(device)
            elif args.stage=='pilot':
                pilot_width(device,args.width,fp)
            else:
                params=read(BASE/'pilots'/f'w{args.width}.json')
                assert params['fp']==fp and args.seed in SEEDS
                train(device,args.width,args.seed,params['peak'],fp)
