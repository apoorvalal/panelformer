"""Extended size grid. Invoke using recipe.sh (CUDA) or recipe_xpu.sh (XPU).

The runner binds the original training and scoring functions to a distinct
directory in this process. Outputs and the original grid remain independent.
"""
import argparse
import os
import time
from pathlib import Path

import torch
from common import WORK, ROOT, digest, read, put, lock
import wombat_train as train
import link_train

BASE=WORK/'wombat/large'
ORIGINAL=WORK/'wombat/grid'
PARAMS={1248:198030176,2880:1016305184}
SEEDS=tuple(train.SEEDS)
WIDTHS=tuple(PARAMS)
SIZES={**train.PARAMS, **PARAMS}

def large_update(model,means,device,opt,peak,seed,i,small):
    # One optimizer step for the original four panels. For the billion-
    # parameter model accumulate one panel at a time with rematerialization.
    return link_train.update(model,means,device,opt,peak,seed,i,
                             small=model.feature_encoder.width==2880)

def bind():
    train.BASE=BASE
    train.WIDTHS=WIDTHS
    train.PARAMS=dict(PARAMS)
    train.update=large_update

def prepare():
    """Use a separate fingerprint so the small fits remain reproducible."""
    bind()
    for d in ('weights','resume','status','logs','pilots','eval','bench','locks','rank'):
        (BASE/d).mkdir(exist_ok=True,parents=True)
    origin=read(ORIGINAL/'manifest.json')
    for f,h in origin['files'].items():
        if digest(ROOT/f)!=h: raise RuntimeError('Input changed: '+f)
    assert digest(train.TUNE)==origin['tune'] and digest(WORK/'links/manifest.json')==origin['links']
    assert list(train.RATES)==origin['rates'] and list(SEEDS)==origin['seeds']
    spec=dict(origin, widths=list(WIDTHS),configs=[train.config(w) for w in WIDTHS],
              parent=digest(ORIGINAL/'manifest.json'),driver=digest(Path(__file__)),
              parameters={str(w):n for w,n in PARAMS.items()},
              accumulation={'1248':'original','2880':'four microbatches of one panel'})
    dest=BASE/'manifest.json'
    if not dest.exists(): put(dest,spec)
    if read(dest)!=spec: raise ValueError('Large-grid specifications changed')
    for seed in SEEDS:
        for sample in ('synthetic','published'):
            sub=f'eval/w768-s{seed}/{sample}.json'
            row=read(ORIGINAL/sub)
            assert row['complete'] and len(row['units'])==(21 if sample=='published' else 500)
            (BASE/sub).parent.mkdir(parents=True,exist_ok=True)
            if not (BASE/sub).exists(): put(BASE/sub,row)
            assert read(BASE/sub)==row
    return digest(dest)

def profile(device,w,fp):
    p=BASE/f'bench/train-{device}-{w}.json'
    if read(p,{}).get('fp')==fp: return
    backend=getattr(torch,device)
    model,means=train.model_for(w,train.tr.PILOT_SEED,device)
    opt=train.optimizer(model,train.RATES[0])
    timings=[]
    backend.reset_peak_memory_stats()
    for i in range(8):
        backend.synchronize()
        t=time.monotonic()
        row=large_update(model,means,device,opt,train.RATES[0],train.tr.PILOT_SEED,i,False)
        backend.synchronize()
        elapsed=time.monotonic()-t
        timings.append(dict(shape=list(row[2:4]),elapsed=elapsed,loss=row[5]))
        print(time.ctime(),w,i+1,row[2:4],round(row[5],5),round(elapsed,3),
              'peak GiB',round(backend.max_memory_allocated()/2**30,2),flush=True)
        put(p.with_suffix('.progress.json'),dict(timings=timings,updated=time.time()))
    assert {tuple(row['shape']) for row in timings[4:]}==set(train.tr.SIZES)
    put(p,dict(width=w,fp=fp,device=device,seconds_per_step=sum(r['elapsed'] for r in timings[4:])/4,
               timings=timings,peak_bytes=backend.max_memory_allocated(),
               reserved_bytes=backend.max_memory_reserved(),updated=time.time()))

def evaluate(device,w,name):
    import wombat_eval as we
    we.BASE=BASE
    we.OUT=BASE/'eval'
    we.JOBS={f'w{x}-s{s}':(x,s) for x in WIDTHS for s in SEEDS}
    we.evaluate(device,name,'both')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('device',choices=('cpu','cuda','xpu'))
    p.add_argument('stage',choices=('prepare','profile','pilot','train','eval','rank'))
    p.add_argument('width',nargs='?',type=int,choices=WIDTHS)
    p.add_argument('seed',nargs='?',type=int,choices=SEEDS)
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    fp=prepare()
    if a.stage=='prepare':
        with torch.device('meta'):
            for width,n in PARAMS.items():
                m=train.tr.FrozenModel(train.config(width))
                assert sum(x.numel() for x in m.parameters())==n
                print(width,n)
        print('Large grid',fp)
        return
    device,w,seed=a.device,a.width,a.seed
    assert device in ('cuda','xpu') and w is not None
    assert getattr(torch,device).is_available()
    if device=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    if w==2880 and a.stage in ('profile','pilot','train'):
        torch.set_autocast_cache_enabled(False)
    with lock(f'wombat/large/locks/{a.stage}-{w}-{seed}'):
        if a.stage=='profile':profile(device,w,fp)
        elif a.stage=='pilot':train.pilot_width(device,w,fp)
        else:
            assert seed in SEEDS
            name=train.key(w,seed)
            if a.stage=='train':
                params=read(BASE/f'pilots/w{w}.json')
                assert params['fp']==fp
                train.train(device,w,seed,params['peak'],fp)
            elif a.stage=='eval':evaluate(device,w,name)
            elif a.stage=='rank':
                import wombat_rank
                wombat_rank.main(device,name)
if __name__=='__main__':main()

