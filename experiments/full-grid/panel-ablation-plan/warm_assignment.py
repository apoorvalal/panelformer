"""Re-evaluate the saved 50-epoch checkpoints on the same synthetic IFE panels.
Run bash env.sh warm_assignment.py cuda warm-cell [warm-ATT cold-cell warm-10 switch-10].
Frozen is evaluated first. Uses no empirical data or new training.
Run bash env.sh warm_assignment.py xpu --fill cold-cell to reuse the archived
XPU scores for random and b=1.5 loading, scoring only the other assignments.
"""
import sys
import time
import json
from collections import defaultdict
import numpy as np
import design
from common import WORK, digest, read, put
from cold_data import CALENDARS
from scoring import _panel, _batch, score

PARENT = WORK / 'cold-warm'
DEST = WORK / 'warm-assignment'
SEED = 920500
RULES = (*design.RULES, design.ATTR['IFE'])
TESTS = [(r,b) for r in RULES for b in ((0.,) if r=='random' else (.5,1.5))]
TASKS = len(TESTS)*2
SPLIT = PARENT/'banks'/'holdout.npz'

def raw_tasks(fill=False):
    assert digest(SPLIT)==read(PARENT/'manifest.json')['banks']['holdout']
    with np.load(SPLIT,allow_pickle=False) as bank:
        original=[json.loads(m) for m in bank['metadata']]
        assert len(original)==2000
        for i in range(500):
            meta=original[4*i]
            assert (meta['seed'],meta['idx'],meta['n'],meta['n_treated'])==(SEED,i,100,20)
            t,t0=meta['t'],meta['t0']
            y,u,_=design.synthetic('IFE',100,t,SEED,i)
            assert np.array_equal(y,bank[f'y{4*i}'])
            draws=np.random.default_rng([SEED,i,3829]).random(100)
            rng=np.random.default_rng([SEED,i,3828])
            dates=[design.calendar(20,t,t0,c,rng) for c in CALENDARS]
            for j,(rule,b) in enumerate(TESTS):
                for k,calendar in enumerate(CALENDARS):
                    mask=design.make_mask(y,t0,dates[k],draws,rule,b,u)
                    if j in (0,len(TESTS)-1):
                        prev=4*i+k+(2 if j else 0)
                        assert np.array_equal(mask,bank[f'm{prev}'])
                        if fill:
                            continue
                    assert mask.any(1).sum()==20 and not mask[:,:t0].any()
                    info=dict(meta, scenario=f'{rule}/{b}/{calendar}',rule=rule,strength=b,adoption=calendar)
                    pos=(TASKS-4)*i+2*(j-1)+k if fill else TASKS*i+2*j+k
                    yield pos,info,y,mask

def build(fill=False):
    groups=defaultdict(list)
    for pos,info,y,mask in raw_tasks(fill):
        groups[y.shape[1]].append((pos,*_panel(y,mask,info)))
    batches=[]
    for t,items in sorted(groups.items(),reverse=True):
        size=max(3,min(24,370//t))
        batches.extend(_batch(items[i:i+size]) for i in range(0,len(items),size))
    return batches

def evaluate(device,groups):
    import torch
    from engine import load
    from real_transfer import roster
    files=roster()
    DEST.mkdir(exist_ok=True)
    fill=groups[:1]==['--fill']
    if fill:
        assert device=='xpu' and groups[1:]==['cold-cell']
    frames=build(fill)
    print('Verified both original masks on all 500 panels. Scoring',sum(len(f.records) for f in frames),'tasks',flush=True)
    model,means,initial=load(device)
    del initial
    for label in dict.fromkeys(groups[1:] if fill else ['frozen',*groups]):
        todo=[val for val in files.values() if val[0]==label]
        assert len(todo)==(1 if label=='frozen' else 3)
        for _,seed,pt,sha in sorted(todo):
            then=time.monotonic()
            path=DEST/(f'{label}-{seed}'+('-extra' if fill else '')+'.csv')
            last=read(path.with_suffix('.json'),{})
            if path.exists() and last.get('checkpoint')==sha and last.get('csv')==digest(path) and last.get('device')==device:
                continue
            assert digest(pt)==sha
            model.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True,mmap=True))
            def monitor(n):
                if n%1500<160:
                    print(label,seed,n,round(time.monotonic()-then,2),flush=True)
            stats=score(model,means,device,frames,path,monitor)
            assert len(stats)==TASKS-(4 if fill else 0)
            put(path.with_suffix('.json'),dict(device=device,checkpoint=sha,csv=digest(path),bank=digest(SPLIT),results=stats))
            print('done',label,seed,round(time.monotonic()-then,2),flush=True)

if __name__=='__main__':
    assert sys.argv[1] in ('cuda','xpu')
    evaluate(sys.argv[1],sys.argv[2:])
