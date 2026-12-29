"""Set test membership, method choices and masks before any test inference."""
from .bank import D,ROOT,HUB,SC,SEED,sha,freeze,load,data_for
import csv,os,json,hashlib
from pathlib import Path
import numpy as np
import design
from full_observed import scores
from .networks import CHECKPOINTS
from . import bank

C=D/'cohort'
def prelock():
    code=[*sorted(Path(__file__).parent.glob('*.py')),Path(__file__).parent/'protocol.md']
    code+=[ROOT/s for s in ['full_observed.py','design.py','observed_did.py','observed_synth.py','observed_mc.py','warm_mc.cpp','full_classical.py','warm_classical.py']]
    freeze(D/'plan-lock.json',dict(seed=SEED,bootstrap=983144,scenarios=SC,networks=CHECKPOINTS,
          files={f.name:sha(f) for f in code},selection_manifest=sha(C/'manifest.csv'),
          ledger=sha(HUB/'ledger-extended.csv'),old={k:sha(D/f'{k}-lock.json') for k in ['validation','prior']}))
def feasible(y,a):
    n,t=y.shape
    if not (10<=n<10000 and 5<=t<100):return {},'outside dimensions'
    good=np.isfinite(y)
    for rule in ['never','not-yet']:
        pools={}
        for start in range(max(3,int(.45*t)),min(t-1,int(np.ceil(.8*t)))):
            last=start+min(t-start,max(2,t//8))-1
            pool=np.flatnonzero(~a[:,-1 if rule=='never' else start] & (good[:,:start].sum(1)>=2) & good[:,last:].any(1))
            if len(pool)>=10 and np.nanstd(y[:,:start])>0:pools[start]=pool
        if pools:return pools,rule
    return {},'insufficient pre/post support'
def draw(y,a,paper,rep):
    n,t=y.shape
    idx=8000000+int(paper.split('-')[1])*100+rep
    rng=np.random.default_rng([SEED,idx,101])
    ids=rng.permutation(n)
    y,a=y[ids],a[ids]
    pools,mode=feasible(y,a)
    if not pools:raise ValueError(mode)
    for _ in range(10000):
        t0=int(rng.uniform(.45,.8)*t)
        if t0 in pools:break
    else:raise ValueError('No valid draw')
    pool=pools[t0]; k=len(pool)//5
    sd=float(np.nanstd(y[:,:t0]))
    u=np.random.default_rng([SEED,idx,3829]).random(len(pool))
    starts=np.full((len(SC),n),-1,np.int32)
    calendars={c:design.calendar(k,t,t0,c,np.random.default_rng([SEED,idx,3828])) for c in ('common','staggered')}
    scoremap={r:scores(r,y[pool,:t0]) for r in bank.RULES}
    for j,(rule,strength,calendar) in enumerate(SC):
        if calendar=='common':adopters=pool[design.select(scoremap[rule],strength,k,u)]
        starts[j,adopters]=calendars[calendar]
    masks=(starts[...,None]>=0)&(np.arange(t)>=starts[...,None])&np.isfinite(y)
    assert not (masks&a).any() and not masks[:,:,:t0].any() and (masks.any(2).sum(1)==k).all()
    meta=dict(paper=paper,rep=rep,idx=idx,bank=5,n=n,t=t,t0=t0,pool=mode,eligible=int(len(pool)),adopters=k,
           mask_hash=hashlib.sha256(masks.tobytes()).hexdigest())
    return meta,dict(y=y,masks=masks,actual=a,rows=ids,placebo=starts,sd=sd,t0=t0)
def build():
    os.umask(0o077)
    prelock()
    registry={r['id']:r for r in csv.DictReader((HUB/'ledger-extended.csv').open())}
    used={r['source'] for r in registry.values() if r['source'] and not r['role'].startswith('screen:')}
    seen=set(); seenmatrix=set(); cases=[]; failures=[]
    for e in sorted(csv.DictReader((C/'manifest.csv').open()),key=lambda e:e['paper']):
        paper=e['paper']; previous=registry[paper]
        assert previous['role'].startswith('screen:') and previous['doi'].lower()==e['doi'].lower()
        assert e['source'] and e['source'] not in used and paper not in seen
        seen.add(paper)
        f=C/e['path']
        assert sha(f)==e['sha256']
        with np.load(f,allow_pickle=False) as z:y,a=z['y'],z['actual']
        assert a.dtype==bool and y.ndim==2 and y.shape==a.shape and not np.isinf(y).any()
        assert not (a[:,:-1]&~a[:,1:]).any() and not np.isfinite(y[a]).any()
        fingerprint=hashlib.sha256(y.tobytes()+a.tobytes()).hexdigest()
        assert fingerprint not in seenmatrix
        seenmatrix.add(fingerprint)
        pools,mode=feasible(y,a)
        if not pools:
            failures.append({'paper':paper,'reason':mode})
            continue
        for rep in range(10):
            meta,data=draw(y,a,paper,rep)
            f=D/'test'/paper/f'{rep}.npz'
            f.parent.mkdir(exist_ok=True,parents=True)
            if not f.exists():
                tmp=f.with_suffix('.part.npz')
                np.savez_compressed(tmp,**data)
                tmp.replace(f)
            else:
                with np.load(f) as z:
                    assert all(np.array_equal(z[k],v,equal_nan=True) for k,v in data.items())
            cases.append(dict(meta,source=e['source'],sha=sha(f)))
        print('locked panels',paper,*y.shape,mode,flush=True)
    assert len(cases)>0 and len(cases)+10*len(failures)==len(seen)*10
    freeze(D/'test-failures.json',failures)
    freeze(D/'test-lock.json',cases)
    for r in data_for('test'):load(r)
    print('studies',len(cases)//10,'sources',len({r['source'] for r in cases}),'assignments',18*len(cases))
if __name__=='__main__':build()
