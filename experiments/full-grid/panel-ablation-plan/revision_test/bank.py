"""Frozen full-grid evaluation banks. Do not read outcome values until the archive eligibility screen."""
from pathlib import Path
import json,hashlib,csv,os
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'work'
HUB=ROOT.parent/'panel-prior'/'huber100'
D=WORK/'revision-test'
RULES=('random','pre_mean','pre_slope','recent_shock','preperiod_PC1_proxy')
SC=[(r,b,c) for r in RULES for b in ((0.,) if r=='random' else (.5,1.5)) for c in ('common','staggered')]
SEED=9242567
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=1)+'\n')
    tmp.replace(path)
def freeze(path,data):
    if path.exists():
        if json.loads(path.read_text())!=json.loads(json.dumps(data)):raise ValueError(f'Changed lock: {path.name}')
    else:put(path,data)
    print(path.name,sha(path),flush=True)
def rows(split):
    if split=='validation':
        src={r['paper']:r['source'] for r in csv.DictReader((WORK/'observed/by-study.csv').open())}
        out=[dict(**r,source=src[r['paper']],path=WORK/'observed/panels'/r['paper']/f"{r['rep']}.npz") for r in json.loads((WORK/'observed/index.json').read_text())]
        assert len(out)==250 and len(set(src.values()))==21
    elif split=='prior':
        out=[]
        for bank,name in enumerate(('bank.json','replication/candidates.json'),3):
            for e in json.loads((HUB/name).read_text())['entries']:
                if e['role']!='final':continue
                for z in e['panels']:
                    out.append(dict(z,paper=e['paper'],source=e['source'],bank=bank,path=HUB/z['path']))
        assert len(out)==200 and len({r['source'] for r in out})==20
    elif split in ('test','descriptive'):
        out=[dict(r,path=D/split/r['paper']/f"{r['rep']}.npz") for r in json.loads((D/f'{split}-lock.json').read_text())]
    else: raise ValueError(split)
    return sorted(out,key=lambda r:(r['paper'],r['rep']))
def load(r):
    if 'sha' in r:assert sha(r['path'])==r['sha'],r['paper']
    with np.load(r['path'],allow_pickle=False) as z:
        y,m,p=(z[k] for k in ['y','masks','placebo'])
        actual=z['actual'] if 'actual' in z else np.zeros_like(y,bool)
        sd=float(np.nanstd(y[:,:r['t0']]))
        if 'sd' in z:assert np.isclose(float(z['sd']),sd)
    assert y.shape==(r['n'],r['t']) and np.isnan(y[actual]).all() and sd>0
    assert m.shape==(18,*y.shape) and m.dtype==bool and m.any((1,2)).all()
    assert np.array_equal(m,np.isfinite(y)&(p[...,None]>=0)&(np.arange(y.shape[1])>=p[...,None]))
    assert not m[:,:,:r['t0']].any()
    return y,m,p,actual,sd
def lock_existing(split):
    items=[]
    for r in rows(split):
        y,m,p,actual,sd=load(r)
        items.append({**{k:r[k] for k in ['paper','source','rep','idx','bank','n','t','t0']},'sha':sha(r['path']),'mask_hash':hashlib.sha256(m.tobytes()).hexdigest()})
    freeze(D/f'{split}-lock.json',items)
def dest(split,method,r):
    return D/'scores'/split/method/(r['paper']+'-'+str(r['rep'])+'.json')
def data_for(split):
    checked=json.loads((D/f'{split}-lock.json').read_text())
    xx=rows(split)
    for r,z in zip(xx,checked,strict=True):
        assert all(z[k]==r[k] for k in ('paper','source','rep','idx','bank','n','t','t0'))
        r.update(z)
    return xx
if __name__=='__main__':
    for split in ('prior','validation'):lock_existing(split)
