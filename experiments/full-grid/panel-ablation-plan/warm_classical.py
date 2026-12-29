"""Paired panel estimators for warm-start.qmd. No test studies are loaded.
bash build_warm_mc.sh
bash env.sh warm_classical.py mc
bash env.sh warm_classical.py donors
"""
import ctypes as ct
import csv
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import numpy as np
import warm_assignment as wa
import real_transfer as rt
from common import WORK, ROOT, digest, read, put, check_inputs

DEST=WORK/'warm-baselines'
FRACTIONS=np.geomspace(1.,.001,13)
FOLDS=5
TOL=1e-7
SEED=930413
RULES=wa.RULES
SOURCES=['synthetic','original','donors']
SOLVE=None

def solver():
    global SOLVE
    if SOLVE is None:
        a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
        SOLVE=ct.CDLL(str(DEST/'mc.so')).mc_cv
        SOLVE.restype=ct.c_int
        SOLVE.argtypes=[ct.c_int,ct.c_int,a,b,ct.c_int,ct.c_int,a,ct.c_double,a,a,a]
    return SOLVE

def cv_masks(observed,seed):
    # Draw training sets of size floor(|O|^2 / NT) as in Athey et al., section 4.2.
    # Retain support for every unit and period in each subsample.
    rng=np.random.default_rng(seed)
    vis=np.flatnonzero(observed)
    omit=len(vis)-len(vis)**2//observed.size
    masks=np.repeat(observed[None,:,:].astype('uint8'),FOLDS+1,axis=0)
    for m in masks[1:]:
        for _ in range(1000):
            idx=rng.choice(vis,omit,replace=False)
            m.flat[idx]=0
            if m.any(0).all() and m.any(1).all():
                break
            m.flat[idx]=1
        else:
            raise ArithmeticError('CV mask support')
    return masks

def mc(y,mask,seed,tol=TOL,grid=FRACTIONS):
    assert np.array_equal(np.isnan(y),mask)
    # Normalize by a common scalar for numerical accuracy. Relative penalties
    # make the fitted completion invariant to changing the outcome units.
    z=y.T if y.shape[0]>=y.shape[1] else y
    z=np.ascontiguousarray(z)
    mu=np.nanmean(z)
    sd=np.nanstd(z)
    if sd==0.: sd=1.
    x=(z-mu)/sd
    t,n=x.shape
    masks=cv_masks(np.isfinite(x),seed)
    values=np.empty_like(x)
    diag=np.empty(4)
    cv=np.empty(len(grid))
    best=solver()(n,t,x,masks,FOLDS,len(grid),grid,tol,cv,values,diag)
    if best<0 or not np.isfinite(values).all() or not np.isfinite(cv).all():
        raise ArithmeticError(f'MC failed at {seed}')
    fitted=values.T if y.shape[0]>=y.shape[1] else values
    return fitted[mask]*sd+mu,dict(index=best,frac=grid[best],lam_max=diag[0]*sd,
        cv=cv[best]*sd**2,max_cv_steps=int(diag[1]),iterations=int(diag[2]),refit_steps=int(diag[3]))

def tasks():
    assert check_inputs()
    records=[]
    for si,bank in enumerate(SOURCES):
        h=hashlib.sha256()
        if si:
            generator=rt.original() if si==1 else rt.donors()
        else:
            generator=((m,y,w) for pos,m,y,w in wa.raw_tasks())
        folder=(rt.BASE/bank if si else wa.DEST)
        saved=folder/('TabImpute-0-7201-0.csv' if si else 'frozen-0.csv')
        assert digest(saved)==read(saved.with_suffix('.json'))['csv']
        with saved.open() as f:
            expected={(int(r['idx']),r['scenario']):r for r in csv.DictReader(f)}
        for m,y,w in generator:
            j,sid,first=int(m['idx']),m['scenario'],m['t0']
            row=expected.pop((j,sid))
            assert int(row['t0'])==first and int(row['n_hidden'])==w.sum()
            assert np.isclose(float(row['pre_sd']),y[:,:first].std(),rtol=1e-13)
            assert row['family']==m['family'] and row['paper']==m['paper']
            if si:
                h.update(json.dumps(m,sort_keys=True).encode())
                h.update(y.tobytes())
                h.update(w.tobytes())
                rule=rt.SC[sid]['selection_score']
                b=float(rt.SC[sid]['strength'])
                c=m['adoption']
            else:
                rule,b,c=m['rule'],m['strength'],m['adoption']
            matched=RULES[-1] if rule=='preperiod_PC1_proxy' else rule
            k=2*wa.TESTS.index((matched,b))+wa.CALENDARS.index(c)
            key=(si,j,k)
            meta=dict(bank=bank,idx=j,scenario=sid,mechanism=rule,b=b,calendar=c,
                 family=m['family'],paper=m['paper'],t0=first,n_hidden=int(w.sum()),pre_sd=float(row['pre_sd']))
            records.append((key,meta,y,w))
        assert not expected
        if si:
            assert h.hexdigest()==read(folder/'panels.json')['bank']
    assert len(records)==len({r[0] for r in records})==13500
    return records

def compute(task):
    key,meta,y,mask=task
    x=np.where(mask,np.nan,y)
    result=dict(meta)
    if METHOD=='mc':
        hat,diag=mc(x,mask,[SEED,*key])
        result.update(diag)
        methods={'mc':hat}
    else:
        from warm_donors import predict_donors
        did,synth=predict_donors(x,mask)
        methods={'did':did,'synth':synth}
    for m,pred in methods.items():
        assert pred.shape==(meta['n_hidden'],) and np.isfinite(pred).all()
        err=(y[mask]-pred)/meta['pre_sd']
        result[m]=err.mean()
        result[m+'_sq']=result[m]**2
    return result

def dispatch(method,workers):
    global METHOD
    METHOD=method
    start=time.monotonic()
    records=tasks()
    np.random.default_rng(3333).shuffle(records)
    codefiles=[ROOT/f for f in ('warm_classical.py','warm_assignment.py','design.py','real_transfer.py')]
    codefiles+=[ROOT/('warm_mc.cpp' if method=='mc' else 'warm_donors.py')]
    print('Paired panels verified',len(records),'workers',workers,'method',method,flush=True)
    path=DEST/(method+'.csv')
    tmp=path.with_suffix('.partial.csv')
    with mp.get_context('fork').Pool(workers) as pool, tmp.open('w') as f:
        for i,res in enumerate(pool.imap_unordered(compute,records,chunksize=3),1):
            if i==1:
                writer=csv.DictWriter(f,fieldnames=list(res))
                writer.writeheader()
            writer.writerow(res)
            if i%500==0 or i in (100,len(records)):
                f.flush()
                print(method,i,round(time.monotonic()-start,2),flush=True)
    tmp.replace(path)
    put(path.with_suffix('.json'),dict(tasks=len(records),csv=digest(path),code={f.name:digest(f) for f in codefiles},
        folds=FOLDS,seed=SEED,tol=TOL,grid=FRACTIONS.tolist()))

if __name__=='__main__':
    assert sys.argv[1] in ('mc','donors')
    dispatch(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 10)
