"""Complement the archived models with identical-mask conventional predictions."""
import os, time, json, traceback, argparse, multiprocessing as mp
from pathlib import Path
import numpy as np
from .bank import SC, WORK, D, data_for, put, dest, load
from functools import lru_cache

def twfe(x):
    # Profile out the unit effects. Solve the smaller time system, switching
    # axes on wide panels. Center the time effects over supported dates.
    if x.shape[1]>x.shape[0]:return twfe(x.T).T
    a=np.isfinite(x).astype(float)
    v=np.where(a>0,x,0.)
    n=a.sum(1).clip(min=1)
    avg=v.sum(1)/n
    s=np.diag(a.sum(0)) - a.T@(a/n[:,None])
    rhs=v.sum(0)-a.T@avg
    d=np.linalg.lstsq(s,rhs,rcond=1.e-10)[0]
    intercept=avg-(a@d)/n
    intercept[~a.any(1)]=np.nanmean(x)
    return intercept[:,None]+d

def fill(x,mask):
    """Only for estimates without native support. Date mean, then own last observed value, then visible mean."""
    a=np.isfinite(x)
    i,t=np.nonzero(mask)
    n=a.sum(0)
    val=np.nansum(x,axis=0)/n.clip(min=1)
    result=val[t]
    bad=n[t]==0
    if bad.any():
        last=np.maximum.accumulate(np.where(a,np.arange(len(n)),-1),axis=1)
        u=i[bad]; prev=last[u,t[bad]]
        result[bad]=np.where(prev>=0,x[u,prev],np.nanmean(x))
    return result

def pairdid(x,m):
    # All donors visible on the target date and a given pre-period. An
    # adopter's other post-treatment observations cannot be seen.
    a=np.isfinite(x).astype(float)
    y=np.nan_to_num(x)
    cnt=a.T@a
    total=a.T@y
    dy=(total-total.T)/cnt.clip(min=1)
    i=np.flatnonzero(m.any(1))
    k=a[i]@(cnt>0)
    z=(y[i]@(cnt>0)+a[i]@dy)/k.clip(min=1)
    return np.where(k>0,z,np.nan)[m[i]]

def estimate(method,x,m,start,actual,r,i):
    info={}
    full=(start[:,None]>=0)&(np.arange(x.shape[1])>=start[:,None])
    assert np.isnan(x[full|actual]).all()
    if method=='twfe':
        p=twfe(x)[m]
        info['empty_axis']=int((m&(~np.isfinite(x).any(1)[:,None]|~np.isfinite(x).any(0))).sum())
    elif method=='asof':
        p=pairdid(x,m)
    elif method in ('sdid','nn'):
        from .extra_estimators import predict
        p=predict(method,x,full)[m]
    elif method=='did':
        from observed_did import predict
        p,info=predict(x,m,start,actual)
    elif method=='synth':
        from observed_synth import predict,last_counts
        p=predict(x,m,start,actual)
        info.update(last_counts)
    elif method=='mc':
        from observed_mc import predict
        try:p=predict(x,m,r,i)
        except ValueError as e:
            if 'Insufficient observations for support-preserving splits' not in str(e):raise
            p=twfe(x)[m]
            info['cv_unsupported']=int(m.sum())
        info['empty_axis']=int((m&(~np.isfinite(x).any(1)[:,None]|~np.isfinite(x).any(0))).sum())
    else:raise KeyError(method)
    if np.isinf(p).any():raise ValueError('Infinite prediction')
    bad=np.isnan(p)
    if bad.any():
        info['unsupported']=int(bad.sum())
        p[bad]=fill(x,m)[bad]
    assert p.shape==(m.sum(),) and np.isfinite(p).all()
    return p,info

def support(y,m,start,t0):
    x=np.where(m,np.nan,y)
    a=np.isfinite(x)
    pre=y[:,:t0]
    z=pre[np.isfinite(pre)]
    controls=start<0
    n=a[controls].sum(0)
    h=a.sum(1)
    i,t=np.nonzero(m)
    info=dict(no_history=int((h[i]==0).sum()),no_date=int((a.sum(0)[t]==0).sum()),
        no_controls=int((n[t]==0).sum()),history=float(np.median(h[i])),
        donors=float(np.median(n[t])),zeros=float((z==0).mean()),
        complete=bool(np.isfinite(y).all()),n=int(x.shape[0]),t=int(x.shape[1]),
        binary=bool(np.isin(z,[0.,1.]).all()),integer=bool((z>=0).all() and (np.rint(z)==z).all()))
    return info

def archive(method,r,i,m):
    f=WORK/'observed'/'bench'/method/r['paper']/f"{r['rep']}-{i}.json"
    a=json.loads(f.read_text())
    assert all(a[k]==r[k] for k in ['paper','rep','n','t']) and a['i']==i
    assert a['hidden']==m.sum() and tuple(a['scenario'])==SC[i]
    return {k:v for k,v in a.items() if k in ('att','cell','empty_axis','donor_mean','no_donors','no_overlap','no_donor','no_pre','shortened','refit')}

def worker(task):
    split,r,methods=task
    y,masks,starts,act,sd=load(r)
    for method in methods:
        path=dest(split,method,r)
        if path.exists():continue
        scores=[]
        for i,m in enumerate(masks):
            rec={'i':i,'hidden':int(m.sum())}
            if method=='support': rec.update(support(y,m,starts[i],r['t0']))
            elif split=='validation' and method in ('mc','synth','did'):
                rec.update(archive(method,r,i,m))
            else:
                x=np.where(m,np.nan,y)
                p,info=estimate(method,x,m,starts[i],act,r,i)
                e=(y[m]-p)/sd
                rec.update(info,att=float(e.mean()),cell=float(e@e/len(e)))
            scores.append(rec)
        put(path,scores)
    return r['paper'],r['rep']

def trial(t):
    try:return worker(t)
    except Exception:
        print('ERROR',t[0],t[1]['paper'],t[1]['rep'],traceback.format_exc(),flush=True)
        return None

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['validation','prior','test','descriptive'])
    parser.add_argument('methods',help='comma-separated methods')
    parser.add_argument('-j',type=int,default=4)
    opt=parser.parse_args()
    methods=opt.methods.split(',')
    tasks=[(opt.split,r,methods) for r in data_for(opt.split) if any(not dest(opt.split,m,r).exists() for m in methods)]
    tasks.sort(key=lambda t:(t[1]['rep'],-t[1]['n']*t[1]['t']))
    monitor=next(p.parent/'temp1_input' for p in Path('/sys/class/hwmon').glob('*/name') if p.read_text().strip()=='k10temp')
    print(time.ctime(),opt,len(tasks),flush=True)
    def check():
        cpu=int(monitor.read_text())/1000
        if cpu>=90: raise SystemExit(f'CPU thermal stop {cpu}')
        return cpu
    check()
    with mp.get_context('fork').Pool(opt.j) as pool:
        it=pool.imap_unordered(trial,tasks)
        count,errors=0,0
        while count<len(tasks):
            temp=check()
            try: result=it.next(timeout=1.)
            except mp.TimeoutError:continue
            count+=1
            errors+=int(result is None)
            if count%10==0 or count in (1,len(tasks)):
                print(time.ctime(),count,'/',len(tasks),errors,'errors',temp,'C',flush=True)
        if errors:raise SystemExit(2)
if __name__=='__main__':main()
