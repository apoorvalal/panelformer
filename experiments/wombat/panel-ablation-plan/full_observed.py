"""Placebo assignments on the original unbalanced N x T grids, without row or date caps."""
import csv,time,sys
import numpy as np
from common import ROOT, WORK, read, put
from full_data import D as BASE, SC

D=WORK/'observed'
def rows():return read(D/'index.json')
def path(r):return D/'panels'/r['paper']/f"{r['rep']}.npz"
def sources():
    src=ROOT.parent/'panel-transfer'
    orig=(BASE/'unbalanced.txt').read_text().splitlines()+(BASE/'remaining.txt').read_text().splitlines()
    override=dict(zip(['aeraej-6','study-16','study-17','aeraej-150','aeraej-120','aeraej-159','study-09','study-20'],orig))
    for j,r in enumerate(csv.DictReader((src/'manifest.csv').open())):
        p=r['paper']
        f=BASE/'source'/override[p] if p in override else src/'incoming'/r['path']
        yield f'source{j:02d}',(p,f)
    for r in csv.DictReader((BASE/'validation.csv').open()):
        p=r['paper']
        yield p,(p,BASE/'source'/override.get(p,r['source']))

def raw(src):
    import pandas as pd
    p,f=src
    dup=0
    if f.suffix=='.npz':
        with np.load(f) as a:
            y,w,num=a['Y'],a['W'],a['row_counts']
            assert not (num>1).any()
            observed=(num==1)&a['observed'].astype(bool)
            y=np.where(observed,y,np.nan)
            units=a['units'].astype(str)
            dates=a['periods'].astype(str)
    else:
        cols=['unit','time','y','d']
        if p=='aeraej-159':
            df=pd.read_parquet(f).rename(columns={'year':'time','v_id':'unit','l_subsidy_rate':'y','cgvo':'d'})[cols]
        else:
            df=pd.read_csv(f,usecols=cols) if f.suffix=='.csv' else pd.read_parquet(f,columns=cols)
        assert df[['unit','time']].notna().all().all(),p
        dup=int(df.duplicated(['unit','time']).sum())
        if dup:
            assert p=='aeraej-6'
            repeat=df[df.duplicated(['unit','time'],keep=False)]
            assert repeat.groupby(['unit','time']).d.nunique().max()==1
            df=df.groupby(['unit','time'],sort=False,as_index=False).agg(y=('y','mean'),d=('d','max'))
        grid=df.pivot(index='unit',columns='time',values=['y','d']).sort_index(axis=1)
        y=grid.y.to_numpy(dtype=float)
        w=grid.d.to_numpy(dtype=float)
        units=grid.index.to_numpy().astype(str)
        dates=grid.y.columns.to_numpy().astype(str)
    # Never use an outcome at or after actual adoption, including treatment reversals.
    adopted=np.maximum.accumulate(w>0,axis=1)
    y=np.ascontiguousarray(np.where((w==0)&~adopted&np.isfinite(y),y,np.nan),dtype=float)
    assert y.shape==(len(units),len(dates)),p
    return y,adopted,units,dates,dup

def center_sum(x,dim):
    n=np.isfinite(x).sum(dim,keepdims=True)
    return np.nansum(x,axis=dim,keepdims=True)/np.maximum(1,n)

def scores(rule,x):
    import design
    if np.isfinite(x).all():return design.scores(rule,x,None)
    n,t=x.shape
    if rule=='random':return np.zeros(n)
    if rule=='pre_mean':
        s=center_sum(x,1)[:,0]
        good=np.isfinite(x).any(1)
    elif rule in ('pre_slope','recent_shock'):
        z=x if rule=='pre_slope' else x[:,:-1]
        time=np.where(np.isfinite(z),np.arange(z.shape[1]),np.nan)
        dt=time-center_sum(time,1)
        denom=np.nansum(dt**2,axis=1)
        slope=np.nansum((z-center_sum(z,1))*dt,axis=1)/np.where(denom>0,denom,1)
        good=denom>0
        s=slope
        if rule=='recent_shock':
            s=x[:,-1]-center_sum(z,1)[:,0]-(t-1-center_sum(time,1)[:,0])*slope
            good=good&np.isfinite(x[:,-1])
    else:
        assert rule=='preperiod_PC1_proxy'
        z=x-center_sum(x,1)
        z=np.nan_to_num(z-center_sum(z,0))
        v=np.linalg.eigh(z.T@z)[1][:,-1]
        s=(z@v)*np.sign(v[np.argmax(abs(v))])
        good=np.isfinite(x).sum(1)>=2
    # No measured score means average log odds of assignment, with no imputed labels.
    return np.where(good,s,s[good].mean() if good.any() else 0.)

def select(s,b,k,u,key):
    import design
    if len(s)<10000 or b==0 or s.std()==0:return design.select(s,b,k,u)
    # Conditioning independent Bernoullis on exactly k successes cancels
    # the intercept, giving the same subset mass exp(b * sum of scores).
    # Set it so E[K]=k for efficient acceptance without a quadratic DP table.
    logits=b*(s-s.mean())/s.std()
    lo,hi=-50.,50.
    for _ in range(55):
        mid=(lo+hi)/2
        probs=1/(1+np.exp(np.clip(-mid-logits,-700,700)))
        if probs.sum()<k:lo=mid
        else:hi=mid
    rng=np.random.default_rng(key)
    while True:
        hits=rng.random((12,len(s)))<probs
        ok=np.flatnonzero(hits.sum(axis=1)==k)
        if len(ok):return np.flatnonzero(hits[ok[0]])

def draw(r,rawdata):
    import design
    y,adopted,units,dates,dup=rawdata
    n,t=y.shape
    p,idx,rep=r['paper'],r['idx'],r['rep']
    seed=47219201 if r['bank']==1 else 921250
    t0=r['t0']
    if p!='aeraej-120' and t!=r['t']:
        rr=np.random.default_rng([seed,idx,101])
        from common import PILOT
        opts=[s['source'] for s in csv.DictReader((PILOT/'results/inventory.csv').open()) if s['status']=='include' and s['paper']==p]
        assert opts[rr.integers(len(opts))]==r['block']
        t0=int(rr.uniform(.45,.8)*t)
    ids=np.random.default_rng([seed,idx,101]).permutation(n)
    y=y[ids]
    adopted=adopted[ids]
    pool=~adopted[:,-1]
    if not pool.any():
        # All 17 units eventually adopt. Keep the planned early sham onset,
        # use units still untreated there, and censor at real adoption.
        assert p=='aeraej-120'
        pool=~adopted[:,t0]
    pool=np.flatnonzero(pool)
    k=max(2,len(pool)//5)
    u=np.random.default_rng([seed,idx,3829]).random(len(pool))
    calendars={c:design.calendar(k,t,t0,c,np.random.default_rng([seed,idx,3828])) for c in ['common','staggered']}
    masks=np.zeros((18,n,t),bool)
    start=np.full((18,n),-1,np.int32)
    scoremap={rule:scores(rule,y[pool,:t0]) for rule in set(z[0] for z in SC)}
    for i,(rule,b,cal) in enumerate(SC):
        if cal=='common':
            picked=pool[select(scoremap[rule],b,k,u,[seed,idx,3829,150])]
        start[i,picked]=calendars[cal]
        masks[i,picked]=(np.arange(t)>=calendars[cal][:,None])&np.isfinite(y[picked])
        assert masks[i].any(),(p,rep,i)
    assert not (masks&adopted).any()
    r.update(n=n,t=t,t0=t0,n_treated=k,eligible=len(pool),observed=int(np.isfinite(y).sum()),
             never=int((~adopted[:,-1]).sum()),duplicates=dup,first=dates[0].item(),last=dates[-1].item())
    dest=path(r)
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix('.part.npz')
    np.savez(tmp,y=y,masks=masks,t0=t0,rows=ids,unit=units[ids],dates=dates,actual=adopted,placebo=start)
    tmp.replace(dest)

# Select whole studies by dimensions. No trimming inside any retained matrix.
REPLACEMENTS={
    'aeraej-6': ('study-21','Landmines and spatial development','analyses/full-archive/prepared/S21-P006.parquet'),
    'aeraej-150': ('aeraej-514','Hometown ties and government monitoring','analyses/new-library/tranche50/aeraej-514/panel.parquet'),
    'study-18': ('aeraej-606','Distributive politics in US state legislatures','analyses/new-library/tranche50/aeraej-606/panel.parquet')
}
def generate(add_only=False):
    D.mkdir(parents=True,exist_ok=True)
    src=dict(sources())
    orig=read(BASE/'index.json')
    names=read(WORK/'goal/study_names.json')
    for old,(p,title,rel) in REPLACEMENTS.items():
        del names[old]
        names[p]=title
        src[p]=(p,D/'archive'/rel)
    sets={}
    records=[r for r in rows() if r['paper'] not in {a[0] for a in REPLACEMENTS.values()}] if add_only else []
    for r in orig:
        if r['paper'] in REPLACEMENTS:
            p=REPLACEMENTS[r['paper']][0]
            r.update(paper=p,block=p,family=p)
        elif add_only:continue
        sets.setdefault(r['block'],[]).append(r)
    for name,pack in sorted(sets.items(),key=lambda item:item[1][0]['n']*item[1][0]['t']):
        p,f=src[name]
        a=raw((p,f))
        n,t=a[0].shape
        if n>=10000 or t>=100:raise ValueError((p,n,t))
        print(time.ctime(),name,p,(n,t),flush=True)
        for r in pack:
            assert r['paper']==p
            if name in {a[0] for a in REPLACEMENTS.values()}:
                # Reuse the draw ID and RNG streams of each vacated study slot.
                rr=np.random.default_rng([921250,r['idx'],101])
                r.update(n=n,t=t,t0=int(t*rr.uniform(.45,.8)))
            r['file']=str(f.relative_to(ROOT.parent))
            draw(r,a)
            records.append(r)
        del a
    assert len(records)==250 and set(names)==set(r['paper'] for r in records)
    assert all(r['n']<10000 and r['t']<100 for r in records)
    put(D/'names.json',names)
    with (D/'dimensions.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    put(D/'index.json',records)

if __name__=='__main__':generate('--add-only' in sys.argv)
