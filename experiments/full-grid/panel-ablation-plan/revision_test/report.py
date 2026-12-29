"""Matched source aggregation. No panel values are written to the aggregate files."""
from .bank import SC,D,WORK,HUB,dest,data_for,sha
import numpy as np,pandas as pd,json,sys,os
from pathlib import Path
MODELS=['frozen','continuous','warm','cold','original','huber','twfe','did','asof','synth','mc','sdid','nn']
B=10000
SEED=983144

def read(split,methods=MODELS):
    pack=[]
    for r in data_for(split):
        info=json.loads(dest(split,'support',r).read_text())
        assert len(info)==18
        for i,x in enumerate(info):
            assert x['i']==i
            x.update(paper=r['paper'],source=r['source'],rep=r['rep'],bank=r['bank'],rule=SC[i][0],cal=SC[i][2],eta=SC[i][1])
            x['supported']=x['no_history']==x['no_date']==x['no_controls']==0
        for m in methods:
            vs=json.loads(dest(split,m,r).read_text())
            for i,(x,s) in enumerate(zip(info,vs,strict=True)):
                assert s['i']==i and s['hidden']==x['hidden'] and s['hidden']>0
                assert np.isfinite([s['att'],s['cell']]).all() and s['att']**2<s['cell']+1e-9
                x[m]=s['att'];x[m+'_cell']=s['cell']
                n=sum(s.get(k,0) for k in ('no_overlap','no_donor','no_donors','donor_mean','cv_unsupported','unsupported','empty_axis'))
                x[m+'_fallback']=n
                x['supported']&=n==0
        pack.extend(info)
    x=pd.DataFrame(pack)
    assert (x.groupby('paper').size()==180).all()
    return x

def means(x,methods):
    # Replicates, calendars and strengths within rule, then rules, then
    # studies per source. In subgroups retain the supported rules only.
    z=x[['source','paper','rule']].copy()
    z[methods]=x[methods]**2
    for suffix,src in [('_bias',''),('_cell','_cell')]:
        z[[m+suffix for m in methods]]=x[[m+src for m in methods]].to_numpy()
    z=z.groupby(['source','paper','rule']).mean().groupby(level=[0,1]).mean()
    return z,z.groupby(level=0).mean()
def strata(x):
    yield 'all',x
    yield 'supported',x[x.supported]
    yield 'rectangular',x[x.complete&(x.cal=='common')]
    yield 'short',x[x.history<10]
    yield 'long',x[x.history>=10]
    yield 'few',x[x.donors<100]
    yield 'many',x[x.donors>=100]
    yield 'zero_light',x[x.zeros<.5]
    yield 'zero_heavy',x[x.zeros>=.5]
    for col in ['cal','rule']:
        yield from x.groupby(col)
    if x.bank.isin([3,4]).all():
        yield 'primary',x[x.bank==3]
        yield 'replication',x[x.bank==4]
    if x.bank.isin([1,2]).all():
        # Replicate the original paper grouping at the study level.
        heavy=x.groupby('paper').zeros.mean().loc[lambda v:v>.5].index
        assert len(heavy)==4
        yield 'high_zero_studies',x[x.paper.isin(heavy)]
        yield 'other_studies',x[~x.paper.isin(heavy)]

def results(split,methods=MODELS):
    x=read(split,methods)
    folder=D/'results'/split
    folder.mkdir(exist_ok=True,parents=True)
    sums=[];comparisons=[];leaves=[]
    coverage=[dict(method=m,assignments=len(x),targets=int(x.hidden.sum()),fallback_cells=int(x[m+'_fallback'].sum()),
                   affected_masks=int((x[m+'_fallback']>0).sum())) for m in methods]
    for name in ['no_history','no_date','no_controls']:
        coverage.append(dict(method=name,assignments=len(x),targets=int(x.hidden.sum()),fallback_cells=int(x[name].sum()),
                             affected_masks=int((x[name]>0).sum())))
    for group,z in strata(x):
        if not len(z):continue
        pp,g=means(z,methods)
        n=len(g)
        if group=='all':
            g.to_csv(folder/'sources.csv')
            pp.to_csv(folder/'studies.csv')
        data=g[methods].to_numpy()
        ix=np.random.default_rng(SEED).integers(n,size=(B,n))
        agg=np.sqrt(data.mean(axis=0))
        boot=np.sqrt(data[ix].mean(axis=1))
        loo=np.sqrt(np.clip((data.sum(axis=0)-data)/max(1,n-1),0,None)) if n>1 else None
        common=dict(group=group,sources=n,studies=len(pp),cases=len(z),targets=int(z.hidden.sum()))
        for j,m in enumerate(methods):
            sums.append(dict(**common,model=m,rmse=agg[j],bias=g[m+'_bias'].mean(),cell=np.sqrt(g[m+'_cell'].mean())))
        pairs=[('warm',m) for m in methods if m!='warm']+[('huber','original'),('huber','warm'),('cold','continuous'),('sdid','mc')]
        for m,b in pairs:
            if m not in methods or b not in methods:continue
            j,k=methods.index(m),methods.index(b)
            if agg[k]==0:continue
            pct=100*(1-agg[j]/agg[k])
            diff=agg[j]-agg[k]
            ratio=np.divide(boot[:,j],boot[:,k],out=np.full(B,np.nan),where=boot[:,k]>0)
            low,high=np.nanquantile(100*(1-ratio),[.025,.975]) if n>1 else (np.nan,np.nan)
            dl,dh=np.quantile(boot[:,j]-boot[:,k],[.025,.975]) if n>1 else (np.nan,np.nan)
            comparisons.append(dict(**common,model=m,baseline=b,rmse=agg[j],ref=agg[k],gain=pct,lo=low,hi=high,difference=diff,dlo=dl,dhi=dh,
                wins=int((g[m]<g[b]).sum()),studies_won=int((pp[m]<pp[b]).sum())))
            if group=='all' and n>1:
                for a,source in enumerate(g.index):
                    leaves.append(dict(model=m,baseline=b,omit=source,rmse=loo[a,j],ref=loo[a,k],gain=100*(1-loo[a,j]/loo[a,k]) if loo[a,k]>0 else np.nan))
    for file,records in [('coverage',coverage),('summary',sums),('contrasts',comparisons),('leave-out',leaves)]:
        pd.DataFrame(records).to_csv(folder/(file+'.csv'),index=False)
    s=pd.DataFrame(sums)
    print(split,s[s.group.isin(['all','supported','rectangular'])].pivot(index='model',columns='group',values='rmse').round(5).to_string())
    print(pd.DataFrame(comparisons).query('group=="all"')[['model','baseline','gain','lo','hi','wins']].round(2).to_string(index=False))
if __name__=='__main__':
    os.umask(0o077)
    for split in sys.argv[1:] or ['validation','prior','test']:results(split)
