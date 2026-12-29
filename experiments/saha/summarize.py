"""Run 'python summarize.py' to compare on shared draws."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
H=Path.cwd()
S=H/'results'
FAMILIES={'california':{'simultaneous':500,'staggered':500},
          'cps':{a+'_'+p:200 for a in ('hours','wage','unemp') for p in ('abort','min','carry')},
          'kansas':{'kansas':200}}
METRICS=['treated_block_rmse','tau_abs_error']
REFERENCES=['parent']
MODELS=REFERENCES+['warm','cold']
FIG3={'california':[11.70,2.90],'cps':[.532,.093],'kansas':[.027,.014]}

def paired_delta(a,b):
    """Positive is better. Mean difference normal CI as in Appendix D.
    Percent change uses paired delta-method SE, fixed fitted models.
    Inputs are rectangular (designs, draws) with equal design weights.
    """
    def se(x):
        return np.sqrt(np.sum(np.var(x,axis=1,ddof=1)/x.shape[1]))/len(x)
    d=b-a
    diff=d.mean()
    mult=1.96*se(d)
    pct=100*diff/b.mean()
    width=1.96*se(100*(d-(pct/100)*b)/b.mean())
    return dict(difference=diff,lo=diff-mult,hi=diff+mult,reduction_pct=pct,
                lo_pct=pct-width,hi_pct=pct+width)

def load_draws(fam,counts):
    keys=REFERENCES+[s+str(seed) for s in ('warm','cold') for seed in range(7201,7204)]
    bank=hashlib.sha256((H/fam/'draws.npz').read_bytes()).hexdigest()
    data={}
    for key in keys:
        path=S/(fam+'-'+key+'.csv')
        sig=json.loads(path.with_suffix('.json').read_text())['sig']
        assert sig['draws']==bank
        assert sig['runner']==hashlib.sha256((H/'compare.py').read_bytes()).hexdigest()
        r=pd.read_csv(path).set_index(['design','draw']).sort_index()
        assert r.index.is_unique and np.isfinite(r.to_numpy()).all()
        if data: assert r.index.equals(data['parent'].index)
        assert r.groupby('design').size().to_dict()==counts
        assert (r.tau_hat.abs()-r.tau_abs_error).abs().max()<1e-10
        assert (r.observed_block_rmse==0).all()
        data[key]=r[METRICS]
    for method in ['warm','cold']:
        data[method]=sum(data[method+str(i)] for i in range(7201,7204))/3
    return data

def summarize(families):
    contrasts,stats,components=[],[],[]
    for fam in families:
        counts=FAMILIES[fam]
        data=load_draws(fam,counts)
        # Square before averaging over fits. For a given panel and fit the
        # cell MSE equals the squared ATT error plus within-panel variance.
        for method in MODELS:
            fits=([method] if method in REFERENCES else
                  [method+str(s) for s in (7201,7202,7203)])
            mse=sum(data[key]**2 for key in fits)/len(fits)
            cell,att=mse.groupby(level='design').mean().mean().values
            components.append(dict(family=fam,method=method,cell_mse=cell,
                                   att_mse=att,within_variance=cell-att,att_rmse=np.sqrt(att)))
        for d in ['all']+list(counts):
            select=list(counts) if d=='all' else [d]
            for j,metric in enumerate(METRICS):
                arr={k:np.stack([v.loc[g,metric].values for g in select]) for k,v in data.items()}
                info=dict(family=fam,design=d,metric=metric,draws=arr['warm'].size)
                stats.append(dict(**info,published=FIG3[fam][j] if d=='all' else None,
                                  **{k:v.mean() for k,v in arr.items()}))
                for model in ('warm','cold'):
                    for ref in REFERENCES:
                        contrasts.append(dict(**info,method=model,ref=ref,
                                              **paired_delta(arr[model],arr[ref])))
    stats=pd.DataFrame(stats)
    contrasts=pd.DataFrame(contrasts)
    if set(families)==set(FAMILIES):
        stats.to_csv(H/'results.csv',index=False)
        contrasts.to_csv(H/'paired.csv',index=False)
        pd.DataFrame(components).to_csv(H/'components.csv',index=False)
    print(stats[['family','design','metric']+MODELS].round(6).to_string(index=False))
    print(contrasts.loc[(contrasts.method=='warm')&(contrasts.design=='all')].round(5).to_string(index=False))
if __name__=='__main__':
    summarize(sys.argv[1:] or list(FAMILIES))
