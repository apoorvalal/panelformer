"""Score new conventional estimators on the matching 8,000 simulation tasks."""
import numpy as np,pandas as pd,os,json,sys,time
from pathlib import Path
from .bank import D,WORK,HUB,sha,freeze
from .report import MODELS,B,SEED
from .classical import estimate
from .networks import CHECKPOINTS

def run():
    from goal_bench import panels
    draws,signature=panels()
    rows=[]
    temp=next(p.parent/'temp1_input' for p in Path('/sys/class/hwmon').glob('*/name') if p.read_text().strip()=='k10temp')
    for idx,items in draws:
        if int(temp.read_text())>=90000:raise SystemExit('CPU temperature stop')
        for r,y,m,seed in items:
            x=np.where(m,np.nan,y)
            starts=np.where(m.any(1),m.argmax(1),-1)
            rec={k:r[k] for k in ['idx','scenario','family','pre_sd','n_hidden']}
            for method in ['twfe','nn','asof','sdid']:
                pred,info=estimate(method,x,m,starts,np.zeros_like(m),{},0)
                err=(y[m]-pred)/r['pre_sd']
                rec[method]=err.mean()
                rec[method+'_cell']=np.mean(err**2)
            rows.append(rec)
        if idx%50==49:print(idx+1,time.ctime(),flush=True)
    assert len(rows)==8000
    pd.DataFrame(rows).to_csv(D/'synthetic.csv',index=False)

def collect():
    data=pd.read_csv(D/'synthetic.csv')
    p=WORK/'links/sim'
    inputs={'warm':p/'mixed-TabImpute-0-7201-50000.csv','cold':p/'mixed-scratch-0-7201-50000.csv',
        'continuous':p/'original-TabImpute-0-7201-50000.csv','frozen':p/'frozen-TabImpute-0-7201-0.csv',
        'original':HUB/'eval/synthetic/original-100.csv','huber':HUB/'eval/synthetic/huber-100.csv'}
    inputs.update({m:WORK/f'goal/baselines/{m}.csv' for m in ['mc','did','synth']})
    for m,path in inputs.items():
        if m in CHECKPOINTS:
            j=json.loads(path.with_suffix('.json').read_text())
            assert j['weights']==CHECKPOINTS[m][1] and sha(path)==j.get('errors',j.get('csv'))
        df=pd.read_csv(path)
        assert (data[['idx','scenario','family','n_hidden']]==df[['idx','scenario','family','n_hidden']]).all().all()
        assert np.allclose(data.pre_sd,df.pre_sd,atol=1e-12,rtol=1e-12)
        data[m]=df.att_error
        data[m+'_cell']=df.cell_mse
    assert data[MODELS].notna().all().all()
    fold=D/'results/synthetic'
    fold.mkdir(exist_ok=True,parents=True)
    data['assignment']=np.where(data.scenario.str.contains('random'),'random','loading')
    z=np.random.default_rng(SEED).integers(500,size=(B,500))
    summary=[];c=[]
    for name,part in [('all',data),*data.groupby('family'),*data.groupby('assignment')]:
        mse=part[MODELS].pow(2).groupby(part.idx).mean()
        est=np.sqrt(mse.mean())
        for model in MODELS:
            summary.append(dict(group=name,model=model,rmse=est[model],bias=part[model].mean(),cell=np.sqrt(part[model+'_cell'].mean())))
        ref=np.sqrt(mse.warm.to_numpy()[z].mean(1))
        for m in ['continuous','mc','sdid','synth','did','frozen','nn']:
            target=np.sqrt(mse[m].to_numpy()[z].mean(1))
            lo,hi=np.percentile(100*(1-ref/target),[2.5,97.5])
            c.append(dict(group=name,model='warm',baseline=m,gain=100*(1-est.warm/est[m]),lo=lo,hi=hi))
    freeze(fold/'inputs.json',{m:sha(path) for m,path in inputs.items()})
    pd.DataFrame(summary).to_csv(fold/'summary.csv',index=False)
    pd.DataFrame(c).to_csv(fold/'contrasts.csv',index=False)
    print(pd.DataFrame(summary).pivot(index='model',columns='group',values='rmse').round(4))
if __name__=='__main__':
    os.umask(0o077)
    if not (D/'synthetic.csv').exists():run()
    collect()
