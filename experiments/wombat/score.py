"""Compute Appendix D equal-block ATT RMSE, optionally saving local blocks for paired contrasts."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from panelformer import PanelFormer
from panelformer.curriculum import transform, FAMILIES
from run_width import ROOT, network, read

sys.path.insert(0, str(ROOT.parent/'full-grid/panel-ablation-plan'))
from revision_test.bank import load, sha


def predictor(kind,path,device):
    if kind in ('small','large'):
        sys.path.insert(0,str(ROOT/('wombat-qwen' if kind=='small' else 'wombat-qwen-large')))
        import model
        net=model.load_checkpoint(path,device)
        return lambda y,m: net.predict_numpy(y[None],m[None])[0][m]
    if kind=='warm':
        net=PanelFormer.from_pretrained(path,device=device)
    else:
        state=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
        net=network(state['width'],state['seed'],device)
        net.network.load_state_dict(state['model'])
    return lambda y,m: net.impute(y,m)[m]


def validation(root):
    rows=read(root/'validation-lock.json')
    assert len(rows)==250 and len({r['paper'] for r in rows})==25
    assert len({r['source'] for r in rows})==21
    assert {(r['paper'],r['rep']) for r in rows}=={(r['paper'],i) for r in rows for i in range(10)}
    for r in rows:
        assert Path(r['paper']).name==r['paper'] and r['paper'] not in ('.','..')
        path=root/'validation'/r['paper']/f"{r['rep']}.npz"
        y,m,_,_,sd=load(dict(r,path=path))
        assert sha256(m.tobytes()).hexdigest()==r['mask_hash']
        yield r['source'], y,m,sd,np.r_[2.,2.,np.ones(16)]/20


def synthetic(root):
    pin=read(ROOT/'width-provenance.json')['assessment_banks']
    path=root/'holdout.npz'
    if sha(path)!=pin['synthetic']:
        raise ValueError('Synthetic bank changed')
    digest=sha256()
    with np.load(path,allow_pickle=False) as data:
        meta=[json.loads(row) for row in data['metadata']]
        assert len(meta)==2000
        for i in range(500):
            j=4*i
            x=data[f'y{j}']
            t0=meta[j]['t0']
            m=np.stack([data[f'm{j+k}'] for k in range(4)])
            for family in FAMILIES:
                y=transform(x,t0,family,920500,i)
                digest.update(y.tobytes())
                sd=y[:,:t0].std()
                yield i,y,m,sd if sd>=1e-8 else 1.,np.full(4,.25)
    if digest.hexdigest()!=pin['linked']:
        raise ValueError('Outcome draws changed')


def score(predict,panels):
    mse=defaultdict(list)
    for source,y,masks,sd,weights in panels:
        errors=[]
        for m in masks:
            pred=predict(np.where(m,np.nan,y),m.copy())
            if pred.shape!=(int(m.sum()),) or not np.isfinite(pred).all():
                raise ValueError('Expected one finite prediction per hidden cell')
            errors.append(np.mean((y[m]-pred)/sd))
        mse[source].append(weights@np.square(errors))
    return np.array([np.mean(mse[k]) for k in sorted(mse)])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('kind',choices=('width','warm','small','large'))
    cli.add_argument('checkpoint')
    cli.add_argument('sample',choices=('validation','synthetic'))
    cli.add_argument('data',type=Path)
    cli.add_argument('--device',default='cpu',choices=('cpu','cuda','xpu'))
    cli.add_argument('--out',type=Path,help='Private block MSEs ordered by source or panel')
    a=cli.parse_args()
    if not __debug__:
        cli.error('Use Python without -O so the shared bank validation remains active')
    cases=validation if a.sample=='validation' else synthetic
    result=score(predictor(a.kind,a.checkpoint,a.device),cases(a.data))
    if not np.isfinite(result).all():
        raise ValueError('Non-finite score')
    print(a.sample,'ATT RMSE',np.sqrt(result.mean()))
    if a.out:
        with a.out.open('xb') as f:
            np.save(f,result,allow_pickle=False)


if __name__=='__main__':
    main()
