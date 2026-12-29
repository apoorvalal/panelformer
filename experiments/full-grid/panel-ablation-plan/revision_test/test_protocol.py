"""Small panels for the evaluation protocol. No archive data needed."""
import numpy as np
import pytest
from .classical import estimate,twfe,fill
from .lock_test import draw,feasible
from .report import means
import pandas as pd

def test_masks_reproducible_and_redacted():
    rng=np.random.default_rng(7)
    x=rng.normal(size=(100,20))
    a=np.zeros_like(x,dtype=bool)
    a[:25,12:]=True
    x[a]=np.nan
    x[50:,1]=np.nan
    meta,d=draw(x,a,'aeraej-799',1)
    assert meta['pool']=='never' and meta['adopters']==15
    assert not d['masks'][:,:,:meta['t0']].any()
    assert not (d['masks']&d['actual']).any()
    assert np.array_equal(d['masks'][::2].any(2),d['masks'][1::2].any(2))
    # Only pre outcomes can change the assignment law.
    x[:,meta['t0']:]*=-123
    b,w=draw(x,a,'aeraej-799',1)
    assert meta==b and np.array_equal(d['masks'],w['masks'])
    assert d['sd']==w['sd']
    assert np.isnan(w['y'][w['actual']]).all()

def fixture():
    x=np.arange(18)[:,None]*1.1+np.arange(11)[None,:]**2
    a=np.zeros_like(x,dtype=bool)
    start=np.full(len(x),-1)
    start[[6,8,9]]=[6,6,8]
    m=(start[:,None]>=0)&(np.arange(11)>=start[:,None])
    return x,m,start,a

@pytest.mark.parametrize('method',['twfe','did','asof','synth','mc','nn','sdid'])
def test_noiseless(method):
    y,m,start,a=fixture()
    x=np.where(m,np.nan,y)
    r=dict(bank=5,idx=777,paper='example',rep=0)
    pred,info=estimate(method,x,m,start,a,r,0)
    y2=y.copy()
    y2[m]=1.e9
    new,_=estimate(method,np.where(m,np.nan,y2),m,start,a,r,0)
    np.testing.assert_allclose(pred,new)
    if method!='nn':np.testing.assert_allclose(pred,y[m],atol=1.e-5)
    if method!='mc':
        fit,_=estimate(method,x*7,m,start,a,r,0)
        np.testing.assert_allclose(pred*7,fit,rtol=1e-6)

@pytest.mark.parametrize('method',['twfe','did','asof','synth','mc','nn','sdid'])
def test_no_donor(method):
    y,m,start,a=fixture()
    x=np.where(m,np.nan,y)
    x[:,-1]=np.nan
    p,info=estimate(method,x,m,start,a,dict(bank=5,idx=777,paper='example',rep=0),0)
    assert np.isfinite(p).all() and sum(info.values())>=3
    assert len(p)==m.sum()

def test_weights():
    # Equal sources, equal papers within source and equal rules. Squaring
    # comes before any aggregation, even when opposite errors cancel.
    x=pd.DataFrame(dict(paper=['a','b','b','b','c'],source=['A','A','A','A','B'],
               rule=['one','one','one','two','one'],p=[1,2,-2,1,3],p_cell=[1,4,4,1,9]))
    _,g=means(x,['p'])
    assert g['p'].mean()==(9+(1+(4+1)/2)/2)/2
    assert g.p_bias.mean()==(3+(1+(0+1)/2)/2)/2

