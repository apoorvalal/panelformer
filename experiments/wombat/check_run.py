"""CPU-only portable runner and scoring tests on generated data."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from paired import compare
from run_width import run
from score import predictor,score
from panelformer.curriculum import mixed_batch


def fixture():
    y,m=mixed_batch(7201,0)
    with TemporaryDirectory() as d:
        out=Path(d)/"tiny"
        run(48,7201,"cpu",out,limit=1)
        pred=predictor("width",out/"step-1.pt","cpu")
        def checked(y,w):
            assert np.isnan(y[w]).all()
            return pred(y,w)
        blocks=score(checked,[(0,y[0],m[:1],1.,np.ones(1))])
        assert blocks.shape==(1,) and np.isfinite(blocks).all()
        p=pred(y[0],m[0])
        np.testing.assert_allclose(pred(y[0]+1e4*m[0],m[0]),p)
    mass=np.r_[2.,2.,np.ones(16)]/20
    masks=np.eye(18,dtype=bool)[:,:,None]
    z=np.zeros((18,1))
    z[0]=10
    scores=score(lambda u,v: np.zeros(1),[(0,z,masks,1.,mass),(0,z*0,masks,1.,mass),(1,z,masks,1.,mass)])
    np.testing.assert_allclose(scores,[5.,10.])
    a=np.ones((2,21))
    np.testing.assert_allclose(compare(4*a,a,'width')[3],[100.,100.])
    print("Width, reload, redaction, source weighting and bootstrap checks passed.")


def calibration():
    sys.path.insert(0,str(Path(__file__).resolve().parent/"panel-prior"))
    from curriculum import Stream
    from model import fit
    x=np.random.default_rng(42).normal(size=(25,17))
    p=dict(source=0,**fit(x,np.ones_like(x,dtype=bool),264127)['smm'])
    u,v=mixed_batch(7201,0)
    for arm in ('old','dependence','fitted'):
        a,b=Stream(arm,profiles=[p])(7201,0)
        assert np.array_equal(b,v) and np.isfinite(a).all()
        assert np.array_equal(u,a)==(arm=='old')
    print("Calibration, margins and matched masks passed.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--calibration',action='store_true')
    opts=cli.parse_args()
    fixture()
    if opts.calibration:
        calibration()
