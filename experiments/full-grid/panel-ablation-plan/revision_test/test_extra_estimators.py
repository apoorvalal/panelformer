"""Run bash env.sh -m pytest -q revision_test/test_extra_estimators.py."""
import numpy as np
import pytest
from scipy.optimize import minimize
from .extra_estimators import predict, _weights, _witnesses


def panel(n, t, missing=0., seed=972):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(n,t))
    y[rng.random((n,t)) < missing] = np.nan
    m = np.zeros((n,t),bool)
    m[:n//5,t//2:] = True
    m[n//5:2*(n//5),t//2+1:] = True
    return y,m


@pytest.mark.parametrize('method', ['nn', 'sdid'])
def test_calendar_and_invariance(method):
    y, m = panel(36,17,.25)
    y[:, -1] = np.nan  # no contemporaneous donor
    y[2, :8] = np.nan  # no own pre-history
    x = predict(method, y, m)
    assert np.isnan(x[:, -1]).all() and np.isnan(x[2]).all()
    assert np.isfinite(x).sum() > m.sum()*.6
    assert np.isnan(x[~m]).all()
    np.testing.assert_array_equal(x,predict(method,np.where(m,1e12,y),m))
    perm = np.random.default_rng(3211).permutation(len(x))
    np.testing.assert_allclose(predict(method, y[perm],m[perm]), x[perm], atol=1e-8)
    np.testing.assert_allclose(predict(method, y*3,m), 3*x, atol=1e-8)
    m[0,-1] = False
    with pytest.raises(ValueError):
        predict(method, y, m)


@pytest.mark.parametrize('method', ['nn', 'sdid'])
def test_no_overlap_and_later_adopter(method):
    y = np.array([[2.,3.,9.,9.],[2.,3.,5.,9.],[6.,6.,np.nan,12.]])
    m = np.array([[0,0,1,1],[0,0,0,1],[0,0,0,0]],bool)
    v = predict(method,y,m)
    assert v[0,2]==pytest.approx(5.)
    y[1,:2] = np.nan
    assert np.isnan(predict(method,y,m)[0,2])


def test_sdid_additive_ragged():
    rng = np.random.default_rng(39)
    y,m = panel(160,20,.3)
    raw = rng.normal(size=(160,1)) + rng.normal(size=(1,20))
    fit = predict('sdid', np.where(np.isfinite(y),raw,np.nan),m)
    np.testing.assert_allclose(fit[m],raw[m],atol=1e-8)


def test_sdid_complete_block_against_independent_solver():
    y,m = panel(27,14)
    m[:8,6:]=True
    m[8:]=False
    pre, post = y[8:,:6],y[8:,6:]
    def fit(x,target,penalty):
        # Explicitly estimate the intercept, no shared algebra with the
        # implementation's projected-residual dual.
        n=len(x)
        def loss(v):
            return ((v[:-1] @ x + v[-1] - target)**2).sum()+penalty*(v[:-1] @ v[:-1])
        opt = minimize(loss, np.r_[np.ones(n)/n, 0], method='SLSQP',
            bounds=[(0,1)]*n+[(None,None)],constraints={'type':'eq','fun':lambda v:v[:-1].sum()-1},
            options={'ftol':1e-13, 'maxiter':1000})
        assert opt.success
        return opt.x[:-1]
    var = np.diff(pre,axis=1).var()
    u = fit(pre,y[:8,:6].mean(0),6*np.sqrt(8*8)*var)
    l = fit(pre.T,post.mean(1),len(pre)*1e-12*var)
    gap = y[:8].mean(0)-u@y[8:]
    estimate = (y[m]-predict('sdid',y,m)[m]).mean()
    assert estimate == pytest.approx(gap[6:].mean()-l@gap[:6],abs=1.e-6)


def test_sdid_large_and_degenerate():
    for n,p,penalty in [(3000,28,2.),(129,3,.01),(215,12,0.)]:
        rng=np.random.default_rng(n)
        x=rng.normal(size=(n,p))
        y=rng.normal(size=p)
        w=_weights(x,y,penalty)
        assert w.min()>=0 and w.sum()==pytest.approx(1.)
        r=w@x-y
        g=x@(r-r.mean()) + penalty*w
        assert w@g-g.min()<=1e-5
    y,m=panel(300,12,.35)
    y[np.isfinite(y)] = 0.
    assert (predict('sdid',y,m)[m]==0).all()


@pytest.mark.parametrize('n', [12, 132])
def test_nn_by_hand(n):
    y,m=panel(n,10,.2)
    hidden=np.where(m,np.nan,y)
    estimate=predict('nn',y,m)
    for i in np.flatnonzero(m.any(1))[:4]:
        onset=m[i].argmax()
        h=hidden[:,:onset]
        witnesses=_witnesses(h)
        for t in range(onset,10):
            rows=[]
            for j in np.flatnonzero(np.isfinite(hidden[:,t])):
                terms=[]
                for k in witnesses:
                    if k==i or k==j: continue
                    z=(h[i]-h[j])*h[k]
                    if np.isfinite(z).any(): terms.append(abs(np.nanmean(z)))
                if terms:rows.append((max(terms),hidden[j,t]))
            if not rows:
                assert np.isnan(estimate[i,t])
                continue
            limit=sorted(rows)[int(np.ceil(np.sqrt(len(rows))))-1][0]
            assert estimate[i,t]==pytest.approx(np.mean([v for d,v in rows if d<=limit]))


def test_nn_boundary_ties():
    y = np.ones((220, 5))
    y[1:,4] = np.arange(219)
    m = np.zeros_like(y,dtype=bool)
    m[0,4] = True
    assert predict('nn',y,m)[0,4]==pytest.approx(109.)
