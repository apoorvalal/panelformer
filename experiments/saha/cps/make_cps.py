"""Recreate the nine CPS designs in Saha et al. (v2), Appendix D.

Use the pinned synthdid checkout in the private work directory. See README.md.
"""
from pathlib import Path
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.special import expit

HERE = Path.cwd() / 'cps'
CPS = HERE / 'synthdid/data/CPS.csv'
SEED = 261006751
RANK, N, T = 4, 50, 40
N1, T1, DRAWS = 10, 10, 200
OUTCOMES = {'wage':'log_wage', 'hours':'hours', 'unemp':'urate'}
POLICIES = {'min':'min_wage', 'abort':'abort_ban', 'carry':'open_carry'}


def fit_noise(E):
    # R/placebo-simulations.R: fit_ar2, ar2_correlation_matrix, estimate_dgp
    lagged = np.stack([E[:, 1:-1].ravel(), E[:, :-2].ravel()], axis=1)
    coef = np.linalg.lstsq(lagged, E[:, 2:].ravel(), rcond=None)[0].round(2)
    corr = np.ones(T)
    corr[1] = coef[0] / (1 - coef[1])
    for t in range(2,T):
        corr[t] = coef[0] * corr[t-1] + coef[1] * corr[t-2]
    R = toeplitz(corr)
    empirical = E.T @ E / N
    sigma = R * (np.linalg.norm(empirical) / np.linalg.norm(R))
    assert np.isclose(np.linalg.norm(sigma), np.linalg.norm(empirical))
    return coef, sigma


def fit_propensity(unit_factors, policy):
    # Binomial GLM with intercept, unpenalized logit, as in estimate_dgp.
    x = np.column_stack([np.ones(N),unit_factors])
    beta = np.zeros(x.shape[1])
    for _ in range(50):
        pi = expit(x @ beta)
        score = x.T @ (policy-pi)
        if np.max(np.abs(score)) < 1e-10:
            return pi
        beta += np.linalg.solve((x.T * (pi*(1-pi))) @ x, score)
    raise RuntimeError("Binomial GLM did not converge.")


def assign(rng, pi):
    # R/placebo-simulations.R randomize_treatment, including the zero case.
    selected = np.flatnonzero(rng.binomial(1,pi))
    if len(selected)>N1:
        selected = rng.choice(selected,N1,replace=False)
    elif len(selected)==0:
        selected = rng.choice(N,N1,replace=False)
    treatment = np.zeros(N,dtype=bool)
    treatment[selected] = True
    return treatment


def did(y, mask):
    # Baseline diagnostic, no role in constructing draws.
    pre, post = y[:, :-T1], y[:, -T1:]
    treated = mask[:, -1]
    delta = post[~treated].mean(0) - pre[~treated].mean()
    err = post[treated] - pre[treated].mean(1,keepdims=True) - delta
    return np.sqrt((err**2).mean()), abs(err.mean())


def main():
    assert sha256(CPS.read_bytes()).hexdigest()=='1efa18c18fcf5a92c2312ef7ee098bf9d24d50efae0a1d663784a880740c99eb'
    data = pd.read_csv(CPS,sep=';').sort_values(['state','year'])
    assert len(data)==N*T==len(data.drop_duplicates(['state','year']))
    assert data.state.nunique()==N and np.array_equal(data.year.unique(),np.arange(1979,2019))
    assert data.notna().all().all()
    rng = np.random.default_rng(SEED)
    all_y, all_mask, labels, rows = [], [], [], []
    for outcome, field in OUTCOMES.items():
        raw = data[field].to_numpy().reshape(N,T)
        # Population SD over all CPS cells for the DGP calibration only.
        y_std = (raw - raw.mean())/raw.std()
        U, s, Vt = np.linalg.svd(y_std,full_matrices=False)
        L = (U[:,:RANK]*s[:RANK]) @ Vt[:RANK]
        # L = F + M, with additive and interactive parts both fixed.
        F = L.mean(axis=1,keepdims=True) + L.mean(axis=0,keepdims=True) - L.mean()
        M = L-F
        assert np.allclose(M.mean(axis=0),0) and np.allclose(M.mean(axis=1),0)
        coef, sigma = fit_noise(y_std-L)
        lower = np.linalg.cholesky(sigma)
        for policy, indicator in POLICIES.items():
            design = outcome+'_'+policy
            w = data[indicator].to_numpy().reshape(N,T)[:,-1].astype(float)
            assert set(w)=={0.,1.}
            pi = fit_propensity(U[:,:RANK]*np.sqrt(N),w)
            assert np.isclose(pi.sum(), w.sum())
            for _ in range(DRAWS):
                tr = assign(rng,pi)
                panel = F+M + rng.standard_normal((N,T)) @ lower.T
                mask = np.zeros((N,T),bool)
                mask[tr,-T1:] = True
                # synthdid::simulate_dgp returns controls then treated units.
                order = np.argsort(tr,kind='stable')
                all_y.append(panel[order])
                all_mask.append(mask[order])
                labels.append(design)
            obs = np.asarray(all_y[-DRAWS:])
            masks = np.asarray(all_mask[-DRAWS:])
            k = masks[:,:,-1].sum(axis=1)
            assert np.all(k>0) and np.all(k<=N1)
            assert not masks[:,:,:-T1].any() and (masks[:,:,-T1:]==masks[:,:,-1:]).all()
            assert not (masks[:,:-1,-1]&~masks[:,1:,-1]).any()
            scores = np.array([did(y,m) for y,m in zip(obs,masks)])
            means = scores.mean(0)
            se = scores.std(axis=0,ddof=1)/np.sqrt(DRAWS)
            rows.append(dict(design=design, draws=DRAWS, phi1=coef[0], phi2=coef[1],
                             noise_sd=np.sqrt(sigma[0,0]), policy_positive=int(w.sum()),
                             mean_treated=k.mean(), min_treated=k.min(), max_treated=k.max(),
                             y_mean=obs.mean(), y_sd=obs.std(),
                             did_rmse=means[0], did_rmse_se=se[0], did_abs_att=means[1], did_abs_att_se=se[1]))
    y, mask, design = np.array(all_y), np.array(all_mask), np.array(labels)
    assert y.shape==mask.shape==(1800,N,T) and mask.dtype==np.bool_
    assert np.isfinite(y).all() and design.shape==(1800,)
    temp=HERE/'draws.part.npz'
    np.savez(temp,y=y,mask=mask,design=design)
    temp.replace(HERE/'draws.npz')
    diag = pd.DataFrame(rows)
    diag.to_csv(HERE/'diagnostics.csv',index=False)
    print(diag.round(5).to_string(index=False))
    print(diag[['did_rmse','did_abs_att']].mean())


if __name__=='__main__':
    main()
