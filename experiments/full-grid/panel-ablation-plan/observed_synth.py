"""Outcome-only synthetic control on the unbalanced replication matrices.

Inputs contain real and placebo adoption separately. The donor pool excludes
placebo adopters and actual adopters. If every unit actually adopts, potential
donors are used only until their own adoption. None of the matching, weighting,
or fallback steps uses an outcome masked by either assignment.
"""
import numpy as np
from scipy.optimize import nnls, minimize
from full_classical import _cohort as _fast_cohort, _basis, _tie

last_counts = {}


def _primal_tie(basis, indices, weights):
    """Minimize weight norm on a small, nearly degenerate simplex face.

    Every feasible weight vector equals x0 + U z, with U an orthonormal
    basis of the null space of basis.T. From the NNLS representation x0,
    project the unconstrained minimizer onto successive active faces of
    x0 + U z >= 0. Equality constraints hold at every iterate.
    """
    n, rank = basis.shape
    x0 = np.zeros(n)
    x0[indices] = weights
    U = np.linalg.qr(basis,mode='complete')[0][:,rank:]
    z = np.zeros(n-rank)
    target = -U.T @ x0
    active = np.zeros(n,bool)
    for _ in range(10*n):
        direction = target-z
        if active.any():
            A = U[active]
            Q = np.linalg.qr(A.T,mode='complete')[0][:,len(A):]
            step = Q @ (Q.T @ direction)
        else:
            step = direction
        if np.linalg.norm(step)<1e-12:
            if not active.any():
                break
            mu = np.linalg.lstsq(A.T,-direction,rcond=None)[0]
            if mu.min()>=-1e-10:
                if np.linalg.norm(A.T @ mu + direction)>1.e-7:
                    raise ArithmeticError('Synth multiplier residual')
                break
            active[np.flatnonzero(active)[mu.argmin()]]=False
            continue
        delta = U @ step
        current = x0 + U @ z
        descending = (delta < -1e-13*np.linalg.norm(step)) & ~active
        alpha = np.full(n,np.inf)
        alpha[descending] = np.maximum(current[descending],0)/(-delta[descending])
        ix = np.argmin(alpha)
        if alpha[ix]<1:
            z += alpha[ix]*step
            active[ix] = True
        else:
            z += step
    else:
        raise ArithmeticError('Synth active set did not converge')
    x = (x0 + U @ z).clip(0)
    x /= x.sum()
    if np.linalg.norm((x-x0) @ basis)>1e-11:
        raise ArithmeticError('Synth feasibility residual')
    return x


def _minimum_norm(basis, indices, weights):
    """Recover a minimum-norm simplex representation even on thin faces."""
    try:
        candidate = _tie(basis, indices, weights)
        if np.linalg.norm(candidate @ basis - weights @ basis[indices]) > 1.e-11:
            raise ArithmeticError("Need a direct minimum-norm refit")
        return candidate
    except (ArithmeticError, np.linalg.LinAlgError):
        # Ill-conditioned normal equations can defeat the dual Newton step.
        # Identify a candidate active set with a first-order solve, then
        # refit and check primal feasibility and stationarity directly.
        if len(basis) <= 256:
            return _primal_tie(basis,indices,weights)
        c = weights @ basis[indices]
        def dual(v):
            p = (basis @ v).clip(0)
            return .5 * (p @ p) - c @ v, basis.T @ p - c
        for method in ('L-BFGS-B', 'BFGS'):
            options = dict(maxiter=2000,gtol=1e-12)
            if method == 'L-BFGS-B':
                options.update(ftol=1e-16,maxcor=26)
            v = minimize(dual, c, jac=True, method=method, options=options).x
            nz = (basis @ v)>0
            b = basis[nz]
            if not len(b):
                continue
            w = np.linalg.lstsq(b.T,c,rcond=None)[0]
            if w.min() < -1e-12:
                continue
            fit = np.zeros(len(basis))
            fit[nz] = w.clip(0)
            if not fit.sum() or np.linalg.norm(fit @ basis - c)>1e-11:
                continue
            v += np.linalg.lstsq(b,w-b@v,rcond=None)[0]
            if np.linalg.norm((basis @ v).clip(0)-fit)<1e-9:
                return fit / fit.sum()
        raise


def _dense_cohort(donor, targets, t):
    """Solve the identical simplex problem on all donors at once.

    Column generation can cycle on panels with many identical sparse paths.
    For a donor-gap matrix G, NNLS on [G; 1ᵀ] against [0; 1] produces a
    positive multiple of the least-squares simplex solution. For the fitted
    path use the closest-to-uniform weights on the optimal face, just as in
    the fast solver, keeping every distinct donor even when paths repeat.
    """
    x = donor[:, :t]
    z = donor[:, t:]
    paths, inv = np.unique(targets, axis=0, return_inverse=True)
    pred = np.empty((len(paths), z.shape[1]))
    b = np.zeros(t+1)
    b[-1] = 1.
    centered = x - x.mean(axis=0)
    spread = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    if not spread or len(x)==1:
        return np.broadcast_to(z.mean(0), (len(targets), z.shape[1])).copy()
    basis_all = None
    for j, path in enumerate(paths):
        diff = x - path
        diff /= np.sqrt(np.mean(np.sum(diff**2, axis=1)))
        # Scaling the NNLS sum row by a strictly positive constant changes
        # its auxiliary norm but preserves the normalized simplex optimum.
        # In a degenerate design, vary that scale until the *original*
        # simplex objective passes the global directional-gradient bound.
        for height in (1.,.5,2.,.25,4.,.125,8.):
            a = np.vstack((diff.T, np.full(len(x),height)))
            b[-1] = height
            try:
                w = nnls(a,b,maxiter=40*len(x))[0]
            except RuntimeError:
                continue
            w /= w.sum()
            g = diff @ (w @ diff)
            if 2*(w@g-g.min()) < 1e-10:
                break
        else:
            raise ArithmeticError("No certified simplex projection")
        support = np.flatnonzero(w>0)
        face = np.union1d(support, np.flatnonzero(g<=w@g+2e-11))
        if len(face)==len(x):
            if basis_all is None:
                basis_all = _basis(np.column_stack((centered/spread, np.ones(len(x)))))
            basis = basis_all
        else:
            basis = _basis(np.column_stack((centered[face]/spread, np.ones(len(face)))))
        wf = w[face]
        if len(face)>basis.shape[1]:
            wf = _minimum_norm(basis,np.searchsorted(face,support),w[support])
        grad = diff @ (wf @ diff[face])
        gap = 2 * (wf @ grad[face] - grad.min())
        if not np.isfinite(gap) or gap > 1e-9:
            raise ArithmeticError(f'Synth full NNLS gap {gap:g}')
        pred[j] = wf @ z[face]
    return pred[inv]


def _cohort(donor, targets, t):
    try:
        return _fast_cohort(donor, targets, t)
    except (ArithmeticError, np.linalg.LinAlgError, RuntimeError):
        return _dense_cohort(donor, targets, t)


def _match(donor, targets, dates, post):
    """Least-squares simplex predictions, with post-period weight normalization.

    The last half of the joint output consists of weighted availability
    indicators. All output columns share the same pre-treatment fit.
    """
    while len(dates):
        keep = np.isfinite(donor[:, dates]).all(axis=1)
        if keep.any():
            break
        dates = dates[1:]
    else:
        keep = np.ones(len(donor), bool)
    donor = donor[keep]
    future = donor[:, post]
    available = np.isfinite(future)
    if not len(dates):
        # Every point on the simplex is optimal with an empty fit history.
        numer = np.where(available, future, 0.).sum(axis=0)
        denom = available.sum(axis=0)
        avg = np.divide(numer, denom, out=np.full(len(post), np.nan), where=denom > 0)
        return np.broadcast_to(avg, (len(targets),len(post))).copy(), 0
    if available.all():
        z = np.column_stack((donor[:,dates], future))
        return _cohort(z,targets[:,dates],len(dates)), len(dates)
    z = np.column_stack((donor[:,dates], np.where(available, future, 0.), available))
    fits = _cohort(z, targets[:,dates], len(dates))
    numer, denom = np.hsplit(fits, 2)
    return np.divide(numer, denom, out=np.full_like(numer, np.nan), where=denom > 1e-12), len(dates)


def predict(x, mask, placebo, actual):
    """Return predictions for recorded untreated cells in row-major mask order."""
    last_counts.clear()
    last_counts.update(shortened=0, donor_mean=0, no_donors=0, refit=0)
    def record(n, total, used):
        if used == 0:
            last_counts['donor_mean'] += int(n)
        elif used < total:
            last_counts['shortened'] += int(n)
    x = np.asarray(x, float)
    mask = np.asarray(mask, bool)
    placebo = np.asarray(placebo)
    actual = np.asarray(actual, bool)
    hidden = (placebo[:,None]>=0) & (np.arange(x.shape[1]) >= placebo[:,None])
    if (mask & (~hidden | actual)).any():
        raise ValueError('Score mask must be inside the placebo period before actual adoption')
    x = np.where(mask | actual | hidden, np.nan, x)
    never = ~actual.any(axis=1)
    pool = placebo < 0
    if never.any():
        pool &= never
    donor = x[pool]
    treated = np.flatnonzero(mask.any(axis=1))
    out = np.full_like(x, np.nan)
    # The adopter's observed pre-history determines the exact matching dates.
    groups = {}
    for i in treated:
        groups.setdefault(tuple(np.flatnonzero(np.isfinite(x[i]))), []).append(i)
    for key, ids in groups.items():
        dates = np.asarray(key, dtype=int)
        ids = np.asarray(ids)
        post = np.flatnonzero(mask[ids].any(0))
        fit,used = _match(donor,x[ids],dates,post)
        needed = mask[np.ix_(ids,post)]
        refit = ~np.isfinite(fit) & needed
        record(needed.sum()-refit.sum(),len(dates),used)
        for j in np.flatnonzero(refit.any(0)):
            # If all positive-weight donors are absent, re-solve using donors
            # observed on this date; omit earliest match dates only as needed.
            obs = np.isfinite(donor[:,post[j]])
            ix = refit[:,j]
            if not obs.any():
                last_counts['no_donors'] += int(ix.sum())
            if obs.any():
                p, used = _match(donor[obs],x[ids[ix]],dates,post[j:j+1])
                fit[ix,j] = p.ravel()
                record(ix.sum(),len(dates),used)
                last_counts['refit'] += int(ix.sum())
            elif len(dates):
                fit[ix,j] = x[ids[ix],dates[-1]]
            else:
                fit[ix,j] = np.nanmean(x)
        out[np.ix_(ids,post)] = fit
    result = out[mask]
    if not np.isfinite(result).all():
        raise FloatingPointError('Nonfinite Synth estimate')
    return result
