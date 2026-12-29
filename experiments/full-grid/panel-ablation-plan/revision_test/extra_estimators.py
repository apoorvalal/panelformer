"""Full-grid imputation benchmarks. Use one BLAS thread per worker.

predict(method, visible, mask) receives units x dates and the *full* absorbing
placebo calendar. Leave natural gaps and any real-treated cells NaN in visible.
Never pass the scoring truth as an input. Returns one prediction per supported
calendar cell and NaN everywhere else, including unsupported targets. Apply any
common fallback centrally in the scorer.

NN: Athey and Imbens (2025), arXiv:2503.19873, Section 5, adapted for finite
panels. Rank j for adopter i by the largest absolute mean of (Yi - Yj)*Yk
over dates before i adopts on which all three units are observed untreated.
These are uncentered cross-moments. Use one distinct witness at a time rather
than the paper's two-witness intersections. To bound cost use at most 16
witnesses per cohort, at evenly spaced quantiles of pre-period means (including
endpoints), excluding i and j from each comparison. Use the nearest ceil(sqrt D)
of the D comparable donors observed untreated on that date, including all ties
at the boundary. Neither the radius nor the adaptation is an asymptotic claim.

SDID: Arkhangelsky et al. (2021), arXiv:1812.09970, (2.1)-(2.3) and fn. 3.
On a complete single-adoption rectangle the mean of treated outcomes minus
these predictions is their weighted DiD. Split by adoption cohort and post
dates with identical visible donor sets (including later adopters until they
adopt). For incomplete grids estimate weights using additive unit and date
effects to fill natural pre-period gaps only. In the final DiD contrast retain
only actually observed adopter and donor pre-period pairs. Normalize the
product of time and unit weights over these pairs, using equal pair weights if
their fitted mass is numerically zero. No shared pre date or no concurrent
donor yields NaN. No outcome is filled for scoring.
"""
import numpy as np
from scipy.optimize import nnls, minimize

N_WITNESSES = 16


def predict(method, visible, mask):
    """Return the imputed untreated potential outcomes on the full calendar."""
    mask = np.asarray(mask, dtype=bool)
    x = np.asarray(visible, dtype=float)
    if x.ndim != 2 or mask.shape != x.shape:
        raise ValueError("visible and mask must have matching two-dimensional shapes")
    if np.any(mask[:, :-1] & ~mask[:, 1:]):
        raise ValueError("mask must include all dates after adoption, also missing ones")
    if method not in ("nn", "sdid"):
        raise ValueError("unknown method")
    x = np.where(mask, np.nan, x)
    if np.isinf(x).any():
        raise ValueError("visible values must be finite or NaN")
    out = np.full_like(x, np.nan)
    for start in np.unique(mask.sum(axis=1)):
        onset = x.shape[1] - start
        if not start or not onset:
            continue
        group = np.flatnonzero(mask[:, onset] & ~mask[:, onset-1])
        group = group[np.isfinite(x[group, :onset]).any(axis=1)]
        if not group.size:
            continue
        donors = np.flatnonzero(np.isfinite(x[:, onset:]).any(axis=1)
                                & np.isfinite(x[:, :onset]).any(axis=1))
        if not donors.size:
            continue
        if method == "nn":
            _neighbors(x, out, group, donors, onset)
        else:
            _sdid(x, out, group, donors, onset)
    return out


def _witnesses(history):
    observed = np.isfinite(history)
    units = np.flatnonzero(observed.any(axis=1))
    if len(units) <= N_WITNESSES:
        return units
    # Lexicographic secondary keys keep quantile selection invariant under
    # permutations of distinct unit paths. Exact duplicate paths are equivalent.
    h = history[units]
    order = np.lexsort((*h.T, observed[units].sum(axis=1), np.nanmean(h, axis=1)))
    return units[order[np.linspace(0, len(order)-1, N_WITNESSES).round().astype(int)]]


def _distance(history, targets, donors, witnesses):
    """Compute the max over eligible, distinct witnesses in a bounded block."""
    a = history[targets]
    b = history[donors]
    am = np.isfinite(a).astype(float)
    bm = np.isfinite(b).astype(float)
    a = np.where(am, a, 0.)
    b = np.where(bm, b, 0.)
    d = np.full((len(a), len(b)), -1.)
    aligned = am.all() and bm.all()
    for k in witnesses:
        observed = np.isfinite(history[k])
        w = np.where(observed, history[k], 0.)
        if aligned:
            gap = np.abs((a @ w)[:, None] - (b @ w)[None, :]) / observed.sum()
        else:
            count = (am * observed) @ bm.T
            gap = (a*w) @ bm.T - am @ (b*w).T
            np.abs(gap, out=gap)
            gap[count == 0] = -1.
            np.divide(gap, count, out=gap, where=count > 0)
        gap[targets == k, :] = -1.
        gap[:, donors == k] = -1.
        np.maximum(d, gap, out=d)
    d[d < 0] = np.inf
    return d


def _neighbors(x, out, targets, donors, onset):
    h = x[:, :onset]
    witnesses = _witnesses(h)
    post = x[donors, onset:]
    seen = np.isfinite(post)
    values = np.where(seen, post, 0.)
    dense = seen.all()
    total = seen.sum(axis=0)
    batch = max(1, 300_000 // len(donors))
    for start in range(0, len(targets), batch):
        ids = targets[start:start+batch]
        dist = _distance(h, ids, donors, witnesses)
        if dense and np.isfinite(dist).all():
            k = int(np.ceil(np.sqrt(len(donors))))
            limit = np.partition(dist, k-1, axis=1)[:, k-1]
            selected = (dist <= limit[:, None]).astype(float)
            out[ids, onset:] = (selected @ values) / selected.sum(axis=1, keepdims=True)
            continue
        for i, d in zip(ids, dist):
            valid = np.isfinite(d)
            if not valid.any():
                continue
            # Only distances up to the last neighbor on each date enter the
            # estimate. If a tie or missing date could cross the partial sort,
            # fall back to all distances. This shortcut never caps donors.
            n = total if valid.all() else seen[valid].sum(axis=0)
            good = np.flatnonzero(n)
            needed = np.ceil(np.sqrt(n)).astype(int)
            count = valid.sum()
            size = min(count, max(64, 2*needed.max()))
            while True:
                if size == count:
                    order = np.argsort(d)[:count]
                else:
                    subset = np.argpartition(d, size-1)[:size]
                    order = subset[np.argsort(d[subset])]
                ranks = np.cumsum(seen[order], axis=0, dtype=np.int32)
                boundary = (ranks >= needed).argmax(axis=0)
                limit = np.searchsorted(d[order], d[order[boundary]], side='right')
                if size == count or ((ranks[-1] >= needed).all() and (limit[good] < size).all()):
                    break
                size = count
            ix = (limit[good]-1, good)
            out[i, onset+good] = values[order].cumsum(axis=0)[ix] / ranks[ix]


def _simplex(v):
    """Euclidean projection onto nonnegative weights summing to one."""
    v = v-v.max()
    z = np.sort(v)[::-1]
    shifts = (z.cumsum()-1) / np.arange(1, len(z)+1)
    theta = shifts[np.flatnonzero(z > shifts)[-1]]
    p = np.maximum(v-theta, 0.)
    return p / p.sum()


def _weights(x, y, penalty):
    """Simplex ridge with an unpenalized intercept and no large donor Gram."""
    n, p = x.shape
    if n == 1 or p == 1:
        return np.full(n, 1./n)
    # After eliminating the intercept and using sum(w)=1 the objective
    # is ||w'Z||^2 + penalty*||w||^2.
    z = x-y
    z -= z.mean(axis=1, keepdims=True)
    scale2 = np.einsum('ij,ij->', z, z)/n + penalty
    if scale2 == 0 or not np.ptp(z, axis=0).any():
        return np.full(n, 1./n)
    z /= np.sqrt(scale2)
    ridge = penalty / scale2
    if n <= 96 or (n <= 512 and (n <= 2*p or ridge < 1e-8)):
        # Augment with the simplex row. For any simplex direction w, the
        # least-squares optimum over radius is 1 / (1 + objective(w)).
        a = np.vstack((z.T, np.sqrt(ridge)*np.eye(n), np.ones(n)))
        b = np.zeros(len(a))
        b[-1] = 1.
        try:
            w = nnls(a, b, maxiter=40*n)[0]
            if w.sum() > 0:
                return w / w.sum()
        except RuntimeError:
            pass

    # Solve in the p-dimensional residual. Partial minimization over the
    # simplex gives w=project(-Zv/ridge) and gradient v-Z'w. A Newton
    # solve needs only p x p matrices, even with thousands of donors.
    if ridge < 1e-14:
        if np.max(np.ptp(z, axis=0)) < 1e-12:
            return np.full(n, 1./n)
        ridge = 1e-14

    def dual(v):
        zv = z @ v
        w = _simplex(-zv / ridge)
        residual = w @ z
        return 0.5*(v @ v-ridge*(w @ w))-w @ zv, v-residual, w

    v = np.zeros(p)
    f, g, w = dual(v)
    for _ in range(60):
        if np.linalg.norm(g) < 1e-10:
            return w
        active = z[w>0]
        design = active-active.mean(axis=0)
        h = design.T @ design
        h.flat[::p+1] += ridge
        step = np.linalg.solve(h, ridge*g)
        for _ in range(30):
            vnew = v-step
            fn, gn, wn = dual(vnew)
            if fn <= f-1e-4*(g @ step)+1e-15:
                break
            step *= .5
        else:
            break
        v, f, g, w = vnew, fn, gn, wn
    # Degenerate data can stall Newton. Certify the objective directly.
    grad = z @ (w @ z) + ridge*w
    if w @ grad - grad.min() > 1e-8:
        res = minimize(lambda v: dual(v)[:2], v, method='L-BFGS-B', jac=True,
                       options={'maxiter':2000, 'ftol':1e-15, 'gtol':1e-11})
        w = dual(res.x)[2]
        grad = z @ (w @ z) + ridge*w
        if w @ grad-grad.min() > 1e-7:
            # When nearly noiseless, the dual may yield a poor primal
            # solution. Add violating donors to a small primal NNLS until
            # all reduced costs satisfy the same global certificate.
            keep = np.array([np.argmax(w)])
            for _ in range(80):
                keep = np.union1d(keep, np.argpartition(grad, min(15,n-1))[:16])
                a = np.vstack((z[keep].T, np.sqrt(ridge)*np.eye(len(keep)), np.ones(len(keep))))
                b = np.zeros(len(a))
                b[-1] = 1.
                fit = nnls(a, b, maxiter=40*len(keep))[0]
                w = np.zeros(n)
                w[keep] = fit / fit.sum()
                grad = z @ (w @ z) + ridge*w
                if w @ grad-grad.min() <= 1e-7:
                    return w
            raise ArithmeticError("SDID weights failed first-order certificate")
    return w


def _pre_fit(raw):
    """Additive least squares for training the weights on a ragged pre-block."""
    seen = np.isfinite(raw)
    if seen.all():
        return raw
    vals = np.where(seen, raw, 0.)
    n = seen.sum(axis=1)
    m = np.maximum(seen.sum(axis=0), 1)
    effects = np.zeros(raw.shape[1])
    unit = vals.sum(axis=1)/n
    # Demean units analytically, solve the small time normal equations.
    a = seen.astype(float)
    if raw.shape[1] <= 96:
        h = np.diag(m) - (a.T / n) @ a
        rhs = vals.sum(axis=0) - unit @ a
        effects = np.linalg.lstsq(h, rhs, rcond=1e-10)[0]
    else:
        for _ in range(100):
            u = unit - (a @ effects)/n
            updated = (vals.sum(axis=0) - u @ a)/m
            if np.max(np.abs(updated-effects)) <= 1e-10 * max(1., np.max(np.abs(updated))):
                break
            effects = updated
    u = unit - (a @ effects)/n
    return np.where(seen, raw, u[:, None]+effects)


def _sdid(x, out, targets, donors, onset):
    # Missing pre entries are used only for training weights. For scoring,
    # pair each pre outcome with actual observations on the very same donor.
    raw = x[np.r_[targets, donors], :onset]
    n = len(targets)
    fit = _pre_fit(raw)
    available = np.isfinite(x[donors, onset:])
    patterns, ids = np.unique(available.T, axis=0, return_inverse=True)
    for keep, pattern in zip(patterns, range(len(patterns))):
        if not keep.any():
            continue
        group = donors[keep]
        dates = np.flatnonzero(ids.ravel()==pattern) + onset
        observed = np.isfinite(raw[n:][keep])
        use = observed.any(0) & np.isfinite(raw[:n]).any(0)
        if not use.any():
            continue
        obs = observed[:, use]
        prior = fit[n:][keep][:, use]
        adopter = raw[:n, use]
        seen = np.isfinite(adopter)
        post = x[np.ix_(group, dates)]
        # Use observed adjacent differences. If absent or degenerate on
        # a ragged grid, use the additive-filled pre-block for the scale.
        first_diff = np.diff(raw[n:][keep], axis=1)
        differences = first_diff[np.isfinite(first_diff)]
        sigma2 = differences.var() if differences.size else 0.
        if sigma2 == 0 and not obs.all() and prior.shape[1] > 1:
            sigma2 = np.diff(prior,axis=1).var()
        unit_penalty = prior.shape[1] * np.sqrt(n*len(dates)) * sigma2
        time_penalty = len(group)*1e-12*sigma2
        w = _weights(prior, fit[:n, use].mean(axis=0), unit_penalty)
        lam = _weights(prior.T, post.mean(axis=1), time_penalty)
        if obs.all() and seen.all():
            pred = (adopter @ lam)[:,None] + w @ (post - (prior @ lam)[:,None])
        else:
            pred = _ragged_changes(adopter, obs, prior, post, w, lam)
        out[np.ix_(targets, dates)] = pred


def _ragged_changes(adopter, obs, prior, post, w, lam):
    """Mean Y_i,s + Y_j,t - Y_j,s over observed (j,s) with product weights."""
    a = np.isfinite(adopter).astype(float)
    y = np.where(a, adopter, 0.)
    def parts(unit, time):
        cell = unit[:, None] * obs * time
        counts = cell.sum(axis=0)
        offsets = y @ counts - a @ np.einsum('ij,ij->j', cell, prior)
        return a @ counts, offsets[:,None] + a @ (cell.T @ post)
    mass, numer = parts(w, lam)
    zero = mass <= 1.e-12
    if zero.any():
        alt, vals = parts(np.ones(len(w)), np.ones(len(lam)))
        mass[zero], numer[zero] = alt[zero], vals[zero]
    return np.divide(numer, mass[:,None], out=np.full_like(numer, np.nan),
                     where=mass[:,None] > 0.)
