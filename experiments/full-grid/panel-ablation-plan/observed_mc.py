"""Nuclear-norm matrix completion on the observed cells of an unbalanced panel.

The estimator and path are those of warm_mc.cpp. The score mask identifies
which of the missing entries have known outcomes for the placebo exercise.
"""
import numpy as np
from warm_classical import FRACTIONS, FOLDS, TOL, SEED, solver


def _cv_masks(visible, size, seed):
    """Keep the original CV fraction, including natural gaps in the denominator.

    A rejection sampler works well for dense panels but almost never succeeds
    when many units have a single measurement. If a draw lacks support, restore
    a random observation for each uncovered unit and date, then thin back to
    the target count without removing the last observation on either axis.
    """
    rng = np.random.default_rng(seed)
    vis = np.flatnonzero(visible)
    n_train = len(vis) ** 2 // size
    omit = len(vis) - n_train
    if n_train < sum(visible.shape) or omit == 0:
        raise ValueError('Insufficient observations for support-preserving splits')
    designs = np.repeat(visible.astype(np.uint8)[None, :, :], FOLDS + 1, axis=0)
    h, w = visible.shape
    for d in designs[1:]:
        d.flat[rng.choice(vis, omit, replace=False)] = 0
        empty_r = ~d.any(1)
        empty_c = ~d.any(0)
        if not (empty_r.any() or empty_c.any()):
            continue
        order = rng.permutation(vis)
        row, col = np.divmod(order, w)
        r, c = np.empty(h, int), np.empty(w, int)
        r[row] = order
        c[col] = order
        d.flat[r[empty_r]] = 1
        d.flat[c[empty_c]] = 1
        selected = d.ravel()[order].astype(bool)
        r[row[selected]] = order[selected]
        c[col[selected]] = order[selected]
        candidates = d.copy()
        candidates.flat[r] = 0
        candidates.flat[c] = 0
        extra = int(d.sum()) - n_train
        d.flat[rng.choice(np.flatnonzero(candidates), extra, replace=False)] = 0
    return designs


def predict(x, mask, r, i):
    """Return one forecast for every True cell of mask, in row-major order."""
    mask = np.asarray(mask, bool)
    x = np.where(mask, np.nan, np.asarray(x, dtype=float))
    obs = np.isfinite(x)
    units, dates = obs.any(1), obs.any(0)
    if not obs.any():
        raise ValueError("No observed untreated entries")
    # Entirely empty axes have no contribution to the data fit. Restrict the
    # numerical solve to supported axes, then extend with zero unidentifiable
    # effects and interactions. Keep all observed entries and all score cells.
    z = x[np.ix_(units, dates)]
    tr = z.shape[0] >= z.shape[1]
    z = np.ascontiguousarray(z.T if tr else z)
    mu, sd = np.nanmean(z), np.nanstd(z)
    if sd == 0 or min(z.shape) == 1:
        return np.full(mask.sum(), mu)
    z = (z - mu) / sd
    t, n = z.shape
    designs = _cv_masks(np.isfinite(z), x.size, [SEED, r['bank'], r['idx'], i])
    values = np.empty_like(z)
    diag, cv = np.empty(4), np.empty(len(FRACTIONS))
    best = solver()(n, t, z, designs, FOLDS, len(FRACTIONS), FRACTIONS, TOL, cv, values, diag)
    if best < 0 or not np.isfinite(values).all() or not np.isfinite(cv).all():
        raise ArithmeticError(f"MC failed at {r['paper']}, {r['rep']}, {i}")
    fit = values.T if tr else values
    if not (units.all() and dates.all()):
        whole = np.full(x.shape, fit.mean())
        whole[np.ix_(units, dates)] = fit
        whole[np.ix_(~units, dates)] = fit.mean(axis=0)
        whole[np.ix_(units, ~dates)] = fit.mean(axis=1, keepdims=True)
        fit = whole
    return fit[mask] * sd + mu
