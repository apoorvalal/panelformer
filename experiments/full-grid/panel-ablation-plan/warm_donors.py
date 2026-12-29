"""DiD and outcome-only synthetic control with never-treated donors.

Each adopter uses its own full prehistory. Both methods impute every
post-adoption cell, so averaging their errors over the mask automatically
weights staggered cohorts by their numbers of treated unit-periods.
"""

import numpy as np
from scipy.optimize import nnls


def _synth_weights(difference):
    """Least-squares simplex weights on columns of pre-treatment gaps.

    For D = donor paths minus the adopter's path, write x = s w with
    w on the simplex and s >= 0. At the optimal s,

        min_s ||D x||^2 + (s - 1)^2 = ||D w||^2 / (1 + ||D w||^2).

    The right side is strictly increasing in the simplex objective. Thus
    NNLS with a final row of ones, followed by normalization, solves the
    problem without an approximate constraint on the sum of weights.

    Break ties toward minimum Euclidean norm (closest to uniform). A
    numerical ridge of 1e-10 times the average individual donor SSE
    identifies the support. Refit with no ridge on that support using
    minimum-norm least squares whenever feasible. In either case check
    the optimality gap for the original, unpenalized simplex objective.
    """
    t, n = difference.shape
    scale = np.abs(difference).max()
    if scale == 0 or n == 1:
        return np.full(n, 1.0 / n)
    # Keep the mean squared column norm at one, regardless of outcome units.
    d = difference / scale
    d /= np.sqrt((d * d).sum() / n)
    design = np.zeros((t + 1 + n, n))
    design[:t] = d
    design[t] = 1.
    np.fill_diagonal(design[t + 1:], 1e-5)
    target = np.zeros(len(design))
    target[t] = 1.
    x = nnls(design, target, maxiter=20*n)[0]
    w = x / x.sum()
    active = np.flatnonzero(x > 0)
    if active.size > 1:
        sub = design[:t + 1, active]
        z = np.linalg.lstsq(sub, target[:t + 1], rcond=None)[0]
        if z.min() >= -1e-13 and z.sum() > 0:
            z = np.maximum(0., z)
            proposed = np.zeros(n)
            proposed[active] = z / z.sum()
            grad = d.T @ (d @ proposed)
            if 2 * (proposed @ grad - grad.min()) <= 1e-10:
                w = proposed
    # Convexity bounds suboptimality by the largest feasible linear decrease.
    grad = d.T @ (d @ w)
    gap = 2 * (w @ grad - grad.min())
    if not np.isfinite(gap) or gap > 1e-9:
        raise ArithmeticError(f"Synthetic control simplex gap {gap:g}")
    return w


def predict_donors(y, mask):
    """Return (DiD, Synth) untreated predictions in y[mask] order.

    y is the raw unit-by-date matrix. Only unmasked values are read.
    mask is true from each adopter's first treated date to the end.
    DiD adds the adopter's mean pre-period gap to the donor path. Synth
    matches pre-treatment outcomes with simplex weights and no intercept.
    """
    y = np.asarray(y, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if y.ndim != 2 or y.shape != mask.shape or not y.size:
        raise ValueError("Expected conformable nonempty unit-by-date arrays")
    if mask[:, 0].any() or (mask[:, :-1] & ~mask[:, 1:]).any():
        raise ValueError("Each adopter needs a pre-period and absorbing treatment")
    if not np.isfinite(y[~mask]).all():
        raise ValueError("Non-finite visible outcome")
    donor = y[~mask[:, -1]]
    if not len(donor):
        raise ValueError("At least one never-treated donor is required")
    mean = donor.mean(axis=0)
    did = np.empty(mask.sum())
    synth = np.empty_like(did)
    offset = 0
    for i in np.flatnonzero(mask[:, -1]):
        first = mask[i].argmax()
        end = offset + y.shape[1] - first
        pre = y[i, :first]
        did[offset:end] = mean[first:] + (pre - mean[:first]).mean()
        weights = _synth_weights(donor[:, :first].T - pre[:, None])
        synth[offset:end] = weights @ donor[:, first:]
        offset = end
    return did, synth
