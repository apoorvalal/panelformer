"""Local simulation conditional on a seed panel's adoption calendar.

Only observed untreated cells enter the fit. The simulator preserves the
empirical marginal, so a draw can contain individual observed values. Keep
the fitted object and draws local when the underlying data are private.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from pypanelsim import Design, assignments, outcomes
from pypanelsim.core import SimulationContext


def _index(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return int(value)


def _inputs(y, treatment):
    labeled = all(hasattr(a, "columns") and hasattr(a, "index") for a in (y, treatment))
    if labeled and not (
        y.index.equals(treatment.index) and y.columns.equals(treatment.columns)
    ):
        raise ValueError("y and treatment must have matching unit and date labels")
    y, w = np.asarray(y), np.asarray(treatment)
    if y.ndim != 2 or not y.size or y.shape != w.shape:
        raise ValueError("y and treatment must be equally shaped nonempty matrices")
    if w.dtype.kind not in "biuf" or not ((w == 0) | (w == 1)).all():
        raise ValueError("treatment must contain only zeros and ones")
    w = w.astype(bool)
    if (w[:, :-1] & ~w[:, 1:]).any():
        raise ValueError("treatment must be absorbing")
    if not w.any() or w[:, -1].all():
        raise ValueError("need both treated and never-treated units")
    first = int(w.any(axis=0).argmax())
    if first < 2:
        raise ValueError("need at least two periods before the first adoption")
    if y.dtype.kind not in "biuf":
        raise ValueError("y must be a real numeric matrix")
    # Discard treated entries before conversion, validation or ranking.
    x = np.full(y.shape, np.nan)
    x[~w] = y[~w]
    if np.isinf(x).any():
        raise ValueError("untreated outcomes must be finite or NaN")
    seen = ~np.isnan(x)
    pre = seen[:, :first]
    if not pre.any(axis=1).all() or pre.any(axis=0).sum() < 2:
        raise ValueError("need pre-period observations for each unit and two dates")
    return x[seen], seen, w


def _scores(values, seen):
    """Midranks keep equal outcomes together on the latent normal scale."""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    mid = (counts.cumsum() - counts * 0.5) / values.size
    scores = np.fromiter(map(NormalDist().inv_cdf, mid), float, count=len(mid))
    z = np.zeros(seen.shape)
    z[seen] = scores[inverse]
    return z


def _pre_fit(z, seen):
    """Learn levels and loadings before the composition of donors changes."""
    n, t = z.shape
    dates = seen.sum(axis=0)
    counts = seen.sum(axis=1)
    common = np.zeros(t)
    for _ in range(12):
        level = (z - seen * common).sum(axis=1) / counts
        common = (z - seen * level[:, None]).sum(axis=0) / dates.clip(min=1)
    residual = z - seen * (level[:, None] + common)

    # Use the RMS of the zero-filled residual to screen out weak directions.
    # Limit the rank so a short history cannot support many fitted factors.
    cutoff = np.sqrt(np.mean(residual**2)) * (np.sqrt(n) + np.sqrt(t))
    filled = residual
    for i in range(5):
        u, s, vt = np.linalg.svd(filled, full_matrices=False)
        if i == 0:
            rank = min(4, int((s > cutoff).sum()))
        loadings = u[:, :rank] * s[:rank]
        factors = vt[:rank]
        fitted = loadings @ factors
        if not rank or seen.all():
            break
        filled = np.where(seen, residual, fitted)

    # Scale each loading by the pre-period SD of the corresponding path.
    # Ridge then shrinks most along directions that were weak in the past.
    noise = np.mean((residual - fitted)[seen] ** 2)
    scale = common[dates > 0].std()
    basis = np.column_stack((np.full(n, max(scale, 1e-6)), loadings / np.sqrt(t)))
    return level, basis, noise


def _decompose(z, seen, first):
    level, basis, noise = _pre_fit(z[:, :first], seen[:, :first])
    t = z.shape[1]
    paths = np.empty((basis.shape[1], t))
    known = np.flatnonzero(seen.any(axis=0))
    centered = z - level[:, None]
    # The donor mean can change at adoption even when the common shock is
    # zero. Estimate each date's shocks using the loadings of surviving donors.
    penalty = max(noise, 1e-10) * np.eye(len(paths))
    for j in known:
        valid = seen[:, j]
        x = basis[valid]
        paths[:, j] = np.linalg.solve(x.T @ x + penalty, x.T @ centered[valid, j])
    for path in paths:
        path[:] = np.interp(np.arange(t), known, path[known])
    return level, basis, paths, centered - basis @ paths


@dataclass(frozen=True, repr=False, eq=False)
class _Bootstrap:
    support: np.ndarray
    seen: np.ndarray
    cohorts: tuple[np.ndarray, ...]
    level: np.ndarray
    loading: np.ndarray
    trend: np.ndarray
    deviations: np.ndarray
    scales: np.ndarray
    errors: outcomes.ARMA

    def __call__(self, context: SimulationContext, rng: np.random.Generator):
        n, t = context.shape
        # Jointly shuffle unit characteristics within each adoption cohort.
        rows = np.arange(n)
        for group in self.cohorts:
            rows[group] = rng.permutation(group)

        # Resample common shocks and factor shocks together in circular blocks.
        length = max(2, round(np.sqrt(t)))
        starts = rng.integers(t, size=(t + length - 1) // length)
        dates = (starts[:, None] + np.arange(length)).ravel()[:t] % t
        paths = self.trend + self.deviations[:, dates]
        noise = self.errors.generate(context, rng).values
        z = self.level[rows, None] + self.loading[rows] @ paths
        z += self.scales[rows, None] * noise

        # Only visible synthetic scores set the inverse rank map. Extrapolation
        # stops at the extremes of the observed untreated empirical support.
        reference = np.sort(z[self.seen[rows]])
        ranks = np.searchsorted(reference, z)
        return self.support[ranks.clip(max=self.support.size - 1)]


@dataclass(frozen=True)
class SeedPanel:
    """Simulate complete untreated panels and the original treatment mask.

    On normal scores of observed outcomes, fit unit levels and up to four
    factor loadings before first adoption. Estimate the common time effect
    and factors at each date using the units still observed and untreated.
    Within each adoption cohort, shuffle levels, loadings and residual scales
    together. The adoption calendar itself stays fixed.

    Each draw keeps fitted linear trends, resamples blocks of shared shocks
    and adds stationary AR(1) unit errors. Ranks map back to the empirical
    distribution, so draws stay within observed support. Missing dates use
    interpolated common paths, with endpoint values outside observed dates.
    The simulator fills gaps and does not model how missingness arises.
    """

    design: Design

    @classmethod
    def fit(cls, y: np.ndarray, treatment: np.ndarray) -> SeedPanel:
        """Fit to unit-by-period matrices with binary, absorbing treatment.

        Provide treated and never-treated units, at least two observed dates
        before first adoption, and at least one observation per unit in that
        common pre-period. NaNs in untreated outcomes are allowed.
        """
        values, seen, w = _inputs(y, treatment)
        n, t = w.shape
        adoption = np.where(w[:, -1], w.argmax(axis=1), t)
        times = {int(i): int(adoption[i]) for i in np.flatnonzero(w[:, -1])}
        cohorts = tuple(np.flatnonzero(adoption == d) for d in np.unique(adoption))
        level, loading, paths, residual = _decompose(
            _scores(values, seen), seen, int(adoption.min())
        )
        time = np.linspace(-1, 1, t)
        slopes = paths @ time / (time @ time)
        trend = paths.mean(axis=1, keepdims=True) + slopes[:, None] * time

        # Shrink short unit histories toward the pooled residual variance.
        ss = np.where(seen, residual**2, 0).sum(axis=1)
        pooled = ss.sum() / seen.sum()
        scales = np.sqrt((ss + 5 * pooled) / (seen.sum(axis=1) + 5))
        pairs = seen[:, 1:] & seen[:, :-1]
        prev, curr = residual[:, :-1][pairs], residual[:, 1:][pairs]
        rho = float(np.clip((prev @ curr) / max(prev @ prev, 1e-12), -0.95, 0.95))
        errors = outcomes.ARMA(
            ar_coefficients=(rho,), innovation_scale=np.sqrt(1 - rho**2)
        )
        model = _Bootstrap(
            np.sort(values),
            seen,
            cohorts,
            level,
            loading,
            trend,
            paths - trend,
            scales.clip(min=1e-8),
            errors,
        )
        return cls(
            Design(
                n_units=n,
                n_periods=t,
                assignment=assignments.FixedAdoption(times),
                outcome=model,
                name="seed_panel",
            )
        )

    def _draw(self, seed):
        panel = self.design.simulate(seed=seed)
        return panel.untreated_outcome.copy(), panel.treatment.astype(bool)

    def sample(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw one complete Y(0) and a boolean treatment mask."""
        return self._draw(_index("seed", seed))

    def batch(self, seed: int, step: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw four panels indexed by zero-based training step."""
        seed, step = _index("seed", seed), _index("step", step)
        draws = [
            self._draw(np.random.SeedSequence(seed, spawn_key=(9713, 4 * step + j)))
            for j in range(4)
        ]
        y, w = zip(*draws, strict=True)
        return np.stack(y), np.stack(w)
