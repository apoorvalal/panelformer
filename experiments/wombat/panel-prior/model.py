"""A distribution of rank-based interactive fixed effects models. No gradients through simulation."""

from dataclasses import dataclass
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from pypanelsim import Design, core

# Quantiles of strictly positive values for hurdle outcomes, all values otherwise.
GRID = np.unique(
    np.r_[
        np.linspace(0.01, 0.99, 99),
        [0, 0.0005, 0.001, 0.0025, 0.005, 0.995, 0.9975, 0.999, 0.9995, 1],
    ]
)


def margin(x):
    if x.min() >= 0 and np.all(x == x.round()):
        values, counts = np.unique(x, return_counts=True)
        return dict(
            kind="binary" if x.max() <= 1 else "count",
            values=values.tolist(),
            cdf=(counts.cumsum() / len(x)).tolist(),
        )
    kind = "signed" if x.min() < 0 else ("fraction" if x.max() <= 1 else "positive")
    zero = 0.0 if kind == "signed" else float((x == 0).mean())
    body = x if not zero else x[x > 0]
    return dict(kind=kind, zero=zero, values=np.quantile(body, GRID).tolist())


def inverse(p, u):
    if "cdf" in p:
        return np.asarray(p["values"])[np.searchsorted(p["cdf"], u)]
    z = p["zero"]
    return np.where(u < z, 0.0, np.interp((u - z) / (1 - z), GRID, p["values"]))


def normal_scores(y):
    ok = np.isfinite(y)
    out = np.full_like(y, np.nan, dtype=float)
    ranks = rankdata(y[ok])
    out[ok] = ndtri((ranks - 0.5) / len(ranks))
    out[ok] /= max(out[ok].std(), 1.0e-10)
    return out


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    a, b = x[ok], y[ok]
    if len(a) < 3:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))


def lag(x):
    return corr(x[..., :-1], x[..., 1:])


def observed_mean(x, axis):
    return np.nansum(x, axis) / np.maximum(np.isfinite(x).sum(axis), 1)


def variance_share(x, axis):
    mean = observed_mean(x, axis)
    return float((np.isfinite(x).sum(axis) * mean**2).sum() / max(np.nansum(x * x), 1.0e-12))


def missing(y, risk):
    """Time-varying two-state process. Transitions only for units still at risk."""
    seen = np.isfinite(y)
    assert not np.any(seen & ~risk)
    base = seen.sum() / risk.sum()
    rate = (seen.sum(0) + 2 * base) / (risk.sum(0) + 2)
    probs = []
    for state in (False, True):
        eligible = (seen[:, :-1] == state) & risk[:, :-1] & risk[:, 1:]
        count = (eligible & seen[:, 1:]).sum(0)
        probs.append(((count + 2 * rate[1:]) / (eligible.sum(0) + 2)).tolist())
    return dict(first=float(rate[0]), transition=probs)


def availability(p, shape, rng):
    n, t = shape
    m = np.empty(shape, bool)
    draws = rng.random(shape)
    m[:, 0] = draws[:, 0] < p["first"]
    prob = np.array(p["transition"])
    index = np.rint(np.linspace(0, prob.shape[1] - 1, t - 1)).astype(int)
    for j, k in enumerate(index, 1):
        m[:, j] = draws[:, j] < prob[m[:, j - 1].astype(int), k]
    return m


def initial(y, risk):
    """Fit on observed entries. FE residuals are orthogonal to observed unit and date dummies."""
    if y.ndim != 2 or risk.shape != y.shape or risk.dtype != bool:
        raise ValueError("Need a panel and a conformable Boolean at-risk indicator")
    if np.isfinite(y[~risk]).any():
        raise ValueError("Censor observed post-exposure outcomes before fitting")
    if not np.isfinite(y).any() or np.nanstd(y) < 1e-12:
        raise ValueError("Constant or empty panel")
    z = normal_scores(y)
    i, j = np.where(np.isfinite(z))
    from trex.demean import demean_torch
    e, converged = demean_torch(z[i, j], np.column_stack((i, j)))
    if not converged:
        raise ArithmeticError("FE projections failed")
    resid = np.full_like(z, np.nan)
    resid[i, j] = e.numpy().ravel()
    n, t = z.shape
    unit = variance_share(z, 1)
    common = max(0.0, 1.0 - unit - np.nanmean(resid**2))
    u = observed_mean(z, 1)
    g = observed_mean(z - u[:, None], 0)
    # The spectrum describes observed residual energy. Zero outside the mask,
    # with a finite-sample noise edge and at most three retained directions.
    mat = np.nan_to_num(resid)
    vals, v = np.linalg.eigh(mat.T @ mat)
    vals, v = vals[::-1], v[:, ::-1]
    total = max(vals.sum(), 1e-12)
    edge = total * (1 / np.sqrt(n) + 1 / np.sqrt(t)) ** 2
    rank = int(min(3, (vals > edge).sum()))
    basis = v[:, :rank]
    factors = (mat @ basis) @ basis.T
    err = resid - factors
    shares = vals[:rank] / len(i)
    rho_f = [lag(vec) for vec in basis.T]
    std = np.sqrt(observed_mean(err**2, 1))
    good = (std > 1e-6) & (np.isfinite(err).sum(1) >= 4)
    h = np.std(np.log(std[good])) if good.sum() > 4 else 0.0
    # Reduce small-T inflation of the estimated spread in log standard deviations.
    h = np.sqrt(max(0.0, h * h - 0.5 / max(t - 2, 1)))
    return dict(
        n=n,
        t=t,
        margin=margin(y[i, j]),
        gaps=missing(y, risk),
        unit=float(unit),
        common=float(common),
        factor=shares.tolist(),
        rho_g=lag(g),
        rho_f=rho_f,
        rho_e=lag(err),
        hetero=float(min(h, 0.65)),
    )


def ar(rng, n, t, rho):
    rho = np.clip(rho, -0.95, 0.98)
    a = rng.normal(size=(n, t))
    for j in range(1, t):
        a[:, j] = rho * a[:, j - 1] + np.sqrt(1 - rho * rho) * a[:, j]
    return a


@dataclass(frozen=True)
class PriorOutcome:
    profile: dict
    coupling: bool = False

    def generate(self, context, rng):
        p = self.profile
        n, t = context.dimensions.n_units, context.dimensions.n_periods
        a, g = p["unit"], p["common"]
        unit = rng.normal(size=(n, 1))
        y = np.sqrt(a) * unit + np.sqrt(g) * ar(rng, 1, t, p["rho_g"])
        first = None
        for share, rho in zip(p["factor"], p["rho_f"], strict=True):
            loading = rng.normal(size=(n, 1))
            if first is None:
                first = loading
            y += np.sqrt(share) * loading * ar(rng, 1, t, rho)
        h = p["hetero"]
        noise = np.sqrt(max(0.01, 1 - a - g - sum(p["factor"])))
        y += noise * rng.lognormal(-h * h, h, size=(n, 1)) * ar(rng, n, t, p["rho_e"])
        # Rank transport preserves the support, empirical tail and point masses.
        meta = {"outcome_kind": p["margin"]["kind"]}
        if self.coupling:
            meta.update(latent=y, loading=(unit if first is None else first).ravel())
        return core.Draw(transport(y, p), meta)


def transport(y, p):
    return inverse(p["margin"], (rankdata(y).reshape(y.shape) - 0.5) / y.size)


def generate(p, seed, shape=None):
    n, t = shape or (p["n"], p["t"])
    design = Design(n_units=n, n_periods=t, outcome=PriorOutcome(p), effect=0.0)
    return design.simulate(seed=np.random.SeedSequence(seed)).untreated_outcome


def dependence(y):
    """Auxiliary statistics on standardized outcome levels."""
    z = (y - np.nanmean(y)) / max(np.nanstd(y), 1e-12)
    v = observed_mean(z, 1)[:, None]
    e = z - v
    m = np.nan_to_num(e - observed_mean(e, 0))
    spectrum = np.linalg.eigvalsh(m.T @ m)
    return dict(
        unit=variance_share(z, 1),
        date=variance_share(z, 0),
        lag=lag(z),
        within=lag(e),
        pc=float(spectrum[-1] / max(spectrum.sum(), 1e-12)),
    )


def adjust(p, unit, common, factor, delta):
    shares = np.array([unit * p["unit"], common * p["common"], *(factor * np.array(p["factor"]))])
    shares /= max(1.0, shares.sum() / 0.98)
    return dict(
        p,
        unit=float(shares[0]),
        common=float(shares[1]),
        factor=shares[2:].tolist(),
        rho_e=float(np.clip(p["rho_e"] + delta, -0.9, 0.95)),
    )


def fit(y, risk, seed):
    """Simulated minimum distance conditional on each training panel's coverage.
    Same row subsample and random numbers for all candidates. No evaluation scores.
    """
    p = initial(y, risk)
    rng = np.random.default_rng(seed)
    sub = y[rng.choice(len(y), min(384, len(y)), replace=False)]
    if np.nanstd(sub) < 1e-10:
        sub = y
    target = np.array(list(dependence(sub).values()))

    def loss(q):
        scores = []
        for k in range(3):
            y0 = generate(q, [seed, k], sub.shape)
            fake = np.where(np.isfinite(sub), y0, np.nan)
            scores.append(list(dependence(fake).values()))
        return float(np.sum((np.mean(scores, 0) - target) ** 2))

    candidates = [p, adjust(p, 0.65, 0.65, 0.6, 0.1), adjust(p, 1.4, 1.3, 1.2, 0.15)]
    for _ in range(20):
        candidates.append(adjust(p, *np.exp(rng.uniform(-1.0, 0.75, 3)), rng.uniform(-0.25, 0.4)))
    losses = [loss(q) for q in candidates]
    best = int(np.argmin(losses))
    return dict(raw=p, smm=candidates[best], loss0=losses[0], loss1=losses[best])


def mixture(profiles, seed):
    """Draw a source uniformly, then one specification from it."""
    rng = np.random.default_rng(seed)
    keys = sorted({p["source"] for p in profiles})
    chosen = keys[rng.integers(len(keys))]
    subset = [p for p in profiles if p["source"] == chosen]
    return subset[rng.integers(len(subset))]
