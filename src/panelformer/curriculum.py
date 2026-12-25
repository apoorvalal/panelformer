"""Reproduce the MatrixFormer interactive fixed-effects training stream.

Each zero-based step draws four fresh untreated panels and their treatment
masks. The continuous and mixed curricula share the latent panels and masks.
The complete outcomes are labels. Redact masked cells before model input.

The stream identifiers and order of draws match the original design,
cold_data and link_data generators, including PyPanelSim's outcome stream.
"""

from dataclasses import dataclass
from operator import index

import numpy as np

FAMILIES = ("continuous", "binary", "poisson", "beta")
SIZES = ((40, 20), (64, 32), (100, 16), (100, 54))
RULES = ("random", "pre_mean", "pre_slope", "recent_shock")
LOADING = "latent_factor_loading"
PC_PROXY = "preperiod_PC1_proxy"


def _ar_draw(rng, rows, periods, rho, df=50):
    innovations = rng.standard_t(df, (rows, periods)) * np.sqrt((df - 2) / df)
    values = innovations.copy()
    scale = np.sqrt(1 - rho * rho)
    for t in range(1, periods):
        values[:, t] = rho * values[:, t - 1] + scale * innovations[:, t]
    return values


@dataclass(frozen=True)
class _InteractiveEffects:
    loading: np.ndarray
    rank: int

    def generate(self, context, rng):
        from pypanelsim import core

        n, t = context.dimensions.n_units, context.dimensions.n_periods
        unit = self.loading[:, None] * rng.uniform(0.4, 1.5)
        common = rng.uniform(0.1, 1.0) * _ar_draw(rng, 1, t, rng.uniform(-0.1, 0.95))
        common += rng.normal() * np.linspace(-0.5, 0.5, t)
        noise_sd = np.exp(rng.uniform(np.log(0.05), np.log(1.2)))
        h = rng.uniform(0, 0.7)
        noise = (
            noise_sd
            * np.exp(rng.normal(-h * h, h, (n, 1)))
            * _ar_draw(rng, n, t, rng.uniform(-0.1, 0.9), rng.uniform(4.5, 40))
        )
        y = unit + common + noise
        for j in range(self.rank):
            loading = self.loading[:, None] if j == 0 else rng.normal(size=(n, 1))
            factor = _ar_draw(rng, 1, t, rng.uniform(-0.1, 0.95))
            y += rng.uniform(0.4 if j == 0 else 0.15, 0.9) * loading * factor
        return core.Draw(y, {"rank": self.rank})


def latent_panel(seed: int, draw: int, n: int, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw Y(0) and the first loading, which also enters the unit intercept."""
    try:
        from pypanelsim import Design
    except ModuleNotFoundError as exc:
        if exc.name != "pypanelsim":
            raise
        raise ImportError(
            "Install panelformer[train] to draw synthetic IFE panels"
        ) from exc

    rng = np.random.default_rng([seed, draw, 7731])
    loading = rng.normal(size=n)
    outcome = _InteractiveEffects(loading, int(rng.integers(1, 7)))
    design = Design(n_units=n, n_periods=t, outcome=outcome, effect=0.0)
    panel = design.simulate(seed=np.random.SeedSequence([seed, draw, 7732]))
    return panel.untreated_outcome, loading


def _scores(rule, pre, attribute):
    n, t = pre.shape
    if rule == "random":
        return np.zeros(n)
    if rule == "pre_mean":
        return pre.mean(axis=1)
    if rule in ("pre_slope", "recent_shock"):
        x = pre if rule == "pre_slope" else pre[:, :-1]
        if x.shape[1] < 2:
            raise ValueError(f"Too few pre-periods for {rule}")
        time = np.arange(x.shape[1], dtype=float)
        time -= time.mean()
        slope = (x - x.mean(axis=1, keepdims=True)) @ time / (time @ time)
        if rule == "pre_slope":
            return slope
        return pre[:, -1] - (x.mean(axis=1) + (t / 2.0) * slope)
    if rule == PC_PROXY:
        x = pre - pre.mean(axis=1, keepdims=True)
        x -= x.mean(axis=0, keepdims=True)
        if np.max(np.abs(x)) <= 1e-13 * np.max(np.abs(pre)):
            return np.zeros(n)
        v = np.linalg.svd(x, full_matrices=False)[2][0]
        return (x @ v) * np.sign(v[np.argmax(np.abs(v))])
    if rule == LOADING and attribute is not None and np.shape(attribute) == (n,):
        return np.asarray(attribute)
    raise ValueError(f"Unknown assignment rule or missing loading for {rule!r}")


def _select(score, strength, k, uniforms):
    """Sample k units with subset probability proportional to exp(sum of logits)."""
    n = len(score)
    sd = float(np.std(score))
    uniform = strength == 0 or sd <= 1e-13 * np.max(np.abs(score))
    if not uniform:
        logits = strength * (score - score.mean()) / sd
        # dp[j, i] is the log total weight of j-subsets of units i through n-1.
        dp = np.full((k + 1, n + 1), -np.inf)
        dp[0] = 0.0
        for j in range(1, k + 1):
            v = logits + dp[j - 1, 1:]
            dp[j, :n] = np.logaddexp.accumulate(v[::-1])[::-1]
    picked = []
    j = k
    for i in range(n):
        if j == n - i:
            picked.extend(range(i, n))
            break
        if uniform:
            prob = j / (n - i)
        else:
            prob = np.exp(logits[i] + dp[j - 1, i + 1] - dp[j, i])
        if uniforms[i] < prob:
            picked.append(i)
            j -= 1
            if j == 0:
                break
    return np.asarray(picked)


def calendar(k, t, t0, adoption, rng):
    """Draw k adoption dates starting in zero-based period t0."""
    if k < 1 or not 0 < t0 < t:
        raise ValueError("Expected at least one adopter and a valid cutoff")
    if adoption == "common":
        return np.full(k, t0, dtype=int)
    if adoption != "staggered" or k < 2 or t - t0 < 2:
        raise ValueError("Staggered adoption requires two units and two dates")
    groups = min(k, max(2, t // 8), t - t0)
    return t0 + rng.permutation(np.arange(k) % groups)


def make_mask(y, t0, dates, uniforms, rule, strength, attribute=None):
    """Assign dates using only the common pre-period and any supplied loading."""
    n, t = y.shape
    dates = np.asarray(dates)
    if (
        dates.ndim != 1
        or not 0 < len(dates) < n
        or not 0 < t0 < t
        or dates.min() != t0
        or dates.max() >= t
        or np.shape(uniforms) != (n,)
    ):
        raise ValueError("Invalid treatment dates or lottery dimensions")
    score = _scores(rule, y[:, :t0], attribute)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite assignment scores")
    treated = _select(score, strength, len(dates), uniforms)
    mask = np.zeros((n, t), dtype=bool)
    mask[treated] = np.arange(t) >= dates[:, None]
    return mask


def training_mask(y, attribute, seed: int, draw: int) -> np.ndarray:
    """Draw the original common/staggered lottery for a panel.

    Supply the latent first loading as attribute for simulated IFE panels.
    For panels without a loading, pass None to substitute the first principal
    component score of the double-demeaned common pre-adoption block.
    """
    n, t = y.shape
    if n < 10 or t < 8:
        raise ValueError("Training masks require at least 10 units and 8 periods")
    rng = np.random.default_rng([seed, draw, 3828])
    adoption = "staggered" if rng.random() < 0.4 else "common"
    minimum = max(int(np.ceil(0.1 * n)), 2 if adoption == "staggered" else 1)
    k = int(rng.integers(minimum, int(0.4 * n) + 1))
    t0 = int(t * rng.uniform(0.45, 0.8))
    dates = calendar(k, t, t0, adoption, rng)
    rule = str(rng.choice((*RULES, LOADING if attribute is not None else PC_PROXY)))
    strength = 0.0 if rule == "random" else float(rng.uniform(0.0, 2.0))
    uniforms = np.random.default_rng([seed, draw, 3829]).random(n)
    return make_mask(y, t0, dates, uniforms, rule, strength, attribute)


def transform(y, t0, family, seed, idx):
    """Draw outcomes conditional on the latent panel, scaling by its pre-period."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}")
    if family == "continuous":
        return y
    pre = y[:, :t0]
    if not 0 < t0 < y.shape[1] or not np.isfinite(pre).all() or pre.std() < 1e-8:
        raise ValueError("Missing or constant latent pre-period")
    rng = np.random.default_rng([seed, idx, 23561, FAMILIES.index(family)])
    z = (y - pre.mean()) / pre.std()
    slope = rng.uniform(0.5, 1.25)
    if family == "poisson":
        log_rate = rng.uniform(np.log(0.05), np.log(3.0)) + slope * z
        out = rng.poisson(np.exp(np.clip(log_rate, -10.0, np.log(50.0))))
    else:
        p0 = np.exp(rng.uniform(np.log(0.04), np.log(0.60)))
        logit = np.log(p0 / (1.0 - p0)) + slope * z
        mu = 1.0 / (1.0 + np.exp(-np.clip(logit, -12.0, 12.0)))
        if family == "binary":
            out = rng.binomial(1, mu)
        else:
            precision = np.exp(rng.uniform(np.log(12.0), np.log(80.0)))
            mu = np.clip(mu, 0.01, 0.99)
            out = np.clip(
                rng.beta(mu * precision, (1 - mu) * precision),
                np.nextafter(0.0, 1.0),
                np.nextafter(1.0, 0.0),
            )
    return np.asarray(out, dtype=np.float64)


def family_order(seed: int, step: int) -> tuple[str, ...]:
    """Return the independent permutation of the four families at one update."""
    rng = np.random.default_rng([seed, step, 23560])
    return tuple(FAMILIES[i] for i in rng.permutation(4))


def continuous_batch(seed: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw four latent panels and masks. Each four-step block uses all sizes."""
    seed, step = index(seed), index(step)
    if seed < 0 or step < 0:
        raise ValueError("seed and step must be nonnegative")
    block, slot = divmod(step, len(SIZES))
    order = np.random.default_rng([seed, block, 3037]).permutation(len(SIZES))
    n, t = SIZES[order[slot]]
    y = np.empty((4, n, t), dtype=np.float64)
    masks = np.empty_like(y, dtype=bool)
    for j in range(4):
        draw = 4 * step + j
        y[j], loading = latent_panel(seed, draw, n, t)
        masks[j] = training_mask(y[j], loading, seed, draw)
    return y, masks


def mixed_batch(seed: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw one panel per family and return (outcomes, masks) of shape (4, n, t)."""
    seed, step = index(seed), index(step)
    y, masks = continuous_batch(seed, step)
    for j, family in enumerate(family_order(seed, step)):
        t0 = int(np.flatnonzero(masks[j].any(axis=0))[0])
        y[j] = transform(y[j], t0, family, seed, 4 * step + j)
    return y, masks
