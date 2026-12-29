"""Deterministic adapter for the native four-panel MatrixFormer update."""

import hashlib


import numpy as np
from pypanelsim import Design


from model import PriorOutcome, availability, mixture, transport
from panelformer import curriculum as design


def assignment_rule(seed, i, n, t):
    # Reproduce the archived RNG order up to rule selection. No outcomes involved.
    rng = np.random.default_rng([seed, i, 3828])
    adoption = "staggered" if rng.random() < 0.4 else "common"
    k = int(rng.integers(int(np.ceil(0.1 * n)), int(0.4 * n) + 1))
    t0 = int(t * rng.uniform(0.45, 0.8))
    design.calendar(k, t, t0, adoption, rng)
    return t0, str(rng.choice((*design.RULES, design.LOADING)))


def aligned(p, x, seed, i, latent_only=False):
    """Hold assignment fixed and order units by the same latent pre-score.
    Matching ranks preserves selection direction even though score distributions differ.
    """
    n, t = x.shape
    panel = Design(
        n_units=n, n_periods=t, outcome=PriorOutcome(p, coupling=True), effect=0.0
    ).simulate(seed=np.random.SeedSequence([seed, i, 101]))
    meta = panel.metadata["outcome"]
    t0, rule = assignment_rule(seed, i, n, t)
    outcome = np.asarray(meta["latent"]) if latent_only else panel.untreated_outcome
    if rule == "random":
        return outcome
    a = np.random.default_rng([seed, i, 7731]).normal(size=n)
    base = design._scores(rule, x[:, :t0], a)
    score = design._scores(rule, np.asarray(meta["latent"])[:, :t0], np.asarray(meta["loading"]))
    order = np.empty(n, int)
    order[base.argsort()] = score.argsort()
    return outcome[order]


class Stream:
    def __init__(self, arm, shared_gaps=False, profiles=None):
        if arm not in ("old", "margins", "fitted", "dependence"):
            raise ValueError(arm)
        self.arm = arm
        self.shared_gaps = shared_gaps
        self.profiles = profiles
        if not profiles:
            raise ValueError("Supply the calibration profiles")
        self.digest = hashlib.sha256()
        self.cells = self.hidden = 0

    def __call__(self, seed, step):
        raw, w = design.continuous_batch(seed, step)
        y = np.empty_like(raw)
        for j, family in enumerate(design.family_order(seed, step)):
            i = 4 * step + j
            p = mixture(self.profiles, [seed, i, 100])
            t0 = np.flatnonzero(w[j].any(0))[0]
            if self.arm == "old":
                y[j] = design.transform(raw[j], t0, family, seed, i)
            elif self.arm == "margins":
                y[j] = transport(raw[j], p)
            elif self.arm == "dependence":
                latent = aligned(p, raw[j], seed, i, latent_only=True)
                y[j] = design.transform(latent, t0, family, seed, i)
            else:
                y[j] = aligned(p, raw[j], seed, i)
            if self.shared_gaps:
                # Apply identical natural gaps to all arms. Keep one visible donor per
                # date and a nonempty treatment target for native observed_scaling.
                rng = np.random.default_rng([seed, i, 103])
                obs = availability(p["gaps"], w[j].shape, rng)
                for c in np.where(~(obs & ~w[j]).any(0))[0]:
                    obs[rng.choice(np.flatnonzero(~w[j, :, c])), c] = True
                if not (w[j] & obs).any():
                    obs.flat[rng.choice(np.flatnonzero(w[j]))] = True
                y[j, ~obs] = np.nan
                w[j] &= obs
        self.digest.update(w.tobytes() + np.isnan(y).tobytes())
        self.cells += y.size
        self.hidden += int(w.sum())
        return y, w
