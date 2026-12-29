"""Couple outcome families to the archived pypanelsim IFE panel and assignment stream."""
import numpy as np
from cold_data import get_batch

FAMILIES = ('continuous', 'binary', 'poisson', 'beta')


def transform(y, t0, family, seed, idx):
    """Outcome draw conditional on the same latent panel. No post-period scaling.

    A random intercept varies the reference probability or count at the
    pre-period mean. The slope varies the contribution of the IFE signal.
    The noncontinuous families include observation noise conditional on Y.
    """
    if family not in FAMILIES:
        raise ValueError(family)
    if family == 'continuous':
        return y
    pre = y[:, :t0]
    if not 0 < t0 < y.shape[1] or not np.isfinite(pre).all() or pre.std() < 1e-8:
        raise ValueError('Missing or constant latent pre-period')
    rng = np.random.default_rng([seed, idx, 23561, FAMILIES.index(family)])
    z = (y - pre.mean()) / pre.std()
    slope = rng.uniform(.5, 1.25)
    if family == 'poisson':
        log_rate = rng.uniform(np.log(.05), np.log(3.)) + slope*z
        out = rng.poisson(np.exp(np.clip(log_rate, -10., np.log(50.))))
    else:
        p0 = np.exp(rng.uniform(np.log(.04), np.log(.60)))
        logit = np.log(p0/(1.-p0)) + slope*z
        mu = 1./(1.+np.exp(-np.clip(logit, -12.,12.)))
        if family == 'binary':
            out = rng.binomial(1, mu)
        else:
            # Avoid rounded boundary masses in continuous fractions.
            concentration = np.exp(rng.uniform(np.log(12.), np.log(80.)))
            mu = np.clip(mu, .01, .99)
            out = np.clip(rng.beta(mu*concentration, (1-mu)*concentration),
                          np.nextafter(0.,1.), np.nextafter(1.,0.))
    return np.asarray(out, dtype=np.float64)


def family_order(seed, step):
    rng = np.random.default_rng([seed, step, 23560])
    return tuple(FAMILIES[i] for i in rng.permutation(4))


def mixed_batch(seed, step):
    y, masks = get_batch(seed,step)
    for j, family in enumerate(family_order(seed,step)):
        t0 = int(np.flatnonzero(masks[j].any(0))[0])
        y[j] = transform(y[j],t0,family,seed,4*step+j)
    return y, masks
