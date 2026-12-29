"""Normalization used by engine.py."""
import numpy as np

def observed_scaling(y, mask):
    """Released column normalization, with outcome-unit targets to avoid 0/0."""
    observed = np.where(mask, np.nan, y)
    mu, sd = np.nanmean(observed, 0), np.nanstd(observed, 0)
    sd = sd + 1e-16
    global_sd = float(np.nanstd(observed))
    if global_sd < 1e-8:
        global_sd = 1.0
    x = (observed-mu) / sd
    # Never divide the hidden target by an observed column's near-zero SD.
    target = (y[mask] - np.broadcast_to(mu, y.shape)[mask]) / global_sd
    weight = np.broadcast_to(sd / global_sd, y.shape)[mask]
    return x, target, weight
