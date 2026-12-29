"""MatrixFormer v2, Appendix D. New Kansas placebo draws in log GDP per capita units."""
from pathlib import Path
import numpy as np

BASE = Path.cwd() / 'kansas'
SEED = 261006752
N_DRAWS, N, T, R, T0 = 200, 50, 105, 3, 89


def calibrate(panel):
    # Two-way fixed effects and least-squares rank-three interactive residual.
    unit = panel.mean(axis=1)
    date = panel.mean(axis=0) - panel.mean()
    residual = panel - unit[:, None] - date[None, :]
    u, s, vt = np.linalg.svd(residual, full_matrices=False)
    # Fix the factor sign by making its largest absolute value positive.
    # F'F / T = I. The scale of each loading cancels in the assignment rule.
    sign = np.sign(vt[np.arange(R), np.argmax(abs(vt[:R]), axis=1)])
    factors = (sign[:, None] * vt[:R]) * np.sqrt(T)
    loadings = (u[:, :R] * s[:R] * sign) / np.sqrt(T)
    assert np.allclose(factors @ factors.T / T, np.eye(R))
    sigma = (residual - loadings @ factors).std(ddof=1)
    return unit.mean(), unit.std(ddof=1), date, np.cov(loadings, rowvar=False), factors, sigma


def z(x):
    return (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)


def simulate(panel):
    a_mean, a_sd, xi, cov, mu, sigma = calibrate(panel)
    print(f"mean log GSP {a_mean:.8f}, unit SD {a_sd:.8f}, noise SD {sigma:.8f}")
    y = np.empty((N_DRAWS, N, T))
    mask = np.zeros_like(y, dtype=bool)
    rng = np.random.default_rng(SEED)
    for i in range(N_DRAWS):
        alpha = rng.normal(a_mean, a_sd, N)
        phi = rng.multivariate_normal(np.zeros(R), cov, size=N, method="cholesky")
        eps = rng.normal(0, sigma, (N, T))
        y[i] = alpha[:, None] + xi[None, :] + phi @ mu + eps
        weight = 1 / (1 + np.exp(-0.5 * (z(alpha) + z(phi).sum(axis=1))))
        treated = rng.choice(N, p=weight / weight.sum())
        mask[i, treated, T0:] = True
    return y, mask


def main():
    src = np.loadtxt(BASE / "lngdpcapita.csv", skiprows=1, delimiter=",")[:, 1:]
    assert src.shape == (N, T) and np.isfinite(src).all()
    y, mask = simulate(src)
    assert y.shape == (N_DRAWS, N, T) and np.isfinite(y).all()
    assert mask.sum() == N_DRAWS * (T - T0)
    assert not mask[:, :, :T0].any()
    assert (mask[:, :, T0:].sum(axis=1) == 1).all()
    assert (mask[:, :, T0:] == mask[:, :, T0, None]).all()
    design = np.full(N_DRAWS, "kansas")
    np.savez(BASE / "draws.npz", y=y, mask=mask, design=design)
    # A simple scale check using the same 89 pre-periods for all 49 donors.
    diff = np.empty((N_DRAWS, T - T0))
    for i, treated in enumerate(mask[:, :, T0]):
        path = y[i, treated][0] - y[i, ~treated].mean(axis=0)
        diff[i] = path[T0:] - path[:T0].mean()
    for label, score in [("DiD block RMSE", np.sqrt((diff**2).mean(axis=1))),
                         ("DiD mean abs ATT", abs(diff.mean(axis=1)))]:
        print(f"{label} {score.mean():.6f}, MCSE {score.std(ddof=1)/np.sqrt(N_DRAWS):.6f}")


if __name__ == "__main__":
    main()
