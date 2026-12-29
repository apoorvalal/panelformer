"""Compute standardized ATT RMSE in the closing paragraph of Appendix F."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path.cwd()
SEEDS = (7201, 7202, 7203)


def benchmarks():
    rows = []
    for label in ("california", "cps", "kansas"):
        with np.load(HERE / label / "draws.npz") as bank:
            y, mask, design = bank["y"], bank["mask"], bank["design"]
        assert mask.any(axis=(1, 2)).all()
        first = mask.any(axis=1).argmax(axis=1)
        assert (first > 0).all()
        scale = np.array([panel[:, :t].std() for panel, t in zip(y, first)])
        assert (scale > 0).all()
        row = dict(benchmark=label)
        for arm, fits in (("frozen", ["parent"]), ("warm", [f"warm{s}" for s in SEEDS])):
            per_fit = []
            for fit in fits:
                d = pd.read_csv(HERE / "results" / f"{label}-{fit}.csv").sort_values("draw")
                np.testing.assert_array_equal(d.draw, np.arange(len(first)))
                np.testing.assert_array_equal(d.design, design)
                np.testing.assert_array_equal(d.n_treated_cells, mask.sum((1, 2)))
                per_fit.append((d.tau_hat.to_numpy() / scale)**2)
            by_design = pd.Series(np.mean(per_fit, axis=0)).groupby(design).mean()
            row[arm] = np.sqrt(by_design.mean())
        row["rmse_reduction_pct"] = 100 * (1 - row["warm"] / row["frozen"])
        rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(HERE / "standardized-att-rmse.csv", index=False)
    print(results.round(6).to_string(index=False))


if __name__ == "__main__":
    benchmarks()
