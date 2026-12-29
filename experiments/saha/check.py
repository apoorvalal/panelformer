"""CPU checks for the matched Appendix F reconstruction."""
import argparse
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from summarize import paired_delta, METRICS, FAMILIES


def smoke():
    # Perturb hidden cells in two complete panels. All preprocessing must match.
    from compare import inputs
    rng = np.random.default_rng(24)
    y = rng.normal(size=(2, 8, 5))
    mask = np.zeros_like(y, bool)
    mask[:, :2, 3:] = True
    for a, b in zip(inputs(y, mask), inputs(np.where(mask, 8., y), mask), strict=True):
        np.testing.assert_array_equal(a, b)
    delta = paired_delta(np.ones((2, 3)), np.full((2, 3), 2.))
    assert delta["lo_pct"] == delta["hi_pct"] == delta["reduction_pct"] == 50
    print("Masked inputs and paired difference checks passed.")


def check(folder, atol):
    qmd = (Path(__file__).resolve().parents[2] / "paper/warm-start.qmd").read_text()
    start = qmd.index("saha_rows = [")
    rows = dict(ast.literal_eval(qmd[qmd.index("[", start):qmd.index("\n]", start)+2]))
    df = pd.read_csv(folder / "results.csv").query("design == 'all'").set_index(["family", "metric"])
    for key, label in [("parent", "Frozen"), ("warm", "Warm start"), ("cold", "Cold start")]:
        values = [df.loc[(family, metric), key] for metric in METRICS for family in FAMILIES]
        np.testing.assert_allclose(values, rows[label], atol=5.001e-9 + atol, rtol=0)
    print("Checked the six scores for each new figure row against the Quarto plot inputs.")
    print(pd.read_csv(folder / "standardized-att-rmse.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", nargs="?", type=Path)
    p.add_argument("--atol", type=float, default=0, help="additional tolerance in outcome units")
    args = p.parse_args()
    smoke()
    if args.directory:
        check(args.directory, args.atol)
