"""Small CPU fixtures. Optionally compare aggregate CSVs with the paper's plot data."""
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from curves import EPOCHS, FAMILIES, HERE, bank, synthetic_plan, validation_plan, measure


def smoke():
    fake = [dict(paper=f"p{i:02d}", source=i % 21, rep=j) for i in range(25) for j in range(10)]
    tasks = list(validation_plan(fake))
    assert len({(r["paper"], r["rep"]) for r, _, _ in tasks}) == 250
    assert len({(r["paper"], *bank.SC[i][::2]) for r, i, _ in tasks}) == 250
    assert len({(r["paper"], *bank.SC[i][:2]) for r, i, _ in tasks}) == 225
    assert np.bincount([t[1] for t in synthetic_plan()]).tolist() == [125]*4

    # The donor and the adopter have parallel trends. One donor value is absent.
    y = np.array([[1., 2., 3., 4.], [2., np.nan, 4., 5.], [3., 4., 5., 6.]])
    mask = np.zeros_like(y, bool)
    mask[-1, 2:] = True
    case = (7201, 1, 1, "pooled", y, mask, 2., np.array([-1, -1, 2]), np.zeros_like(mask))
    assert measure(case)["att_sq"] == 0
    y[mask] += [2., -2.]
    result = measure(case)
    assert result["att_sq"] == 0 and result["cell_mse"] == 1
    print("Balanced assignments, donor gaps and ATT cancellation passed.")


def read_array(text, name):
    start = text.index(name + " = [")
    literal = text[text.index("[", start):text.index("\n]", start)+2]
    return ast.literal_eval(literal.replace("checkpoints", repr(list(EPOCHS))))


def check(folder, atol=0.0):
    qmd = (HERE.parents[1] / "paper/warm-start.qmd").read_text()
    train = pd.read_csv(folder / "training.csv").set_index(["start", "epoch"])
    for metric, (_, warm, cold) in zip(("att", "cell"), read_array(qmd, "training_curves"), strict=True):
        for start, expected in (("warm", warm), ("cold", cold)):
            values = train.loc[start, metric].sort_index()
            np.testing.assert_array_equal(values.index, range(1, 51))
            np.testing.assert_allclose(values, expected, rtol=0, atol=5.001e-6)

    scores = pd.concat([pd.read_csv(folder / f"{s}.csv") for s in ("synthetic", "published")])
    indexed = scores.set_index(["sample", "family", "start", "epoch"]).sort_index()

    def test(row, sample, metric, family):
        epochs, warm, cold, did = row
        for start, expected in (("warm", warm), ("cold", cold), ("did", [did])):
            values = indexed.loc[(sample, family, start), metric]
            np.testing.assert_array_equal(values.index, [0] if start == "did" else epochs)
            np.testing.assert_allclose(values, expected, rtol=0, atol=5.001e-7+atol)

    rows = iter(read_array(qmd, "evaluation_curves"))
    for metric in ("att_rmse", "cell_rmse"):
        for sample in ("synthetic", "published"):
            test(next(rows), sample, metric, "pooled")
    for family, (label, *row) in zip(FAMILIES, read_array(qmd, "outcome_curves"), strict=True):
        assert label.lower() == family
        test(row, "synthetic", "att_rmse", family)
    print("Checked Figures 3–5 against the Quarto plot inputs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument("--atol", type=float, default=0, help="additional tolerance on inference RMSE")
    args = p.parse_args()
    smoke()
    if args.directory:
        check(args.directory, args.atol)
