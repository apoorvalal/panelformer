"""CPU test using synthetic matrices and a tiny randomly initialized model."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch

from assess import network, stress, classical, error, aggregate
from fit import wt, lt, Stream, rate
from spec import START, SEED, SCHEDULE, sha, BASE, WIDTHS
from report import contrast
import banks


def main():
    torch.manual_seed(81)
    torch.set_num_threads(1)
    for width in [*WIDTHS, 768]:
        with torch.device("meta"):
            model = lt.tr.FrozenModel(wt.config(width))
        assert sum(v.numel() for v in model.parameters()) == wt.PARAMS[width]
    assert sha("schedule.csv") == SCHEDULE
    a, b = [Stream(k).batch(SEED, START) for k in ("original", "huber")]
    assert np.array_equal(a[1], b[1])
    assert np.all(np.isfinite(b[0]))
    assert np.isclose(rate(START + 100, 1e-6), 1e-6, atol=1e-12)
    assert np.isclose(rate(START + 25000, 1e-6), 1e-7, atol=1e-12)
    with TemporaryDirectory() as root:
        os.chdir(root)
        banks.BASE = Path(root)
        Path("banks").mkdir()
        data = pd.DataFrame(np.random.default_rng(99).normal(size=(14, 10)))
        meta = {"source": "A", "paper": "fixture-1"}
        assert len(banks.full(1, data, meta)["panels"]) == 10
        subsample = banks.pack(1, data, meta)["panels"]
        assert len(subsample) == 4
        with np.load(subsample[0]["path"]) as f:
            m, y, sd = f["masks"][0], f["y"], float(f["sd"])
        z = dict(meta, bank="final_balanced", rep=0, scenario=0, weight=.1)
        assert len(classical(z, y, m, sd)) == 3
        net = network("cpu", 48)
        pred = net.predict(np.where(m, np.nan, y), m)
        assert np.allclose(pred, net.predict(np.where(m, -300, y), m))
        one = error(z, y, m, sd, pred)
        two = dict(one, source="B", att=-.1)
        res = aggregate([one, two])
        assert np.isclose(res["att"] ** 2, (one["att"]**2 + .01)/2)
        assert contrast(res, res)["att_hi"] == 0.
        row = next(stress(net))
        assert row["target"] == "realized" and np.isfinite(row["att"])
        os.chdir(BASE)
    print("CPU checks passed for all four parameter counts, paired stream, masks, "
          "three baselines, redaction, shock scoring and paired aggregation.")


if __name__ == "__main__":
    main()
