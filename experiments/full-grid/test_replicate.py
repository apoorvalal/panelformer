"""Generated panels only. No weights or published-study data required."""
import numpy as np

import replicate as rep


def fixture():
    y = np.random.default_rng(151).normal(size=(18, 12))
    starts = np.full((4, len(y)), -1)
    starts[:, :4] = 8
    starts[1::2, 2:4] = 9
    masks = (starts[..., None] >= 0) & (np.arange(y.shape[1]) >= starts[..., None])
    return y, starts, masks


def test_paired_methods():
    y, starts, masks = fixture()
    raw = rep.balanced_scores(0, y, masks, 8)
    for method in rep.report.MODELS:
        if method in rep.networks.CHECKPOINTS:
            continue
        sim = rep.simulation_rows(method, None, 0, "continuous", y, masks, 8, raw)
        assert len(sim) == 4
        r = dict(bank=1, idx=0, rep=0, paper="example", t0=8)
        y1 = y.copy()
        y1[9, 0] = np.nan
        real = rep.conventional(method, y1, masks, starts, np.zeros_like(y, bool),
                                np.nanstd(y1[:, :8]), r)
        rep.networks.validate(real, masks.sum((1, 2)))


def test_scoring_sees_no_target():
    y, _, masks = fixture()

    class Net:
        def predict(self, panels, targets, batch):
            assert all(np.isnan(p[m]).all() for p, m in zip(panels, targets, strict=True))
            return [np.nan_to_num(p) for p in panels]

    rows = rep.simulation_rows("warm", Net(), 0, "continuous", y, masks, 8)
    for r, m in zip(rows, masks, strict=True):
        np.testing.assert_allclose(r["att"], y[m].mean() / y[:, :8].std())
