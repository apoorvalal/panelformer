"""Original Qwen scoring kernels with data-free parity checks."""
import numpy as np


def errors(net, y, masks, sd):
    """Score a batch. Repeated assignments may share Y, never model context."""
    y = np.broadcast_to(y, masks.shape)
    scales = np.broadcast_to(sd, (len(masks),))
    if (masks.ndim != 3 or masks.dtype != np.bool_ or not masks.any(axis=(1, 2)).all()
            or not np.isfinite(y[masks]).all() or not np.isfinite(scales).all()
            or np.min(scales) <= 0):
        raise ValueError("Invalid evaluation targets or scale")
    visible = np.where(masks, np.nan, y)
    pred = np.asarray(net.predict_numpy(visible, masks.copy()))
    if pred.shape != masks.shape:
        raise ValueError(f"Expected predictions of shape {masks.shape}, got {pred.shape}")
    if not np.isfinite(pred).all():
        raise FloatingPointError(f"Non-finite panel prediction at shape {masks.shape}")
    result = []
    for truth, output, mask, scale in zip(y, pred, masks, scales):
        e = (truth[mask].astype(np.float64) - output[mask].astype(np.float64)) / scale
        att, cell = float(e.mean()), float(np.mean(e**2))
        if not np.isfinite([att, cell]).all():
            raise FloatingPointError("Non-finite score at a target cell")
        result.append(dict(att=att, cell=cell))
    return result


def assignment_scores(net, panel, budget):
    y, masks, sd = panel
    # This limit only constrains the batch dimension. Never split the panel.
    size = max(1, budget // y.size)
    return [row for i in range(0, len(masks), size)
            for row in errors(net, y, masks[i:i+size], sd)]


def self_test():
    """Small mock panels only. No archived cases or trained models are opened."""
    import scoring
    import factorial_real
    class ColumnMean:
        def predict_numpy(self, visible, masks):
            assert np.isnan(visible[masks]).all()
            return np.broadcast_to(np.nanmean(visible, axis=-2, keepdims=True), visible.shape)

        def predict(self, visible, mask):
            return self.predict_numpy(visible, mask)[mask]

    net = ColumnMean()
    y = np.arange(24, dtype=float).reshape(4, 6) + 17
    masks = np.zeros((2, *y.shape), dtype=bool)
    masks[0, 0, 3:] = masks[0, 1, 4:] = masks[1, 3, 3:] = True
    sd = y[:, :3].std()
    got = assignment_scores(net, (y, masks, sd), 12000)
    for j, mask in enumerate(masks):
        meta = dict(t0=3, scenario="test", idx=j, family="continuous", paper="IFE")
        batch = scoring._batch([(0, *scoring._panel(y, mask, meta))])
        rows = [None]
        scoring._consume([batch], np.zeros(len(batch.idx)), rows)
        np.testing.assert_allclose([got[j]["att"], got[j]["cell"]],
                                   [rows[0]["att_error"], rows[0]["cell_mse"]])
    y[0, 1] = y[2, 4] = np.nan
    panel = y, masks, np.nanstd(y[:, :3])
    expected = [factorial_real.score(net, panel, j) for j in range(2)]
    assert assignment_scores(net, panel, 1) == assignment_scores(net, panel, 12000) == expected
    class BadPrediction:
        def predict_numpy(self, visible, masks):
            return np.full_like(visible, np.nan)
    try:
        assignment_scores(BadPrediction(), panel, 12000)
    except FloatingPointError:
        pass
    else:
        raise AssertionError("Accepted non-finite predictions")
    print("Mock parity passed for synthetic and published scoring, natural gaps and batch sizes.")
