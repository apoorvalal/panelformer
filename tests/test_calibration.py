"""Tests use only small local NumPy panels."""

import numpy as np
import pytest

from panelformer.calibration import SeedPanel


def _staggered():
    rng = np.random.default_rng(45)
    y = rng.normal(size=(24, 16))
    w = np.zeros_like(y, dtype=bool)
    w[:4, 8:] = True
    w[4:9, 12:] = True
    return y, w


def test_example():
    y = np.random.default_rng(1).normal(size=(20, 15))
    treatment = np.zeros_like(y, dtype=bool)
    treatment[:4, 8:] = True
    generator = SeedPanel.fit(y, treatment)
    y0, w = generator.sample(seed=7)
    assert y0.shape == y.shape
    assert w.dtype == bool
    np.testing.assert_array_equal(w, treatment)
    assert np.isfinite(y0).all()


def test_hidden_perturbation_and_missing_observations():
    y, w = _staggered()
    y[2, 3] = np.nan
    y[:, 11] = np.nan  # Missing for every untreated donor on this date.
    before = y.copy()
    generator = SeedPanel.fit(y, w)
    np.testing.assert_array_equal(y, before)
    expected, masks = generator.batch(seed=7201, step=2)
    assert np.isfinite(expected).all()
    assert np.isin(expected, y[~w]).all()
    for hidden in (1e300, -1e300, np.nan, np.inf, -np.inf):
        y[w] = hidden
        simulated, treatment = SeedPanel.fit(y, w.astype(int)).batch(7201, 2)
        np.testing.assert_array_equal(simulated, expected)
        np.testing.assert_array_equal(treatment, masks)
    # The generator must own its fitted state.
    y[:] = -100
    w[:] = True
    simulated, treatment = generator.batch(7201, 2)
    np.testing.assert_array_equal(simulated, expected)
    np.testing.assert_array_equal(treatment, masks)


def test_batches_are_reproducible_and_random_access():
    y, w = _staggered()
    sim = SeedPanel.fit(y, w)
    batch, mask = sim.batch(7201, 7)
    assert batch.shape == mask.shape == (4, *y.shape)
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, np.broadcast_to(w, mask.shape))
    other = sim.batch(7202, 7)[0]
    prior = sim.batch(7201, 6)[0]
    assert len(np.unique(np.concatenate([batch, other, prior]), axis=0)) == 12
    np.testing.assert_array_equal(batch, sim.batch(7201, 7)[0])
    np.testing.assert_array_equal(sim.sample(41)[0], sim.sample(np.int64(41))[0])
    assert not np.array_equal(sim.sample(41)[0], sim.sample(42)[0])


@pytest.mark.parametrize("family", ["binary", "counts", "fraction", "constant"])
def test_support_and_visible_distribution(family):
    y, w = _staggered()
    y = {
        "binary": y > 0.5,
        "counts": np.floor(np.exp(y)),
        "fraction": 1 / (1 + np.exp(-y)),
        "constant": np.full(y.shape, -8),
    }[family]
    generated, mask = SeedPanel.fit(y, w).sample(9)
    np.testing.assert_array_equal(np.sort(generated[~mask]), np.sort(y[~w]))
    assert np.isin(generated[mask], y[~w]).all()


def test_cohort_levels_and_shared_trend():
    rng = np.random.default_rng(11)
    y = rng.normal(scale=0.08, size=(40, 32)) + np.linspace(-1.5, 1.5, 32)
    y += rng.normal(scale=0.3, size=(40, 1))
    y[:10] += 2
    w = np.zeros_like(y, bool)
    w[:10, 18:] = True
    y[w] = np.nan
    for panel in SeedPanel.fit(y, w).batch(7201, 0)[0]:
        assert panel[:10, :18].mean() - panel[10:, :18].mean() > 1
        assert panel[:, -4:].mean() - panel[:, :4].mean() > 1.5
        assert np.corrcoef(panel).mean() > 0.7


def test_cohorts_with_opposite_factor_loadings():
    y = np.random.default_rng(8).normal(scale=0.1, size=(48, 60))
    shock = np.sin(np.linspace(0, 5 * np.pi, 60))
    y[:24] += shock
    y[24:] -= shock
    w = np.zeros_like(y, bool)
    w[:24, 40:] = True
    panels, _ = SeedPanel.fit(y, w).batch(7201, 0)
    for panel in panels:
        assert np.corrcoef(panel[:24].mean(0), panel[24:].mean(0))[0, 1] < -0.5


@pytest.mark.parametrize("rho", [-0.7, 0.7])
def test_serial_dependence(rho):
    y = np.random.default_rng(41).normal(size=(64, 75))
    for j in range(1, y.shape[1]):
        y[:, j] += rho * y[:, j - 1]
    w = np.zeros_like(y, bool)
    w[:12, 45:] = True
    panels, _ = SeedPanel.fit(y, w).batch(7201, 0)
    lag = np.corrcoef(panels[:, :, 1:].ravel(), panels[:, :, :-1].ravel())[0, 1]
    assert abs(lag - rho) < 0.2


def test_invalid_inputs():
    y, w = _staggered()
    for bad_y, bad_w in (
        (y.ravel(), w.ravel()),
        (y, w[:-1]),
        (y[:0], w[:0]),
        (y, np.zeros_like(w)),
        (y, np.broadcast_to(w[0], w.shape)),
        (y, np.where(w, np.nan, 0.0)),
        (y, np.where(w, 2, 0)),
        (y, np.roll(w, 1, axis=1)),
        (y, np.roll(w, -7, axis=1)),
        (np.where(w, 0, np.inf), w),
        (np.where(w, 0, np.nan), w),
    ):
        with pytest.raises(ValueError):
            SeedPanel.fit(bad_y, bad_w)
    y[1, :8] = np.nan
    with pytest.raises(ValueError, match="pre-period"):
        SeedPanel.fit(y, w)


@pytest.mark.parametrize("value", [-1, 0.5, False, None])
def test_seed_and_step_validation(value):
    sim = SeedPanel.fit(*_staggered())
    with pytest.raises((TypeError, ValueError), match="seed"):
        sim.sample(value)
    with pytest.raises((TypeError, ValueError), match="step"):
        sim.batch(7201, value)
