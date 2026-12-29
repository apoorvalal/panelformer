"""Generated fixtures only. These checks are separate from the frozen protocol."""
import numpy as np

import cold_data
import draw_simulations
import retry_synth


def test_generated_draw(tmp_path):
    path = tmp_path / "small.npz"
    cold_data.write_eval(path, 1234, 1)
    cold_data.load_eval(path, seed=1234, count=1)
    draws = list(draw_simulations.panels(path, count=1, seed=1234))
    assert [x[1] for x in draws] == ["continuous", "binary", "poisson", "beta"]
    for idx, _, y, masks in draws:
        assert idx == 0 and np.isfinite(y).all()
        assert masks.dtype == bool and masks.shape == (4, *y.shape)
        np.testing.assert_array_equal(masks, draws[0][-1])


def test_certified_simplex_tie(monkeypatch):
    # Identical histories must receive equal weight even when only one
    # appears in the sparse feasible solution returned by the first solver.
    histories = np.array([[0., 1.], [0., 1.], [2., 1.]])
    basis = retry_synth.basis_with_duplicates(histories)
    index = np.array([0, 2])
    weight = np.array([.6, .4])
    default = retry_synth.certified(basis, index, weight)

    def failed_solve(*args):
        raise ArithmeticError("Fixture requests the LP certificate")

    monkeypatch.setattr(retry_synth, "old", failed_solve)
    fallback = retry_synth.certified(basis, index, weight)
    np.testing.assert_allclose(fallback, [.3, .3, .4], atol=1e-12)
    np.testing.assert_allclose(fallback, default, atol=1e-12)
    np.testing.assert_allclose(fallback @ histories, weight @ histories[index], atol=1e-12)
