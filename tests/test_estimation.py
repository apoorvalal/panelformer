"""Counterfactual and ATT checks using the same architecture at small width."""

import os

import numpy as np
import pytest
import torch

from panelformer import PanelFormer, estimate_att
from panelformer._network import CONFIG
from panelformer.model import MODEL_ID


@pytest.fixture()
def net(monkeypatch):
    tiny = dict(
        CONFIG,
        embedding_size=16,
        mlp_hidden_size=24,
        num_attention_heads=2,
        num_layers=2,
        num_cls=2,
    )
    monkeypatch.setattr("panelformer.model.CONFIG", tiny)
    return PanelFormer.from_scratch(device="cpu")


def example():
    y = np.array(
        [
            [10, 11, 12, 16, 17, 18],
            [6, 7, 8, 9, 10, 13],
            [4, 5, 6, 7, 8, 9],
            [7, 8, 9, 10, 11, 12],
        ],
        dtype=float,
    )
    w = np.arange(6) >= np.array([3, 5, 6, 6])[:, None]
    return y, w


def test_counterfactual_is_invariant(net):
    y, w = example()
    original = y.copy()
    a = estimate_att(y, w, model=net)
    delta = np.zeros_like(y)
    delta[w] = [2, 3, 1, 6]
    b = net.estimate_att(y + delta, w)
    np.testing.assert_array_equal(a.counterfactual, b.counterfactual)
    np.testing.assert_array_equal(a.counterfactual[~w], y[~w])
    np.testing.assert_array_equal(
        net.impute(np.where(w, np.nan, y), w), a.counterfactual
    )
    np.testing.assert_array_equal(y, original)
    assert np.isnan(a.effects[~w]).all() and a.n_treated == 4
    assert b.att - a.att == pytest.approx(3.0)


def test_gaps_and_empty_dates(net):
    y, w = example()
    y[1, 5] = np.nan  # A genuinely missing treated outcome
    y[2:, 5] = np.nan  # No observed donors at date six
    y[2, 0] = np.nan
    r = net.estimate_att(y, w)
    assert r.n_treated == 3
    assert np.isfinite(r.counterfactual[w]).all()
    assert np.isnan(r.effects[1, 5]) and np.isnan(r.counterfactual[2, 0])
    assert r.att == pytest.approx(np.mean(y[0, 3:] - r.counterfactual[0, 3:]))


def test_tiling_does_not_change_the_panel(net):
    y, w = example()
    a = net.impute(y, w, tile_size=6)
    b = net.impute(y, w, tile_size=500)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        net.impute(y * 2 + 7, w), 2 * b + 7, rtol=1e-5, atol=1e-5
    )


def test_reject_invalid_input(net):
    y, w = example()
    for bad in [w.T, w * 2, w * np.nan, np.ones_like(w), np.zeros_like(w)]:
        with pytest.raises(ValueError):
            net.estimate_att(y, bad)
    with pytest.raises(ValueError, match="recorded treated"):
        net.estimate_att(np.where(w, np.nan, y), w)


def test_save_load_and_tampering(net, tmp_path):
    y, w = example()
    net.save_pretrained(tmp_path)
    restored = PanelFormer.from_pretrained(tmp_path, device="cpu")
    np.testing.assert_array_equal(net.impute(y, w), restored.impute(y, w))
    with (tmp_path / "model.safetensors").open("ab") as handle:
        handle.write(b"corrupted")
    with pytest.raises(ValueError, match="match"):
        PanelFormer.from_pretrained(tmp_path)


def test_local_initialization_does_not_change_random_stream(net):
    state = torch.random.get_rng_state()
    other = PanelFormer.from_scratch(seed=7201, device="cpu")
    assert torch.equal(state, torch.random.get_rng_state())
    for a, b in zip(net.network.parameters(), other.network.parameters(), strict=True):
        assert torch.equal(a, b)


@pytest.mark.skipif(
    not os.environ.get("PANELFORMER_CHECKPOINT"),
    reason="set PANELFORMER_CHECKPOINT to a local path or 'hub' for real weights",
)
def test_published_att():
    path = os.environ["PANELFORMER_CHECKPOINT"]
    model = PanelFormer.from_pretrained(
        MODEL_ID if path == "hub" else path, device="cpu"
    )
    r = model.estimate_att(*example())
    assert r.n_treated == 4
    assert r.att == pytest.approx(3.53250, abs=1e-4)
