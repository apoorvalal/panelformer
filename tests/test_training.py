"""CPU checks for the public training entry points without downloading weights."""

import csv
import hashlib

import numpy as np
import pytest
import torch

from panelformer import PanelFormer, training
from panelformer._network import CONFIG


@pytest.fixture
def tiny(monkeypatch):
    # Exercise the real loader, network, training loop and save format at low cost.
    config = dict(
        CONFIG,
        embedding_size=8,
        mlp_hidden_size=16,
        num_attention_heads=2,
        num_layers=1,
        num_cls=1,
    )
    monkeypatch.setattr("panelformer.model.CONFIG", config)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def test_masked_values_only_affect_labels():
    y = np.array([[[2, 3, 4], [4, 3, 9], [8, 3, 3]], np.zeros((3, 3))])
    w = np.zeros_like(y, dtype=bool)
    w[:, 0, 1:] = True
    w[:, 1, 2] = True
    x, idx, target, weight, lengths = training._batch(y, w, "cpu")
    y[w] += 100
    other = training._batch(y, w, "cpu")
    torch.testing.assert_close(x, other[0], equal_nan=True)
    assert torch.equal(torch.isnan(x.flatten()).nonzero().flatten(), idx)
    assert torch.equal(idx, other[1]) and torch.equal(weight, other[3])
    assert not torch.equal(target, other[2])
    assert lengths == [3, 3]
    np.testing.assert_allclose(target[:3], np.array([0, 1, 6]) / y[0][~w[0]].std())
    assert torch.equal(other[2][3:], torch.full((3,), 100.0))
    assert torch.isfinite(weight).all()


def test_initial_and_restart_schedules():
    lr = training._learning_rate
    assert lr(1, 1.0, 250, False) == 1 / 600
    assert lr(600, 1.0, 12_500, False) == 1.0
    assert lr(6550, 1.0, 12_500, False) == pytest.approx(0.525)
    assert lr(12_500, 1.0, 12_500, False) == 0.05
    assert lr(50, 1.0, 250, True) == 1.0
    assert lr(100, 1.0, 1250, True) == 1.0
    assert lr(250, 1.0, 250, True) == 0.1


@pytest.mark.parametrize("start,peak,chunk", [("warm", 1e-6, 1), ("cold", 3e-5, 4)])
def test_mixed_run(tiny, tmp_path, start, peak, chunk, monkeypatch):
    original = PanelFormer.from_scratch(
        seed=9 if start == "warm" else 7201, device="cpu"
    )
    path = None
    if start == "warm":
        path = tmp_path / "base.pth"
        torch.save({"model": original.network.state_dict()}, path)
        monkeypatch.setattr(
            "panelformer.model.BASE_SHA256",
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    model = training.train(
        start=start,
        output_dir=tmp_path,
        seed=7201,
        device="cpu",
        base_path=path,
        epochs=2,
        steps_per_epoch=2,
        max_steps=3,
        microbatch_size=chunk,
    )
    assert not torch.equal(
        model.network.decoder.layers[-1].bias, original.network.decoder.layers[-1].bias
    )
    assert all(p.grad is None for p in model.network.parameters())
    checkpoint = PanelFormer.from_pretrained(tmp_path / "epoch-1", device="cpu")
    assert checkpoint.training_info["steps"] == 2
    assert not (tmp_path / "epoch-2").exists()
    latest = PanelFormer.from_pretrained(tmp_path, device="cpu")
    assert latest.training_info["steps"] == 3 and latest.training_info["start"] == start
    for key, value in model.network.state_dict().items():
        assert torch.equal(latest.network.state_dict()[key], value)
    with (tmp_path / "training.csv").open() as f:
        first, _, last = csv.DictReader(f)
    assert int(last["panels"]) == 12 and float(first["lr"]) == peak / 600
    # Compare the first loss to inference in original units before any updates.
    y, w = training.mixed_batch(7201, 0)
    errors = []
    for values, mask, family in zip(y, w, training.family_order(7201, 0)):
        prediction = original.impute(values, mask)
        e = (values - prediction)[mask] / values[~mask].std()
        assert float(first["cell_" + family]) == pytest.approx(np.mean(e**2), rel=1e-5)
        errors.append(e)
    assert float(first["loss"]) == pytest.approx(
        np.mean([np.mean(e**2) for e in errors]), rel=1e-5
    )
    assert float(first["att"]) == pytest.approx(
        np.mean([e.mean() ** 2 for e in errors]), rel=1e-5
    )


def test_continuation_on_seed_panel(tiny, tmp_path, monkeypatch):
    from panelformer.calibration import SeedPanel

    y = np.random.default_rng(23).normal(size=(20, 15))
    w = np.zeros_like(y, dtype=bool)
    w[:4, 8:] = True
    y[w] = np.nan
    generator = SeedPanel.fit(y, w)
    calls = []
    original = SeedPanel.batch

    def draw(self, seed, step):
        calls.append((seed, step))
        return original(self, seed, step)

    monkeypatch.setattr(SeedPanel, "batch", draw)
    model = PanelFormer.from_scratch(device="cpu")
    model.training_info.update(
        seed=7201, start="warm", steps=12_500, panels=50_000, epochs=50, loss="cell"
    )
    same = training.continue_training(
        model,
        generator=generator,
        output_dir=tmp_path,
        max_steps=2,
        att_weight=10,
    )
    assert same is model and model.training_info["steps"] == 12_502
    assert model.training_info["epochs"] == 50 + 2 / 250
    assert model.training_info["panels"] == 50_008
    assert model.training_info["source"]["loss"] == "cell"
    assert model.training_info["loss"] == "cell+ATT"
    with (tmp_path / "training.csv").open() as f:
        first, second = csv.DictReader(f)
    assert "cell_binary" not in first
    assert float(first["lr"]) == 1e-6 / 50
    assert float(second["loss"]) == pytest.approx(
        (float(second["cell"]) + 10 * float(second["att"])) / 11
    )
    model = PanelFormer.from_pretrained(tmp_path, device="cpu")
    training.continue_training(
        model,
        seed=7202,
        generator=generator,
        output_dir=tmp_path / "next",
        max_steps=1,
        att_weight="ATT_only",
    )
    assert calls == [(7201, 12_500), (7201, 12_501), (7202, 0)]
    assert model.training_info["steps"] == 12_503
    assert model.training_info["next_step"] == 1
    assert model.training_info["loss"] == "ATT_only"
    with (tmp_path / "next" / "training.csv").open() as f:
        row = next(csv.DictReader(f))
    assert float(row["att"]) == float(row["loss"]) == model.training_info["last_loss"]
