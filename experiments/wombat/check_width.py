"""Check the Wombat archive without private panels, predictions, weights or GPUs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "width-config"
SIZES = {48: 766976, 192: 6342944, 384: 21454496, 768: 77998496, 1248: 198030176}


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check(count):
    if not __debug__:
        raise RuntimeError("Run without Python optimization so checks are enabled.")
    info = load(HERE / "width-provenance.json")
    for name, pair in info["archive_files"].items():
        path = HERE / name
        assert digest(path) == pair["archive_sha256"], path
        compile(path.read_text(), name, "exec")
    for name, expected in info["config_sha256"].items():
        assert digest(CONFIG / name) == expected, name

    grid = load(CONFIG / "grid.json")
    large = load(CONFIG / "large.json")
    assert large["parent"] == digest(CONFIG / "grid.json")
    assert large["driver"] == digest(HERE / "panel-ablation-plan/wombat_scale.py")
    assert grid["links"] == large["links"] == digest(CONFIG / "links.json")
    assert grid["files"] == large["files"]
    for name, expected in grid["files"].items():
        # The historical manifests describe the training source. The first
        # loop checks the archived bytes, including the portable key lookup.
        pair = info["archive_files"]["panel-ablation-plan/" + name]
        assert pair["original_sha256"] == expected, name
    configs = {r["embedding_size"]: r for r in grid["configs"] + large["configs"]}
    assert grid["steps"] * grid["panels_per_update"] == 50000
    assert grid["seeds"] == [7201, 7202, 7203]
    runs = load(CONFIG / "fits.json")
    fits = {(r["width"], r["seed"]): r for r in runs}
    expected = {(w, s) for w in SIZES for s in grid["seeds"] if (w, s) != (1248, 7203)}
    assert len(runs) == len(fits) and set(fits) == expected
    continuations = load(CONFIG / "continuations.json")
    assert len(continuations) == 4
    assert {(r["arm"], r["origin"]["width"]) for r in continuations} == {
        ("fresh", 192), ("fresh", 768), ("fresh", 1248), ("replay", 192)
    }
    streams, origins = {}, {}
    for run in continuations:
        original = run["origin"]
        width, seed = original["width"], original["seed"]
        assert seed == 7201 and original == origins.setdefault(width, original)
        fit = fits[width, seed]
        assert original["weights"] == fit["state_dict_sha256"]
        assert isclose(original["lr"], fit["peak_lr"] * 0.05, rel_tol=1e-12)
        assert original["previous_step"] == 12500
        trainer = "train198.py" if width == 1248 else "train.py"
        assert run["script"] == digest(HERE / "wombat-long" / trainer)
        fresh = run["arm"] == "fresh"
        assert run["first_task"] == (50000 if fresh else 0)
        rows = run["checkpoints"]
        assert [r["epoch"] for r in rows] == ([60, 70, 80, 90, 100] if fresh else [60])
        for row in rows:
            if width==1248:
                expected_device = None if row["epoch"] in (80,90) else "cuda"
                assert row["scoring_device"] == expected_device
            key = run["arm"], row["epoch"]
            assert row["step"] == row["epoch"] * 250
            assert row["next_batch"] == row["step"] - (0 if fresh else 12500)
            assert row["stream_hash"] == streams.setdefault(key, row["stream_hash"])
    assert streams["fresh", 60] != streams["replay", 60]
    print("Source hashes and schedules verified for 14 fits and 16 continuation checkpoints.")
    if count:
        import torch
        from panelformer._network import Network

        # Keep tensors on the metadata device. No weights are loaded or evaluated.
        with torch.device("meta"):
            for width, target in SIZES.items():
                model = Network(configs[width])
                total = sum(p.numel() for p in model.parameters())
                assert total == target, (width, total, target)
                print(f"Width {width:4d}    {total:>11,} parameters")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--models", action="store_true", help="also count parameters with PanelFormer")
    check(cli.parse_args().models)
