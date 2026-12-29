"""Check Qwen source, model revisions and matched training streams without fitting."""
from argparse import ArgumentParser
from hashlib import sha1, sha256
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
SMALL, LARGE = "wombat-qwen", "wombat-qwen-large"


def read(path):
    return json.loads(path.read_text())


def verify_pins(pin, root, run):
    """Cross-check config and the digests required by each original downloader."""
    large = root.name == LARGE
    files = {v["rfilename"]: v for v in pin["siblings"]}
    assert len(files) == len(pin["siblings"]) == (10 if large else 2)
    parts = ([f"model-{i:05d}-of-00008.safetensors" for i in range(1, 9)]
             if large else ["model.safetensors"])
    for name in parts:
        entry = files[name]
        assert len(bytes.fromhex(entry["lfs"]["sha256"])) == 32 and entry["size"] > 0
    if large:
        assert len(bytes.fromhex(files["model.safetensors.index.json"]["blobId"])) == 20
    cfg_path = root / ("base/14/config.json" if large else "base/config.json")
    config = cfg_path.read_bytes()
    assert len(config) == files["config.json"]["size"]
    assert sha1(f"blob {len(config)}\0".encode() + config).hexdigest() == files["config.json"]["blobId"]
    cfg = read(cfg_path)
    assert (cfg["num_hidden_layers"], cfg["hidden_size"]) == ((40, 5120) if large else (24, 896))

    # Count the attention and FFN projections, normalization and bias terms.
    h = cfg["hidden_size"]
    d = cfg.get("head_dim", h // cfg["num_attention_heads"])
    v = d * cfg["num_key_value_heads"]
    n = cfg["num_hidden_layers"]
    norm_or_bias = 2*d if large else h + 2*v
    body = n*(2*h*(h+v) + 3*h*cfg["intermediate_size"] + 2*h + norm_or_bias) + h
    assert body == (13212482560 if large else 357898112)
    # Two input projections and normalized 64-dimensional interaction heads.
    numeric = 2*((3*64+4+3)*h + 65*(h+1)) + 2*h
    trainable = n*run["lora_rank"]*(3*h+v) if large else body
    assert trainable + numeric == run["trainable"]


def refresh_pins(pin):
    """Regenerate only the fields used by get_weights.py at the immutable revision."""
    from urllib.request import urlopen
    url = f"https://huggingface.co/api/models/{pin['id']}/revision/{pin['sha']}?blobs=true"
    with urlopen(url, timeout=60) as response:
        meta = json.load(response)
    assert (meta["id"], meta["sha"]) == (pin["id"], pin["sha"])
    files = {r["rfilename"]: r for r in meta["siblings"]}
    data = dict(id=meta["id"], sha=meta["sha"], siblings=[])
    for wanted in pin["siblings"]:
        entry = files[wanted["rfilename"]]
        record = dict(rfilename=entry["rfilename"], size=entry["size"])
        if entry["rfilename"].endswith(".safetensors"):
            record["lfs"] = {"sha256": entry["lfs"]["sha256"]}
        else:
            record["blobId"] = entry["blobId"]
        data["siblings"].append(record)
    assert data == pin, "Upstream artifact metadata changed"
    print(f"Verified upstream metadata for {pin['id']} at {pin['sha']}")


def check(hub):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the archive checks.")
    provenance = read(ROOT / "qwen-provenance.json")
    for rel, expected in provenance["files"].items():
        path = ROOT / rel
        assert sha256(path.read_bytes()).hexdigest() == expected, rel
        if path.suffix == ".py":
            compile(path.read_text(), rel, "exec")
    grid = read(ROOT / "width-config/grid.json")
    assert grid["tune"] == provenance["tune_sha256"]
    assert grid["pilot_seed"] == provenance["pilot_seed"] == 7291
    assert grid["panels_per_update"] == 4 and grid["steps"] == 12500
    assert provenance["fit_seed"] == 7201
    streams = {}
    for name, epochs in [(SMALL, 100), (LARGE, 50)]:
        run = provenance["models"][name]
        pin = read(ROOT / name / run["pin"])
        assert (pin["id"], pin["sha"]) == (run["model"], run["revision"])
        verify_pins(pin, ROOT / name, run)
        if hub:
            refresh_pins(pin)
        assert run["epochs"] == epochs
        assert [x["epoch"] for x in run["checkpoints"]] == list(range(10, epochs + 1, 10))
        for ck in run["checkpoints"]:
            epoch = ck["epoch"]
            assert ck["step"] == epoch * 250
            assert streams.setdefault(epoch, ck["stream_hash"]) == ck["stream_hash"]
            for key in ("sha", "state_sha", "stream_hash"):
                assert len(bytes.fromhex(ck[key])) == 32
    for run in read(ROOT / "width-config/continuations.json"):
        if run["arm"] == "fresh":
            for ck in run["checkpoints"]:
                assert ck["stream_hash"] == streams[ck["epoch"]]
    print("Verified Qwen source hashes, model pins, parameter counts and 15 checkpoint records.")


def mock():
    """Exercise original self tests without loading the private study registry."""
    # The archive reader indexes empirical inputs at import. Substitute only its
    # unused I/O dependencies. Both reference scoring functions run unchanged.
    old_path = sys.path[:]
    try:
        sys.path.insert(0, str(ROOT / "panel-ablation-plan"))
        with patch.dict(sys.modules, {
            "full_mf": SimpleNamespace(SEEDS=None, checkpoint=None),
            "full_observed": SimpleNamespace(D=None, SC=None, path=None, rows=None),
        }):
            import factorial_real
            import scoring
            for name in (SMALL, LARGE):
                print(name, flush=True)
                runpy.run_path(str(ROOT / name / "evaluate.py"))["self_test"]()
    finally:
        sys.path[:] = old_path


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--mock", action="store_true", help="run CPU-only scoring parity tests")
    cli.add_argument("--hub", action="store_true", help="regenerate and compare pins from Hugging Face")
    args = cli.parse_args()
    check(args.hub)
    if args.mock:
        mock()
