"""Load a checkpoint and impute untreated outcomes on the original panel."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file

from ._inference import _staged
from ._network import CONFIG, Network

MODEL_ID = "meanmrmustard/panelformer"
REVISION = "8de6136b1fdbade568d936f6b75268ba5427b2d6"
BASE_ID = "Tabimpute/TabImpute"
BASE_REVISION = "727574989ddebe71860141c9a8b9f6e7958e3cce"
BASE_FILE = "matrixformer/impute/best_validation_checkpoint.pth"
BASE_SHA256 = "c0ddf75274c8ff92ca5fd22c1263369ffa7e55eb7cb85fe80961b0afa101f7a9"


def _device(device):
    if str(device) != "auto":
        return torch.device(device)
    for name in ("cuda", "xpu"):
        if hasattr(torch, name) and getattr(torch, name).is_available():
            return torch.device(name)
    return torch.device("cpu")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _arrays(y, treatment):
    # Catch a common mistake when two pandas pivot tables are indexed differently.
    labeled = all(hasattr(v, "columns") and hasattr(v, "index") for v in (y, treatment))
    if labeled and not (
        y.index.equals(treatment.index) and y.columns.equals(treatment.columns)
    ):
        raise ValueError("Outcomes and treatment must have matching unit and date labels")
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(treatment)
    if y.ndim != 2 or not y.size or y.shape != w.shape:
        raise ValueError("Use equally shaped, nonempty unit-by-period matrices")
    if w.dtype.kind not in "buif" or not np.isin(w, (0, 1)).all():
        raise ValueError("Treatment must be a binary matrix with no missing values")
    if np.isinf(y).any():
        raise ValueError("Use NaN for missing outcomes, not infinity")
    w = w.astype(bool, copy=False)
    if not w.any():
        raise ValueError("No treated cells")
    if not np.isfinite(y[~w]).any():
        raise ValueError("At least one recorded untreated outcome is required")
    return y, w


@dataclass(frozen=True)
class ATTResult:
    """ATT in outcome units, imputed Y(0), and cell effects on the scored set."""

    att: float
    n_treated: int
    counterfactual: np.ndarray
    effects: np.ndarray


class PanelFormer:
    """MatrixFormer-Impute adapted to treatment masks on unit-by-period panels."""

    def __init__(self, network, *, device="auto", training_info=None):
        self.network = network.eval()
        self.training_info = dict(training_info or {})
        with files("panelformer").joinpath("bucket_means.npy").open("rb") as handle:
            self.bucket_means = torch.from_numpy(np.load(handle, allow_pickle=False))
        self.to(device)

    @property
    def device(self):
        return self.bucket_means.device

    def to(self, device):
        device = _device(device)
        self.network.to(device)
        self.bucket_means = self.bucket_means.to(device)
        return self

    @classmethod
    def _from_state(cls, state, *, device, training_info):
        with torch.device("meta"):
            network = Network(CONFIG)
        network.load_state_dict(state, strict=True, assign=True)
        return cls(network, device=device, training_info=training_info)

    @classmethod
    def from_pretrained(
        cls,
        source=MODEL_ID,
        *,
        device="auto",
        revision=None,
        cache_dir=None,
        local_files_only=False,
    ):
        """Load a saved directory or a Hugging Face model ID. The default is the warm fit."""
        if Path(source).is_dir():
            folder = Path(source)
            config = folder / "config.json"
            weights = folder / "model.safetensors"
        else:
            if isinstance(source, Path) or str(source).startswith((".", "/", "~")):
                raise FileNotFoundError(source)
            if revision is None and source == MODEL_ID:
                revision = REVISION
            options = {
                "repo_id": source,
                "cache_dir": cache_dir,
                "local_files_only": local_files_only,
            }
            config = Path(
                hf_hub_download(filename="config.json", revision=revision, **options)
            )
            # Use a single Hub snapshot even for a moving branch.
            commit = (
                config.parent.name
                if config.parent.parent.name == "snapshots"
                else revision
            )
            weights = Path(
                hf_hub_download(
                    filename="model.safetensors", revision=commit, **options
                )
            )
        meta = json.loads(config.read_text(encoding="utf-8"))
        if meta.get("model_type") != "panelformer" or meta.get("network") != CONFIG:
            raise ValueError("Expected a PanelFormer 78M checkpoint")
        if _sha256(weights) != meta["sha256"]:
            raise ValueError("Weights do not match config.json")
        return cls._from_state(
            load_file(str(weights), device="cpu"),
            device=device,
            training_info=meta["training_info"],
        )

    @classmethod
    def from_base(
        cls, path=None, *, device="auto", cache_dir=None, local_files_only=False
    ):
        """Original frozen imputation weights, before the panel curriculum."""
        if path is None:
            path = hf_hub_download(
                BASE_ID,
                BASE_FILE,
                revision=BASE_REVISION,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
            )
        elif Path(path).is_dir():
            path = Path(path) / BASE_FILE
        if _sha256(path) != BASE_SHA256:
            raise ValueError("Unexpected MatrixFormer-Impute base checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        return cls._from_state(
            state, device=device, training_info={"start": "warm", "steps": 0}
        )

    @classmethod
    def from_scratch(cls, seed=7201, *, device="auto"):
        """Untrained network with the paper's seeded CPU initialization."""
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            network = Network(CONFIG)
        return cls(
            network,
            device=device,
            training_info={"start": "cold", "seed": seed, "steps": 0},
        )

    def save_pretrained(self, path):
        """Write weights and model metadata locally. No inputs or optimizer states are saved."""
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        weights = folder / "model.safetensors"
        tmp = folder / "model.safetensors.tmp"
        tensors = {
            k: v.detach().cpu().contiguous()
            for k, v in self.network.state_dict().items()
        }
        save_file(tensors, str(tmp), metadata={"format": "pt"})
        meta = {
            "model_type": "panelformer",
            "architectures": ["PanelFormer"],
            "network": CONFIG,
            "training_info": self.training_info,
            "sha256": _sha256(tmp),
        }
        config = folder / "config.json.tmp"
        config.write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        tmp.replace(weights)
        config.replace(folder / "config.json")

    @torch.inference_mode()
    def impute(self, y, treatment, *, tile_size=16384, host_memory=None):
        """Replace all treated entries by predicted untreated means.

        Other entries, including gaps, stay as supplied. Tiles split independent
        attention problems. No unit, period or donor is dropped.
        """
        y, w = _arrays(y, treatment)
        if not isinstance(tile_size, int) or tile_size < 1:
            raise ValueError("tile_size must be a positive integer")
        visible = np.where(w, np.nan, y)
        has_data = np.isfinite(visible).any(axis=0)
        mu = np.full(y.shape[1], np.nanmean(visible))
        sd = np.full(y.shape[1], np.nanstd(visible))
        mu[has_data] = np.nanmean(visible[:, has_data], axis=0)
        sd[has_data] = np.nanstd(visible[:, has_data], axis=0)
        sd += 1e-16
        x = torch.as_tensor(
            (visible - mu) / sd, device=self.device, dtype=torch.float32
        )
        idx = np.flatnonzero(w)
        kind = self.device.type
        if host_memory is None:
            # Large residual arrays can stay on the host while layers run on the GPU.
            size = (
                np.prod(np.array(y.shape) + CONFIG["num_cls"])
                * CONFIG["embedding_size"]
                * 4
            )
            host_memory = kind != "cpu" and size > 1024**3
        amp = kind in ("cuda", "xpu") and getattr(torch, kind).is_bf16_supported()
        self.network.eval()
        with torch.autocast(kind, enabled=amp, dtype=torch.bfloat16):
            z = _staged(self.network, self.bucket_means, x, idx, tile_size, host_memory)
        cols = idx % y.shape[1]
        predictions = mu[cols] + sd[cols] * z.float().cpu().numpy()
        if not np.isfinite(predictions).all():
            raise FloatingPointError("Nonfinite predicted outcome")
        visible[w] = predictions
        return visible

    def estimate_att(self, y, treatment, **options):
        """Equally weight recorded treated unit-periods. NaN outcomes do not contribute."""
        y, w = _arrays(y, treatment)
        scored = w & np.isfinite(y)
        if not scored.any():
            raise ValueError("No recorded treated outcomes to score")
        y0 = self.impute(y, w, **options)
        effects = np.full_like(y, np.nan)
        effects[scored] = y[scored] - y0[scored]
        return ATTResult(float(effects[scored].mean()), int(scored.sum()), y0, effects)


def estimate_att(y, treatment, *, model=None, device="auto", **options):
    """Estimate the ATT in one call. For repeated use, pass a loaded model."""
    if model is None:
        _arrays(y, treatment)
        model = PanelFormer.from_pretrained(device=device)
    return model.estimate_att(y, treatment, **options)
