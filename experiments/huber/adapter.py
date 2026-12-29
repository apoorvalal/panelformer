"""Adapt the archived training imports to the network in this distribution."""
import sys
import types
from pathlib import Path
import numpy as np
import torch
import panelformer
from panelformer._network import Network, CONFIG, apply_rotary


def bucket_means(device):
    p = Path(panelformer.__file__).with_name("bucket_means.npy")
    return torch.from_numpy(np.load(p, allow_pickle=False)).to(device)


# Only the obsolete engine.load() entry point uses the original HF wrapper.
# Continue from raw model states. All eight blocks and their names are unchanged.
compat = types.ModuleType("matrixformer")
compat.MatrixFormerImpute = None
compat.FrozenModel = Network
compat.apply_rotary = apply_rotary
compat.bucket_means = bucket_means
for name in ("matrixformer", "matrixformer._model", "matrixformer._inference"):
    sys.modules[name] = compat

import link_train as lt
import wombat_train as wt

wt.PARAMS[1248] = 198030176


def config(width):
    assert width in wt.PARAMS
    return dict(CONFIG, embedding_size=width, num_attention_heads=width // 48,
                mlp_hidden_size=2 * width)


wt.config = config
