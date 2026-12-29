"""Regenerate and verify the synthetic evaluation inputs without model or empirical files."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import cold_data
from link_data import FAMILIES, transform
from link_synthetic import N, SEED

# Digests from the paired IFE archive and the original 8,000-task solver run.
BANK = "69a85cccccdb167e1d364e65a0f9aea8e5bae74d2039fc63e1fad8e1ea982828"
LINKED = "23d687ca3d56f0f3c8fbea7606faaf20ada5ba58e97733572fb45f1e6021a2c7"


def panels(path, count=N, seed=SEED):
    """Each tuple contains a panel index, a family, an untreated matrix and its four masks."""
    with np.load(path, allow_pickle=False) as bank:
        info = [json.loads(item) for item in bank["metadata"]]
        if len(info) != count * 4:
            raise ValueError("Expected four masks per latent panel")
        for idx in range(count):
            offset = idx * 4
            latent = bank[f"y{offset}"]
            masks = np.stack([bank[f"m{offset + j}"] for j in range(4)])
            for family in FAMILIES:
                y = transform(latent, info[offset]["t0"], family, seed, idx)
                yield idx, family, y, masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path, help="new or existing holdout.npz")
    path = parser.parse_args().bank
    if not path.exists():
        cold_data.write_eval(path, SEED, N)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != BANK:
            raise ValueError("Latent panel bank mismatch")
    cold_data.load_eval(path, SEED, N)
    linked = hashlib.sha256()
    for idx, family, y, masks in panels(path):
        linked.update(y.tobytes())
    if linked.hexdigest() != LINKED:
        raise ValueError("Transformed outcome mismatch")
    print(f"Verified {N} latent panels and {N * 4 * len(FAMILIES)} linked assignments.")


if __name__ == "__main__":
    main()
