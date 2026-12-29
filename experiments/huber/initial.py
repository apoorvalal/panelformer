"""Export the public warm model or a portable width fit into a new Huber workspace."""
import argparse
import hashlib
import os
from pathlib import Path

import torch


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="working directory created by full-grid/prepare.py")
    parser.add_argument("width", type=int, choices=(768,192,384,1248))
    parser.add_argument("--checkpoint", type=Path, help="step-12500.pt for a cold width")
    a = parser.parse_args()
    root = a.run.resolve() / "panel-ablation-plan"
    if not (root / "replicate.py").exists() or root.is_relative_to(Path(__file__).resolve().parents[2]):
        parser.error("Use the prepared private workspace outside the checkout")
    if a.width == 768:
        if a.checkpoint is not None:
            parser.error("The 78M starting point is the public warm fit.")
        from panelformer import PanelFormer
        state = PanelFormer.from_pretrained(device="cpu").network.state_dict()
        target = root / "work/links/weights/TabImpute-0-7201-50000.pt"
    else:
        if a.checkpoint is None:
            parser.error("Provide the epoch-50 Wombat state via --checkpoint.")
        saved = torch.load(a.checkpoint, map_location="cpu", mmap=True, weights_only=True)
        if (saved["width"], saved["seed"], saved["step"], saved["arm"]) != (a.width,7201,12500,"fresh"):
            parser.error("Expected matching width, seed 7201, epoch 50 and a fresh stream.")
        state = saved["model"]
        folder = "large" if a.width == 1248 else "grid"
        target = root / "work/wombat" / folder / "weights" / f"w{a.width}-s7201-50000.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as f:
        torch.save(state, f)
    with target.open("rb") as f:
        print(hashlib.file_digest(f, "sha256").hexdigest())


if __name__ == "__main__":
    main()
