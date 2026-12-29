"""Refit the 78M models for the outcome ablation and learning curves."""
import argparse
import os
from pathlib import Path
import shutil

from panelformer.curriculum import continuous_batch
from panelformer.training import train


class Continuous:
    batch = staticmethod(continuous_batch)


def export(dest, data, start, seed):
    """Export mixed-fit tensors in the naming convention of Appendices A and F."""
    from safetensors.torch import load_file
    import torch

    name = f"{'TabImpute' if start == 'warm' else 'scratch'}-0-{seed}"
    for folder in ("weights", "logs"):
        (data / folder).mkdir(exist_ok=True)
    for epoch in (1, 2, 5, 10, 25, 50):
        source = dest / f"epoch-{epoch}" / "model.safetensors"
        target = data / "weights" / f"{name}-{1000*epoch}.pt"
        with target.open("xb") as f:
            torch.save(load_file(source, device="cpu"), f)
    with (data / "logs" / f"{name}.csv").open("xb") as f:
        with (dest / "training.csv").open("rb") as source:
            shutil.copyfileobj(source, f)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="private root outside the checkout")
    p.add_argument("model", choices=["continuous", "warm", "cold"])
    p.add_argument("--seed", type=int, choices=[7201, 7202, 7203], default=7201)
    p.add_argument("--device", choices=["cuda", "cpu", "xpu"], required=True)
    p.add_argument("--export", action="store_true", help="also write raw states for Appendices A and F")
    args = p.parse_args()
    if args.model == "continuous" and args.export:
        p.error("Only mixed models enter the learning and Saha curves.")
    root = args.data / "fits" / f"{args.model}-{args.seed}"
    train(output_dir=root, start="cold" if args.model == "cold" else "warm",
          generator=Continuous() if args.model == "continuous" else None, device=args.device,
          seed=args.seed, epochs=50, steps_per_epoch=250, att_weight=0,
          save_epochs=(1, 2, 5, 10, 25, 50))
    if args.export:
        export(root, args.data, args.model, args.seed)
