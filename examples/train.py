"""Run either initialization from the paper on a paired stream of synthetic panels."""

from argparse import ArgumentParser
from pathlib import Path

from panelformer.training import train


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("start", choices=["warm", "cold"])
    parser.add_argument("--seed", type=int, default=7201)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--max-steps", type=int, help="Stop after this many updates")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    args = parser.parse_args()
    target = args.output or Path("runs") / f"{args.start}-{args.seed}"
    model = train(
        start=args.start,
        output_dir=target,
        seed=args.seed,
        epochs=args.epochs,
        max_steps=args.max_steps,
        device=args.device,
    )
    print(f"Saved {model.training_info['steps']} updates to {target}")


if __name__ == "__main__":
    main()
