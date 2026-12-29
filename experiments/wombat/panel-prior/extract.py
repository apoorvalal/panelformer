"""Export only pooled curriculum results. Standard library, no GPU or panel access."""
import argparse
import csv
import hashlib
import io
import json
from math import isclose
from pathlib import Path

BASE = Path(__file__).resolve().parent
TARGET = BASE.parent / "aggregates" / "curriculum.csv"
SAMPLES = {"original": ("original25", 21)}
WIDTHS = [192, 768]
ARMS = ["dependence", "fitted"]
SEEDS = [7201, 7202]
HEADER = "sample,width,arm,seeds,blocks,change_pct,lo,hi".split(",")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def extract(axis):
    scores = {(r["sample"], int(r["width"]), r["arm"], int(r["seed"])): r
              for r in load(axis / "summary/scores.csv") if r["sample"] in SAMPLES}
    comparisons = {(r["sample"], r["contrast"]): r
                   for r in load(axis / "summary/contrasts.csv")
                   if r["sample"] in SAMPLES and r["seed"] == "0"}
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    for sample, (name, n) in SAMPLES.items():
        for w in WIDTHS:
            ref = float(scores[sample, w, "old", 0]["att"])
            for arm in ARMS:
                pooled = scores[sample, w, arm, 0]
                assert int(pooled["blocks"]) == n
                for col in ("att", "cell"):
                    mse = sum(float(scores[sample, w, arm, s][col])**2 for s in SEEDS)/len(SEEDS)
                    assert isclose(float(pooled[col])**2, mse, rel_tol=1e-11)
                pct = lo = hi = 0.0
                if arm != "old":
                    c = comparisons[sample, f"{w}_{arm}_vs_old"]
                    pct, lo, hi = (float(c[k]) for k in ("pct", "lo", "hi"))
                    assert isclose(100 * (float(pooled["att"]) / ref - 1), pct, abs_tol=1e-10)
                    assert lo <= hi
                writer.writerow([name, w, arm, "+".join(map(str, SEEDS)), n,
                                 pct, lo, hi])
    return buffer.getvalue().encode()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--axis", type=Path, help="Original private axis/ directory")
    cli.add_argument("--output", type=Path, default=TARGET)
    args = cli.parse_args()
    manifest = json.loads((BASE / "provenance.json").read_text())
    if args.axis:
        for name, digest in manifest["inputs_sha256"].items():
            if sha(args.axis / name) != digest:
                raise ValueError(f"Source mismatch: {name}")
        out = extract(args.axis)
        if hashlib.sha256(out).hexdigest() != manifest["output_sha256"]:
            raise ValueError("Unexpected aggregate output")
        args.output.write_bytes(out)
    if sha(args.output) != manifest["output_sha256"]:
        raise ValueError("Aggregate checksum mismatch")
    rows = load(args.output)
    assert len(rows) == 4
    print("Verified four calibration contrasts on validation.")


if __name__ == "__main__":
    main()
