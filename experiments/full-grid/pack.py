"""Make a minimal private replication input directory from the locked archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "panel-ablation-plan"))
from revision_test import bank


def pack(archive, dest):
    # Layout of the files authenticated by the paper's lock. Never serialize
    # the original unit labels, file paths, row keys or unused archive fields.
    bank.WORK = archive / "panel-ablation-plan/work"
    bank.D = bank.WORK / "revision-test"
    bank.HUB = archive / "panel-prior/huber100"
    digests = json.loads((HERE / "provenance.json").read_text())["masks_and_provenance"]
    dest.mkdir(parents=True, exist_ok=False)
    for split in ("validation", "test", "prior"):
        name = f"{split}-lock.json"
        if bank.sha(bank.D / name) != digests[name]:
            raise ValueError(f"Original {name} changed")
        records = []
        for r in bank.data_for(split):
            y, masks, placebo, actual, sd = bank.load(r)
            if hashlib.sha256(masks.tobytes()).hexdigest() != r["mask_hash"]:
                raise ValueError("Unexpected masks")
            target = dest / split / r["paper"] / f"{r['rep']}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, y=y, masks=masks, placebo=placebo, actual=actual, sd=sd)
            item = {k: r[k] for k in ("paper","source","rep","idx","bank","n","t","t0","mask_hash")}
            item["sha"] = bank.sha(target)
            records.append(item)
        bank.put(dest / name, records)
        print(name, len(records), bank.sha(dest / name), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dest", type=Path, help="new private directory outside the repository")
    args = parser.parse_args()
    if args.dest.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Keep study data outside the checkout")
    pack(args.archive.resolve(), args.dest.resolve())
