"""Reconstruct Appendix A with a private bank, paired weights and training logs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / sub / "panel-ablation-plan")
                for sub in ("full-grid", "wombat")]
import observed_did
from revision_test import bank

SEEDS = (7201, 7202, 7203)
EPOCHS = (1, 2, 5, 10, 25, 50)
STARTS = {"warm": "TabImpute", "cold": "scratch"}
FAMILIES = ("continuous", "binary", "count", "fraction")
CHECKS = json.loads((HERE / "checkpoints.json").read_text())


def synthetic_plan():
    order = np.random.default_rng(921252).permutation(500)
    return [(idx, int(k % 4), SEEDS[k % 3]) for idx, k in enumerate(order)]


def validation_plan(records):
    rng = np.random.default_rng(20261225)
    index = {(r["paper"], r["rep"]): r for r in records}
    papers = sorted({p for p, _ in index})
    assert len(index) == len(records) == 250 and len(papers) == 25
    assert len({r["source"] for r in records}) == 21
    for j, p in enumerate(papers):
        conditions = [0, 1]
        for k in range(4):
            c = (j+k) % 2
            conditions.extend([2+4*k+c, 2+4*k+2+1-c])
        reps = rng.permutation(10)
        for slot, i in enumerate(conditions):
            yield index[p, int(reps[slot])], i, SEEDS[(j+slot) % 3]


def validation(data):
    records = json.loads((data / "validation-lock.json").read_text())
    for r, i, seed in validation_plan(records):
        path = data / "validation" / r["paper"] / f"{r['rep']}.npz"
        y, masks, placebo, actual, sd = bank.load(dict(r, path=path))
        assert hashlib.sha256(masks.tobytes()).hexdigest() == r["mask_hash"]
        yield seed, r["source"], r["paper"], "pooled", y, masks[i], sd, placebo[i], actual


def synthetic(data):
    from draw_simulations import panels, BANK
    path = data / "holdout.npz"
    if bank.sha(path) != BANK:
        raise ValueError("Synthetic draw bank hash mismatch")
    plan = synthetic_plan()
    names = dict(zip(("continuous", "binary", "poisson", "beta"), FAMILIES))
    with np.load(path, allow_pickle=False) as src:
        t0 = [json.loads(m)["t0"] for m in src["metadata"][::4]]
    for idx, family, y, masks in panels(path):
        _, i, seed = plan[idx]
        mask = masks[i]
        first = np.where(mask.any(1), mask.argmax(1), -1)
        yield seed, idx, idx, names[family], y, mask, y[:, :t0[idx]].std(), first, np.zeros_like(mask)


def measure(case, model=None, tile=32768):
    seed, source, paper, family, y, mask, sd, first, actual = case
    visible = np.where(mask, np.nan, y)
    if model is None:
        pred, _ = observed_did.predict(visible, mask, first, actual)
    else:
        pred = model.impute(visible, mask, tile_size=tile)[mask]
    assert sd > 0 and mask.any() and np.isfinite(pred).all()
    err = (y[mask] - pred) / sd
    return dict(seed=seed, source=source, paper=paper, family=family,
                att_sq=err.mean()**2, cell_mse=np.mean(err**2))


def aggregate(rows, sample, start, epoch):
    df = pd.DataFrame(rows)
    groups = [("pooled", df)]
    if sample == "synthetic":
        groups.extend((f, df[df.family == f]) for f in FAMILIES)
    for family, group in groups:
        by_source = group.groupby("source")[["att_sq", "cell_mse"]].mean()
        assert len(by_source) == (500 if sample == "synthetic" else 21)
        att, cell = np.sqrt(by_source.mean())
        yield dict(sample=sample, start=start, epoch=epoch, family=family, att_rmse=att, cell_rmse=cell)


def training(logs):
    fits = []
    for seed in SEEDS:
        shapes = []
        for start, label in STARTS.items():
            d = pd.read_csv(logs / f"{label}-0-{seed}.csv")
            np.testing.assert_array_equal(d.step, range(1, 12501))
            np.testing.assert_array_equal(d.panels, 4*d.step)
            np.testing.assert_allclose(d.loss, d.cell)
            shapes.append(d[["units", "periods", "panels"]])
            fits.append(d.assign(start=start, epoch=1+(d.step-1)//250))
        assert shapes[0].equals(shapes[1])
    return np.sqrt(pd.concat(fits).groupby(["start", "epoch"])[["att", "cell"]].mean())


def load(weights, start, seed, epoch, device, rerun=False):
    import torch
    from panelformer import PanelFormer
    path = weights / f"{STARTS[start]}-0-{seed}-{1000*epoch}.pt"
    if not rerun and bank.sha(path) != CHECKS[path.name]:
        raise ValueError(f"Expected the original mixed checkpoint {path.name}")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    return PanelFormer._from_state(state, device=device, training_info={"start": start, "seed": seed})


def validation_change(changes):
    """Descriptive check in the paragraph following Figure 3."""
    d = pd.DataFrame(changes)
    by_paper = d.groupby(["paper", "epoch"]).att_sq.mean().unstack()
    drop = (by_paper[10] - by_paper[5]).nlargest(2).index
    other = d[~d.paper.isin(drop)]
    print("Other 23 studies, epochs 5 and 10",
          np.sqrt(other.groupby(["epoch", "source"]).att_sq.mean().groupby(level=0).mean()).tolist())


def score(sample, args):
    data = args.data
    cases = list((synthetic if sample == "synthetic" else validation)(data))
    assert len(cases) == (2000 if sample == "synthetic" else 250)
    results = list(aggregate([measure(c) for c in cases], sample, "did", 0))
    if not args.did_only:
        changes = []
        for epoch in EPOCHS:
            for start in STARTS:
                rows = []
                for seed in SEEDS:
                    model = load(data / "weights", start, seed, epoch, args.device, args.rerun)
                    tile = 24576 if args.device == "xpu" else 32768
                    rows.extend(measure(c, model, tile) for c in cases if c[0] == seed)
                    del model
                assert len(rows) == len(cases)
                if sample == "published" and start == "warm" and epoch in (5, 10):
                    changes.extend(dict(r, epoch=epoch) for r in rows)
                results.extend(aggregate(rows, sample, start, epoch))
                print(sample, start, epoch, flush=True)
        if changes:
            validation_change(changes)
    return pd.DataFrame(results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", choices=("training", "synthetic", "published"))
    p.add_argument("data", type=Path, help="private bank directory (see README)")
    p.add_argument("--device", choices=("cpu", "cuda", "xpu"), default="cuda")
    p.add_argument("--did-only", action="store_true", help="compute the dashed references without weights")
    p.add_argument("--rerun", action="store_true", help="accept newly trained checkpoints in place of archived states")
    args = p.parse_args()
    if args.sample == "training":
        if args.did_only:
            p.error("DiD is an evaluation reference")
        frame = training(args.data / "logs").reset_index()
    else:
        frame = score(args.sample, args)
    target = args.data / (args.sample + ("-did" if args.did_only else "") + ".csv")
    frame.to_csv(target, index=False)
    print(target, frame.round(6).to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
