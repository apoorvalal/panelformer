"""Recompute the fixed comparisons without the lab's prediction caches.

Run this file in the private workspace made by prepare.py, via recipe.sh.
All case outputs stay in that workspace. One writer per method and split.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import draw_simulations as sim
import goal_bench
from revision_test import bank, classical, networks, report

MAIN = "frozen continuous warm twfe did synth mc sdid nn".split()
VERIFY = json.loads((bank.ROOT / "provenance.json").read_text())


def model_for(name, weights, device):
    """Accept original verified states, explicitly supplied refits, or the two public models."""
    from panelformer import PanelFormer
    if weights is None:
        return networks.load(name, device), networks.CHECKPOINTS[name][1]
    if weights == "public":
        from panelformer.model import BASE_REVISION, REVISION
        if name == "warm":
            model, tag = PanelFormer.from_pretrained(device=device), REVISION
        elif name == "frozen":
            model, tag = PanelFormer.from_base(device=device), BASE_REVISION
        else:
            raise ValueError("Only frozen and warm have public weights.")
    else:
        path = Path(weights).resolve(strict=True)
        if path.is_dir():
            model = PanelFormer.from_pretrained(path, device=device)
            tag = [bank.sha(path / f) for f in ("config.json", "model.safetensors")]
        else:
            import torch
            state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            model = PanelFormer._from_state(state, device=device, training_info={})
            tag = bank.sha(path)
    return networks.Predictor(model), tag


def records(split, data):
    path = data / f"{split}-lock.json"
    if bank.sha(path) not in {VERIFY[key][path.name] for key in ("masks_and_provenance", "portable_locks")}:
        raise ValueError(f"Unrecognized input manifest for {split}")
    rows = json.loads(path.read_text())
    for r in rows:
        r["path"] = data / split / r["paper"] / f"{r['rep']}.npz"
    return rows


def conventional(method, y, masks, starts, actual, sd, r):
    rows = []
    for i, m in enumerate(masks):
        row = dict(i=i, hidden=int(m.sum()))
        if method == "support":
            row.update(classical.support(y, m, starts[i], r["t0"]))
        else:
            args = (method, np.where(m, np.nan, y), m, starts[i], actual, r, i)
            try:
                pred, info = classical.estimate(*args)
            except (ArithmeticError, np.linalg.LinAlgError):
                if method != "synth":
                    raise
                from unittest.mock import patch
                import retry_synth as retry
                with patch.object(retry.synth, "_basis", retry.basis_with_duplicates), \
                     patch.object(retry.synth, "_minimum_norm", retry.certified):
                    pred, info = classical.estimate(*args)
            errors = (y[m] - pred) / sd
            row.update(info, att=float(errors.mean()), cell=float(errors @ errors / len(errors)))
        rows.append(row)
    return rows


def empirical(split, entries, method, net):
    for r in entries:
        path = bank.dest(split, method, r)
        if path.exists():
            continue
        y, masks, starts, actual, sd = bank.load(r)
        if hashlib.sha256(masks.tobytes()).hexdigest() != r["mask_hash"]:
            raise ValueError("Mask mismatch")
        if net is None:
            rows = conventional(method, y, masks, starts, actual, sd, r)
        else:
            rows = networks.errors(net, y, masks, sd)
        if method != "support":
            networks.validate(rows, masks.sum((1, 2)))
        bank.put(path, rows)


def balanced_scores(idx, y, masks, t0):
    sd = y[:, :t0].std()
    tasks = [(dict(n_hidden=int(m.sum()), pre_sd=sd), y, m, goal_bench.cv_seed(idx, j))
             for j, m in enumerate(masks)]
    return goal_bench.compute((idx, tasks))[1]


def simulation_rows(method, net, idx, family, y, masks, t0, raw=None):
    sd = y[:, :t0].std()
    if method in goal_bench.METHODS:
        # Match the balanced-panel donors and CV folds of the original simulation.
        if raw is None:
            raw = balanced_scores(idx, y, masks, t0)
        rows = [dict(i=j, hidden=int(m.sum()), att=v[method]["att_error"], cell=v[method]["cell_mse"])
                for j, (m, v) in enumerate(zip(masks, raw, strict=True))]
    elif net is not None:
        rows = networks.errors(net, y, masks, sd)
    else:
        starts = np.where(masks.any(2), masks.argmax(2), -1)
        rows = conventional(method, y, masks, starts, np.zeros_like(y, bool), sd, {})
    networks.validate(rows, masks.sum((1, 2)))
    return [dict(idx=idx, family=family, scenario=f"{family}/{name}", **r)
            for name, r in zip(goal_bench.link.SCENARIOS, rows, strict=True)]


def sim_path(method, idx):
    return bank.D / "scores/synthetic" / method / f"{idx}.json"


def synthetic(data, methods, net):
    path = networks.verify(data / "holdout.npz", sim.BANK)
    with np.load(path, allow_pickle=False) as source:
        t0 = [json.loads(s)["t0"] for s in source["metadata"][::4]]
    # goal_bench computes its three baselines jointly, so keep all requested results.
    group = len(methods) > 1
    for idx, family, y, masks in sim.panels(path):
        if all(sim_path(m, idx).exists() for m in methods):
            continue
        if family == sim.FAMILIES[0]:
            block = {m: [] for m in methods}
        raw = balanced_scores(idx, y, masks, t0[idx]) if group else None
        for m in methods:
            block[m].extend(simulation_rows(m, net, idx, family, y, masks, t0[idx], raw))
        if family == sim.FAMILIES[-1]:
            for m in methods:
                if not sim_path(m, idx).exists():
                    bank.put(sim_path(m, idx), block[m])


def summarize_simulation(methods):
    columns = ["idx", "family", "scenario", "i", "hidden"]
    data = None
    for method in methods:
        frame = pd.DataFrame([r for i in range(sim.N) for r in json.loads(sim_path(method, i).read_text())])
        if len(frame) != 8000 or frame.duplicated(["idx", "scenario"]).any():
            raise ValueError("Incomplete or duplicated simulation scores")
        if data is None:
            data = frame[columns].copy()
        pd.testing.assert_frame_equal(data[columns], frame[columns])
        if not np.isfinite(frame[["att", "cell"]]).all().all():
            raise ValueError("Invalid simulation score")
        data[method], data[method + "_cell"] = frame.att, frame.cell
    data["assignment"] = np.where(data.scenario.str.contains("random"), "random", "loading")
    indices = np.random.default_rng(report.SEED).integers(sim.N, size=(report.B, sim.N))
    estimates, contrasts = [], []
    for name, part in [("all", data), *data.groupby("family"), *data.groupby("assignment")]:
        mse = part[methods].pow(2).groupby(part.idx).mean()
        rmse = np.sqrt(mse.mean())
        if "warm" in methods:
            ref = np.sqrt(mse.warm.to_numpy()[indices].mean(1))
        for m in methods:
            estimates.append(dict(group=name, model=m, rmse=rmse[m], bias=part[m].mean(),
                                  cell=np.sqrt(part[m + "_cell"].mean())))
            if "warm" in methods and m != "warm":
                other = np.sqrt(mse[m].to_numpy()[indices].mean(1))
                lo, hi = np.percentile(100 * (1 - ref / other), [2.5, 97.5])
                contrasts.append(dict(group=name, model="warm", baseline=m,
                                      gain=100 * (1 - rmse.warm / rmse[m]), lo=lo, hi=hi))
    folder = bank.D / "results/synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(estimates).to_csv(folder / "summary.csv", index=False)
    pd.DataFrame(contrasts, columns=["group","model","baseline","gain","lo","hi"]).to_csv(
        folder / "contrasts.csv", index=False)
    print(pd.DataFrame(estimates).query('group == "all"')[["model", "rmse"]].to_string(index=False))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["synthetic", "validation", "test", "prior"])
    parser.add_argument("data", type=Path, help="prepared input directory")
    parser.add_argument("--methods", nargs="+", choices=report.MODELS, default=MAIN)
    parser.add_argument("--weights", action="append", default=[], metavar="NAME=PATH",
                        help="refitted local state or package directory, or NAME=public for frozen/warm")
    parser.add_argument("--device", choices=["cuda","xpu","cpu"], default="cpu")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--collect", action="store_true", help="only pool scores that already exist")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Protocol checks require assertions enabled")
    split, data = args.split, args.data.resolve()
    weights = dict(item.split("=", 1) for item in args.weights)
    if len(set(args.methods)) != len(args.methods) or not weights.keys() <= networks.CHECKPOINTS.keys():
        parser.error("Duplicate method or unknown weight key")
    entries = None if split == "synthetic" else records(split, data)
    if entries is None:
        networks.verify(data / "holdout.npz", sim.BANK)
    if args.check_data:
        if entries is not None:
            for r in entries:
                bank.load(r)
        print(split, "input checks passed")
        return
    if not args.collect:
        pending = list(args.methods) if entries is None else ["support", *args.methods]
        while pending:
            m = pending.pop(0)
            group = [m]
            if entries is None and m in goal_bench.METHODS:
                for other in goal_bench.METHODS:
                    if other in pending:
                        pending.remove(other)
                        group.append(other)
            print(split, *group, flush=True)
            net, tag = model_for(m, weights.get(m), args.device) if m in networks.CHECKPOINTS else (None, None)
            for name in group:
                folder = bank.D / "scores" / split / name
                lock = folder / "replication-lock.json"
                if folder.exists() and not lock.exists() and any(folder.iterdir()):
                    raise ValueError("Use a fresh workspace for uncached replication")
                bank.freeze(lock, dict(method=name, split=split, weights=tag,
                                       device=args.device if net is not None else "cpu",
                                       runner=bank.sha(Path(__file__))))
            if entries is None:
                synthetic(data, group, net)
            else:
                empirical(split, entries, m, net)
            del net
    # The original paired report requires at least one of its planned
    # contrasts. A one-method job can finish first and be pooled later.
    selected = set(args.methods)
    paired = ("warm" in selected and len(selected) > 1) or any(
        {a, b} <= selected for a, b in [
            ("huber", "original"), ("cold", "continuous"), ("sdid", "mc")
        ]
    )
    if entries is None:
        summarize_simulation(args.methods)
    elif not paired:
        report.data_for = lambda _: entries
        cases = report.read(split, args.methods)
        _, blocks = report.means(cases, args.methods)
        print(np.sqrt(blocks[args.methods].mean()).rename("ATT RMSE"))
        print("Use --collect with a planned pair for the complete comparison files.")
    else:
        # Supply the same ordered, checksum-verified roster without any original lab files.
        report.data_for = lambda _: entries
        report.results(split, methods=args.methods)


if __name__ == "__main__":
    os.umask(0o077)
    run()
