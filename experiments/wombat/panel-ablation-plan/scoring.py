"""Score paired validation and synthetic assignments with a common panel scale."""
from collections import defaultdict
from dataclasses import dataclass
import csv
import json
import math
import os
from pathlib import Path

import numpy as np


# Same validation-only allowlist as panel-pilot/prepare.py. Check it before
# reading outcome arrays. No split directory lookup is needed for scoring.
VALIDATION_PAPERS = {"study-09", "study-20", "aeraej-11", "aeraej-48", "aeraej-161"}


@dataclass
class _Batch:
    positions: list
    records: list
    x: np.ndarray
    idx: np.ndarray
    target: np.ndarray
    weight: np.ndarray


def _panel(y, mask, meta):
    """Use observed column statistics for inputs and a fixed pre-period SD for scoring."""
    t0 = int(meta["t0"])
    if (y.ndim != 2 or mask.shape != y.shape or not np.isfinite(y).all()
            or not 0 < t0 < y.shape[1] or mask[:, :t0].any()
            or not mask[:, t0].any() or mask.all(axis=0).any()):
        raise ValueError(f"Invalid panel or treatment timing for {meta}")
    pre_sd = float(y[:, :t0].std())
    scale = pre_sd if pre_sd >= 1e-8 else 1.0
    visible = np.where(mask, np.nan, y)
    mu = np.nanmean(visible, axis=0)
    sd = np.nanstd(visible, axis=0) + 1e-16
    x = ((visible - mu) / sd).astype("float32")
    hidden_cols = mask.nonzero()[1]
    target = (y[mask] - mu[hidden_cols]) / scale
    weight = sd[hidden_cols] / scale
    if (not np.isfinite(x[~mask]).all() or not np.isfinite(target).all()
            or not np.isfinite(weight).all()):
        raise ValueError(f"Non-finite scoring input for {meta}")
    record = dict(scenario=meta["scenario"], idx=int(meta["idx"]),
                  family=meta["family"], paper=meta["paper"],
                  t0=t0, n_hidden=len(target), pre_sd=pre_sd,
                  scale_fallback=int(pre_sd < 1e-8))
    return record, x, target, weight


def _batch(items):
    positions, records, xs, targets, weights = zip(*items)
    x = np.stack(xs)
    return _Batch(list(positions), list(records), x, np.flatnonzero(np.isnan(x)),
                  np.concatenate(targets), np.concatenate(weights))


def load_eval(path):
    """Precompute the fixed CPU scoring bank once for all checkpoints."""
    with Path(__file__).with_name("evaluation.csv").open(newline="") as f:
        spec = {row["scenario"]: row for row in csv.DictReader(f)}
    expected = {(s, i) for s, r in spec.items() for i in range(int(r["panels"]))}
    groups = defaultdict(list)
    batches = []
    panels = {}
    with np.load(path, allow_pickle=False) as data:
        md = [json.loads(s) for s in data["metadata"]]
        if (len(md) != 3900 or len(expected) != len(md)
                or {(m["scenario"], int(m["idx"])) for m in md} != expected):
            raise ValueError("Expected exactly the 78 × 50 planned evaluation tasks")
        for m in md:
            if spec[m["scenario"]]["evaluation_data"] == "real":
                if (m["paper"] not in VALIDATION_PAPERS or not m["family"]
                        or m.get("split", "validation") != "validation"):
                    raise ValueError("Unapproved empirical evaluation source")
        for i, m in enumerate(md):
            y = np.asarray(data[f"y{i}"], dtype=np.float64)
            mask = np.asarray(data[f"m{i}"], dtype=bool)
            panel_key = spec[m["scenario"]]["evaluation_data"], int(m["idx"])
            base, onset = panels.setdefault(panel_key, (y, m["t0"]))
            if onset != m["t0"] or not np.array_equal(y, base):
                raise ValueError(f"Unpaired outcomes or onset for {panel_key}")
            item = (i, *_panel(y, mask, m))
            group = groups[y.shape]
            group.append(item)
            limit = 4 if y.size <= 2400 else 3
            if len(group) == limit:
                batches.append(_batch(group))
                group.clear()
    batches.extend(_batch(g) for g in groups.values() if g)
    # Consecutive same-shape batches limit allocation churn on the accelerator.
    batches.sort(key=lambda b: b.x.shape[1:], reverse=True)
    return batches


def _summarize(rows):
    by_scenario = defaultdict(list)
    for row in rows:
        by_scenario[row["scenario"]].append(row)
    scores = {}
    for scenario, cases in by_scenario.items():
        metrics = np.array([[r["att_sq"], r["att_error"], r["cell_mse"]] for r in cases])
        if scenario.startswith("real-"):
            family = defaultdict(lambda: defaultdict(list))
            for r, values in zip(cases, metrics):
                family[r["family"]][r["paper"]].append(values)
            metrics = [np.mean([np.mean(v, axis=0) for v in papers.values()], axis=0)
                       for papers in family.values()]
        att, bias, cell = map(float, np.mean(metrics, axis=0))
        scores[scenario] = dict(att_mse=att, att_rmse=math.sqrt(att),
                                bias=bias, cell_rmse=math.sqrt(cell))
    return scores


def _consume(packets, predictions, rows):
    """The placebo ATT error is the observed outcome minus the imputation."""
    if not np.isfinite(predictions).all():
        raise FloatingPointError("Non-finite evaluation predictions")
    offset = 0
    for b in packets:
        end = offset + len(b.idx)
        error = b.target - predictions[offset:end] * b.weight
        offset = end
        start = 0
        for position, record in zip(b.positions, b.records):
            stop = start + record["n_hidden"]
            e = error[start:stop]
            att = float(e.mean())
            cell = float(e @ e) / len(e)
            if not math.isfinite(cell):
                raise FloatingPointError(f"Non-finite error for {record}")
            rows[position] = dict(record, att_error=att, att_sq=att * att, cell_mse=cell)
            start = stop
    if offset != len(predictions):
        raise ValueError("Prediction count mismatch")


def score(model, means, device, bank, output_path, progress):
    """Evaluate a checkpoint, write task errors atomically, return scenario scores."""
    import torch
    from engine import predict

    rows = [None] * sum(len(b.records) for b in bank)
    packets, predictions = [], []
    done = last = 0
    model.eval()
    with torch.inference_mode(), torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        for b in bank:
            x = torch.from_numpy(b.x).to(device, non_blocking=True)
            idx = torch.from_numpy(b.idx).to(device, non_blocking=True)
            p = predict(model, means, x, idx)
            if p.shape != idx.shape:
                raise ValueError("Expected one prediction per hidden cell")
            predictions.append(p.float())
            packets.append(b)
            done += len(b.records)
            if done - last >= 150 or done == len(rows):
                # Synchronize once per chunk. All scoring arithmetic runs in
                # float64 on the CPU after de-normalizing the predicted cells.
                _consume(packets, torch.cat(predictions).cpu().numpy(), rows)
                predictions.clear()
                packets.clear()
                last = done
                if progress is not None:
                    progress(done)

    summary = _summarize(rows)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    return summary
