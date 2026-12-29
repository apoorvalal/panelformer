"""Paired link-function experiment on the archived 500-panel IFE assessment bank.

bash env.sh link_synthetic.py --check     # validate the full CPU bank
bash env.sh link_synthetic.py             # aggregate completed checkpoints
"""
from collections import defaultdict
import csv
import fcntl
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from cold_data import DESIGN, load_eval
from common import ROOT, WORK, digest, put, read
from link_data import FAMILIES, transform
from scoring import _batch, _panel, score

OLD = WORK / "cold-warm"
SOURCE = OLD / "banks/holdout.npz"
BASE = WORK / "links"
OUT = BASE / "sim"
RESULTS = BASE / "results"
N, SEED, B = 500, 920500, 10000
SCENARIOS = sum(DESIGN, ())
RULES = ("random", "loading", "pooled")
STARTS = {"TabImpute": "warm", "scratch": "cold"}
JOBS = {(arm, f"{s}-0-{seed}-50000"): (STARTS[s], seed)
        for arm, s, seed in product(("original", "mixed"), STARTS, (7201, 7202, 7203))}
JOBS["frozen", "TabImpute-0-7201-0"] = ("frozen", 0)


@lru_cache(maxsize=1)
def inputs():
    audit = read(OLD / "audit.json")
    manifest = OLD / "manifest.json"
    bank = digest(SOURCE)
    if (not audit["complete"] or audit["manifest"] != digest(manifest)
            or audit["checkpoints"] != digest(OLD / "checkpoint-audit.json")
            or bank != read(manifest)["banks"]["holdout"]):
        raise ValueError("Archived IFE assessment inputs failed validation")
    files = ("cold_data.py", "engine.py", "scoring.py", "link_data.py", "link_synthetic.py")
    return dict(bank=bank, code={f: digest(ROOT / f) for f in files})


@lru_cache(maxsize=1)
def batches(backend):
    """Draw each outcome matrix once before crossing it with the four original masks."""
    inputs()
    # The original reader verifies the scenario order, adoption dates, selected
    # units, common Y and first treatment date for all four tasks in each panel.
    load_eval(SOURCE, seed=SEED, count=N)
    groups, bank = defaultdict(list), []
    signature = sha256()
    budget = 12500 if backend == "cuda" else 24000
    with np.load(SOURCE, allow_pickle=False) as archive:
        metadata = [json.loads(m) for m in archive["metadata"]]
        for idx in range(N):
            first = idx * 4
            y = archive[f"y{first}"]
            t0 = metadata[first]["t0"]
            masks = [archive[f"m{first+j}"] for j in range(4)]
            size = min(32, max(2, budget // math.prod(y.shape)))
            group = groups[y.shape]
            for f, family in enumerate(FAMILIES):
                z = transform(y, t0, family, SEED, idx)
                if (z.shape != y.shape or not np.isfinite(z).all() or z[:, :t0].std() < 1e-8
                        or (family == "continuous" and not np.array_equal(y, z))
                        or (family == "binary" and not ((z == 0) | (z == 1)).all())
                        or (family == "poisson" and (z.min() < 0 or (z != np.floor(z)).any()))
                        or (family == "beta" and not 0 < z.min() <= z.max() < 1)):
                    raise ValueError(f"Invalid linked IFE outcome at {idx=}, {family=}")
                signature.update(z.tobytes())
                for j, mask in enumerate(masks):
                    meta = dict(metadata[first+j], family=family, scenario=f"{family}/{SCENARIOS[j]}")
                    pos = (idx * len(FAMILIES) + f) * 4 + j
                    group.append((pos, *_panel(z, mask, meta)))
                    if len(group) == size:
                        bank.append(_batch(group))
                        group.clear()
    bank.extend(_batch(g) for g in groups.values() if g)
    bank.sort(key=lambda b: b.x.shape[1:], reverse=True)
    return bank, signature.hexdigest()


def moments(path):
    """Average squared errors over calendars and then form the equal-rule pool."""
    data = np.full((N, len(FAMILIES), 2, 2, 3), np.nan)
    with path.open(newline="") as stream:
        for pos, row in enumerate(csv.DictReader(stream)):
            i, j = divmod(pos, 4)
            idx, f = divmod(i, len(FAMILIES))
            family = FAMILIES[f]
            mse, err, cell = (float(row[k]) for k in ("att_sq", "att_error", "cell_mse"))
            if (idx >= N or int(row["idx"]) != idx or row["family"] != family
                    or row["scenario"] != f"{family}/{SCENARIOS[j]}" or row["paper"] != "IFE"
                    or int(row["scale_fallback"]) or not 1e-8 <= float(row["pre_sd"]) < np.inf
                    or int(row["n_hidden"]) < 1 or mse != err*err or cell < 0):
                raise ValueError(f"Invalid result for task {pos} in {path}")
            data[idx, f, j//2, j%2] = mse, err, cell
    if not np.isfinite(data).all():
        raise ValueError(f"Incomplete or non-finite scores in {path}")
    by_rule = data.mean(axis=3)
    return np.concatenate((by_rule, by_rule.mean(axis=2, keepdims=True)), axis=2)


def run(device, name, path, sha, model, means, arm):
    """Score an already loaded checkpoint. Publish a hash-checked JSON marker last."""
    start, seed = JOBS[arm, name]
    path = Path(path)
    if path.stem != name or digest(path) != sha:
        raise ValueError(f"Incorrect checkpoint for {arm} {name}")
    if arm == "mixed":
        info = read(path.with_suffix(".json"))
        if info["fp"] != digest(BASE / "manifest.json") or info["step"] != 12500 or info["sha"] != sha:
            raise ValueError(f"Unexpected mixed checkpoint {path}")
    elif read(OLD / "checkpoint-audit.json")[name]["sha256"] != sha:
        raise ValueError(f"Unexpected archived checkpoint {path}")
    dest = OUT / f"{arm}-{name}.csv"
    meta = dest.with_suffix(".json")
    bank, linked = batches(str(device).split(":")[0])
    expected = dict(**inputs(), name=name, arm=arm, start=start, seed=seed, weights=sha, linked=linked)
    old = read(meta, {})
    if (expected.items() <= old.items() and dest.exists() and old.get("csv") == digest(dest)):
        return old
    scores = score(model, means, device, bank, dest, None)
    moments(dest)
    result = dict(**expected, device=str(device), csv=digest(dest), scenarios=scores)
    put(meta, result)
    return result


def _write(key, rows, fields):
    path = RESULTS / f"synthetic_{key}.csv"
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields.split())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _metrics(arm, start, data, **counts):
    for f, family in enumerate(FAMILIES):
        for j, rule in enumerate(RULES):
            mse, bias, cell = data[:, f, j].mean(0)
            yield dict(family=family, rule=rule, arm=arm, start=start, **counts,
                       att_rmse=math.sqrt(mse), bias=bias, cell_rmse=math.sqrt(cell))


def _comparisons(groups):
    """Paired panel bootstrap. Hold fitted models fixed and pair by training seed."""
    rng = np.random.default_rng(SEED+1)
    mass = rng.multinomial(N, np.full(N, 1/N), size=B)/N
    for (arm, start), fits in groups.items():
        if arm == "frozen":
            continue
        refs = [("frozen", "frozen")]
        if arm == "mixed":
            refs.append(("original", start))
        if start == "cold":
            refs.append((arm, "warm"))
        for ref_arm, ref_start in refs:
            controls = groups.get((ref_arm, ref_start), {})
            seeds = sorted(fits if ref_arm == "frozen" and controls else fits.keys() & controls.keys())
            if not seeds:
                continue
            a = np.mean([fits[s][..., 0] for s in seeds], axis=0)
            b = np.mean([controls[s if ref_arm != "frozen" else 0][..., 0] for s in seeds], axis=0)
            mse = np.stack((a, b), axis=-1)
            point = np.sqrt(mse.mean(axis=0))
            draws = (mass @ mse.reshape(N, -1)).reshape(B, *point.shape)
            lift = 100 * (1 - np.sqrt(draws[..., 0] / draws[..., 1]))
            lo, hi = np.quantile(lift, [.025, .975], axis=0)
            for f, family in enumerate(FAMILIES):
                for j, rule in enumerate(RULES):
                    actual, ref = point[f, j]
                    yield dict(family=family, rule=rule, arm=arm, start=start,
                               ref_arm=ref_arm, ref_start=ref_start, seeds=len(seeds),
                               att_rmse=actual, ref_rmse=ref, reduction=100*(1-actual/ref),
                               low=lo[f, j], high=hi[f, j])


def summarize():
    """Allow partial updates. Only include paired seeds in direct contrasts."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "synthetic.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        groups = defaultdict(dict)
        by_seed, pooled = [], []
        signatures = set()
        for (arm, name), (start, seed) in JOBS.items():
            path = OUT / f"{arm}-{name}.csv"
            meta = read(path.with_suffix(".json"))
            if not meta:
                continue
            expected = dict(**inputs(), arm=arm, name=name, start=start, seed=seed)
            if not expected.items() <= meta.items() or digest(path) != meta["csv"]:
                raise ValueError(f"Stale or invalid scores in {path}")
            signatures.add(meta["linked"])
            data = moments(path)
            groups[arm, start][seed] = data
            by_seed.extend(_metrics(arm, start, data, seed=seed))
        if len(signatures) > 1:
            raise ValueError("Unpaired outcome draws across evaluation processes")
        for (arm, start), fits in groups.items():
            data = np.mean(list(fits.values()), axis=0)
            pooled.extend(_metrics(arm, start, data, seeds=0 if arm == "frozen" else len(fits)))
        contrasts = list(_comparisons(groups)) if len(groups) > 1 else []
        _write("by_seed", by_seed, "family rule arm start seed att_rmse bias cell_rmse")
        _write("rmse", pooled, "family rule arm start seeds att_rmse bias cell_rmse")
        _write("contrasts", contrasts,
               "family rule arm start ref_arm ref_start seeds att_rmse ref_rmse reduction low high")
        return len(by_seed) // (len(FAMILIES) * len(RULES))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        bank, signature = batches("cuda")
        assert sorted(i for batch in bank for i in batch.positions) == list(range(N*4*len(FAMILIES)))
        print("Linked Y digest", signature)
        for f in FAMILIES:
            scales = [r["pre_sd"] for b in bank for r in b.records if r["family"] == f]
            print(f, len(scales), "masks, minimum pre-period SD", min(scales))
    else:
        print(summarize(), "completed evaluations")
