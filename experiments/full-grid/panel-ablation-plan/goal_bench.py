"""Conventional estimators on the linked IFE assessment tasks.

Run nice -n 10 bash env.sh goal_bench.py to start or resume.
Run bash env.sh goal_bench.py --check to verify completed results.
The existing CPU solver is built by build_warm_mc.sh.
"""

import argparse
import csv
import fcntl
from hashlib import sha256
import multiprocessing as mp
import os
import time

import numpy as np

from cold_data import ASSIGNMENTS, CALENDARS
from common import ROOT, WORK, digest, put, read
import link_synthetic as link
import warm_classical as classical
from warm_donors import predict_donors

DEST = WORK / "goal/baselines"
PARTS = DEST / "panels"
METHODS = ("did", "synth", "mc")
WIDTH = len(link.SCENARIOS) * len(link.FAMILIES)


def cv_seed(idx, scenario):
    """Match warm_classical.tasks for the synthetic bank, with common folds across links."""
    rule, calendar = divmod(scenario, len(CALENDARS))
    test = classical.wa.TESTS.index(ASSIGNMENTS[rule])
    return [classical.SEED, 0, idx, test * len(CALENDARS) + calendar]


def panels():
    """Reuse the neural scorer's records, masks and fingerprint without rounding raw outcomes."""
    batches, signature = link.batches("cpu")
    tasks = [None] * (link.N * WIDTH)
    for batch in batches:
        for pos, record, x in zip(batch.positions, batch.records, batch.x):
            tasks[pos] = record, np.isnan(x)
    linked = sha256()
    bank = []
    with np.load(link.SOURCE, allow_pickle=False) as source:
        for idx in range(link.N):
            y = source[f"y{idx * len(link.SCENARIOS)}"]
            items = []
            for family in link.FAMILIES:
                start = idx * WIDTH + len(items)
                t0 = tasks[start][0]["t0"]
                z = link.transform(y, t0, family, link.SEED, idx)
                linked.update(z.tobytes())
                scale = z[:, :t0].std()
                for j, scenario in enumerate(link.SCENARIOS):
                    record, mask = tasks[start+j]
                    if (record["idx"] != idx or record["scenario"] != f"{family}/{scenario}"
                            or record["pre_sd"] != scale or record["scale_fallback"]
                            or record["n_hidden"] != mask.sum()):
                        raise ValueError(f"Unpaired task {start+j}")
                    items.append((record, z, mask, cv_seed(idx, j)))
            bank.append((idx, items))
    if linked.hexdigest() != signature:
        raise ValueError("Linked outcome mismatch")
    return bank, signature


def compute(panel):
    idx, items = panel
    scores = []
    for record, y, mask, seed in items:
        visible = np.where(mask, np.nan, y)
        did, synth = predict_donors(visible, mask)
        mc, diag = classical.mc(visible, mask, seed)
        result = dict(record=record, diagnostics=diag)
        for method, pred in zip(METHODS, (did, synth, mc)):
            if pred.shape != (record["n_hidden"],) or not np.isfinite(pred).all():
                raise ValueError(f"Invalid predictions for {method} on {record}")
            error = (y[mask] - pred) / record["pre_sd"]
            att = float(error.mean())
            result[method] = dict(att_error=att, att_sq=att*att, cell_mse=float(error @ error)/len(error))
        scores.append(result)
    return idx, scores


def write_csv(path, rows):
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def inputs(signature):
    solver = classical.DEST / "mc.so"
    files = ("goal_bench.py", "warm_assignment.py", "warm_classical.py", "warm_donors.py", "warm_mc.cpp")
    return dict(**link.inputs(), linked=signature, solver=digest(solver),
                methods={f: digest(ROOT/f) for f in files}, panels=link.N, tasks=link.N*WIDTH,
                cv_seed=[cv_seed(0, j) for j in range(len(link.SCENARIOS))],
                tol=classical.TOL, folds=classical.FOLDS, grid=classical.FRACTIONS.tolist())


def publish(bank, manifest):
    rows = []
    for idx, items in bank:
        part = PARTS / f"{idx:03}.json"
        scores = read(part)
        if ([r["record"] for r in scores] != [t[0] for t in items]
                or digest(part) != manifest["parts"][str(idx)]):
            raise ValueError(f"Invalid checkpoint {part}")
        rows.extend(scores)
    summary = []
    for method in METHODS:
        path = DEST / f"{method}.csv"
        write_csv(path, [dict(r["record"], **r[method]) for r in rows])
        data = link.moments(path)
        for row in link._metrics("classical", method, data):
            summary.append(dict(family=row["family"], rule=row["rule"], method=method,
                                att_rmse=row["att_rmse"], bias=row["bias"], cell_rmse=row["cell_rmse"]))
    write_csv(DEST/"rmse.csv", summary)
    write_csv(DEST/"diagnostics.csv", [dict(r["record"], **r["diagnostics"]) for r in rows])
    files = [f"{method}.csv" for method in METHODS] + ["rmse.csv", "diagnostics.csv"]
    put(DEST/"complete.json", dict(**manifest["inputs"], csv={f: digest(DEST/f) for f in files}))


def check(expected):
    result = read(DEST/"complete.json")
    if not result or not expected.items() <= result.items():
        raise ValueError("Missing or stale results")
    for f, sha in result["csv"].items():
        if sha != digest(DEST/f):
            raise ValueError(f"Modified results in {f}")
    for method in METHODS:
        link.moments(DEST/f"{method}.csv")
    print("Verified", result["tasks"], "tasks per method", result["linked"])


def run(workers, verify):
    start = time.monotonic()
    bank, signature = panels()
    expected = inputs(signature)
    if verify or (DEST/"complete.json").exists():
        return check(expected)
    state = DEST / "resume.json"
    manifest = read(state, dict(inputs=expected, parts={}))
    if manifest["inputs"] != expected:
        raise ValueError("Resume inputs differ from the original run")
    done = manifest["parts"]
    pending = [p for p in bank if str(p[0]) not in done]
    # Long panels take more iterations. Fit them first to balance the last few jobs.
    pending.sort(key=lambda p: p[1][0][1].size, reverse=True)
    print(len(pending), "panels left,", workers, "workers", signature, flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        for idx, scores in pool.imap_unordered(compute, pending):
            part = PARTS / f"{idx:03}.json"
            put(part, scores)
            done[str(idx)] = digest(part)
            put(state, manifest)
            if len(done) % 20 == 0 or len(done) == 1:
                print(len(done), "panels", round(time.monotonic()-start, 2), "seconds", flush=True)
    publish(bank, manifest)
    check(expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", choices=range(1, 5), type=int, default=4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    with (DEST/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.workers, args.check)
