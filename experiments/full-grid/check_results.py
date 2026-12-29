"""Check the published aggregates, or verify the full private replication outputs.
"""
from pathlib import Path
import ast
import csv
import json
import math
import argparse
import re

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
PLAN = json.loads((ROOT / "plan-lock.json").read_text())
PAPER = (ROOT.parents[1] / "paper/warm-start.qmd").read_text()
METHODS = "frozen continuous warm cold original huber twfe did asof synth mc sdid nn".split()
SPLITS = {"validation": (25, 21), "prior": (20, 20), "test": (14, 14)}


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def array(name):
    match = re.search(rf"^{name} = \[\n[\s\S]+?^\]", PAPER, re.MULTILINE)
    assert match, name
    return ast.literal_eval(match.group().split(" = ", 1)[1])


def compare(a, b, tol=1e-10):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def check_private():
    all_sources = set()
    scores = {}
    for split, (papers, n) in SPLITS.items():
        folder = DATA / split
        studies = read(folder / "studies.csv")
        sources = read(folder / "sources.csv")
        ids = {q["source"] for q in sources}
        assert len(studies) == papers and len(sources) == len(ids) == n
        assert ids == {q["source"] for q in studies}
        assert not ids & all_sources
        all_sources.update(ids)
        if split == "test":
            roster = read(ROOT / "test-roster.csv")
            assert {q["paper"] for q in studies} == {q["paper"] for q in roster}
            for r, (_, vals) in zip(roster, array("study_rows"), strict=True):
                row, = [q for q in studies if q["paper"] == r["paper"]]
                compare(vals, [math.sqrt(float(row[k])) for k in ("continuous", "warm", "synth", "sdid")]
                        + [float(row["warm_bias"])], 1.e-7)
        x = np.array([[float(q[m]) for m in METHODS] for q in sources])
        for q in sources:
            rows = [r for r in studies if r["source"] == q["source"]]
            for key in q.keys() - {"source"}:
                compare(np.mean([float(r[key]) for r in rows]), float(q[key]))
        summary = [q for q in read(folder / "summary.csv") if q["group"] == "all"]
        assert len(summary) == len(METHODS)
        for row in summary:
            assert int(row["cases"]) == 180 * papers and int(row["sources"]) == n
            m = row["model"]
            scores[split, m] = float(row["rmse"])
            for key, suffix in [("rmse", ""), ("cell", "_cell"), ("bias", "_bias")]:
                mean = np.mean([float(r[m + suffix]) for r in sources])
                compare(float(row[key]), mean if suffix == "_bias" else np.sqrt(mean))
        ix = np.random.default_rng(PLAN["bootstrap"]).integers(n, size=(10000, n))
        boot = np.sqrt(x[ix].mean(axis=1))
        loo = np.sqrt((x.sum(axis=0) - x) / (n - 1))
        for row in read(folder / "contrasts.csv"):
            if row["group"] != "all":
                continue
            a, b = row["model"], row["baseline"]
            u, v = METHODS.index(a), METHODS.index(b)
            compare(float(row["gain"]), 100*(1-scores[split,a]/scores[split,b]))
            compare([float(row[k]) for k in ("lo", "hi")],
                    np.quantile(100*(1-boot[:,u]/boot[:,v]), [.025, .975]))
            compare([float(row[k]) for k in ("dlo", "dhi")],
                    np.quantile(boot[:,u]-boot[:,v], [.025, .975]))
        for row in read(folder / "leave-out.csv"):
            j = next(i for i, q in enumerate(sources) if q["source"] == row["omit"])
            for field, method in [("rmse", "model"), ("ref", "baseline")]:
                compare(float(row[field]), loo[j, METHODS.index(row[method])])
        print(split, papers, "studies", n, "sources. ATT RMSE",
              ", ".join(f"{m} {scores[split,m]:.5f}" for m in ("continuous","warm","sdid","synth")))
    print("Verified private source weights, paired intervals, leave-one-out and study estimates.")


def check():
    scores = {}
    for split in SPLITS:
        for r in read(DATA / split / 'summary.csv'):
            if r['group'] in ('all','primary','replication'):
                key = split if r['group'] == 'all' else r['group']
                scores[key, r['model']] = float(r['rmse'])
        if split != 'prior':
            groups = ['all','short','long','few','many','zero_light','zero_heavy']
            seen = set()
            for r in read(DATA / split / 'contrasts.csv'):
                if r['group'] not in groups or r['model'] != 'warm' or r['baseline'] != 'continuous':
                    continue
                seen.add(r['group'])
                values = array('strata')[groups.index(r['group'])][1][int(split=='test')]
                compare(values, [float(r[k]) for k in ('gain','lo','hi','sources')], 1.e-6)
            assert seen == set(groups)
    simulated = {(r["group"], r["model"]): float(r["rmse"])
                 for r in read(DATA / "synthetic/summary.csv")}
    for (group, m), value in simulated.items():
        if group == "all":
            scores["synthetic", m] = value
    columns = ("synthetic", "validation", "test")
    models = {"BJS imputation": "twfe", "Difference-in-differences": "did",
              "Synthetic control": "synth", "Matrix completion": "mc", "Synthetic DiD": "sdid",
              "Covariance neighbors": "nn", "Frozen MatrixFormer": "frozen",
              "Continuous only": "continuous", "PanelFormer": "warm"}
    grid = array("error_rows")
    assert [label for label, _ in grid] == list(models)
    for label, values in grid:
        compare(values, [scores[s, models[label]] for s in columns], 1.e-8)
    groups = {"Continuous": "continuous", "Binary": "binary", "Count": "poisson",
              "Fraction": "beta", "Simulation": "all"}
    ablation = array("mix_rows")
    assert [name for name, _ in ablation] == [*groups, "Validation", "Test"]
    for name, values in ablation:
        compare(values, [simulated[groups[name], m] if name in groups else scores[name.lower(), m]
                         for m in ("frozen", "continuous", "warm")], 1.e-8)
    # The historical sources remain a sensitivity check in the shock appendix.
    table = PAPER.split("{#sec-huber-results}", 1)[1].split("{#tbl-huber}", 1)[0]
    for s, row in (("synthetic", "Simulation"), ("validation", "Validation"),
                   ("test", "Test"), ("prior", "Pooled (20)"),
                   ("primary", "Primary (12)"), ("replication", "Replication (8)")):
        line, = [v for v in table.replace("**", "").splitlines() if v.startswith("| " + row + " |")]
        fields = line.replace("−", "-").replace("%", "").split("|")
        refs = [scores[s, m] for m in ("warm", "original", "huber")]
        compare([float(x) for x in fields[2:5]], refs, 5.e-6)
        compare(float(fields[5]), 100 * (refs[2] / refs[1] - 1), 0.005)
    print("Verified Figures 1, 2 and 7 and Table 1 against the manuscript.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-results", type=Path, help="original complete results directory with source tables")
    args = parser.parse_args()
    if args.private_results:
        DATA = args.private_results
        check_private()
    check()
