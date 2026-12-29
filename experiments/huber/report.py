"""Rebuild Appendix E from full-grid summaries and private score files."""
from pathlib import Path
import argparse, csv, json
import numpy as np


def contrast(x, y):
    assert set(x["moments"]) == set(y["moments"])
    a, b = [
        np.array([m["moments"][k][:2] for k in sorted(m["moments"])]) for m in (x, y)
    ]
    rng = np.random.default_rng(983144)
    idx = rng.integers(0, len(a), size=(10000, len(a)))
    out = dict(
        groups=len(a), cases=x["cases"], groups_improved=int((a[:, 0] < b[:, 0]).sum())
    )
    for i, label in enumerate(("att", "cell")):
        u, v = [np.sqrt(r[:, i][idx].mean(1)) for r in (a, b)]
        delta = x[label] - y[label]
        ci = np.percentile(u - v, [2.5, 97.5]).tolist() if len(a) >= 2 else [None, None]
        out.update(
            {
                label + "_delta": delta,
                label + "_pct": 100 * delta / y[label] if y[label] else None,
                label + "_lo": ci[0],
                label + "_hi": ci[1],
            }
        )
    return out



def table(folder):
    rows = []
    for label, split, group in [
        ("Primary (12)", "prior", "primary"),
        ("Replication (8)", "prior", "replication"),
        ("Pooled (20)", "prior", "all"),
        ("Validation", "validation", "all"),
        ("Test", "test", "all"),
        ("Simulation", "synthetic", "all"),
    ]:
        with (folder / split / "summary.csv").open() as f:
            selected = [r for r in csv.DictReader(f) if r["group"] == group]
        values = {r["model"]: float(r["rmse"]) for r in selected}
        assert len(selected) == len(values)
        w, a, b = (values[k] for k in ("warm", "original", "huber"))
        rows.append([label, w, a, b, 100 * (b / a - 1)])
    print("| Sample | Released | Ordinary | Huber | Change |")
    print("|:--|--:|--:|--:|--:|")
    for label, w, a, b, delta in rows:
        print(f"| {label} | {w:.5f} | {a:.5f} | {b:.5f} | {delta:+.2f}% |")
    return rows


def read_rows(root, group, tag):
    from spec import sha
    file = root / "eval" / group / f"{tag}.csv"
    meta = json.loads(file.with_suffix(".json").read_text())
    if sha(file) != meta["errors"]:
        raise ValueError(f"Digest mismatch for {file.name}")
    with file.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("att", "cell", "weight"):
            r[k] = float(r[k])
    return rows


def describe(label, a, b):
    d = contrast(a, b)
    v, u = [np.array([q["moments"][s][0] for s in sorted(q["moments"])]) for q in (a, b)]
    loo = 100 * (np.sqrt((v.sum() - v) / (u.sum() - u)) - 1)
    print(f"{label}: {a['att']:.5f} vs {b['att']:.5f}, {d['att_pct']:+.2f}%, "
          f"difference {d['att_delta']:+.5f} [{d['att_lo']:+.5f}, {d['att_hi']:+.5f}], "
          f"{d['groups_improved']}/{len(v)} lower, leave-one-out {loo.min():+.2f}% to {loo.max():+.2f}%")


def full_scores(root, cold=False):
    from assess import aggregate
    pairs = ["warm-0", "original-100", "huber-100"]
    if cold:
        pairs += [f"w{w}-{e}" for w in (192, 384, 1248) for e in (0, 100)]
    all_rows = {}
    for tag in pairs:
        a, b = [read_rows(root, group, tag) for group in ("final", "replication_final")]
        rows = a + b
        keys = {(r["source"], r["paper"], int(r["rep"]), int(r["scenario"]),
                 r["hidden"], r["tail"], r["weight"]) for r in rows}
        assert len(a) == 2160 and len(b) == 1440 and len(keys) == 3600
        assert len({r["source"] for r in rows}) == 20
        if not all_rows:
            expected = keys
        assert keys == expected
        all_rows[tag] = rows
    filters = {
        "Primary": lambda r: r["bank"] == "final",
        "Replication": lambda r: r["bank"] == "replication_final",
        "Pooled": lambda r: True,
        "Extreme": lambda r: r["tail"] == "True",
        "Other": lambda r: r["tail"] == "False",
    }
    for label, take in filters.items():
        m = {k: aggregate([r for r in v if take(r)]) for k, v in all_rows.items()}
        print(label, "released", round(m["warm-0"]["att"], 5))
        describe(label + " Huber vs ordinary", m["huber-100"], m["original-100"])
        if cold and label == "Pooled":
            for w in (192, 384, 1248):
                describe(f"w{w} end vs start", m[f"w{w}-100"], m[f"w{w}-0"])
            describe("198M vs 6M", m["w1248-100"], m["w192-100"])


def sensitivities(root):
    from assess import groups
    for bank in ("stress", "final_balanced"):
        tags = ["original-100", "huber-100"]
        if bank == "final_balanced":
            tags += ["classical-0", "warm-0"]
        for tag in tags:
            rows = read_rows(root, bank, tag)
            for key, m in groups(rows, bank).items():
                if key in ("cell-cell-realized", "cell-cell-clean", bank, "MC", "Synth", "DiD"):
                    print(bank, tag, key, m["cases"], f"{m['att']:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, nargs="?",
                        const=Path(__file__).resolve().parents[1] / "full-grid/results")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--cold", action="store_true")
    parser.add_argument("--sensitivity", action="store_true")
    options = parser.parse_args()
    if options.table:
        table(options.table)
    if options.full or options.cold:
        full_scores(Path.cwd(), options.cold)
    if options.sensitivity:
        sensitivities(Path.cwd())
    if not any(vars(options).values()):
        parser.print_help()
