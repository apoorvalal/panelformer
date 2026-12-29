"""Matched continuation. Training consumes the original masks and Y(0) only."""

from spec import PLAN, START, SEED, STEPS, put
import itertools, csv, collections
import numpy as np
from pypanelsim import core, effects, outcomes
import design, cold_data, link_data

SCOPES = ("clean", "cell", "unit")
MODES = ("constant", "unit", "time", "full")
RULES = (*design.RULES, design.ATTR["IFE"])


def design_info(seed, i, n, t):
    rng = np.random.default_rng([seed, i, 3828])
    cal = "staggered" if rng.random() < 0.4 else "common"
    k = int(rng.integers(int(np.ceil(0.1 * n)), int(0.4 * n) + 1))
    t0 = int(t * rng.uniform(0.45, 0.8))
    dates = design.calendar(k, t, t0, cal, rng)
    rule = str(rng.choice(RULES))
    strength = 0.0 if rule == "random" else float(rng.uniform(0, 2))
    return cal, rule, strength, dates, t0


def size(seed, i):
    block, slot = divmod(i, 4)
    return cold_data.SIZES[
        np.random.default_rng([seed, block, 3037]).permutation(4)[slot]
    ]


def plan():
    rng = np.random.default_rng([SEED, 441098])
    blocks = collections.defaultdict(list)
    counts = collections.Counter()
    train = collections.Counter()
    rows = []
    checks = {}
    for j in range(PLAN["updates"]):
        s = START + j
        n, t = size(SEED, s)
        for a, f in enumerate(link_data.family_order(SEED, s)):
            i = 4 * s + a
            cal, rule, b, dates, t0 = design_info(SEED, i, n, t)
            key = (cal, rule, f)
            levels = MODES + (("cohort",) if cal == "staggered" else ())
            if not blocks[key]:
                blocks[key] = list(itertools.product(SCOPES, levels))
                rng.shuffle(blocks[key])
            scope, mode = blocks[key].pop()
            if scope == "clean":
                eps, k = 0.0, 1.0
            else:
                eps, k = (
                    rng.uniform(*PLAN["eps_" + scope]),
                    rng.uniform(*PLAN["k_" + scope]),
                )
            counts[key + (scope, mode)] += 1
            train[key + (scope,)] += 1
            rows.append((j + 1, i, n, t, t0, cal, rule, b, f, scope, mode, eps, k))
        if (j + 1) in (100, 250, 2500, 6250, 12500, 25000):
            checks[j + 1] = dict(
                training_strata=len(train),
                min_training=min(train.values()),
                max_training=max(train.values()),
                covered=len(counts),
                smallest=min(counts.values()),
                largest=max(counts.values()),
            )
    assert len(counts) == 540 and len(train) == 120
    with open("train-strata.csv", "w") as f:
        w = csv.writer(f)
        w.writerow("calendar rule family scope panels".split())
        w.writerows([(*k, v) for k, v in sorted(train.items())])
    with open("schedule.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            "step draw n t t0 calendar rule strength family scope effect epsilon k".split()
        )
        w.writerows(rows)
    with open("coverage.csv", "w") as f:
        w = csv.writer(f)
        w.writerow("calendar rule family scope effect panels".split())
        w.writerows([(*k, v) for k, v in sorted(counts.items())])
    put(
        "coverage.json",
        dict(
            milestones=checks,
            panels=len(rows),
            arms=collections.Counter(r[9] for r in rows),
            training_cells=sum(r[2] * r[3] for r in rows),
        ),
    )
    print(checks, flush=True)


def effect(mask, mode, seed, i):
    rng = np.random.default_rng([seed, i, 7134])
    n, t = mask.shape
    base = rng.normal(size=(n, 1)) + rng.normal(size=t) + rng.normal(size=(n, t))
    law = effects.Calibrated(lambda ctx: base, att=0.25, rms=0.45, mode=mode)
    ctx = core.SimulationContext(core.Dimensions(n, t), mask.astype(float))
    shift = law.generate(ctx, rng).values
    assert np.all(shift[~mask] == 0) and abs(shift[mask].mean() - 0.25) < 1e-12
    return shift


def selected_link(clean, latent, delta, selected, pre, f, seed, i):
    # Append the perturbed panel to a clean scaling reference so a selected pre-cell
    # never changes the scale elsewhere. Draw selected responses with a separate seed.
    if f == "continuous":
        return latent + delta
    if not selected.any():
        return clean
    augmented = np.concatenate((latent[:, :pre], latent + delta), axis=1)
    resampled = link_data.transform(augmented, pre, f, seed, i + 10**8)[:, pre:]
    return np.where(selected, resampled, clean)


def perturb(latent, w, r, seed, i, f, scope=None):
    t0 = int(r["t0"])
    clean = link_data.transform(latent, t0, f, seed, i)
    scope = scope or r["scope"]
    eps, k = float(r["epsilon"]), float(r["k"])
    sigma = float(latent[:, :t0].std())
    if scope == "clean":
        return clean, np.zeros_like(w), np.zeros_like(latent)
    rng = np.random.default_rng([seed, i, 62391])
    if scope == "dense":
        dims = latent.shape if r["scope"] == "cell" else (len(w), 1)
        delta = np.broadcast_to(
            rng.normal(scale=sigma * np.sqrt(eps * (k * k - 1)), size=dims),
            latent.shape,
        )
        select = np.ones_like(w)
    else:
        shock = outcomes.HuberContamination(eps, k, scope).shocks(
            latent.shape, rng, scale=sigma
        )
        delta, select = shock.values, shock.metadata["mask"]
    return selected_link(clean, latent, delta, select, t0, f, seed, i), select, delta


class Stream:
    def __init__(self, arm):
        assert arm in ("original", "huber")
        self.arm = arm
        with open("schedule.csv") as f:
            self.rows = list(csv.DictReader(f))

    def batch(self, seed, step, audit=False):
        assert seed == SEED and START <= step < START + PLAN["updates"]
        raw, masks = cold_data.get_batch(seed, step)
        y = np.empty_like(raw)
        info = []
        for j, f in enumerate(link_data.family_order(seed, step)):
            i = 4 * step + j
            r = self.rows[i - 4 * START]
            w = masks[j]
            assert (int(r["draw"]), r["family"], int(r["t0"])) == (
                i,
                f,
                int(np.flatnonzero(w.any(0))[0]),
            )
            assert w.shape == (int(r["n"]), int(r["t"]))
            scope = r["scope"] if self.arm == "huber" else "clean"
            y[j], select, delta = perturb(raw[j], w, r, seed, i, f, scope)
            if audit:
                shift = effect(w, r["effect"], seed, i)
                # Treat in latent units and redraw only treated responses. The training
                # target is the full untreated panel, never the realized treated response.
                z = raw[j] + delta
                treated = selected_link(
                    y[j], z, shift, w, int(r["t0"]), f, seed, i + 10**7
                )
                info.append((r, shift, select, delta, treated, raw[j]))
        if audit:
            return y, masks, info
        return y, masks


if __name__ == "__main__":
    plan()
