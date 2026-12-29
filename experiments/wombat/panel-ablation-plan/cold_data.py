"""Deterministic, CPU-only IFE draws for the cold and warm starts."""
from collections import defaultdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

import design
from scoring import _batch, _panel

SIZES = ((40, 20), (64, 32), (100, 16), (100, 54))
CALENDARS = ("common", "staggered")
ASSIGNMENTS = (("random", 0), (design.ATTR["IFE"], 1.5))
DESIGN = tuple(tuple(f"IFE-{a}-{rule}-{strength}" for a in CALENDARS)
               for rule, strength in ASSIGNMENTS)


def _training_panel(seed, draw, n, t):
    """Follow design.make_training's mixture lottery, including its RNG order."""
    y, attribute, _ = design.synthetic("IFE", n, t, seed, draw)
    rng = np.random.default_rng([seed, draw, 3828])
    adoption = "staggered" if rng.random() < .4 else "common"
    k = int(rng.integers(int(np.ceil(.1*n)), int(.4*n) + 1))
    t0 = int(t*rng.uniform(.45, .8))
    dates = design.calendar(k, t, t0, adoption, rng)
    rule = str(rng.choice((*design.RULES, design.ATTR["IFE"])))
    strength = 0. if rule == "random" else float(rng.uniform(0., 2.))
    uniforms = np.random.default_rng([seed, draw, 3829]).random(n)
    return y, design.make_mask(y, t0, dates, uniforms, rule, strength, attribute)


def get_batch(seed: int, step: int):
    """Return four fresh panels at a zero-based update, independent of call order."""
    if step < 0:
        raise ValueError("step must be nonnegative")
    block, slot = divmod(step, len(SIZES))
    order = np.random.default_rng([seed, block, 3037]).permutation(len(SIZES))
    n, t = SIZES[order[slot]]
    ys, masks = zip(*(_training_panel(seed, 4*step+i, n, t) for i in range(4)))
    y = np.stack(ys)
    if not np.isfinite(y).all():
        raise FloatingPointError(f"Non-finite IFE draw at {seed=}, {step=}")
    return y, np.stack(masks)


def _eval_tasks(seed, idx):
    # Sample windows independently of outcomes and treatment lotteries.
    rng = np.random.default_rng([seed, idx, 3038])
    n, k, t = 100, 20, int(rng.integers(12, 55))
    t0 = int(t*rng.uniform(.45, .8))
    y, attribute, record = design.synthetic("IFE", n, t, seed, idx)
    uniforms = np.random.default_rng([seed, idx, 3829]).random(n)
    rng = np.random.default_rng([seed, idx, 3828])
    dates = [design.calendar(k, t, t0, a, rng) for a in CALENDARS]
    for (rule, strength), pair in zip(ASSIGNMENTS, DESIGN):
        for adoption, onset, scenario in zip(CALENDARS, dates, pair):
            mask = design.make_mask(y, t0, onset, uniforms, rule, strength, attribute)
            meta = dict(record, source="IFE", seed=seed, idx=idx, n=n, t=t, t0=t0,
                        n_treated=k, adoption=adoption, rule=rule, strength=strength,
                        scenario=scenario)
            yield y, mask, meta


def write_eval(path, seed, count):
    """Atomically save four tasks per panel. Use distinct seeds for each split."""
    if count <= 0:
        raise ValueError("count must be positive")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays, metadata = {}, []
    for idx in range(count):
        for y, mask, meta in _eval_tasks(seed, idx):
            i = len(metadata)
            arrays[f"y{i}"], arrays[f"m{i}"] = y, mask
            metadata.append(json.dumps(meta, allow_nan=False))
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with tmp as f:
            np.savez(f, metadata=np.asarray(metadata), **arrays)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def load_eval(path, seed=None, count=None):
    """Load batches for scoring.score. scoring.load_eval requires all 78 scenarios."""
    groups, batches = defaultdict(list), []
    scenarios = sum(DESIGN, ())
    with np.load(path, allow_pickle=False) as data:
        metadata = [json.loads(m) for m in data["metadata"]]
        panels, extra = divmod(len(metadata), len(scenarios))
        if not panels or extra or (count is not None and count != panels):
            raise ValueError("Wrong number of paired IFE tasks")
        if seed is None:
            seed = metadata[0]["seed"]
        for idx in range(panels):
            dates = {}
            for j, scenario in enumerate(scenarios):
                i = idx*len(scenarios) + j
                meta = metadata[i]
                rule, strength = ASSIGNMENTS[j//2]
                adoption = CALENDARS[j%2]
                expected = dict(seed=seed, idx=idx, scenario=scenario, source="IFE",
                                family="IFE", paper="IFE", n=100, n_treated=20,
                                rule=rule, strength=strength, adoption=adoption)
                if not expected.items() <= meta.items():
                    raise ValueError(f"Unexpected IFE metadata at task {i}")
                y, mask = data[f"y{i}"], data[f"m{i}"]
                t, t0 = meta["t"], meta["t0"]
                if j == 0:
                    base, first = y, t0
                if (not 12 <= t <= 54 or y.shape != (100, t) or mask.shape != y.shape
                        or mask.dtype != bool or t0 != first or not np.array_equal(y, base)):
                    raise ValueError(f"Unpaired outcomes or timing at task {i}")
                treated = mask.any(axis=1)
                onset = mask[treated].argmax(axis=1)
                if adoption == "common":
                    units = treated
                if (len(onset) != 20 or not np.array_equal(units, treated)
                        or not np.array_equal(onset, dates.setdefault(adoption, onset))
                        or (np.unique(onset).size == 1) != (adoption == "common")
                        or np.any(mask[:, :-1] & ~mask[:, 1:])):
                    raise ValueError(f"Unpaired treatment mask at task {i}")
                group = groups[y.shape]
                group.append((i, *_panel(y, mask, meta)))
                if len(group) == (4 if y.size <= 2400 else 3):
                    batches.append(_batch(group))
                    group.clear()
    batches.extend(_batch(g) for g in groups.values() if g)
    batches.sort(key=lambda b: b.x.shape[1:], reverse=True)
    return batches
