"""Reproducible treatment masks for the two-policy MatrixFormer study.

All draws use separate random streams for the panel, scores, treatment lottery
and adoption calendar. No saved pilot input files other than the training bank
and the real validation subset are needed.
"""
import csv
import json
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "panel-pilot"
sys.path[:0] = [str(PILOT / "reference"), str(PILOT)]
from pypanelsim import Design, core
from calibrate import ar_draw
from draws import STRATA, bank
from prepare import ALLOWED, VALID

ATTR = {"TWFE": "latent_unit_intercept", "IFE": "latent_factor_loading",
        "real": "preperiod_PC1_proxy"}
RULES = ("random", "pre_mean", "pre_slope", "recent_shock")
SHAPES = [key for key, families in STRATA.items() for _ in families]


@dataclass(frozen=True)
class Outcome:
    source: str
    attribute: np.ndarray
    rank: int

    def generate(self, context, rng):
        n, t = context.dimensions.n_units, context.dimensions.n_periods
        unit = self.attribute[:, None] * rng.uniform(.4, 1.5)
        common = rng.uniform(.1, 1.) * ar_draw(rng, 1, t, rng.uniform(-.1, .95))
        common += rng.normal() * np.linspace(-.5, .5, t)
        # Within a pair, U, additive effects and the whole disturbance matrix
        # are fixed. Only IFE adds an interaction with U and other factors.
        noise_sd = np.exp(rng.uniform(np.log(.05), np.log(1.2)))
        h = rng.uniform(0, .7)
        noise = noise_sd * np.exp(rng.normal(-h*h, h, (n, 1))) * ar_draw(
            rng, n, t, rng.uniform(-.1, .9), rng.uniform(4.5, 40))
        y = unit + common + noise
        if self.source == "IFE":
            for j in range(self.rank):
                loading = self.attribute[:, None] if j == 0 else rng.normal(size=(n, 1))
                factor = ar_draw(rng, 1, t, rng.uniform(-.1, .95))
                y += rng.uniform(.4 if j == 0 else .15, .9) * loading * factor
        return core.Draw(y, {"rank": self.rank})


def synthetic(source, n, t, seed, draw):
    rng = np.random.default_rng([seed, draw, 7731])
    attribute = rng.normal(size=n)
    rank = int(rng.integers(1, 7)) if source == "IFE" else 0
    design = Design(n_units=n, n_periods=t, outcome=Outcome(source, attribute, rank),
                    effect=0.)
    panel = design.simulate(seed=np.random.SeedSequence([seed, draw, 7732]))
    return panel.untreated_outcome, attribute, {"family": source, "paper": source,
                                                "provenance": "pypanelsim", "rank": rank}


def empirical(store, n, t, seed, draw):
    rng = np.random.default_rng([seed, draw, 1729])
    family = str(rng.choice(STRATA[n,t]))
    paper = str(rng.choice(sorted(store[family])))
    assert paper in ALLOWED
    choices = store[family][paper]
    source, values = choices[rng.integers(len(choices))]
    start = int(rng.integers(values.shape[1]-t+1))
    rows = rng.choice(len(values), n, replace=False)
    return values[rows,start:start+t].astype(float), None, dict(
        family=family, paper=paper, provenance=source, window_start=start)


def scores(rule, pre, attribute):
    n, t = pre.shape
    if rule == "random":
        return np.zeros(n)
    if rule == "pre_mean":
        return pre.mean(1)
    if rule in ("pre_slope", "recent_shock"):
        x = pre if rule == "pre_slope" else pre[:, :-1]
        time = np.arange(x.shape[1], dtype=float)
        time -= time.mean()
        slope = (x - x.mean(1, keepdims=True)) @ time / (time @ time)
        if rule == "pre_slope":
            return slope
        return pre[:, -1] - (x.mean(1) + (t / 2.)*slope)
    if rule == ATTR["real"]:
        x = pre - pre.mean(1, keepdims=True)
        x -= x.mean(0, keepdims=True)
        if np.max(np.abs(x)) <= 1e-13 * np.max(np.abs(pre)):
            return np.zeros(n)
        v = np.linalg.svd(x, full_matrices=False)[2][0]
        return (x @ v) * np.sign(v[np.argmax(np.abs(v))])
    if rule not in (ATTR["TWFE"], ATTR["IFE"]) or attribute is None:
        raise ValueError(rule)
    return attribute


def select(score, strength, k, uniforms):
    """Exact k-subset logit, using log elementary symmetric sums for suffixes."""
    n = len(score)
    sd = float(np.std(score))
    uniform = strength == 0 or sd <= 1e-13 * np.max(np.abs(score))
    if not uniform:
        logits = strength * (score-score.mean()) / sd
        dp = np.full((k+1, n+1), -np.inf)
        dp[0] = 0.
        for j in range(1, k+1):
            v = logits + dp[j-1,1:]
            dp[j,:n] = np.logaddexp.accumulate(v[::-1])[::-1]
    picked = []
    j = k
    for i in range(n):
        if j == n - i:
            picked.extend(range(i,n))
            break
        prob = j/(n-i) if uniform else np.exp(logits[i]+dp[j-1,i+1]-dp[j,i])
        if uniforms[i] < prob:
            picked.append(i)
            j -= 1
            if j == 0:
                break
    assert len(picked) == k
    return np.asarray(picked)


def calendar(k, t, t0, adoption, rng):
    if adoption == "common":
        return np.full(k, t0, dtype=int)
    assert adoption == "staggered" and k >= 2 and t-t0 >= 2
    groups = min(k, max(2, t//8), t-t0)
    return t0 + rng.permutation(np.arange(k) % groups)


def make_mask(y, t0, dates, uniforms, rule, strength, attribute):
    n, t = y.shape
    pre = y[:, :t0]
    treated = select(scores(rule, pre, attribute), strength, len(dates), uniforms)
    mask = np.zeros((n, t), dtype=bool)
    mask[treated] = np.arange(t) >= dates[:, None]
    assert mask.any() and not mask[:,:t0].any() and mask[:,t0].any()
    return mask


def make_training(source: str, seed: int):
    if source not in ATTR:
        raise ValueError(source)
    store = bank() if source == "real" else None
    for chunk in range(5):
        rng = np.random.default_rng([seed, chunk, 3037])
        shapes = rng.integers(len(SHAPES), size=250)
        ids = rng.permutation(1000) + 1000*chunk
        for batch, shape in enumerate(shapes):
            n, t = SHAPES[shape]
            ys, random_masks, mixture_masks, metadata = [], [], [], []
            for draw in ids[4*batch:4*batch+4].tolist():
                if source == "real":
                    y, attribute, record = empirical(store, n, t, seed, draw)
                else:
                    y, attribute, record = synthetic(source, n, t, seed, draw)
                r = np.random.default_rng([seed, draw, 3828])
                adoption = "staggered" if r.random() < .4 else "common"
                k = int(r.integers(max(int(np.ceil(.1*n)), 2 if adoption == "staggered" else 1),
                                   int(.4*n)+1))
                t0 = int(t*r.uniform(.45, .8))
                dates = calendar(k, t, t0, adoption, r)
                rule = str(r.choice((*RULES, ATTR[source])))
                strength = 0. if rule == "random" else float(r.uniform(0., 2.))
                u = np.random.default_rng([seed, draw, 3829]).random(n)
                rm = make_mask(y, t0, dates, u, "random", 0., attribute)
                mm = make_mask(y, t0, dates, u, rule, strength, attribute)
                assert np.array_equal(rm.sum(0), mm.sum(0)) and np.isfinite(y).all()
                ys.append(y)
                random_masks.append(rm)
                mixture_masks.append(mm)
                metadata.append(dict(record, source=source, draw=draw, n=n, t=t,
                                     rule=rule, strength=strength, adoption=adoption,
                                     t0=t0, n_treated=k))
            yield np.stack(ys), np.stack(random_masks), np.stack(mixture_masks), metadata


def make_eval():
    """Each evaluation setting remasks the same 50 underlying panels per source."""
    evaluation_seed = 47219201
    with np.load(PILOT / "bank/validation-real.npz", allow_pickle=False) as data:
        meta = [json.loads(x) for x in data["metadata"]]
        assert len(meta) == 50 and {r["paper"] for r in meta} == VALID
        assert all(r["split"] == "validation" and r["suite"] == "real" for r in meta)
        panels = {k: [] for k in ATTR}
        for idx, m in enumerate(meta):
            observed = data[f"y{idx}"].astype(float)
            first = int(np.flatnonzero(data[f"mask{idx}"].any(0))[0])
            n, t = observed.shape
            assert n == 100 and 3 <= first < t-1 and np.isfinite(observed).all()
            panels["real"].append((observed, None, dict(
                family=m["family"], paper=m["paper"], provenance="validation"), first))
            for src in ("IFE", "TWFE"):
                panels[src].append((*synthetic(src, n, t, evaluation_seed, idx), first))
    with (HERE / "evaluation.csv").open(newline="") as f:
        scenarios = list(csv.DictReader(f))
    assert len(scenarios) == len({r["scenario"] for r in scenarios}) == 78
    for s in scenarios:
        src, adoption, rule = s["evaluation_data"], s["adoption"], s["selection_score"]
        strength = float(s["strength"])
        assert int(s["panels"]) == 50 and rule in (*RULES, ATTR[src])
        for idx, (y, attribute, record, t0) in enumerate(panels[src]):
            n, t = y.shape
            dates = calendar(n//5, t, t0, adoption, np.random.default_rng([evaluation_seed, idx, 3828]))
            uniforms = np.random.default_rng([evaluation_seed, idx, 3829]).random(n)
            mask = make_mask(y, t0, dates, uniforms, rule, strength, attribute)
            info = dict(record, t0=t0, n=n, t=t, rule=rule, strength=strength,
                        adoption=adoption, source=src, n_treated=n//5)
            yield s["scenario"], idx, y, mask, info
