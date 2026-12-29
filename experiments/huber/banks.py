"""Regenerate the placebo assignments from authorized, harmonized grids."""
from spec import *
import pandas as pd
import design
from full_data import SC


from full_observed import scores
ASSIGNMENT_SEED = 9242567


def eligible(y,actual,t0,p):
    # Only the pattern of available records enters these eligibility decisions.
    # Two outcomes before the first adoption suffice for a slope. Each retained
    # candidate has at least one target at or after the last possible cohort.
    t=y.shape[1]
    last=t0+min(t-t0,max(2,t//8))-1
    eligible=~actual[:,-1]
    eligible&=np.isfinite(y[:,:t0]).sum(axis=1)>=2
    eligible&=np.isfinite(y[:,last:]).any(axis=1)
    return np.flatnonzero(eligible)


def assignment(y,actual,p,idx):
    import design
    n,t=y.shape
    rng=np.random.default_rng([ASSIGNMENT_SEED,idx,101])
    ids=rng.permutation(n)
    y,actual=y[ids],actual[ids]
    allowed={t0:eligible(y,actual,t0,p) for t0 in range(max(3,int(.45*t)),min(t-1,int(np.ceil(.8*t))))}
    valid=[t0 for t0,pool in allowed.items() if len(pool)>=10]
    if not valid:raise ValueError(('No eligible onset',p))
    # Same uniform draw law as the original bank, conditional on feasibility.
    for _ in range(1000):
        t0=int(rng.uniform(.45,.8)*t)
        if t0 in valid:break
    else:raise ValueError(('No eligible draw',p))
    pool=allowed[t0]
    k=len(pool)//5
    u=np.random.default_rng([ASSIGNMENT_SEED,idx,3829]).random(len(pool))
    calendars={c:design.calendar(k,t,t0,c,np.random.default_rng([ASSIGNMENT_SEED,idx,3828])) for c in ['common','staggered']}
    mask=np.zeros((len(SC),n,t),bool)
    start=np.full((len(SC),n),-1,np.int32)
    scoremap={rule:scores(rule,y[pool,:t0]) for rule in sorted(set(z[0] for z in SC))}
    for i,(rule,b,cal) in enumerate(SC):
        if cal=='common':pick=pool[design.select(scoremap[rule],b,k,u)]
        start[i,pick]=calendars[cal]
        mask[i,pick]=(np.arange(t)>=calendars[cal][:,None])&np.isfinite(y[pick])
    if not np.all(mask.any(axis=2).sum(axis=1)==k) or (mask&actual).any():
        raise ValueError(('Invalid assignment',p,idx))
    pre_sd=np.nanstd(y[:,:t0])
    if not np.isfinite(pre_sd) or pre_sd<=0:raise ValueError(('Invalid scale',p,idx))
    # Count cases in which a target date has no contemporaneous visible donor.
    empty=(mask.sum(axis=1)==np.isfinite(y).sum(axis=0))&(mask.sum(axis=1)>0)
    props=dict(idx=idx,n=n,t=t,t0=t0,feasible_onsets=valid,n_treated=k,eligible=len(pool),
               observed=int(np.isfinite(y).sum()),never=int((~actual[:,-1]).sum()),
               cells=int(mask.sum()),empty_dates=int(empty.sum()),sd=float(pre_sd))
    return dict(y=y,actual=actual,masks=mask,rows=ids,placebo=start),props


def full(i, a, meta, folder=Path("banks")):

    z = a.to_numpy(dtype=float)
    z = z[np.isfinite(z).any(1)]
    z = z[:, np.isfinite(z).any(0)]
    n, t = z.shape
    if n < 10 or t < 5:
        return meta | dict(role="unsupported")
    actual = np.zeros_like(z, dtype=bool)
    panels = []
    for rep in range(10):
        idx = PLAN["seed_masks"] + 100 * i + rep
        try:
            batch, props = assignment(z, actual, meta["paper"], idx)
        except ValueError as e:
            if e.args[0][0] not in ("No eligible onset", "Invalid scale"):
                raise
            return meta | dict(role="unsupported")
        y, masks = batch["y"], batch["masks"]
        t0 = props["t0"]
        assert not masks[:, :, :t0].any() and np.isfinite(y[masks.any(0)]).all()
        pre = y[:, :t0]
        sd = props["sd"]
        tail = bool(np.nanmax(np.abs(pre - np.nanmean(pre))) > 4 * sd)
        out = folder / f"full-{i}-{rep}.npz"
        np.savez_compressed(
            out, y=y, masks=masks, sd=sd, rows=batch["rows"], placebo=batch["placebo"]
        )
        panels.append(
            dict(rep=rep, pre_extreme=tail, sha=sha(out), path=str(out), **props)
        )
    return meta | dict(panels=panels)


def pack(i, a, meta):
    # Longest contiguous window with sufficient fully observed units. No target imputation.
    x = a.to_numpy(dtype=float)
    good = np.isfinite(x)
    runs = np.cumsum(~good, axis=1, dtype=np.int32)
    best = []
    for t in range(min(PLAN["tcap"], x.shape[1]), PLAN["min_t"] - 1, -1):
        best = [
            j
            for j in range(x.shape[1] - t + 1)
            if (runs[:, j + t - 1] == (runs[:, j - 1] if j else 0)).sum()
            >= PLAN["min_n"]
        ]
        if best:
            break
    if not best:
        return meta | dict(role="unsupported")
    panels = []
    for rep, j in enumerate(
        np.array(best)[
            np.linspace(0, len(best) - 1, PLAN["repeats"]).round().astype(int)
        ]
    ):
        rng = np.random.default_rng([PLAN["seed_masks"], i, rep])
        valid = np.flatnonzero(good[:, j : j + t].all(1))
        n = min(PLAN["ncap"], len(valid))
        units = rng.choice(valid, n, replace=False)
        y = x[units, j : j + t]
        t0 = int(np.clip(round(0.60 * t), 3, t - 2))
        sd = float(y[:, :t0].std())
        if not sd > 1e-8:
            return meta | dict(role="constant pre")
        k = max(2, n // 5)
        uniforms = rng.random(n)
        dates = {c: design.calendar(k, t, t0, c, rng) for c in ("common", "staggered")}
        masks = np.stack(
            [design.make_mask(y, t0, dates[c], uniforms, r, b, None) for r, b, c in SC]
        )
        assert np.all(np.isfinite(y)) and not masks[:, :, :t0].any()
        assert (masks.sum(1)[:, -1] == k).all() and not masks.all(1).any()
        assert np.array_equal(
            masks,
            np.stack(
                [
                    design.make_mask(
                        np.where(np.arange(t) < t0, y, np.nan),
                        t0,
                        dates[c],
                        uniforms,
                        r,
                        b,
                        None,
                    )
                    for r, b, c in SC
                ]
            ),
        )
        pre = y[:, :t0]
        p = BASE / "banks" / f"{i}-{rep}.npz"
        np.savez_compressed(p, y=y, masks=masks, sd=sd, unit_positions=units)
        panels.append(
            dict(
                rep=rep,
                n=n,
                t=t,
                t0=t0,
                first=str(a.columns[j]),
                last=str(a.columns[j + t - 1]),
                pre_extreme=bool(np.max(np.abs(pre - pre.mean())) > 4 * sd),
                sha=sha(p),
                path=str(p.relative_to(BASE)),
            )
        )
    return meta | dict(panels=panels)


def build(roster):
    """Start from ordered untreated grids after original study-specific extraction."""
    if Path("bank.json").exists() or Path("replication/candidates.json").exists():
        raise FileExistsError("Use an empty private workspace to regenerate the banks")
    entries = {"primary": [], "replication": []}
    sources = set()
    for item in read(roster):
        group = item["group"]
        info = {k: item[k] for k in ("paper", "source", "support")}
        assert info["source"] not in sources
        sources.add(info["source"])
        i = int(info["paper"].split("-")[1])
        matrix = pd.DataFrame(np.load(item["path"], allow_pickle=False))
        folder = Path("banks" if group == "primary" else "replication/banks")
        folder.mkdir(parents=True, exist_ok=True)
        result = full(i, matrix, dict(info, role="final"), folder)
        if group == "primary":
            result["balanced"] = pack(i, matrix, info)["panels"]
        assert result["role"] == "final"
        entries[group].append(result)
    assert [len(items) for items in entries.values()] == [12, 8]
    put("bank.json", {"entries": entries["primary"]})
    put("replication/candidates.json", {"entries": entries["replication"]})


if __name__ == "__main__":
    build(sys.argv[1])
