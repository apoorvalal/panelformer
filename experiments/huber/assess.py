"""Score the Huber appendix. Per-assignment residuals stay in the private workspace."""
from spec import *
import torch
import csv, collections
from fit import path, loaded
import warm_classical, full_classical, link_synthetic as sim, scoring, link_data, cold_data
from stream import perturb


LINKED = '23d687ca3d56f0f3c8fbea7606faaf20ada5ba58e97733572fb45f1e6021a2c7'

def synthetic_units(path):
    # Within each latent panel average across calendars, rules and families.
    return sim.moments(path)[:, :, 2, :].mean(1)[:, [0, 2, 1]]


def network(device, width, path=None):
    import torch
    from full_mf import FrozenModel, FullMatrixFormer, bucket_means
    from wombat_train import config

    class Wombat(FullMatrixFormer):
        def __init__(self):
            if path is None:
                model = FrozenModel(config(width))
            else:
                with torch.device('meta'):
                    model = FrozenModel(config(width))
                state = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
                model.load_state_dict(state, strict=True, assign=True)
            self.model = model.eval().to(device)
            self.device = next(self.model.parameters()).device
            self.means = bucket_means('cpu').to(self.device)
            self.tokens = 32768 if device == 'cuda' else 24576
            self.query_chunk = 0
            self.host_hidden = self.last_host = None

    return Wombat()


def synthetic_bank(device):
    bank, linked = sim.batches(device)
    if linked != LINKED or sum(len(b.records) for b in bank) != 8000:
        raise ValueError('Synthetic assessment bank changed')
    return bank


def fresh(bank):
    if bank == "legacy":
        # Recover only the 25 validation panels in their archived order.
        from revision_test import bank as full_grid
        for r in full_grid.rows("validation"):
            y, masks, _, _, sd = full_grid.load(r)
            for j, m in enumerate(masks):
                z = dict(bank="original25", source=r["source"], paper=r["paper"],
                         rep=r["rep"], scenario=j, weight=(2 if j < 2 else 1) / 20)
                yield z, y, m, sd
        return
    manifest = "replication/candidates.json" if bank == "replication_final" else "bank.json"
    entries = [r for r in read(manifest)["entries"] if r["role"] == "final"]
    assert len(entries) == len({e["source"] for e in entries}) == (8 if bank == "replication_final" else 12)
    for e in entries:
        for p in e["balanced" if bank.endswith("_balanced") else "panels"]:
            assert sha(p["path"]) == p["sha"]
            with np.load(p["path"], allow_pickle=False) as data:
                y, masks, sd = data["y"], data["masks"], float(data["sd"])
            assert masks.dtype == bool and masks.shape == (18, *y.shape)
            assert np.isfinite(y[masks.any(0)]).all() and sd > 0 and masks.any((1,2)).all()
            for j, m in enumerate(masks):
                yield (
                    dict(
                        bank=bank,
                        source=e["source"],
                        paper=e["paper"],
                        rep=p["rep"],
                        scenario=j,
                        weight=(2 if j < 2 else 1) / 20,
                        tail=p["pre_extreme"],
                        support=e["support"],
                    ),
                    y,
                    m,
                    sd,
                )


def error(z, y, m, sd, pred):
    err = (y[m] - pred) / sd
    assert pred.shape == (int(m.sum()),) and np.isfinite(err).all()
    return dict(
        **z,
        att=float(err.mean()),
        cell=float(err @ err / len(err)),
        hidden=int(m.sum()),
    )


def classical(z, y, m, sd):
    redacted = np.where(m, np.nan, y)
    assert z["bank"] == "final_balanced"
    assert np.isfinite(y).all()
    did, synth = full_classical.predict_donors(redacted, m)
    cvseed = (
        930413 + int(z["paper"].split("-")[1]) * 100 + z["rep"] * 20 + z["scenario"]
    )
    mc, _ = warm_classical.mc(redacted, m, cvseed)
    return [
        error(dict(z, model=name), y, m, sd, pred)
        for name, pred in [("DiD", did), ("Synth", synth), ("MC", mc)]
    ]


def stress(net):
    # Hold family, mask, latent draw and panel pre-SD fixed across variance controls.
    seed = 938501
    for s in range(32):
        raw, w = cold_data.get_batch(seed, s)
        for j, f in enumerate(link_data.family_order(seed, s)):
            i = 4 * s + j
            m = w[j]
            t0 = int(np.flatnonzero(m.any(0))[0])
            clean = link_data.transform(raw[j], t0, f, seed, i)
            sd = float(clean[:, :t0].std())
            assert sd > 0
            z = dict(
                bank="stress",
                source=str(i),
                paper=str(i),
                rep=0,
                scenario=0,
                weight=1.0,
                support=f,
            )
            for scope, eps, k in [("cell", 0.015, 6.0), ("unit", 0.08, 3.0)]:
                r = dict(epsilon=eps, k=k, scope=scope, t0=t0)
                for law in (scope, "dense"):
                    y, sel, delta = perturb(raw[j], m, r, seed, i, f, law)
                    pred = net.predict(np.where(m, np.nan, y), m)
                    # For cell errors, isolate unpredictable hidden label noise. For persistent
                    # shifts the target includes their predictable continuation.
                    yield error(
                        dict(z, scope=scope, law=law, target="realized"), y, m, sd, pred
                    )
                    if scope == "cell":
                        yield error(
                            dict(z, scope=scope, law=law, target="clean"),
                            clean,
                            m,
                            sd,
                            pred,
                        )


def source_moments(rows):
    # Equal assignment rules, then replications, papers, sources. No mask resampling.
    papers = collections.defaultdict(list)
    for r in rows:
        papers[r["source"], r["paper"]].append(r)
    grouped = collections.defaultdict(list)
    for (source, paper), a in papers.items():
        vals = np.asarray([[x["att"] ** 2, x["cell"], x["att"]] for x in a])
        grouped[source].append(
            np.average(vals, axis=0, weights=[x["weight"] for x in a])
        )
    return {k: np.mean(v, axis=0).tolist() for k, v in sorted(grouped.items())}


def aggregate(rows):
    moments = source_moments(rows)
    v = np.mean(list(moments.values()), axis=0)
    return dict(
        att=float(np.sqrt(v[0])),
        cell=float(np.sqrt(v[1])),
        bias=float(v[2]),
        groups=len(moments),
        cases=len(rows),
        moments=moments,
    )


def groups(rows, bank):
    if bank == "legacy":
        return {"original25": aggregate(rows)}
    if bank == "stress":
        return {
            "-".join(k): aggregate(
                [r for r in rows if (r["scope"], r["law"], r["target"]) == k]
            )
            for k in sorted(set((r["scope"], r["law"], r["target"]) for r in rows))
        }
    if rows[0].get("model"):
        return {
            k: aggregate([r for r in rows if r["model"] == k])
            for k in sorted(set(x["model"] for x in rows))
        }
    out = {bank: aggregate(rows)}
    for key in ("tail", "support"):
        for val in sorted(set(r[key] for r in rows)):
            out[key + "-" + str(val)] = aggregate([r for r in rows if r[key] == val])
    return out


ENDPOINTS = {
    "huber": "fea0ce16b41e8a29636f79cffbcaa4a9a852dcd44032eb5d956d7449da3661a3",
    "original": "79f444549cd199e56de6da0e74699128a008e2157eccc1d825af0af77fb3b24d",
    "w192": "b5bb91e8d1ed3264adf60de7070b298ef437dda079ad5a1321efce0da51ad988",
    "w384": "de2cbd376e86260bf7d56f3af3a7897089d869ae2c42ffbd938f07812f126167",
    "w1248": "2523fba598a4d360b0cfe67ebb4d8e8f68e6e68c1f9323cc270b394936b8006a"
}


def weights(arm, epoch):
    if not epoch:
        assert arm == "warm" or arm.startswith("w")
        return origin(WIDTH[arm])
    assert arm in ENDPOINTS and epoch == 100
    p = path(arm, epoch) / "weights.pt"
    if sha(p) != ENDPOINTS[arm]:
        # A fresh fit carries its own state and continuation metadata.
        spec = read(p.with_name("metadata.json"))
        loaded(arm, epoch, spec["fp"])
    return p


def main(bank, arm, epoch, device):
    assert bank in ("legacy", "final", "replication_final", "final_balanced", "synthetic", "stress")
    torch.set_num_threads(1)
    folder = BASE / "eval" / bank
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{arm}-{epoch}.csv"
    dest = file.with_suffix(".json")
    if file.exists() or dest.exists():
        raise FileExistsError(file)
    if arm == "classical":
        assert bank == "final_balanced" and epoch == 0
        digest = None
    else:
        p = weights(arm, epoch)
        digest = sha(p)
        net = network(device, WIDTH[arm], p)
    if bank == "synthetic":
        scoring.score(net.model, net.means, device, synthetic_bank(device), file, None)
        v = synthetic_units(file)
        assert v.shape == (500, 3) and np.isfinite(v).all()
        results = {bank: dict(att=float(np.sqrt(v[:, 0].mean())), cases=8000)}
    else:
        if bank == "stress":
            rows = list(stress(net))
            assert len(rows) == 768
        else:
            rows = []
            for z, y, m, sd in fresh(bank):
                if arm == "classical":
                    rows.extend(classical(z, y, m, sd))
                else:
                    pred = net.predict(np.where(m, np.nan, y), m)
                    rows.append(error(z, y, m, sd, pred))
            n = dict(legacy=4500, final=2160, replication_final=1440, final_balanced=864)[bank]
            assert len(rows) == n * (3 if arm == "classical" else 1)
        results = groups(rows, bank)
        with file.open("x") as fh:
            writer = csv.DictWriter(fh, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    put(dest, dict(tag=file.stem, weights=digest, errors=sha(file), results=results))
    print(bank, arm, epoch, {k: r["att"] for k, r in results.items() if "-" not in k})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
