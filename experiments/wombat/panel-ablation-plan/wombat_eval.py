"""Wombat checkpoint evaluation using the paper's complete, fixed assessment banks.

    bash recipe.sh wombat_eval.py --archive
    bash recipe.sh wombat_eval.py cuda --bench
    bash recipe.sh wombat_eval.py cuda w48-s7201
    bash recipe_xpu.sh wombat_eval.py xpu w48-s7201 --sample published

The last two workers can score the same checkpoint concurrently. The published
queue commits one complete set of 25 studies per replication and scenario.
"""
import argparse
import csv
import fcntl
import time

import numpy as np

from common import WORK, digest, put, read
from full_observed import D, SC, rows
import link_synthetic as sim

BASE = WORK / 'wombat/grid'
OUT = BASE / 'eval'
WIDTHS = (48, 192, 384)
SEEDS = (7201, 7202, 7203)
JOBS = {f'w{w}-s{s}': (w, s) for w in (*WIDTHS, 768) for s in SEEDS}
TOTAL = {'synthetic': 8000, 'published': 4500}
LINKED = '23d687ca3d56f0f3c8fbea7606faaf20ada5ba58e97733572fb45f1e6021a2c7'
ARCHIVE_SHA = '23639b8754a8937743272a79ac4083262155aa21d612f3567d6fa20bf7a75393'
FAMILY = {r['paper']: r['family'] for r in rows()}
PAPERS = sorted(FAMILY)
SOURCES = sorted(set(FAMILY.values()))
TASKS = [(rep, i) for rep in range(10) for i in range(len(SC))]


def synthetic_units(path):
    # Within each latent panel average across calendars, rules and families.
    return sim.moments(path)[:, :, 2, :].mean(1)[:, [0, 2, 1]]


def published_units(records):
    # Shape 25 x 10 x 18 x 3. Random assignment has one strength, all
    # other rules have two. Average within source before pooling sources.
    if set(records) != set(TASKS):
        raise ValueError('Incomplete published panel scores')
    data = np.array([records[k] for k in TASKS]).reshape(10, 18, 25, 3)
    weights = np.r_[2., 2., np.ones(16)] / 20
    studies = np.average(data.mean(0), axis=0, weights=weights)
    return np.stack([studies[[FAMILY[p] == source for p in PAPERS]].mean(0)
                     for source in SOURCES])


def summary(name, sample, device, sha, done, seconds, moments=None, **extra):
    width, seed = JOBS[name]
    folder = OUT / name
    folder.mkdir(exist_ok=True, parents=True)
    obj = dict(name=name, width=width, seed=seed, device=device, sample=sample,
               weights=sha, done=done, total=TOTAL[sample], seconds=seconds,
               updated=time.time(), complete=moments is not None, **extra)
    if moments is not None:
        size = 500 if sample == 'synthetic' else 21
        if (done != TOTAL[sample] or moments.shape != (size, 3)
                or not np.isfinite(moments).all() or (moments[:, :2] < 0).any()):
            raise ValueError(f'Invalid {name} {sample} moments')
        att, cell, bias = moments.mean(0)
        ref = moments[:, 0]
        if width != 768:
            ref = np.asarray(read(OUT / f'w768-s{seed}' / f'{sample}.json')['units'])
        obj.update(att_rmse=float(np.sqrt(att)), cell_rmse=float(np.sqrt(cell)),
                   bias=float(bias), ref_att_rmse=float(np.sqrt(ref.mean())),
                   att_pct_vs_78m=float(100*(np.sqrt(att/ref.mean())-1)) if width != 768 else 0.,
                   units=moments[:, 0].tolist(), cell_units=moments[:, 1].tolist())
        print(name, sample, 'ATT RMSE', obj['att_rmse'], 'cell RMSE', obj['cell_rmse'])
    put(folder / f'{sample}.json', obj)


def archive_moments(start):
    stem = {'cold': 'scratch', 'warm': 'TabImpute'}[start]
    path = D / 'errors.csv'
    if digest(path) != ARCHIVE_SHA:
        raise ValueError(f'Updated archive {path}')
    with path.open() as f:
        records = [r for r in csv.DictReader(f) if r['start'] == start]
    for seed in SEEDS:
        path = sim.OUT / f'mixed-{stem}-0-{seed}-50000.csv'
        sha = read(sim.BASE / f'weights/{stem}-0-{seed}-50000.json')['sha']
        meta = read(path.with_suffix('.json'))
        if (meta['linked'] != LINKED or meta['csv'] != digest(path)
                or meta['weights'] != sha or meta['bank'] != sim.inputs()['bank']):
            raise ValueError(path)
        yield 'synthetic', seed, sha, meta.get('seconds', 0), synthetic_units(path)
        scores = {k: np.full((25, 3), np.nan) for k in TASKS}
        hidden = 0
        elapsed = 0.
        for r in records:
            if int(r['seed']) != seed:
                continue
            i = int(r['i'])
            dst = scores[int(r['rep']), i][PAPERS.index(r['paper'])]
            if (np.isfinite(dst).any() or r['weights'] != sha
                    or r['scenario'] != ' '.join(map(str, SC[i]))):
                raise ValueError(r)
            att = float(r['att'])
            dst[:] = att*att, float(r['cell']), att
            hidden += int(r['hidden'])
            elapsed += float(r['seconds'])
        if hidden != 6181679:
            raise ValueError(f'Changed hidden-cell count {hidden}')
        yield 'published', seed, sha, elapsed, published_units(scores)


def archive():
    for sample, seed, sha, elapsed, moments in archive_moments('cold'):
        extra = dict(hidden=6181679) if sample == 'published' else dict(linked=LINKED)
        summary(f'w768-s{seed}', sample, 'archive', sha, TOTAL[sample], elapsed, moments, **extra)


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


def benchmark(device, widths):
    """Time representative full panels with untrained weights. No evaluation files."""
    import torch
    from engine import predict
    from factorial_real import archive as load_panels, score
    torch.manual_seed(7201)
    gpu = getattr(torch, device)
    path = BASE / f'bench/eval-{device}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    report = read(path, dict(device=device, widths={}))
    start = time.monotonic()
    bank = synthetic_bank(device)
    synth_load = time.monotonic() - start
    start = time.monotonic()
    panels, _ = load_panels()
    pub_load = time.monotonic() - start
    chosen = [bank[j] for j in np.linspace(0, len(bank)-1, 48, dtype=int)]
    for width in widths:
        net = network(device, width)
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            def run(b):
                return predict(net.model, net.means, torch.from_numpy(b.x).to(device),
                               torch.from_numpy(b.idx).to(device))
            for b in chosen[:4]:
                run(b)
            gpu.synchronize()
            start = time.monotonic()
            for b in chosen:
                run(b)
            gpu.synchronize()
            elapsed = time.monotonic() - start
        synth = synth_load + elapsed * len(bank)/len(chosen)
        score(net, panels[PAPERS[1], 0], 0)
        start = time.monotonic()
        for j, paper in enumerate(PAPERS):
            score(net, panels[paper, j % 10], j % 18)
        pub = pub_load + (time.monotonic() - start) * len(TASKS)
        row = dict(synthetic=synth, published=pub,
                   n_synthetic=sum(len(b.records) for b in chosen), n_published=len(PAPERS))
        report['widths'][str(width)] = row
        report['updated'] = time.time()
        put(path, report)
        print(device, width, row)
        del net


def load_checkpoint(name):
    path = BASE / 'weights' / f'{name}-50000.pt'
    width, seed = JOBS[name]
    info = read(path.with_suffix('.json'))
    if (not info or info['name'] != name or info['width'] != width or info['seed'] != seed
            or info['step'] != 12500 or info['epoch'] != 50 or info['sha'] != digest(path)
            or info['fp'] != digest(BASE / 'manifest.json')):
        raise ValueError(f'Invalid checkpoint {name}')
    return path, info['sha']


def ready(name, sample, sha):
    old = read(OUT / name / (sample + '.json'), {})
    if old and old['weights'] != sha:
        raise ValueError(f'{name} already scored with different weights')
    return old.get('complete', False)


def claim(fd):
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def save_arrays(path, **arrays):
    """Commit per-cell output before writing the corresponding status marker."""
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
    tmp.replace(path)
    return digest(path)


def synthetic_scores(net, device, bank, dest, progress):
    """Use scoring._consume with the paper's batches, saving per-cell predictions.

    synthetic.npz holds forecasts in standardized network units, in CSV order.
    For row j use predictions[offsets[j]:offsets[j+1]]. Within each row the
    order is that of the hidden cells in mask.nonzero(). In the corresponding
    synthetic_bank() batch the signed errors are target - predictions * weight.
    """
    import torch
    from engine import predict
    from scoring import _consume
    n = sum(len(b.records) for b in bank)
    metrics = [None] * n
    cells = [None] * n
    packets, preds = [], []
    done = last = 0
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        for b in bank:
            x = torch.from_numpy(b.x).to(device, non_blocking=True)
            idx = torch.from_numpy(b.idx).to(device, non_blocking=True)
            pred = predict(net.model, net.means, x, idx)
            if pred.shape != idx.shape:
                raise ValueError('Expected one prediction per hidden cell')
            packets.append(b)
            preds.append(pred.float())
            done += len(b.records)
            if done-last < 150 and done != n:
                continue
            forecasts = torch.cat(preds).cpu().numpy()
            _consume(packets, forecasts, metrics)
            j = 0
            for batch in packets:
                for pos, record in zip(batch.positions, batch.records):
                    k = j + record['n_hidden']
                    cells[pos] = forecasts[j:k]
                    j = k
            if j != len(forecasts):
                raise ValueError('Cell count mismatch')
            packets.clear()
            preds.clear()
            last = done
            progress(done)
    tmp = dest.with_suffix('.partial')
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    tmp.replace(dest)
    offsets = np.cumsum([0] + [len(arr) for arr in cells])
    return save_arrays(dest.with_suffix('.npz'), forecasts=np.concatenate(cells), offsets=offsets)


def published_block(net, panels, rep, i, path):
    """Save one original-scale prediction vector per full mask, in row-major order."""
    from factorial_real import score
    cells, results = {}, {}

    class Recorder:
        def predict(self, observed, mask):
            self.pred = net.predict(observed, mask)
            return self.pred

    recorder = Recorder()
    for p in PAPERS:
        results[p] = score(recorder, panels[p, rep], i)
        cells[p] = recorder.pred
    sha = save_arrays(path.with_suffix('.npz'), **cells)
    return results, sum(len(arr) for arr in cells.values()), sha


def synthetic(device, name, sha, net):
    """Use the original synthetic scorer, retaining all errors in canonical order."""
    folder = OUT / name
    with (folder / 'synthetic.lock').open('a') as fd:
        if not claim(fd) or ready(name, 'synthetic', sha):
            return
        start = time.monotonic()
        dest = folder / 'synthetic.csv'

        def progress(n):
            summary(name, 'synthetic', device, sha, n, time.monotonic()-start, linked=LINKED)

        progress(0)
        cells = synthetic_scores(net, device, synthetic_bank(device), dest, progress)
        results = synthetic_units(dest)
        summary(name, 'synthetic', device, sha, TOTAL['synthetic'], time.monotonic()-start,
                results, linked=LINKED, csv=digest(dest), forecasts=cells)


def published(device, name, sha, net):
    """Share immutable blocks of 25 forecasts. A failed worker leaves its block unclaimed."""
    from factorial_real import PANELS, archive as load_panels
    folder = OUT / name
    parts = folder / 'parts'
    parts.mkdir(exist_ok=True)
    files = {(rep, i): parts / f'{rep}-{i}.json' for rep, i in TASKS}
    cache = {}

    def publish():
        # Only one worker updates the summary at a time. A worker exiting while a
        # peer still holds a task never marks the sample as complete.
        with (folder / 'published.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if ready(name, 'published', sha):
                return True
            for key, path in files.items():
                if key in cache or not path.exists():
                    continue
                part = read(path)
                if (part['weights'] != sha or part['panels'] != PANELS
                        or (part['rep'], part['i']) != key or part['name'] != name
                        or list(part['values']) != PAPERS):
                    raise ValueError(f'Incompatible results in {path}')
                cache[key] = part
            hidden = sum(r['hidden'] for r in cache.values())
            seconds = sum(r['seconds'] for r in cache.values())
            devices = sorted(set(r['device'] for r in cache.values()))
            done = len(cache) * len(PAPERS)
            moments = None
            if done == TOTAL['published']:
                if hidden != 6181679:
                    raise ValueError(f'Unexpected hidden-cell count {hidden}')
                scores = {key: [(a['att']**2, a['cell'], a['att'])
                                for a in r['values'].values()] for key, r in cache.items()}
                moments = published_units(scores)
            summary(name, 'published', device, sha, done, seconds, moments, hidden=hidden,
                    panels=PANELS, devices=devices)
            if done % 500 == 0 and done:
                print(time.ctime(), device, name, done, 'published')
            return moments is not None

    if publish():
        return
    panels, _ = load_panels()
    for key, path in files.items():
        if key in cache or path.exists():
            continue
        with path.with_suffix('.lock').open('a') as lock:
            if not claim(lock) or path.exists():
                continue
            start = time.monotonic()
            rep, i = key
            results, hidden, cells = published_block(net, panels, rep, i, path)
            put(path, dict(name=name, rep=rep, i=i, device=device, weights=sha, panels=PANELS,
                           seconds=time.monotonic()-start, values=results, hidden=hidden,
                           forecasts=cells))
            if publish():
                return
    if not publish():
        print(device, name, 'remaining blocks claimed by another worker')


def evaluate(device, name, sample):
    path, sha = load_checkpoint(name)
    (OUT / name).mkdir(exist_ok=True, parents=True)
    net = None
    for key, worker in [('synthetic', synthetic), ('published', published)]:
        if sample in ('both', key) and not ready(name, key, sha):
            if net is None:
                net = network(device, JOBS[name][0], path)
            print(time.ctime(), device, name, key)
            worker(device, name, sha, net)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('device', nargs='?', choices=['cuda', 'xpu'])
    cli.add_argument('name', nargs='?', choices=[n for n, (w, _) in JOBS.items() if w != 768])
    cli.add_argument('--archive', action='store_true')
    cli.add_argument('--bench', action='store_true')
    cli.add_argument('--width', type=int, choices=WIDTHS)
    cli.add_argument('--sample', choices=['both', *TOTAL], default='both')
    args = cli.parse_args()
    if args.archive:
        return archive()
    if not args.device or not (args.bench or args.name):
        cli.error('Provide device and name, device and --bench, or --archive')
    import torch
    torch.set_num_threads(1)
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
    if args.bench:
        return benchmark(args.device, [args.width] if args.width else WIDTHS)
    return evaluate(args.device, args.name, args.sample)


if __name__ == '__main__':
    main()
