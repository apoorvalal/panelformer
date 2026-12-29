"""Original 25-study bank validation and single-case scorer."""
import csv
import hashlib
import json

import numpy as np
from full_mf import SEEDS, checkpoint
from full_observed import D, SC, path, rows

PANELS = '9dbd923bf55fadee3ff5a9a76016d552ec4b80ebb78261f69de466dfafde5a08'
SCORES = 'dba1e068a544f1fe741d9eda2040721d733aa691437c61212711cc65a6856632'




def archive():
    panels = {}
    h = hashlib.sha256()
    for r in sorted(rows(), key=lambda x: (x['paper'], x['rep'])):
        key = r['paper'], r['rep']
        with np.load(path(r)) as a:
            y, masks, actual, onset = (a[k] for k in ('y', 'masks', 'actual', 'placebo'))
            if a['t0'] != r['t0'] or y.shape != (r['n'], r['t']):
                raise ValueError(key)
        h.update(json.dumps(r, sort_keys=True).encode())
        for x in (y, masks, actual, onset):
            h.update(x.tobytes())
        # Preserve natural gaps and censor at actual adoption, including reversals.
        expected = np.isfinite(y) & (onset[..., None] >= 0) & (np.arange(r['t']) >= onset[..., None])
        if (not np.isnan(y[actual]).all() or masks[:, :, :r['t0']].any()
                or not np.array_equal(masks, expected)):
            raise ValueError(f'Invalid placebo mask {key}')
        panels[key] = y, masks, np.nanstd(y[:, :r['t0']])
    if h.hexdigest() != PANELS or len(panels) != 250:
        raise ValueError('Published panels changed')

    with (D / 'errors.csv').open() as f:
        jobs = {(a['paper'], int(a['rep']), int(a['i']), int(a['seed'])): a
                for a in csv.DictReader(f) if a['start'] == 'warm'}
    encoded = json.dumps([jobs[k] for k in sorted(jobs)], sort_keys=True).encode()
    if hashlib.sha256(encoded).hexdigest() != SCORES or len(jobs) != 13500:
        raise ValueError('Published warm forecasts changed')
    weights = {s: checkpoint('archive-warm-mixed50', s)[1] for s in SEEDS}
    for (p, rep, i, s), a in jobs.items():
        y, masks, _ = panels[p, rep]
        if (a['weights'] != weights[s] or a['scenario'] != ' '.join(map(str, SC[i]))
                or y.shape != (int(a['n']), int(a['t'])) or masks[i].sum() != int(a['hidden'])):
            raise ValueError((p, rep, i, s))
    return panels, jobs


def score(net, panel, i):
    y, masks, sd = panel
    mask = masks[i]
    pred = net.predict(np.where(mask, np.nan, y), mask)
    if pred.shape != (int(mask.sum()),) or not np.isfinite(pred).all() or not sd > 0:
        raise ValueError('Invalid forecast or pre-period scale')
    err = (y[mask] - pred) / sd
    return dict(att=float(err.mean()), cell=float(np.mean(err**2)))
