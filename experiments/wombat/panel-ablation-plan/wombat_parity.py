"""Wombat fixed-fit noninferiority analysis. Run after any evaluation.

    bash recipe.sh wombat_parity.py

Outputs work/wombat/grid/parity.{json,md}. Each row pools exactly the available
seeds for that width against the same archived seeds. The released checkpoint
is a separate, fixed practical alternative. All comparisons within a sample
use identical paired bootstrap weights. An unfinished width gets no decision.
"""
import argparse
import fcntl
import os
from pathlib import Path
import time

import numpy as np

import wombat_eval as we
from common import put, read

MARGIN = 1.05
BOOT = 10_000
BOOT_SEEDS = {'synthetic': 920501, 'published': 921251}
REFERENCES = ('cold', 'warm', 'released')
SIZES = {48: '0.77M', 192: '6.34M', 384: '21.45M', 768: '78M'}
LABELS = dict(cold='78M cold', warm='78M warm', released='Released warm fit')


def compare(a, b, mass):
    """Take square roots only after pooling squared errors across seeds and blocks."""
    left = np.mean(a, axis=0)
    right = np.mean(b, axis=0)
    ratio = float(np.sqrt(left.mean() / right.mean()))
    upper = float(np.quantile(np.sqrt((mass @ left) / (mass @ right)), .95))
    return dict(rmse=float(np.sqrt(left.mean())), reference_rmse=float(np.sqrt(right.mean())),
                ratio=ratio, upper95=upper)


def calculate(sample, refs, root):
    count = 500 if sample == 'synthetic' else 21
    rng = np.random.default_rng(BOOT_SEEDS[sample])
    mass = rng.multinomial(count, np.full(count, 1/count), size=BOOT) / count
    rows = []
    fits = {}
    for width in (*we.WIDTHS, 768):
        for seed in we.SEEDS:
            if width == 768:
                fits[width, seed] = refs['cold', sample, seed]
                continue
            name = f'w{width}-s{seed}'
            info = read(root / f'eval/{name}/{sample}.json', {})
            if not info.get('complete'):
                continue
            scores = np.asarray(info['units'], dtype=float)
            if (info['done'] != we.TOTAL[sample] or info['name'] != name or
                    scores.shape != (count,) or not np.isfinite(scores).all()
                    or np.min(scores) < 0 or not np.isclose(info['att_rmse'], np.sqrt(scores.mean()))):
                raise ValueError(f'Invalid or incomplete units for {name} {sample}')
            fits[width, seed] = scores
        seeds = [s for s in we.SEEDS if (width, s) in fits]
        if not seeds:
            continue
        a = np.stack([fits[width, s] for s in seeds])
        for ref in REFERENCES:
            if width == 768 and ref == 'cold':
                continue
            matched = seeds if ref != 'released' else [7201] * len(seeds)
            key = 'warm' if ref == 'released' else ref
            b = np.stack([refs[key, sample, s] for s in matched])
            pooled = compare(a, b, mass)
            individual = [dict(seed=s, ref_seed=r, **compare(x[None], y[None], mass))
                          for s, r, x, y in zip(seeds, matched, a, b)]
            decision = pooled['upper95'] < MARGIN if len(seeds) == len(we.SEEDS) else None
            rows.append(dict(width=width, reference=ref, seeds=seeds, **pooled,
                             parity=decision, per_seed=individual))
    individual = {f'{SIZES[w]} cold': {s: float(np.sqrt(fits[w, s].mean())) for s in we.SEEDS
                                       if (w, s) in fits} for w in (*we.WIDTHS, 768)}
    individual['78M warm'] = {s: float(np.sqrt(refs['warm', sample, s].mean())) for s in we.SEEDS}
    return dict(blocks=count, bootstrap_seed=BOOT_SEEDS[sample], comparisons=rows, fits=individual)


def markdown(report):
    out = ['# Wombat · ATT RMSE by model width', '',
           'The primary comparison pairs each smaller model with the 78M cold start. '
           'The warm comparison pairs the same seeds. The released model uses warm seed 7201 throughout.',
           '', 'A ratio below 1 favors the candidate. A model meets the 5% margin when the '
           'one-sided 95% upper bound falls below 1.05. Decisions use all three training seeds.',
           '', 'We pool squared errors across fits and evaluation blocks before taking the square root. '
           'The 10,000 paired bootstrap draws resample blocks and hold the trained models fixed.']
    headings = dict(synthetic='500 latent panels', published='25 studies from 21 sources')
    for sample, title in headings.items():
        rows = report[sample]['comparisons']
        out.extend(['', '## ' + title, '',
                    '| Cold model | Reference | Fits | RMSE | Ref. RMSE | Ratio | Upper 95% | Margin |',
                    '|---:|:---|---:|---:|---:|---:|---:|:---|'])
        for r in rows:
            verdict = {None: 'Pending', True: 'Met', False: 'Unresolved'}[r['parity']]
            out.append(f"| {SIZES[r['width']]} | {LABELS[r['reference']]} | {len(r['seeds'])} | "
                       f"{r['rmse']:.5f} | {r['reference_rmse']:.5f} | "
                       f"{r['ratio']:.4f} | {r['upper95']:.4f} | {verdict} |")
        out.extend(['', '### ATT RMSE by training seed', '',
                    '| Model | 7201 | 7202 | 7203 |', '|:---|---:|---:|---:|'])
        for name, scores in report[sample]['fits'].items():
            cells = [f'{scores[s]:.5f}' if s in scores else '—' for s in we.SEEDS]
            out.append('| ' + ' | '.join([name, *cells]) + ' |')
    out.extend(['', '[Ratios and upper bounds by seed](parity.json)'])
    return '\n'.join(out) + '\n'


def report(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / 'parity.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        refs = {(start, sample, seed): data[:, 0]
                for start in ('cold', 'warm')
                for sample, seed, _, _, data in we.archive_moments(start)}
        result = dict(bootstrap_draws=BOOT, margin=MARGIN, updated=time.time(),
                      **{sample: calculate(sample, refs, root) for sample in BOOT_SEEDS})
        text = markdown(result)
        temp = root / f'parity.md.tmp.{os.getpid()}'
        temp.write_text(text)
        temp.replace(root / 'parity.md')
        put(root / 'parity.json', result)
        return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=we.BASE)
    args = cli.parse_args()
    result = report(args.root)
    for sample in BOOT_SEEDS:
        for r in result[sample]['comparisons']:
            print(sample, r['width'], r['reference'], r['seeds'], round(r['ratio'], 4),
                  round(r['upper95'], 4), r['parity'])
