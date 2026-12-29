"""Check the four Wombat figures against aggregate data. Optionally save PNGs.

The paper contains all plot code and numbers. Check its literals before running
its four plotting cells, so a change in the estimates cannot silently drift.
"""
import argparse
import ast
import csv
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]/'paper'/'warm-start.qmd'
LABELS = ['size', 'duration', 'mix', 'qwen']


def read(name):
    with (HERE/'aggregates'/f'{name}.csv').open(newline='') as stream:
        return list(csv.DictReader(stream))


def check(a, b):
    if a is None or b is None:
        if a != b:
            raise ValueError("Missing scores differ")
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            check(x,y)
    elif isinstance(a,dict):
        if a.keys()!=b.keys():
            raise ValueError('Evaluation samples changed')
        for k in a:
            check(a[k], b[k])
    elif not math.isclose(a, b, rel_tol=0, abs_tol=5.01e-7):
        raise ValueError(f'Manuscript value {a} differs from {b}')


def verify(cells):
    inputs = {}
    for cell in cells:
        for node in ast.parse(cell).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0], ast.Name):
                k = node.targets[0].id
                if k in ('size_rmse','duration_rmse','calibration_changes','qwen_losses','qwen_scores'):
                    inputs[k] = ast.literal_eval(node.value)

    rows = read('size_figure')
    if len(rows)!=10 or any(r['seeds']!='7201|7202' for r in rows):
        raise ValueError('All five widths must use the same two seeds')
    size = {(r['sample'],int(r['width'])):float(r['att_rmse']) for r in rows}
    models = [48,192,384,768,1248]
    samples = ['synthetic', 'original25']
    check(inputs['size_rmse'],{s:[size[s,w] for w in models] for s in samples})
    panels = samples
    rows = [r for r in read('duration') if r['sample'] in panels]
    values = {(r['sample'],r['arm'],int(r['width']),int(r['epoch'])):float(r['att_rmse'])
              for r in rows if r['seed']=='7201'}
    if len(rows)!=34 or len(values)!=34:
        raise ValueError('Expected six checkpoints for 6.34M and 78M, four for 198M and one replay per sample for seed 7201')
    check(inputs['duration_rmse'],{s:[[values[s,'fresh',w,e] for e in (range(50,101,10) if w!=1248 else (50,60,70,100))]
          for w in [192,768,1248]]+[values[s,'replay',192,60]] for s in panels})
    change = {(r['arm'],int(r['width'])):[float(r[k]) for k in ['change_pct','lo','hi']]
              for r in read('curriculum') if r['sample']=='original25'}
    check(inputs['calibration_changes'], [change[a,w] for a in ['dependence','fitted'] for w in [192,768]])
    models = ['Qwen3-14B','Qwen2.5-0.5B','6.34M cold','78M cold','78M warm']
    losses = {(r['model'],int(r['epoch'])):float(r['cell_mse']) for r in read('qwen_training') if r['seed']=='7201'}
    scores = {(r['model'],r['sample']):float(r['att_rmse']) for r in read('qwen_scores')
              if r['seed']=='7201' and r['epoch']=='50'}
    if len(scores)!=10 or len(losses)!=50:
        raise ValueError('Unexpected Qwen comparison coverage')
    check(inputs['qwen_losses'],[[losses[m,e] for e in range(5,51,5)] for m in models])
    # The published warm checkpoint uses the current full-grid validation summary.
    with (HERE.parent/'full-grid/results/validation/summary.csv').open(newline='') as f:
        warm, = [float(r['rmse']) for r in csv.DictReader(f)
                 if r['group'] == 'all' and r['model'] == 'warm']
    assert round(warm, 5) == round(scores['78M warm', 'original25'], 5)
    scores['78M warm', 'original25'] = warm
    check(inputs['qwen_scores'], [[scores[m, s] for s in samples] for m in models])
    print('Verified 50 five-epoch loss bins and 10 matched ATT scores.')
    print('Verified the 10 size estimates, 34 duration estimates and four paired curriculum contrasts.')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, help='Render the four verified plots in this directory')
    opts=cli.parse_args()
    chunks = re.findall(r'^\x60{3}\{python\}\n(.*?)^\x60{3}\s*$', PAPER.read_text(), re.M|re.S)
    cells = []
    for name in LABELS:
        cell, = [c for c in chunks if c.startswith('#| label: fig-wombat-'+name+'\n')]
        cells.append(cell)
    verify(cells)
    if opts.out:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        opts.out.mkdir(parents=True, exist_ok=True)
        env = {}
        for name,cell in zip(LABELS,cells):
            # Quarto displays each cell inline. The standalone version saves it.
            code = cell.rstrip().removesuffix('plt.show()')
            exec(compile(code, f'{PAPER.name}#fig-wombat-{name}', 'exec'), env)
            path = opts.out/f'wombat-{name}.png'
            env['fig'].savefig(path,dpi=195,bbox_inches='tight',pad_inches=.04)
            plt.close(env['fig'])
            print(path)


if __name__=='__main__':
    main()
