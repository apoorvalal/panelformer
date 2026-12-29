"""Export cell-loss curves and matched ATT errors from the private inputs."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLES = {'synthetic': 8000, 'original25': 4500}
SMALL, LARGE = 'Qwen2.5-0.5B', 'Qwen3-14B'
COLD6, COLD78, WARM = '6.34M cold', '78M cold', '78M warm'


def export(root, out):
    work = root / 'panel-ablation-plan/work'
    small, large = root/'wombat-qwen', root/'wombat-qwen-large'
    hashes = {}

    def source(path):
        raw = path.read_bytes()
        hashes[str(path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
        return raw.decode()

    def rows(path):
        return list(csv.DictReader(source(path).splitlines()))

    def read(path):
        return json.loads(source(path))

    logs = {
        COLD6: work/'wombat/grid/logs/w192-s7201.csv',
        COLD78: work/'links/logs/scratch-0-7201.csv',
        WARM: work/'links/logs/TabImpute-0-7201.csv',
        SMALL: small/'runs/fresh/train.csv',
        LARGE: large/'runs/fresh/train.csv',
    }
    losses, errors, intervals = [], [], []
    layout = None
    for model, path in logs.items():
        data = rows(path)
        assert len(data) == (25000 if model == SMALL else 12500)
        shapes = [(int(r['units']), int(r['periods'])) for r in data[:12500]]
        if layout is None:
            layout = shapes
        assert layout == shapes
        for i, r in enumerate(data, 1):
            assert int(r['step']) == i and int(r['panels']) == 4*i
            assert float(r['loss']) == float(r['cell'])
            assert all(0 <= float(r[k]) < math.inf for k in ('cell','att'))
        for i in range(0, len(data), 250):
            block = data[i:i+250]
            losses.append(dict(model=model, seed=7201, epoch=i//250+1,
                cell_mse=statistics.mean(float(r['cell']) for r in block),
                att_rmse=math.sqrt(statistics.mean(float(r['att']) for r in block))))

    def add(model, epoch, sample, value):
        assert 0 < value < math.inf
        errors.append(dict(model=model, seed=7201, epoch=epoch, sample=sample,
                           cases=SAMPLES[sample], att_rmse=value))

    parity = read(work/'wombat/grid/parity.json')
    for key, sample in [('synthetic','synthetic'),('published','original25')]:
        add(WARM, 50, sample, parity[key]['fits'][WARM]['7201'])
    scores = [(COLD6,root/'wombat-long/eval/fresh/w192-s7201',50),
              (COLD78,root/'wombat-long/eval/fresh/w768-s7201',50),
              (SMALL,small/'eval/fresh',50), (SMALL,small/'eval/fresh',100),
              (LARGE,large/'eval/fresh',50)]
    bank = None
    for name, base, epoch in scores:
        info = read(base/f'e{epoch:03d}/done.json')
        assert info['seed'] == 7201 and info['epoch'] == epoch and info['arm'] == 'fresh'
        assert info['complete'] and info['done'] >= sum(SAMPLES.values())
        if bank is None:
            bank = info['banks']
        assert info['banks'] == bank
        for sample in SAMPLES:
            if epoch==100 and sample=="synthetic":
                continue
            value = info['samples'][sample]['att_rmse']
            if name in (COLD6,COLD78) and sample in ('synthetic','original25'):
                key = 'synthetic' if sample == 'synthetic' else 'published'
                assert math.isclose(parity[key]['fits'][name]['7201'], value, abs_tol=1e-8)
            add(name,epoch,sample,value)
    streams = [read(base/'runs/fresh/e050/metadata.json')['stream_hash'] for base in (small,large)]
    assert streams[0] == streams[1]
    targets = {(r['model'],r['epoch'],r['sample']): r['att_rmse'] for r in errors}
    for name,folder in [(SMALL,small),(LARGE,large)]:
        for row in rows(folder/'contrasts.csv'):
            epoch, sample = int(row['epoch']), row['sample']
            if epoch!=50 or sample!='original25' or row['reference']!='78M':
                continue
            ref = {'78M': COLD78,'6.34M': COLD6,SMALL: SMALL,'Qwen e50': SMALL}.get(row['reference'])
            if ref is None:
                continue
            assert int(row['seed'])==7201
            expected=100*(targets[name,epoch,sample]/targets[ref,50,sample]-1)
            assert math.isclose(expected,float(row['change_pct']),abs_tol=1e-8)
            intervals.append(dict(model=name, epoch=epoch, reference=ref, reference_epoch=50,
                                  sample=sample, blocks=int(row['blocks']),
                                  **{k:float(row[k]) for k in ('change_pct','lo95','hi95')}))
    assert len(errors)==11 and len(intervals)==2 and len(losses)==300
    losses=binned(losses)
    out.mkdir(parents=True,exist_ok=True)
    for key, data in [('training',losses),('scores',errors),('contrasts',intervals)]:
        with (out/f'qwen_{key}.csv').open('w',newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=data[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    print("Exported",len(losses),"loss bins and",len(errors),"scores.")

def binned(losses):
    result=[]
    for model in dict.fromkeys(r["model"] for r in losses):
        points={int(r['epoch']):float(r['cell_mse']) for r in losses if r['model']==model}
        for end in range(5,51,5):
            value=sum(points[e] for e in range(end-4,end+1))/5
            result.append(dict(model=model,seed=7201,epoch=end,cell_mse=value))
    return result
if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace',type=Path)
    parser.add_argument('--out',type=Path,default=HERE/'aggregates')
    opts=parser.parse_args()
    export(opts.workspace,opts.out)
