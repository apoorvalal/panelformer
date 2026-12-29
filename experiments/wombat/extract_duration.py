"""Export only matched, aggregate ATT estimates. No model or evaluation data needed."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def export(source, dest):
    meta = {}
    def read(name):
        file = source / name
        meta[name] = hashlib.sha256(file.read_bytes()).hexdigest()
        with file.open(newline="") as f:
            return list(csv.DictReader(f))

    def save(name, rows):
        with (dest/name).open('w', newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    rows, contrasts = [], []
    for r in read("checkpoints.csv"):
        assert int(r["seed"]) == 7201
        # The report defines a gain as a reduction in RMSE. Use increases
        # everywhere in the appendix, reversing the endpoints as well.
        lo, hi = json.loads(r["att_gain_ci95"])
        delta = -float(r["att_gain_pct"])
        assert math.isclose(delta, 100*(float(r["att_rmse"])/float(r["att_rmse50"])-1), abs_tol=1e-9)
        row = {k:r[k] for k in ("sample","width","arm","epoch","seed","blocks","cases","att_rmse","cell_rmse")}
        rows.append(dict(row, change_pct=delta or 0., lo95=-hi or 0., hi95=-lo or 0.))
    samples = {"original25":21,"synthetic":500}
    rows = [r for r in rows if r["sample"] in samples]
    expected = {(s,w,'fresh',e) for s in samples for w in (192,768) for e in range(50,101,10)}
    expected |= {(s,192,'replay',60) for s in samples}
    assert len(rows)==26
    assert {(r['sample'],int(r['width']),r['arm'],int(r['epoch'])) for r in rows} == expected
    assert all(int(r["blocks"]) == samples[r["sample"]] for r in rows)
    # Reuse the historical rows and the replay control. The extended analysis
    # independently recomputes the earlier fresh rows on identical resamples.
    extension = [r for r in read("198/duration.csv") if r["sample"] in samples]
    key = lambda r: (r['sample'],int(r['width']),int(r['epoch']))
    prior = {key(r): r for r in rows if r['arm']=='fresh'}
    required = {(s,w,e) for s in samples for w in (192,768,1248) for e in range(50,101,10)
                if w!=1248 or e not in (80,90)}
    assert len(extension)==len(required) and {key(r) for r in extension}==required
    for row in extension:
        assert row['arm']=='fresh' and row['seed']=='7201'
        assert int(row['blocks'])==samples[row['sample']]
        if int(row['width'])==1248:
            rows.append(row)
        else:
            old = prior[key(row)]
            for field in ('att_rmse','cell_rmse','change_pct','lo95','hi95'):
                assert math.isclose(float(row[field]),float(old[field]),abs_tol=1e-10)
    for r in rows:
        r.pop('cell_rmse')
        if r['sample']!='original25' or r['epoch']!='100':
            r['change_pct']=''
        if not r['change_pct'] or r['width']!='1248':
            r['lo95']=r['hi95']=''
    dest.mkdir(exist_ok=True,parents=True)
    save('duration.csv',rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"aggregates")
    args = parser.parse_args()
    export(args.report,args.out)
