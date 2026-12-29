"""Pool matched width runs across seeds 7201 and 7202, then take square roots."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

WIDTHS = {48: (766976, "0.77M"), 192: (6342944, "6.34M"), 384: (21454496, "21.45M"),
          768: (77998496, "78M"), 1248: (198030176, "198M")}
BLOCKS = {"synthetic": 500, "original25": 21}


def extract(root):
    for width,(params, label) in WIDTHS.items():
        for sample, blocks in BLOCKS.items():
            key="published" if sample=="original25" else sample
            folder=root / ("large" if width==1248 else "grid") / "eval"
            pieces=[]
            for seed in (7201,7202):
                path=folder/f"w{width}-s{seed}"/f"{key}.json"
                r=json.loads(path.read_text())
                assert r["width"]==width and r["seed"]==seed and r["complete"]
                assert r["done"]==r["total"]==(4500 if key=="published" else 8000)
                assert len(r["units"])==blocks
                pieces.append(mean(r["units"]))
                assert math.isclose(math.sqrt(pieces[-1]), r["att_rmse"])
            yield dict(width=width,parameters=params,label=label,n_seeds=2,seeds="7201|7202",
                       epoch=50,panels=50000,sample=sample,blocks=blocks,
                       att_rmse=math.sqrt(mean(pieces)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path,help="Archived work/wombat directory")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    rows=list(extract(args.root))
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"size_figure.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
