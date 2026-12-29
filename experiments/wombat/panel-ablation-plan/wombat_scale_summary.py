"""Paired comparisons for the extended experiment. Original results stay intact."""
import os
import numpy as np
from common import WORK, put, read
import wombat_parity as parity

BASE=WORK/'wombat/large'
GRID=WORK/'wombat/grid'
def main():
    os.umask(0o077)
    for width in parity.we.WIDTHS:
        for seed in parity.we.SEEDS:
            for sample in parity.BOOT_SEEDS:
                sub=f'eval/w{width}-s{seed}/{sample}.json'
                score=read(GRID/sub,{})
                if not score.get('complete'):continue
                (BASE/sub).parent.mkdir(exist_ok=True,parents=True)
                if not (BASE/sub).is_file():put(BASE/sub,score)
                assert read(BASE/sub)==score
    parity.we.WIDTHS=(*parity.we.WIDTHS,1248)
    parity.SIZES.update({1248:'198M'})
    results=parity.report(BASE)
    comparisons=[]
    for sample,rs in parity.BOOT_SEEDS.items():
        for r in results[sample]['comparisons']:
            if r['width']!=1248 or r['reference']!='cold':continue
            def pool(width):
                return np.mean([read(BASE/f'eval/w{width}-s{s}/{sample}.json')['units']
                                for s in r['seeds']],axis=0)
            a,b=pool(r['width']),pool(768)
            mass=np.random.default_rng(rs).multinomial(len(a),[1/len(a)]*len(a),size=10000)
            change=100*(np.sqrt((mass@a)/(mass@b))-1)
            lo,hi=np.quantile(change,[.025,.975])
            comparisons.append(dict(width=r['width'],seeds=r['seeds'],sample=sample,
                rmse=r['rmse'],cold78=r['reference_rmse'],change_pct=100*(r['ratio']-1),
                interval=[float(lo),float(hi)],blocks_improved=int(sum(a<b)),blocks=len(a)))
    put(BASE/'changes.json',comparisons)
    lines=['# Scaling above 78 million parameters','',
       'ATT RMSE relative to the 78M cold start. Each comparison uses the same seeds and panels. '
       'Negative changes indicate lower error. Intervals use 10,000 paired draws of simulation panels or study sources, holding the fits fixed.',
       '', '|Test|Model|Seeds|RMSE|78M|Change|95% interval|Blocks improved|',
       '|:---|---:|---:|---:|---:|---:|---:|---:|']
    for r in comparisons:
        lo,hi=r['interval']
        lines.append(f"|{r['sample'].title()}|{parity.SIZES[r['width']]}|{len(r['seeds'])}|{r['rmse']:.5f}|{r['cold78']:.5f}|{r['change_pct']:+.1f}%|{lo:+.1f}% to {hi:+.1f}%|{r['blocks_improved']} / {r['blocks']}|")
    if not comparisons:lines.append('\nThe first extended fit is pending.')
    lines+=['','[All paired comparisons](parity.md)']
    tmp=BASE/f'changes.{os.getpid()}.tmp'
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(BASE/'changes.md')
    print(*comparisons,sep='\n')
if __name__=='__main__':main()
