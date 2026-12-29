"""Pool block MSE vectors, pairing seeds and sources before taking square roots."""
import argparse
import numpy as np


def compare(a,b,axis):
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1] not in (21,500):
        raise ValueError("Expected matched arrays of seed by 21 sources or 500 simulated panels")
    x,y=a.mean(0),b.mean(0)
    n=len(x)
    seed=[264127,3] if axis=='calibration' else (921251 if n==21 else 920501)
    mass=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),10000)
    change=100*(np.sqrt((mass@x)/(mass@y))-1)
    return np.sqrt(x.mean()),np.sqrt(y.mean()),100*(np.sqrt(x.mean()/y.mean())-1),np.quantile(change,[.025,.975])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--candidate',nargs='+',required=True)
    cli.add_argument('--reference',nargs='+',required=True)
    cli.add_argument('--axis',choices=('calibration','width','duration','qwen'),required=True)
    a=cli.parse_args()
    def read(paths):
        return np.stack([np.load(p,allow_pickle=False) for p in paths])
    print('Candidate RMSE, reference RMSE, % change, paired 95% interval')
    print(*compare(read(a.candidate),read(a.reference),a.axis))
