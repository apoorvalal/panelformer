"""Moderate-panel experiment, isolated from the completed continuation sweep.

Prepare the three synthetic banks with bash env.sh cold_train.py cpu --prepare.
Start GPU workers with cold_service.sh only after the original validation audit.
"""
import argparse
import csv
import functools
import math
import os
import shutil
import subprocess
import sys
import time
import types

import numpy as np
import torch

from common import ROOT, WORK, PILOT, digest, read, put, lock
from cold_data import get_batch, write_eval, load_eval, DESIGN, SIZES
from engine import batch, predict
from matrixformer._model import FrozenModel
from matrixformer._inference import bucket_means
from scoring import score

BASE = WORK / 'cold-warm'
SOURCE = WORK / 'tabular-src'
REVISION = '9c28633de0045bb51fc190a8941c12a8b7c3ac7d'
PKG = SOURCE / 'mcpfn/src/tabimpute'
ASSETS = PILOT / 'reference/matrixformer/assets'
CONFIG = PILOT / 'weights/matrixformer/impute/config.json'
WARM = CONFIG.with_name('best_validation_checkpoint.pth')
GRID = ROOT / 'cold-warm-grid.csv'
TOTAL = 12500
WARMUP = 600
PILOT_STEPS = 800
PILOT_SEED = 7291
PEAKS = {'scratch': (3e-5, 1e-4, 2e-4), 'TabImpute': (1e-6, 5e-6, 1e-5)}
PILOT_WEIGHT = {'cuda': '0', 'xpu': 'ATT_only'}
BANKS = {'tune': (920064, 64), 'dev': (920100, 100), 'holdout': (920500, 500)}
SCHEDULE = (0,100,252,500,1000,1500,2000,5000,10000,25000,50000)
DEVICE = {7201:'cuda', 7202:'cuda', 7203:'xpu'}
STATUS = BASE/'status'
WEIGHTS = BASE/'weights'
PILOTS = BASE/'pilots'
GIB = 2**30


def grid():
    with GRID.open() as f:
        rows = list(csv.DictReader(f))
    expected = {(s,w,k) for s in PEAKS for k in DEVICE for w in ('0','10','ATT_only')}
    assert len(rows)==len(expected) and {(r['start'],r['weight'],int(r['seed'])) for r in rows}==expected
    for r in rows:
        assert DEVICE[int(r['seed'])]==r['device'] and r['source']=='IFE' and r['assignment']=='mixture'
        assert int(r['updates'])==TOTAL and int(r['panels'])==TOTAL*4 and int(r['panels_per_update'])==4
        assert tuple(map(int,r['checkpoints'].split()))==SCHEDULE
    return rows


def identity():
    rev = subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
    assert rev==REVISION
    metadata=read(ASSETS/'checkpoints.json')
    release=metadata['experts']['impute']
    assert digest(CONFIG)==release['config_sha256'] and digest(WARM)==release['checkpoint_sha256']
    assert digest(PKG/'data/borders.pt')==digest(ASSETS/'borders.pt')==metadata['borders_sha256']
    # Match the immutable upstream module regardless of the author's build directory.
    expected, = [sha for key, sha in read(CONFIG)['source_sha256'].items()
                 if Path(key).as_posix().endswith('mcpfn/src/tabimpute/model/model_new_stable.py')]
    assert digest(PKG/'model/model_new_stable.py')==expected
    files=[ROOT/f for f in ('cold_train.py','cold_data.py','cold_score.py','design.py','scoring.py','engine.py')]
    files += [GRID, CONFIG, ASSETS/'checkpoints.json', PKG/'model/model_new_stable.py',
              PKG/'model/positional.py', PILOT/'reference/train_probe.py',
              PILOT/'reference/scaling_data.py', PILOT/'reference/matrixformer/_model.py',
              PILOT/'reference/matrixformer/_inference.py', PILOT/'reference/calibrate.py']
    files += sorted((PILOT/'reference/pypanelsim').rglob('*.py'))
    return dict(revision=rev,files={str(p.relative_to(ROOT.parent)):digest(p) for p in files},
                banks={k:digest(BASE/f'banks/{k}.npz') for k in BANKS},rows=grid(),
                shapes=[list(sh) for sh in SIZES],peaks={k:list(v) for k,v in PEAKS.items()},
                schedule=list(SCHEDULE), hf=metadata['revision'])


@functools.lru_cache
def source_class():
    # Import only the upstream model, avoiding unrelated tree-prior dependencies
    # pulled in by the package's top-level interface.
    ns=types.ModuleType("tabimpute")
    ns.__path__=[str(PKG)]
    sys.modules['tabimpute']=ns
    from tabimpute.model.model_new_stable import TabImputeModelStable
    return TabImputeModelStable


def model_for(start,seed,device):
    cfg=read(CONFIG)['model']
    model=FrozenModel(cfg)
    if start=='scratch':
        ctor=source_class()
        # CPU initialization and output head come from upstream, no teacher/student weights.
        torch.manual_seed(seed)
        upstream=ctor(**cfg)
        model.load_state_dict(upstream.state_dict(),strict=True)
        del upstream
    elif start=='TabImpute':
        model.load_state_dict(torch.load(WARM,map_location='cpu',weights_only=True)['model'],strict=True)
    else:
        raise ValueError(start)
    assert len(model.state_dict())==254
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==77998496
    assert all(p.dtype==torch.float32 and torch.isfinite(p).all() for p in model.parameters())
    # The released config has zero dropout. The adapter uses the same differentiable
    # block_forward for both starts on both backends.
    return model.eval().to(device),bucket_means('cpu').to(device)


def learning_rate(step,peak):
    # mcpfn/scripts/streamed_large_matrix_training.py, 1-based step.
    if not 1<=step<=TOTAL:
        raise ValueError(step)
    if step<=WARMUP:
        return peak*step/WARMUP
    x=(step-WARMUP)/(TOTAL-WARMUP)
    return peak*(.05+.95*.5*(1+math.cos(math.pi*x)))


def objective(err,lens,weight):
    parts=err.split(lens)
    cell=sum(p.square().mean() for p in parts)/4.
    att=sum(p.mean().square() for p in parts)/4.
    loss=att if weight=='ATT_only' else (cell+float(weight)*att)/(1+float(weight))
    return torch.stack([loss,cell,att])


def update(model,means,device,opt,weight,peak,seed,i):
    lr=learning_rate(i+1,peak)
    for g in opt.param_groups:
        g['lr']=lr
    y,w=get_batch(seed,i)
    chunk=2 if y.shape[1:]==(100,54) else 4
    opt.zero_grad(set_to_none=True)
    losses=torch.zeros(3,device=device)
    for j in range(0,4,chunk):
        x,idx,target,v,lens=batch(y[j:j+chunk],w[j:j+chunk],device)
        with torch.autocast(device,dtype=torch.bfloat16):
            err=target-predict(model,means,x,idx)*v
            values=objective(err,lens,weight)
        values[0].backward()
        losses+=values.detach()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=False)
    stats=tuple(losses.tolist())+(norm.item(),)
    if not all(map(math.isfinite,stats)):
        raise FloatingPointError((seed,weight,i,stats))
    opt.step()
    return (i+1,4*(i+1),*y.shape[1:],lr,*stats)


def save_atomic(obj,path):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)


def heartbeat(device,**fields):
    put(STATUS/f'{device}.json',dict(updated=time.time(),device=device,**fields))


def run_one(device,fp,start,weight,seed,peak,trial=None,tune=None):
    pilot=trial is not None
    name=f'{start}-{weight}-{seed}'+(f'-pilot{trial}' if pilot else '')
    end=PILOT_STEPS if pilot else TOTAL
    state=STATUS/f'{name}.json'
    mark=read(state,{})
    if mark:
        assert mark['fp']==fp and mark['peak']==peak
    if mark.get('done'):
        if not pilot:
            assert all((WEIGHTS/f'{name}-{n}.pt').exists() for n in SCHEDULE)
        return
    print(time.ctime(),'starting',device,name,peak,flush=True)
    heartbeat(device,job=name,phase='loading',step=0,total=end)
    model,means=model_for(start,seed,device)
    opt=torch.optim.AdamW(model.parameters(),lr=peak,weight_decay=.02,betas=(.9,.999),eps=1e-8,fused=True)
    resume=BASE/'resume'/f'{name}.pt'
    first=0
    if resume.exists():
        s=torch.load(resume,map_location='cpu',weights_only=True)
        assert s['fp']==fp and s['peak']==peak and s['name']==name
        first=s['step']
        model.load_state_dict(s['model'],strict=True)
        opt.load_state_dict(s['optimizer'])
        del s
    def checkpoint(n):
        assert all(torch.isfinite(p).all().item() for p in model.parameters())
        if not pilot and n in SCHEDULE:
            dest=WEIGHTS/f'{name}-{n}.pt'
            # Atomic resume precedes publication. On restart, publish if the
            # process stopped between the two writes.
            if not dest.exists():
                save_atomic(model.state_dict(),dest)
    log=BASE/'logs'/f'{name}.csv'
    headers='step,panels,units,periods,lr,loss,cell,att,grad'
    if first:
        lines=log.read_text().splitlines()
        assert lines[0]==headers and len(lines)>first
        if len(lines)>first+1:
            tmp=log.with_suffix('.recovered')
            tmp.write_text('\n'.join(lines[:first+1])+'\n')
            tmp.replace(log)
    else:
        log.write_text(headers+'\n')
    checkpoint(first*4)
    clock=time.monotonic()
    with log.open('a',buffering=1) as f:
        writer=csv.writer(f)
        for i in range(first,end):
            try:
                row=update(model,means,device,opt,weight,peak,seed,i)
            except FloatingPointError as exc:
                if not pilot:
                    raise
                # One transient accelerator fault should not disqualify a rate.
                # A nonfinite update was detected before opt.step().
                try:
                    row=update(model,means,device,opt,weight,peak,seed,i)
                except FloatingPointError:
                    put(state,dict(fp=fp,peak=peak,job=name,done=True,rejected=True,
                                   reason=repr(exc),step=i,total=end,updated=time.time()))
                    print(time.ctime(),'rejected nonfinite pilot',name,i,flush=True)
                    return
            writer.writerow(row)
            step=i+1
            if step%25==0 or step==first+1 or step==end:
                progress=dict(job=name,fp=fp,peak=peak,phase='pilot' if pilot else 'training',
                              step=step,total=end,epoch=step/250,loss=row[5],grad=row[-1],
                              seconds_per_step=(time.monotonic()-clock)/(step-first),done=False)
                heartbeat(device,**progress)
                put(state,progress)
            if (step%500==0 or step==end or (not pilot and 4*step in SCHEDULE)):
                if not all(torch.isfinite(p).all().item() for p in model.parameters()):
                    raise FloatingPointError(f'Nonfinite parameter at {name}:{step}')
                save_atomic(dict(name=name,fp=fp,peak=peak,step=step,model=model.state_dict(),
                                 optimizer=opt.state_dict()),resume)
                checkpoint(step*4)
    del opt
    model.zero_grad(set_to_none=True)
    metrics={}
    if pilot:
        scores=score(model,means,device,tune,PILOTS/f'{name}.csv',None)
        risk=[float(np.mean([scores[k]['att_mse'] for k in pair])) for pair in DESIGN]
        metrics=dict(random_mse=risk[0],selected_mse=risk[1])
    put(state,dict(fp=fp,peak=peak,job=name,done=True,step=end,total=end,epoch=end/250,
                   updated=time.time(),**metrics))
    # Only this job's own temporary optimizer state is retired.
    resume.unlink(missing_ok=True)
    print(time.ctime(),'finished',name,metrics,flush=True)


def tune_peak(device,fp,start,tune):
    for i,lr in enumerate(PEAKS[start]):
        run_one(device,fp,start,PILOT_WEIGHT[device],PILOT_SEED,lr,i,tune)
    # Each objective gets the same stream, initial parameters and GPU at every rate.
    output=PILOTS/f'{start}-choice.json'
    deadline=time.monotonic()+14400
    while not output.exists():
        heartbeat(device,phase='selecting rate',job=start)
        summaries=[]
        for i,lr in enumerate(PEAKS[start]):
            runs=[read(STATUS/f'{start}-{w}-{PILOT_SEED}-pilot{i}.json',{}) for w in PILOT_WEIGHT.values()]
            if all(v.get('done') for v in runs):
                assert all(v['fp']==fp and v['peak']==lr for v in runs)
                risk=None if any(v.get('rejected') for v in runs) else float(np.mean([v['selected_mse'] for v in runs]))
                summaries.append(dict(peak=lr,risk=risk))
        if len(summaries)==len(PEAKS[start]):
            candidates=[r for r in summaries if r['risk'] is not None]
            if not candidates:
                raise FloatingPointError(f'No finite pilot for {start}')
            pick=min(candidates,key=lambda r:(r['risk'],r['peak']))
            # Both workers compute the deterministic answer, only CUDA publishes it.
            if device=='cuda':
                put(output,dict(fp=fp,start=start,candidates=summaries,**pick))
                break
        if time.monotonic()>deadline:
            raise TimeoutError(f'Waiting for paired pilots for {start}')
        time.sleep(10)
    choice=read(output)
    assert choice['fp']==fp and choice['start']==start
    return choice['peak']


def prepare():
    for key in ('banks','weights','resume','logs','pilots','status'):
        (BASE/key).mkdir(exist_ok=True,parents=True)
    for name,(seed,count) in BANKS.items():
        path=BASE/f'banks/{name}.npz'
        if not path.exists():
            write_eval(path,seed,count)
        load_eval(path,seed,count)
    version=identity()
    file=BASE/'manifest.json'
    if file.exists():
        assert read(file)==version, 'Existing queue manifest differs'
    else:
        put(file,version)
    print('Prepared synthetic inputs and manifest for',len(grid()),'trajectories')


def gate():
    audit=read(WORK/'final-audit.json',{})
    expected=dict(complete=True,trained_runs=108,full_states=217,full_task_rows=846300,
                  matched_duration_states=36,original_checkpoints_checked=216)
    return all(audit.get(k)==v for k,v in expected.items()) and not audit.get('pending')


def main(device):
    handle=lock('cold-warm-'+device)
    version=read(BASE/'manifest.json')
    assert version and version==identity()
    fp=digest(BASE/'manifest.json')
    while not gate():
        heartbeat(device,phase='waiting for completed 108-run audit')
        time.sleep(30)
    if shutil.disk_usage(BASE).free<70*GIB and not list(WEIGHTS.glob('*.pt')):
        raise RuntimeError('Need 70 GiB free for checkpoint storage')
    gpu=getattr(torch,device)
    assert gpu.is_available() and gpu.is_bf16_supported()
    print(time.ctime(),gpu.get_device_name(),torch.__version__,'verified inputs',fp,flush=True)
    torch.set_num_threads(2)
    if device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
    tune=load_eval(BASE/'banks/tune.npz',*BANKS['tune'])
    rates={}
    # Paired workers tune both starts before splitting into unequal main queues.
    for start in PEAKS:
        rates[start]=tune_peak(device,fp,start,tune)
    for start in PEAKS:
        for r in version['rows']:
            if r['device']==device and r['start']==start:
                run_one(device,fp,start,r['weight'],int(r['seed']),rates[start])
    heartbeat(device,phase='training complete',rates=rates)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('device',choices=('cuda','xpu','cpu'))
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        assert args.device=='cpu'
        prepare()
    else:
        assert args.device!='cpu'
        try:
            main(args.device)
        except Exception as e:
            if not isinstance(e,BlockingIOError):
                heartbeat(args.device,phase='error',error=repr(e))
            raise
