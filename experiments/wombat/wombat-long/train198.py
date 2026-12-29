"""Only the LR tail and stream index are specified here. Keep the original update."""
import argparse,csv,hashlib,os,sys,time,types,tempfile,shutil,random
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'panel-ablation-plan'))
import numpy as np
import torch
from common import put,read,digest,ROOT
import wombat_train as wt
import link_train as lt
from guard import sensors,temp,safe
STEP=250
START=12500

def archive(w,seed):
    src=wt.BASE if w==192 else lt.BASE
    name=f'w192-s{seed}' if w==192 else f'scratch-0-{seed}'
    if w==1248:
        import wombat_scale as scale
        assert seed==7201
        src=scale.BASE
        wt.PARAMS=scale.SIZES.copy()
        name=f'w1248-s{seed}'
        lm=read(src/'manifest.json')
        assert lm['driver']==digest(Path(scale.__file__))
        assert lm['parent']==digest(wt.BASE/'manifest.json')
        assert lm['accumulation'][str(w)]=='original'
    fp=digest(src/'manifest.json')
    weights=src/'weights'/f'{name}-50000.pt'
    m=read(weights.with_suffix('.json'))
    info=read(src/'status'/f'{name}.json')
    assert m['step']==info['step']==START and info['done'] and m['fp']==fp==info['fp']
    assert m['sha']==digest(weights)
    assert lt.identity()==read(lt.BASE/'manifest.json')
    wm=read((src if w==1248 else wt.BASE)/'manifest.json')
    assert wm['links']==digest(lt.BASE/'manifest.json')
    assert all(digest(ROOT/f)==h for f,h in wm['files'].items())
    path=src/'resume'/f'{name}.pt'
    s=torch.load(path,mmap=True,weights_only=True,map_location='cpu')
    assert s['name']==name and s['step']==START and s['fp']==fp
    p=torch.load(weights,mmap=True,weights_only=True,map_location='cpu')
    assert p.keys()==s['model'].keys() and all(torch.equal(p[k],v) for k,v in s['model'].items())
    if w==1248:
        assert m['sha']=='2e5c2ff8f9eb9a498969e66276c423dabcd6f4eec5324559fc4c188960350ebc'
        assert info['peak']==s['peak']==3e-5 and not info.get('small',False)
        assert all(torch.isfinite(t).all() for t in p.values())
    opt=s['optimizer']
    assert len(opt['state'])==238
    assert all(v['step'].item()==START and torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all() for v in opt['state'].values())
    assert opt['param_groups'][0]['lr']==lt.tr.learning_rate(START,info['peak'])
    cfg=wt.config(w)
    assert cfg==next(v for v in wm['configs'] if v['embedding_size']==w)
    assert all(cfg[k]==0 for k in ('attention_dropout','embedding_dropout','ffn_dropout','drop_path_rate'))
    return s,dict(name=name,seed=seed,width=w,fp=fp,weights=m['sha'],resume=digest(path),peak=info['peak'],
        lr=opt['param_groups'][0]['lr'],small=info.get('small',False),device50=info['device'],
        previous_step=START,archive_seconds_per_step=info['seconds_per_step'])

def update_function(lr,capture):
    def tracked(seed,i):
        y,w=lt.mixed_batch(seed,i)
        h=hashlib.sha256(y.tobytes()+w.tobytes()).digest()
        capture['chain']=hashlib.sha256(capture['chain']+h).digest()
        capture['last_batch']=h.hex()
        return y,w
    proxy=types.SimpleNamespace(learning_rate=lambda step,peak:lr,objective=lt.tr.objective)
    return types.FunctionType(lt.update.__code__,dict(lt.update.__globals__,tr=proxy,mixed_batch=tracked))

def main(args):
    w,seed,dev,arm=args.width,args.seed,args.device,args.arm
    if w==1248:
        assert arm=='fresh' and seed==7201 and args.end<=100
    os.umask(0o077)
    torch.set_num_threads(2)
    files=sensors();safe(temp(files))
    run=BASE/'runs'/arm/f'w{w}-s{seed}'
    s,origin=archive(w,seed)
    print('Verified',origin,flush=True)
    if args.audit:
        for i in [0,2499,12499,12500,24999]:
            y,m=lt.mixed_batch(seed,i)
            print(i,y.shape,hashlib.sha256(y.tobytes()+m.tobytes()).hexdigest())
        return
    assert args.end in range(60,151,10) and (arm=='fresh' or args.end<=100)
    api=getattr(torch,dev)
    assert api.is_available() and api.is_bf16_supported()
    if dev=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
    print(api.get_device_name(),torch.__version__,flush=True)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=lt.tr.FrozenModel(wt.config(w)).eval().to(dev)
    means=lt.tr.bucket_means('cpu').to(dev)
    opt=wt.optimizer(model,origin['peak'])
    run.mkdir(parents=True,exist_ok=True)
    spec=dict(origin=origin,arm=arm,device=dev,torch=str(torch.__version__),numpy=np.__version__,
              schedule='fixed terminal rate',script=digest(Path(__file__)),first_task=50000 if arm=='fresh' else 0)
    if (run/'spec.json').is_file():
        assert read(run/'spec.json')==spec
    else: put(run/'spec.json',spec)
    chain={'chain':bytes(32)}
    first=START
    for e in range(args.end,50,-10):
        ck=run/f'e{e:03d}'
        if ck.is_dir():
            meta=read(ck/'metadata.json')
            assert meta['state_sha']==digest(ck/'state.pt') and meta['sha']==digest(ck/'weights.pt')
            s=torch.load(ck/'state.pt',map_location='cpu',weights_only=True,mmap=True)
            first=e*STEP
            assert s['spec']==spec and s['step']==first
            chain['chain']=bytes.fromhex(s['stream_hash'])
            torch.set_rng_state(s['torch_rng']);api.set_rng_state(s['gpu_rng'])
            random.setstate(s['python_rng'])
            np.random.set_state(tuple(s['numpy_rng']))
            break
    model.load_state_dict(s['model'],strict=True)
    opt.load_state_dict(s['optimizer'])
    assert all(v['step'].item()==first for v in opt.state.values())
    assert sum(v.numel() for v in model.parameters())==wt.PARAMS[w]
    del s
    if first==args.end*STEP:return
    update=update_function(origin['lr'],chain)
    log=run/'train.csv'
    lines=log.read_text().splitlines() if log.exists() else [lt.HEADER]
    assert len(lines)>=(first-START)+1 and lines[0]==lt.HEADER
    lines=lines[:first-START+1]
    if first>START:assert int(lines[-1].split(',')[0])==first
    if log.exists() and len(log.read_text().splitlines())>len(lines):
        shutil.copyfile(log,run/f'interrupted-{time.time_ns()}.csv')
    log.write_text('\n'.join(lines)+'\n')
    def publish(step,idx):
        epoch=step//STEP
        out=run/f'e{epoch:03d}'
        assert not out.exists()
        if w==1248:
            for sibling in [192,768]:
                ref=read(BASE/'runs'/arm/f'w{sibling}-s{seed}'/out.name/'metadata.json')
                assert ref['stream_hash']==chain['chain'].hex() and ref['next_batch']==idx+1
        stage=Path(tempfile.mkdtemp(dir=run,prefix='.saving-'))
        assert all(v['step'].item()==step for v in opt.state.values())
        assert torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all().item()
        ns=list(np.random.get_state());ns[1]=ns[1].tolist()
        state=dict(step=step,spec=spec,next_batch=idx+1,stream_hash=chain['chain'].hex(),
                   model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
                   gpu_rng=api.get_rng_state(),numpy_rng=ns,python_rng=random.getstate())
        torch.save(state,stage/'state.pt')
        torch.save(state['model'],stage/'weights.pt')
        check=torch.load(stage/'state.pt',map_location='cpu',weights_only=True,mmap=True)
        assert check['step']==step and len(check['optimizer']['state'])==238
        put(stage/'metadata.json',dict(spec=spec,epoch=epoch,step=step,sha=digest(stage/'weights.pt'),
            state_sha=digest(stage/'state.pt'),stream_hash=state['stream_hash'],next_batch=idx+1,updated=time.time()))
        for f in stage.iterdir():
            f.chmod(0o400)
            with f.open('rb') as fd:os.fsync(fd.fileno())
        stage.chmod(0o500);stage.rename(out)
        print(time.ctime(),'Published',out,flush=True)
    start=time.monotonic()
    def progress(step,row,phase):
        sps=(time.monotonic()-start)/(step-first) if step>first else origin['archive_seconds_per_step']
        put(run/'progress.json',dict(width=w,seed=seed,arm=arm,device=dev,phase=phase,
            step=step,epoch=step/STEP,target=args.end,seconds_per_step=sps,updated=time.time(),
            remaining_s=(args.end*STEP-step)*sps,loss=row[5] if row else None,lr=origin['lr'],
            stream_hash=chain['chain'].hex(),last_batch=chain.get('last_batch')))
    progress(first,None,'starting')
    with log.open('a',buffering=1) as f:
        writer=csv.writer(f)
        for i in range(first,args.end*STEP):
            safe(temp(files))
            idx=i if arm=='fresh' else i-START
            row=update(model,means,dev,opt,origin['peak'],seed,idx,origin['small'])
            step=i+1
            writer.writerow((step,4*step,*row[2:]))
            if step%2500==0:
                f.flush();os.fsync(f.fileno());publish(step,idx)
            if step%25==0 or step==first+1:progress(step,row,'complete' if step==args.end*STEP else 'training')
            if step%250==0 or step==first+1:print(time.ctime(),step,row[4:9],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cuda','xpu'],required=True)
    p.add_argument('--width',type=int,choices=[192,768,1248],required=True)
    p.add_argument('--seed',type=int,default=7201)
    p.add_argument('--arm',choices=['fresh','replay'],default='fresh')
    p.add_argument('--end',type=int,default=100)
    p.add_argument('--audit',action='store_true')
    main(p.parse_args())

