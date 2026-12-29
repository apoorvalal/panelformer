"""Pinned official model shards only. Resume interrupted transfers, verify before use."""
import json,hashlib,os,urllib.request,shutil,time,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.umask(0o077)
folder=Path(__file__).resolve().parent/'base'
size=int(sys.argv[1])
rev=json.loads((folder/f'rev{size}.json').read_text())
assert rev['sha']=={14:'0b0bd3732e2c374d483664439ea334928b65f304',8:'49e3418fbbbca6ecbdf9608b4d22e5a407081db4'}[size]
assert rev['id']==f'Qwen/Qwen3-{size}B-Base'
folder=folder/str(size)
folder.mkdir(exist_ok=True)
def fetch(name):
    assert Path(name).name==name
    info=next(e for e in rev['siblings'] if e['rfilename']==name)
    out=folder/name
    tmp=folder/(name+'.part')
    for k in range(8):
        n=tmp.stat().st_size if tmp.exists() else 0
        if out.exists() or n==info['size']:break
        try:
            req=urllib.request.Request(f"https://huggingface.co/{rev['id']}/resolve/{rev['sha']}/{name}",headers={'Range':f'bytes={n}-'} if n else {})
            with urllib.request.urlopen(req,timeout=95) as r, tmp.open('ab' if n and r.status==206 else 'wb') as f:
                shutil.copyfileobj(r,f,1024**2)
        except Exception as e:
            print(name,type(e).__name__,getattr(e,'code',''),flush=True)
            time.sleep(5+k)
    check=out if out.exists() else tmp
    assert check.stat().st_size==info['size']
    if name.endswith('.safetensors'):
        with check.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==info['lfs']['sha256']
    else:
        assert hashlib.sha1(b'blob '+str(info['size']).encode()+b'\0'+check.read_bytes()).hexdigest()==info['blobId']
    if not out.exists():tmp.rename(out)
    print(name,'verified',flush=True)
fetch('config.json')
fetch('model.safetensors.index.json')
names=sorted(set(json.loads((folder/'model.safetensors.index.json').read_text())['weight_map'].values()))
with ThreadPoolExecutor(3) as pool:list(pool.map(fetch,names))
print('complete',rev['sha'])
