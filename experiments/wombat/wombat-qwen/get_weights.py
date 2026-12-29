"""Retrieve only official configuration and weights into this private workspace."""
import json,hashlib,os,urllib.request,shutil
from pathlib import Path
folder=Path(__file__).resolve().parent/'base'
os.umask(0o077)
rev=json.loads((folder/'revision.json').read_text())
assert rev['sha']=='060db6499f32faf8b98477b0a26969ef7d8b9987'
for name in ('config.json','model.safetensors'):
    info=next(e for e in rev['siblings'] if e['rfilename']==name)
    out=folder/name
    tmp=folder/(name+'.part')
    if not out.exists():
        with urllib.request.urlopen(f"https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/{rev['sha']}/{name}",timeout=100) as r, tmp.open('wb') as f:
            shutil.copyfileobj(r,f,1024**2)
    check=out if out.exists() else tmp
    assert check.stat().st_size==info['size']
    if name=='model.safetensors':
        with check.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==info['lfs']['sha256']=='88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342'
    else:
        assert hashlib.sha1(b'blob '+str(info['size']).encode()+b'\0'+check.read_bytes()).hexdigest()==info['blobId']
    if not out.exists():tmp.rename(out)
    print(name,'verified',flush=True)
