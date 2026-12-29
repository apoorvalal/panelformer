"""Local file helpers. The unrelated 108-arm pilot registry is omitted."""
from pathlib import Path
import fcntl, hashlib, json, os

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / 'panel-pilot'
WORK = ROOT / 'work'


def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def put(path,val):
    tmp=path.with_suffix('.tmp.'+str(os.getpid()))
    tmp.write_text(json.dumps(val,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)


def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default


def lock(name):
    fd=(WORK/(name+'.lock')).open('a')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return fd
