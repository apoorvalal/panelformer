"""Guard only this worker group. Never stop other jobs or restart on a trip."""
from pathlib import Path
import time, sys, subprocess, os, signal, json, fcntl
BASE=Path(__file__).resolve().parent
def sensors():
    files=[f for hw in Path('/sys/class/hwmon').glob('hwmon*')
        if (hw/'name').read_text().strip()=='k10temp' for f in hw.glob('temp*_input')]
    if not files:raise RuntimeError('No CPU readings')
    return files
def temp(files):
    return max(int(f.read_text())/1000 for f in files)
def safe(t):
    if not 0<t<90:raise RuntimeError(f'CPU {t} C, stop')
def put(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(path)
def main(device,name,cmd):
    os.umask(0o077)
    lock=(BASE/(device+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    files=sensors()
    status=BASE/(name+'-guard.json')
    d=dict(device=device,job=name,started=time.time(),phase='starting',maximum=0)
    p=None
    def stop(*_):
        raise InterruptedError('Stopped by operator')
    signal.signal(signal.SIGTERM,stop)
    try:
        while True:
            t=temp(files); d.update(cpu=t,updated=time.time(),maximum=max(t,d['maximum']))
            safe(t)
            if p is None:
                p=subprocess.Popen(cmd,start_new_session=True,cwd=BASE)
                d.update(phase='running',pid=p.pid);put(status,d)
            rc=p.poll()
            if rc is not None:
                d.update(phase='complete' if not rc else 'error',exit=rc)
                put(status,d);return rc
            if time.time()-d.get('written',0)>4:
                d['written']=time.time();put(status,d)
            time.sleep(.5)
    except BaseException as e:
        if p is not None and p.poll() is None:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
        d.update(phase='thermal-stop' if d.get('cpu',0)>=90 else 'stopped',error=str(e),updated=time.time())
        put(status,d);raise
if __name__=='__main__':
    dev,name=sys.argv[1:3]
    assert dev in ['cuda','xpu']
    sys.exit(main(dev,name,sys.argv[3:]))

