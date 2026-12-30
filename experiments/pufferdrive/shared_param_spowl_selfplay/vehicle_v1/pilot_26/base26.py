import torch,numpy as np,os,json,hashlib,csv,time,fcntl,sys
from pathlib import Path
from collections import Counter
HOME=Path(__file__).resolve().parent
ARM=WORK='P26B'
root=HOME/ARM
RUN='P26B-20261224-seed1'
SEED=260126
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
    for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def get(p):
 import io
 p=Path(p)
 if p.parent.name=='packets' and p.suffix=='.pt':
    cached=root/'checkcache/packets'/p.name
    if cached.exists() and (root/'proof/pcopy.sha').exists():
        assert sha(cached) in (root/'proof/pcopy.sha').read_text();p=cached
    return torch.load(io.BytesIO(p.read_bytes()),weights_only=False,map_location='cpu')
 return torch.load(p,weights_only=False,map_location='cpu',mmap=True)
def rd(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def rows(f):
 with open(f,encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def tmp(p):return p.with_name(f'.{p.name}.{os.getpid()}.tmp')
def write(p,x):
 p=Path(p);z=tmp(p);z.write_text(json.dumps(x,indent=1,allow_nan=False));z.replace(p)
def save(p,x):
 p=Path(p);z=tmp(p);torch.save(x,z)
 assert z.stat().st_size and set(get(z))==set(x)
 z.replace(p)
def lock(n):
 f=(root/'logs'/f'{n}.lock').open('a+')
 fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
 f.seek(0);f.truncate();f.write(str(os.getpid()));f.flush();return f
def digest(st):
 h=hashlib.sha256()
 for n in sorted(st):h.update(np.ascontiguousarray(st[n].detach().cpu().numpy()).tobytes())
 return h.hexdigest()
def deploy(ag):
 st={**{'_encoder.'+n:v for n,v in ag.ec.state_dict().items()},**{'_pi.'+n:v for n,v in ag.model._pi.state_dict().items()}}
 return {n:v.detach().cpu().clone() for n,v in st.items()}
def snapshot(ag,k):
 p=root/'snap'/f'{k}.pt';st=deploy(ag);d=digest(st)
 if p.exists():assert get(p)['sha']==d==digest(get(p)['model'])
 else:save(p,dict(run=RUN,k=k,sha=d,model=st))
 return d
def online(k):
 obj=get(root/f'snap/{k}.pt')
 assert obj['run']==RUN and obj['k']==k and obj['sha']==digest(obj['model'])
 return obj['model']
def rng(k,m,n,t=0):return np.random.default_rng([SEED,k,m,n,t])
def ticks(k):return range(k+1+(-k)%16,k+1001,16)
def roster():
 a=rd(HOME/'contract.json');return set(a['train']),set(a['watch'])
def modules():
 files={str(Path(m.__file__).resolve()) for m in tuple(sys.modules.values()) if getattr(m,'__file__',None) and '/liangshuang/' in m.__file__ and '/.venv/' not in m.__file__ and Path(m.__file__).is_file()}
 return {f:sha(f) for f in sorted(files)}
def pulse(k,status,**data):
 write(root/'heartbeat.json',dict(run_id=RUN,arm=ARM,s=k,pid=os.getpid(),status=status,at=time.time(),date=time.ctime(),root=str(root),**data))
