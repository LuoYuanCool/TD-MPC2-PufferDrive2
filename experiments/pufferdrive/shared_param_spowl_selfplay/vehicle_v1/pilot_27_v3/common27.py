from pathlib import Path
import torch, numpy as np, os, sys, csv, time, json, hashlib, fcntl
from collections import Counter,defaultdict
H=Path(__file__).resolve().parent
V=H.parent
J=H/'job'
I=J/'init'
P=V/'pilot_26'
M=P/'maps'
C0=V/'pilot_19_p2/C0/pilot_05_ego/R0-LR/checkpoints'
EMA=C0/'inference-ema-00350000.pt'
WM=C0/'step-00350000.pt'
RUN='P27v3-20261226-s1'
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read(p):
 with Path(p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def tmp(p):return p.with_name('.'+p.name+'.'+str(os.getpid())+'.tmp')
def write(p,d):
 p=Path(p);t=tmp(p);t.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist(),separators=(',',':')));t.replace(p)
def table(p,records):
 p=Path(p);records=list(records);t=tmp(p)
 with t.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
    w.writeheader();w.writerows(records)
 t.replace(p)
def get(p):return torch.load(p,weights_only=False,map_location='cpu',mmap=True)
def save(p,d):
 t=tmp(p);torch.save(d,t);assert get(t).keys()==d.keys();t.replace(p)
def lock(p):
 f=p.open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);f.seek(0);f.truncate();f.write(str(os.getpid()));f.flush();return f
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
    for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def digest(st):
 h=hashlib.sha256()
 for k in sorted(st):h.update(st[k].detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def snap(p,st,r,arm):
 d=digest(st)
 save(p,dict(run=RUN,arm=arm,r=r,model=st,sha=d))
 assert digest(get(p)['model'])==d
 return d
def graph(st):return {k:v.detach().cpu().clone() for k,v in st.items() if k.startswith(('_encoder.','_pi.'))}
def counter(y):return np.bincount(y,minlength=4).tolist()
def rng(r,m,f,i=0,rep=0):return np.random.default_rng([1,r,m,f,i,rep])
def key(x):return (int(x['map_id']),x['scenario_id'],int(x['track_id']))
def identity(m):return dict(map_id=m,scenario_id=roster[m]['scenario_id'],track_id=int(roster[m]['track_id']))
def modules():return {p:sha(p) for p in sorted({str(Path(x.__file__).resolve()) for x in tuple(sys.modules.values()) if getattr(x,'__file__',None) and '/liangshuang/' in x.__file__ and '/.venv/' not in x.__file__ and Path(x.__file__).is_file()})}
split=rd(H/'ref/v3/split27_v3.json')
learn=sorted(split['learn']);pool=set(learn);audit=split['audit'];mix=set(split['revisit_mix'])
roster={int(x['map_id']):x for x in read(V/'manifests/train.csv') if x['is_sdc']=='True' and x['starts_inside_goal_radius']=='False'}
dev=read(P/'official/dev.csv')
confirm=[x for x in read(P/'rosters/split.csv') if x['pool']=='confirm']
replication=read(P/'official/replication.csv')
def score(rows):return [x['y'] for x in rows]
