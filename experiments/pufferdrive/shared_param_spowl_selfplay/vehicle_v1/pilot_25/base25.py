"""Immutable, legal 99k archive and disjoint rosters. Only histories <= the parent."""
import torch,numpy as np,os,json,hashlib,csv,time
from pathlib import Path
from collections import Counter
def get(p):return torch.load(p,weights_only=False,map_location='cpu',mmap=True)
def rd(f):return json.loads(Path(f).read_text())
def rows(f):return list(csv.DictReader(open(f)))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 p=Path(p);z=p.with_suffix('.tmp');z.write_text(json.dumps(x,indent=2));z.replace(p)
def save(p,x):
 p=Path(p);z=p.with_suffix('.tmp');torch.save(x,z);z.replace(p)
def layer(h):
 if not h:return 'first'
 if 'tape' not in h:return 'never'
 if h['y']:return 'regressed'
 if h['first']>=90000:return 'recent'
 return 'switch' if h['switches'] else 'stable'
def verifytraj(r):
 x,a=r['x'],r['a'];n=len(x)
 assert len(a)==n==r['T'] and 0<n<=90 and not r['y']
 assert np.isfinite(x).all() and np.max(abs(a))<=1 and np.max(abs(x[:,-2]*90-(90-np.arange(n))))<1e-4
 assert np.all(x[:,1121:1124]==1)

import fcntl,sys
HOME=Path(__file__).resolve().parent
WORK=os.getenv('WORK','P25A')
ARM=os.getenv('ARM','P25A')
root=HOME/WORK
RUN=WORK+'-20261225-s1'
PARENT=HOME.parent/'pilot_20/D/pilot_01/common/checkpoints/resume-00100000.pt'
SEED=20261225
def lock(n):
 f=(root/'logs'/f'{n}.lock').open('a')
 fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX)
 return f
def digest(st):
 h=hashlib.sha256()
 for n in sorted(st):h.update(np.ascontiguousarray(st[n].detach().cpu().numpy()).tobytes())
 return h.hexdigest()
def policy_state(st,*unused):
 assert not any(n.startswith('_plan.') for n in st)
 z={n:v.detach().cpu() for n,v in st.items() if n.startswith(('_pi.','_encoder.'))}
 assert len([k for k in z if k.startswith('_pi.')])==10 and len(z)>10 and z['_pi.2.weight'].shape==(4,512)
 return z
def names(ag):
 look={id(p):k for k,p in ag.model.named_parameters()}
 return {k:[[look[id(p)] for p in g['params']] for g in o.param_groups] for k,o in [('model',ag.optim),('actor',ag.pi_optim)]}
def restore(ag,spec,saved,fn):
 from train_optim import check_equal
 if saved['gradient_updates']!=100000:
    assert saved['run_id']==RUN and saved['arm25']==ARM and names(ag)==saved['param_names']
 l=fn(ag,spec,saved)
 check_equal(saved['model'],ag.model.state_dict(),'networks')
 for k,opt in [('optimizer',ag.optim),('policy_optimizer',ag.pi_optim)]:check_equal(saved[k],opt.state_dict(),k)
 assert len(l.pi_params)==10 and l.which==(True,True) and l.h==3
 assert names(ag)['actor']==[list(rd(HOME/'evidence/parent.json')['actor'])]
 assert not {id(p) for p in l.pi_params}&{id(p) for g in ag.optim.param_groups for p in g['params']}
 return l
def det(model,z):return model._pi(z)[...,:2].tanh()
def stop(v):
 return all(i in v and v[i]['confirmed'] and v[i]['dev'][0]<=607 and v[i]['dev'][1]>=132 and v[i]['diagnostic'][0]<=385 and v[i]['diagnostic'][1]>=101 for i in ['110000','120000'])
def rng(k,m,n,t=0):
 return np.random.default_rng([SEED,k,m,n,t])
def ticks(k):return range(k+1+(-k)%16,k+1001,16)
def freeze(dest,paths):
 obj={str(p):sha(p) for p in paths}
 if Path(dest).exists():assert rd(dest)==obj
 else:write(dest,obj)
