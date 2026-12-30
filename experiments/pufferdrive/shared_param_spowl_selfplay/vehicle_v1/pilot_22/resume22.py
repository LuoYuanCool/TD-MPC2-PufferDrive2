import json, torch,numpy as np
from pathlib import Path
from collections.abc import Mapping
def same(a,b,key):
 if torch.is_tensor(a):
  assert torch.equal(a,b),key
 elif isinstance(a,np.ndarray):
  assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),key
 elif isinstance(a,Mapping):
  assert a.keys()==b.keys(),key
  for k,x in a.items():same(x,b[k],key+'.'+str(k))
 elif isinstance(a,(tuple,list)):
  for i,(x,y) in enumerate(zip(a,b,strict=True)):same(x,y,key+str(i))
 else:assert a==b,key
def read(a):return torch.load(f'{a}/pilot_01/D/checkpoints/resume.pt',mmap=True,weights_only=False,map_location='cpu')
a,b=read('Twin'),read('Split')
assert a['gradient_updates']==b['gradient_updates']==100032
for k in ['model','scale','optimizer','policy_optimizer','learner','pid_readings','rng','collector','simulator']:
 same(a[k],b[k],k)
same(a['readout']['params'],b['readout']['params'],'readout')
for k in ['rng','total_rows','spans','sampled_windows']:same(a['replay'][k],b['replay'][k],k)
for k in ['rng','last','uses','ema','count','pending22']:same(a['extra20'][k],b['extra20'][k],k)
def evt(a):return [json.loads(i) for i in Path(a,'data/events.jsonl').read_text().splitlines()]
for x,y in zip(evt('Twin'),evt('Split'),strict=True):
 x.pop('graph');y.pop('graph');same(x,y,'events')
import math,hashlib
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
v=json.loads(Path('evidence/baseline.json').read_text())
c=v['step_100001']
old=evt('Old')[0]
assert old['ids']==c['ids'] and old['sha']==c['encoder_actor_sha'] and math.isclose(old['impact'],c['adam_delta_norm'],rel_tol=1e-5)
assert math.isclose(old['pid'],7.305938081052889e-08,rel_tol=1e-6)
base='../pilot_20/D/pilot_01/D/logs/samples.jsonl'
base0=json.loads(Path(base).read_text().splitlines()[0])
def load(a):return torch.load(f'bulk/{a}/replay22/100001.pt',map_location='cpu',mmap=True,weights_only=False)
ref=load('Old')
ev={}
for arm in ['Old','Fcheck','Ucheck','Echeck','Twin','Split']:
 assert json.loads(Path(arm,'pilot_01/D/logs/samples.jsonl').read_text().splitlines()[0])==base0
 p=load(arm)
 for key in ['batch','rng','imagine','task','tm','base','rk','pid']:same(p[key],ref[key],key)
 if arm=='Fcheck':f=p
 if arm!='Old':same(p['ce'],f['ce'],'ce')
 ev[arm]=r=evt(arm)[0]
 assert r['ce_effect']>1e-9 and r['impact']>1e-9 and r['ids']==c['ids']
 if r['enable_u']:assert r['axis']['fixed']['impact']>1e-9 and r['axis']['old_fixed']['impact']>1e-9
 if r['enable_e']:assert r['protect']['n'] and r['protect']['maxdiff']<=2.e-6
 print(arm,r['impact'],r['ce_effect'],r['axis']['du'],r['axis']['old'],r['axis']['fixed']['impact'],r.get('protect',{}).get('reason'))
assert torch.equal(f['task_after'],ref['task_after']) and json.loads(Path('evidence/changed.json').read_text())['adam']>1e-9
assert digest('bulk/Common/pairs/100000.trace.json')==digest('../pilot_20/bulk/D/pairs/100000.trace.json')
assert any(x['graph'] for x in evt('Twin'))
Path('evidence/restart.json').write_text(json.dumps(dict(full=100032,split=100016,exact=True,same_input=True,changed_ce=True,first=ev)))
print('P0_OK')
