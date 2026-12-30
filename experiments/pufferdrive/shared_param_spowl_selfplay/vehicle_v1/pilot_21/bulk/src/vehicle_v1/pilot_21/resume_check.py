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
for k in ['rng','last','uses','ema','count','actema','pending21']:same(a['extra20'][k],b['extra20'][k],k)
def evt(a):return [json.loads(i) for i in Path(a,'data/events.jsonl').read_text().splitlines()]
for x,y in zip(evt('Twin'),evt('Split'),strict=True):
 x.pop('graph');y.pop('graph');same(x,y,'events')
orig=evt('Old')
for i,r in enumerate(evt('Acheck')):
 r.pop('ce_effect',None);same(r,orig[i],'A vs Old on same batch')
print('RESTORE_EQUIVALENT and A_MODE_OK')
Path('evidence/restart.json').write_text(json.dumps(dict(full=100032,split=100016,reload=100032,exact=True,Acheck=True,first=evt('Twin')[0]),indent=2))
