import json,math,os
from pathlib import Path
from cohorts17 import digest
import torch
root=Path(__file__).resolve().parent
O=root/'Old';T=root.parent/'pilot_20';h=T/'D'
def J(p):return json.loads(p.read_text())
def compare(a,b,name=''):
 if isinstance(a,dict):
  assert a.keys()==b.keys(),(name,a.keys()^b.keys())
  for k,v in a.items():compare(v,b[k],name+'.'+k)
 elif isinstance(a,list):
  for i,(v,w) in enumerate(zip(a,b,strict=True)):compare(v,w,name+str(i))
 elif isinstance(a,float):assert math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-7),(name,a,b)
 else:assert a==b,(name,a,b)
assert digest(root/'dev/Old/100000.csv')==digest(T/'dev/D/100000.csv')
f='pilot_01/D/logs/samples.jsonl'
a,b=[json.loads((p/f).read_text().splitlines()[0]) for p in (O,h)]
assert a==b and a['step']==100001
s=J(root/'baseline.json')['history100001']
a,b=[J(p/'data/100000.json') for p in (O,h)]
r=a['rows'][0]
assert r['sha']==s['encoder_actor_sha'] and r['ids']==s['ids']
assert math.isclose(r['impact'],s['adam_delta_norm'],rel_tol=1e-5)
compare(a['rows'],b['rows'])
for n in ('episodes','feedback','safety_grad'):
 f=f'pilot_01/D/logs/{n}.jsonl'
 assert (h/f).read_bytes().startswith((O/f).read_bytes()),n
for k in (100000,101000):
 a,b=[p/f'bulk/{arm}/pairs/{k}.json' for p,arm in [(root,'Old'),(T,'D')]]
 v,u=J(a),J(b)
 v.pop('seconds');u.pop('seconds')
 compare(v,u)
 assert digest(a.with_suffix('.trace.json'))==digest(b.with_suffix('.trace.json'))
p=O/'pilot_01/D/checkpoints/resume.pt'
x=torch.load(p,map_location='cpu',mmap=True,weights_only=False)
assert x['gradient_updates']==101008 and x['extra20']['last']==101001
for name in ['optimizer','policy_optimizer']:
 assert all(int(t['step'])==101008 for t in x[name]['state'].values())
j=dict(step=r['step'],ids=r['ids'],sha=r['sha'],impact=r['impact'],pid=r['pid'],end=x['gradient_updates'],events=len(J(O/'data/100000.json')['rows']),base_sample=digest(O/'pilot_01/D/logs/samples.jsonl'),next_actor=v['sha'],parent=J(root/'evidence/parent.json'),trace=digest(a.with_suffix('.trace.json')),equal=True)
(root/'evidence/control.json').write_text(json.dumps(j,indent=2))
print('CONTROL_OK',j['events'],j['end'])
