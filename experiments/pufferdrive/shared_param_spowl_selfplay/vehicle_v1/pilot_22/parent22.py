from pathlib import Path
import torch,json,hashlib,sys,os
from collections import Counter
from cohorts17 import read,key,digest
root=Path(__file__).resolve().parent
old=root.parent/'pilot_20'
c=old/'D/pilot_01/common'
p=c/'checkpoints/resume-00100000.pt'
def get(p):return torch.load(p,map_location='cpu',mmap=True,weights_only=False)
x=get(p)
print(x.keys(),x['gradient_updates'],flush=True)
assert x['gradient_updates']==100000==x['readout']['updates']==x['extra20']['k'] and x['group']=='common'
assert json.loads((c/'logs/complete.json').read_text())['gradient_updates']==100000
for name,n in x['offsets'].items():
 assert (c/f'logs/{name}.jsonl').stat().st_size==n,(name,n)
for name in ['optimizer','policy_optimizer']:
 opt=x[name];print(name,Counter(int(t['step']) for t in opt['state'].values()))
 assert all('exp_avg' in t and 'exp_avg_sq' in t for t in opt['state'].values())
for k in ['rng','simulator','collector','scale','learner','replay','readout','pid_readings']:
 print(k,list(x[k])[:30] if isinstance(x[k],dict) else type(x[k]))
assert x['pid_totals']['n']==100000 and x['calibration_100k']['step']==100000
assert 'anchor' not in x['replay']
st=x['extra20'];q=root/'bulk/D20/pairs/99000.pt'
z=get(q)
assert z['k']==99000 and z['info']==json.loads(q.with_suffix('.json').read_text()) and z['mem'] and z['hist']
assert st['packet']==str(old/'bulk/D/pairs/99000.pt') and st['last']==99961 and st['count']['ranking']==1600
e=(old/'D/data/events.jsonl').read_bytes()
assert e[st['bytes']-1:st['bytes']]==b'\n'
assert json.loads(e[st['bytes']:].splitlines()[0])['step']==100001
fields={k:list(v.shape) for k,v in x['model'].items() if k.startswith('_pi')}
print(fields,st['count'],st['bytes'],st['packet'])
r=dict(parent=str(p),counts=st['count'],packet_sha=digest(q),packet_version=z['sha'],actor=fields,offsets=x['offsets'],memory=len(z['mem']),hist=len(z['hist']),replay=x['replay']['total_rows'],log_n=st['bytes'],prefix_sha=hashlib.sha256(e[:st['bytes']]).hexdigest())
assert digest(q)==digest(old/'bulk/D/pairs/99000.pt')
(root/'evidence/parent.json').write_text(json.dumps(r,indent=2))
print('PARENT_OK')
prior=old.parent/'pilot_21/bulk/src/vehicle_v1/pilot_21'
ctrl=json.loads((prior/'evidence/control.json').read_text())
assert ctrl['equal'] and ctrl['parent']==r and ctrl['end']==101008 and ctrl['events']==250
assert r['replay']==499540
for name in ['optimizer','policy_optimizer']:assert all(int(t['step'])==100000 for t in x[name]['state'].values())
assert digest(prior/'Old/pilot_01/D/logs/samples.jsonl')==ctrl['base_sample']
assert digest(prior/'bulk/Old/pairs/101000.trace.json')==ctrl['trace']
from collections import Counter
assert Counter(int(r['y']) for r in read(root/'dev/D20/100000.csv'))[0]==646
print('queues',len(st['q']),len(st['rows']),st['mode'],st['k'])
print('parent and control matched')
