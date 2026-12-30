"""Compute consumed budgets, counting reused branches only once."""
import csv,json,re
from pathlib import Path
import pandas as pd
from hashlib import sha256
root=Path(__file__).resolve().parent
out=root/'out'
ps=['I909','I910','I911']
rows=[]
def add(tag,t):
    rows.append(dict(stage=tag,runs=t.n.sum(),steps=t.steps.sum(),agent_steps=t.get('agent_steps',t.steps).sum(),
                inferences=t.inferences.sum(),seconds=t.seconds.sum(),peak_MiB=t.peak_MiB.max()))
def read(p):return pd.read_csv(p/'cost.csv')
for k in ['scale','base']:add(k,read(out/k))
for k in ['hist','random','matched','single','multi']:
    add(k,pd.concat([read(out/p/k) for p in ps]))
t=pd.concat([read(out/p) for p in ps])
for k,s in t.groupby('tag'):add(k,s)
add('keep',read(out/'I909/keep'))
s=pd.read_csv(root/'logs/phase',sep=' ',names=['parent','n','steps','seconds'])
s['inferences']=s['peak_MiB']=0
add('kinematics',s)
for k in ['eval_valid/womd','eval_valid/self','eval_blind/womd']:
    t=[]
    for p in sorted((out/k).glob('*.json')):
        if p.name=='stats.json':continue
        r=json.loads(p.read_text())
        assert sha256((out/(r['split']+'.csv')).read_bytes()).hexdigest()==r['manifest_sha256']
        if r['model'].startswith('I') and not r['model'].endswith('_A'):
            parent,arm=r['model'].split('_')
            assert sha256((out/parent/(arm+'.pt')).read_bytes()).hexdigest()==r['checkpoint_sha256']
        t.append(dict(n=r['maps'],steps=r['steps'],agent_steps=r['agent_steps'],inferences=r['agent_steps'],
                 seconds=r['seconds'],peak_MiB=r['peak_allocated_bytes']/2**20))
    assert len(t)==19
    add(k,pd.DataFrame(t))
pd.DataFrame(rows).to_csv(out/'cost_total.csv',index=False)
t=[]
for p in ps:
    log=(root/'logs'/(p+'_train')).read_text()
    for arm,seconds in re.findall(r'^([BCDE]) .* seconds ([.0-9]+)',log,re.M):
        t.append(dict(parent=p,arm=arm,seconds=seconds,peak_MiB=int(log.split('GPU bytes ')[1].strip())/2**20))
assert len(t)==12
pd.DataFrame(t).to_csv(out/'training_cost.csv',index=False)
