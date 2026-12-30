"""Portable snapshot of actual entry tensors plus all native executed controls, source masks and motion."""
from pathlib import Path
import csv,glob,hashlib,json
import torch,numpy as np
def table(f):return list(csv.DictReader(open('tables/'+f+'.csv')))
e=table('entry');want={r[k] for r in e for k in ('auto','old')}
found={};keys=[];length=[];masks=[];act=[];pi=[];motion=[]
for file in sorted(glob.glob('bulk/records/*.pt')):
    for r in torch.load(file,map_location='cpu',mmap=True,weights_only=False):
        if r['id'] in want:found[r['id']]=r
        keys.append(r['id']);length.append(r['T'])
        h=np.arange(r['T'])-r['t'];masks.append((h>=0)&(h<r['L']))
        act.append(r['a']);pi.append(r['pi']);motion.append(r['motion'])
assert keys==[r['id'] for r in table('native')]
np.savez_compressed('archive/controls.npz',id=np.array(keys,'S64'),T=np.array(length),external=np.concatenate(masks),executed=np.concatenate(act),policy=np.concatenate(pi),motion=np.concatenate(motion))
xs=[];old=[];meta=[]
for r in e:
    if int(r['reached']):
        q=int(r['q']);x=found[r['auto']]['x'][q];y=found[r['old']]['x'][q]
        assert hashlib.sha256(x.tobytes()).hexdigest()==r['x']
        xs.append(x);old.append(y);meta.append([int(r[k]) for k in ['map_id','delta','q','primary']])
np.savez_compressed('archive/entry.npz',meta=meta,autonomous=xs,old=old)
print('EXPORTED',len(meta),sum(length))
