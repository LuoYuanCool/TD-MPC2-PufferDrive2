"""Prepare one immutable auxiliary dataset for all arms. Batches 0-7 are diagnostics only."""
from pathlib import Path
import hashlib,json
import numpy as np
root=Path(__file__).resolve().parent/'data'

def pack(start,end,name):
    chunks=[]
    for b in range(start,end):
        with np.load(root/f'pairs{b:03d}.npz') as pair, np.load(root/f'base{b:03d}.npz') as base:
            keep=base['y']==0
            chunk=dict(pair)
            chunk.update(maps=base['mid'],baseline=base['y'],base_steps=base['end'],
                         ref_x=base['anchors'][keep].reshape(-1,1126),ref_a=base['anchor_a'][keep].reshape(-1,2))
            chunks.append(chunk)
    d={k:np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    p=root/(name+'.npz')
    np.savez(p,**d)
    digest=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(1<<20),b''): digest.update(buf)
    print(name,'scenes',len(d['maps']),'base',np.bincount(d['baseline'],minlength=4).tolist(),
          'branch scenes',len(d['meta']),'demo scenes',len(np.unique(d['demo_mid'])),'demo rows',len(d['demo_x']),
          'SDC steps',int(d['meta'][:,-1].sum()+d['base_steps'].sum()))
    for h in (3,1):
        s=d['h']==h
        a,b=d['y'][s],d['yr'][s]
        print(h,'pairs',len(a),'safe+/-',int(((a==0)&(b!=0)).sum()),int(((a!=0)&(b==0)).sum()),
              'incident changes',int((np.isin(a,[1,2])!=np.isin(b,[1,2])).sum()))
    return d['maps'],digest.hexdigest()
if __name__=='__main__':
    seen,testid=pack(0,8,'dev')
    train,trainid=pack(8,91,'train')
    assert len(np.unique(np.r_[seen,train]))==8721
    (root/'identity.json').write_text(json.dumps(dict(train=trainid,dev=testid)))
