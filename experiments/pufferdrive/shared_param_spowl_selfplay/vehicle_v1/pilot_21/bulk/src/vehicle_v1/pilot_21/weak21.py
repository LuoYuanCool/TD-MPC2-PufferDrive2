"""Unassisted evaluation. Fixed previously observed weak set plus all earlier rescue selections."""
import json,sys,time
import torch,numpy as np
from locate import find,root as R
from cohorts17 import write,digest
import collect17 as s
def get(p):return json.loads(p.read_text())
def measure(a,k):
    train=set(get(R/'split.json')['uniform'])
    weak=get(R/'evidence/past.json')['weak']
    first={}
    for j in range(100000,k,1000):
        p=R.parent/'pilot_20/bulk/D' if a=='D20' else R/'bulk'/a
        for t in get(p/f'pairs/{j}.json')['pairs']:
            if t['side']=='rescue':first.setdefault(t['m'],j)
    ids=weak+sorted(set(first)-set(weak))
    assert set(ids)<=train and len(set(ids))==len(ids)
    d=R/'evidence'/'weak'/a;d.mkdir(exist_ok=True,parents=True)
    p=d/f'{k}.csv';m=d/f'{k}.json'
    sig=dict(ck=digest(find(a,k)),name=digest(R/'evidence/past.json'),script=digest(Path(__file__)))
    if m.exists():
        meta=get(m)
        assert meta['csv']==digest(p) and sig==meta['hashes']
        return
    start=time.monotonic()
    ck=s.get(find(a,k))
    assert ck['gradient_updates']==k
    env=s.environment([s.roster[ids[0]]],s.TROOT)
    try:w=s.install(ck['model'],env.envs[0])
    finally:env.close()
    pilots=[]
    for ix in range(0,len(ids),48):
        mids=ids[ix:ix+48]
        y,n=s.rollout([s.roster[mid] for mid in mids],s.TROOT,w)
        for mid,val,dur in zip(mids,y,n,strict=True):
            v=s.roster[mid]
            pilots.append(dict(map_id=mid,scenario_id=v['scenario_id'],track_id=v['track_id'],y=int(val),steps=int(dur),weak=int(mid in weak),first=first.get(mid)))
    write(p,pilots)
    info=dict(hashes=sig,csv=digest(p),seconds=time.monotonic()-start,counts=np.bincount([v['y'] for v in pilots if v['weak']],minlength=4).tolist(),steps=sum(v['steps'] for v in pilots),n=len(pilots))
    s.dump(m,info)
    print('WEAK',a,k,info['counts'],info['n'],info['seconds'])
if __name__=='__main__':
    from pathlib import Path
    s.enforce_strict_fp32(s.EVAL_SEED,label='weak21')
    torch.set_num_threads(1);s.device='cpu'
    if (R/'cache/uniform/ready').exists():s.TROOT=str(R/'cache/uniform')
    for k in sys.argv[2:]:measure(sys.argv[1],int(k))
