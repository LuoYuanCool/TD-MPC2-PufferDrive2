"""Train split only. Vary sign, size and length on verified steering-only corrections."""
import csv
import numpy as np
import torch
from segment12 import P10,OUT,s


@torch.no_grad()
def replay(rows,w):
    mid=[int(r['map_id']) for r in rows]
    n=len(rows)
    start=np.array([int(r['t']) for r in rows])
    length=np.array([int(r['duration']) for r in rows])
    target=np.array([r['target_steer'] for r in rows],np.float32)
    sign=np.sign(target)
    labels=('free','change_sign','change_size','half','three_quarters','full','first','three','six')
    for label in labels:
        env=s.new(mid,'train')
        try:
            stop=start+np.minimum(length,dict(first=1,three=3,six=6).get(label,90))
            live=np.ones(n,bool)
            y=np.full(n,-1)
            for t in range(90):
                if not live.any():break
                a=np.zeros((n,env.cap,2),np.float32)
                obs=env.actor_observations()[live,0]
                a[live,0]=s.pi(s.encode(torch.from_numpy(obs),s.net,s.m),w).numpy()
                active=live&(t>=start)&(t<stop)
                if label!='free':
                    steer=a[:,0,1]
                    if label=='change_sign':
                        new=sign*np.abs(steer)
                    elif label=='change_size':
                        new=np.sign(steer)*np.abs(target)
                    else:
                        new=target*dict(half=.5,three_quarters=.75).get(label,1.)
                    steer[active]=new[active]
                out=env.step_all_agents(a,live)
                hit=out['events'][:,0]
                done=live&((hit>0)|out['terminated'][:,0].astype(bool)|out['truncated'][:,0].astype(bool))
                y[done]=np.where(hit[done]>0,hit[done],np.where(out['reached'][done,0],0,3))
                live &= ~done
            assert not live.any()
            for r,v in zip(rows,y):r['steer_'+label]=int(v)
        finally:
            env.close()
    np.testing.assert_array_equal([r['steer_free'] for r in rows],[int(r['autonomous']) for r in rows])
    assert all(r['steer_full']==0 for r in rows)
    print('n',n,*[label+'='+str(sum(r['steer_'+label]==0 for r in rows)) for label in labels])


if __name__=='__main__':
    dst=OUT/'steer.csv'
    assert not dst.exists()
    with (OUT/'handoff.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if abs(float(r['bearing_deg']))>=25 and int(r['long_only']) and not int(r['steer_only'])]
    for seed in (909,910,911):
        chosen=[r for r in rows if int(r['seed'])==seed]
        replay(chosen,s.get(P10/f'I{seed}/actor.pt')['head'])
    s.table(dst,rows)
