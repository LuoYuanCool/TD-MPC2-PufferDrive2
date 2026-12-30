"""Offline speed visibility experiment. The stored onset fields are diagnostic, not certified causal observations."""
import csv
import struct
import sys
from pathlib import Path
import numpy as np
import torch
from segment12 import s,P10,OUT

DEST=OUT.parent/'speed'


def parse(folder,mid):
    with (Path(folder)/f'map_{mid:03d}.bin').open('rb') as f:
        scenario,ego,n=struct.unpack('<16sii',f.read(24))
        f.seek(4*n,1)
        k,_=struct.unpack('<ii',f.read(8))
        items=[]
        for i in range(k):
            _,typ,track,n=struct.unpack('<4i',f.read(16))
            a=np.frombuffer(f.read(28*n),'<f4').reshape(7,n)
            valid=np.frombuffer(f.read(4*n),'<i4')
            f.seek(28,1)
            items.append((typ,track,a,valid))
    return scenario.rstrip(b'\0').decode(),ego,items


@torch.no_grad()
def replay(ids,w,split,raw,mode):
    n=len(ids)
    env=s.new(ids,split)
    y=np.full(n,-1)
    tick=np.zeros(n,int)
    counts=np.zeros((n,11),int)
    first=np.zeros((n,2),np.float32)
    try:
        assert env.cfg['init_steps']==0
        roster=[]
        for i,(sid,ego,items) in enumerate(raw):
            state=env.dump(i)
            assert env.identity(i)['scenario_id']==sid and state[0,0]==ego
            assert np.array_equal(state[0,9:11],items[ego][2][3:5,0])
            obsrows=[]
            for r in state[1:]:
                typ,track,arr,valid=items[int(r[0])]
                assert r[1]==track and r[2]==typ
                obsrows.append((typ,arr,valid))
            roster.append(obsrows)
        for t in range(90):
            live=y<0
            if not live.any():break
            x=env.actor_observations()[:,0].copy()
            if mode=='zero':
                x[:,14:225:7]=0
            elif mode in ('native','onset') or t==0:
                for i in np.flatnonzero(live):
                    state=env.dump(i)
                    v=state[1:]
                    ego=state[0]
                    assert ego[16]==t
                    visible=np.flatnonzero((v[:,5]>0)&(v[:,23]==-1)&(((v[:,6:8]-ego[6:8])**2).sum(1)<=2500))
                    partner=x[i,8:225].reshape(31,7)
                    assert len(visible)==np.count_nonzero(partner[:,4]**2+partner[:,5]**2>.5)
                    for j,k in enumerate(visible):
                        typ,a,valid=roster[i][k]
                        if typ!=1:continue
                        assert valid[t]
                        speed=float(partner[j,6])*100
                        vx,vy=a[3:5,t]
                        recorded=np.hypot(vx,vy)
                        if t and valid[t-1]:
                            if mode=='native':
                                d=np.hypot(a[0,t]-a[0,t-1],a[1,t]-a[1,t-1])/.1
                                counts[i,0]+=1
                                counts[i,1]+=int(d>=1 and speed==0)
                                counts[i,2]+=int(abs(d-abs(speed))>.003)
                            continue
                        assert speed==0 and np.isfinite(recorded)
                        j0=3 if t==0 else 7
                        counts[i,j0]+=1
                        counts[i,j0+1]+=int(recorded>=1)
                        if t+1<len(valid) and valid[t+1] and recorded>=1:
                            counts[i,j0+2]+=1
                            counts[i,j0+3]+=int(np.max(np.abs((a[:2,t+1]-a[:2,t])/.1-a[3:5,t]))<.001)
                        if mode in ('first','onset'):
                            dot=vx*np.cos(a[6,t])+vy*np.sin(a[6,t])
                            # Only the recorded current entry. No next position is passed to the policy.
                            partner[j,6]=np.copysign(recorded,dot)/100
            a=np.zeros((n,env.cap,2),np.float32)
            z=s.encode(torch.from_numpy(x[live]),s.net,s.m)
            a[live,0]=s.pi(z,w).numpy()
            if t==0:first[:]=a[:,0]
            out=env.step_all_agents(a,live)
            hit=out['events'][:,0]
            done=live&((hit>0)|out['terminated'][:,0].astype(bool)|out['truncated'][:,0].astype(bool))
            y[done]=np.where(hit[done]>0,hit[done],np.where(out['reached'][done,0],0,3))
            tick[done]=t+1
    finally:
        env.close()
    assert (y>=0).all()
    return y,tick,counts,first


def run(seed,smoke):
    w=s.get(P10/f'I{seed}/actor.pt')['head']
    ids=s.devids[:48] if smoke else s.devids
    ref=list(csv.DictReader((OUT/str(seed)/'parent_dev.csv').open()))[:len(ids)]
    dest=DEST/f'I{seed}.csv'
    assert not dest.exists()
    fields='continuous falsezero mismatch initial moving_initial first_comparable first_forward reentry moving_reentry again_comparable again_forward'.split()
    results=[]
    for j in range(0,len(ids),48):
        mid=ids[j:j+48]
        raw=[parse(s.TROOT,i) for i in mid]
        part=[dict(map_id=i,scenario_id=s.train[i]['scenario_id'],track_id=s.train[i]['track_id']) for i in mid]
        for mode in ['native','first','onset','zero']:
            y,end,stats,first=replay(mid,w,'dev',raw,mode)
            for k,r in enumerate(part):
                if mode=='native':
                    a=ref[j+k]
                    assert a['scenario_id']==r['scenario_id'] and (int(a['outcome']),int(a['steps']))==(y[k],end[k])
                    r.update(dict(zip(fields,stats[k])))
                    r['accel'],r['steer']=first[k]
                elif mode=='first':
                    r['delta_accel'],r['delta_steer']=first[k]-[r['accel'],r['steer']]
                r[mode]=int(y[k])
                r[mode+'_end']=int(end[k])
        results.extend(part)
        if j%192==0:print(seed,j+len(mid))
    print(seed,{k:sum(r[k] for r in results) for k in fields})
    for k in ['native','first','onset','zero']:
        print(seed,k,s.classifier([r[k] for r in results]))
    if not smoke:s.table(dest,results)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    run(int(sys.argv[1]),'--smoke' in sys.argv)
