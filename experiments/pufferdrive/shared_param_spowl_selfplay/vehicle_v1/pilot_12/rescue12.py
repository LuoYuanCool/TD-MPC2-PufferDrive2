"""Dev-only causal probes, never used by a deployed policy or as reported driving scores."""
import sys
import numpy as np
import torch
from scenes12 import ROOT,OUT,VehicleEnv,EVAL_SEED,scenarios,load_model
from results12 import read,write

# Same signed, normalized perturbations as the single-axis Pilot07 probes.
OFFSETS = np.array([[0,0],[-.6,0],[.6,0],[0,-.15],[0,.15]],np.float32)


def jobs(rows):
    for i,row in enumerate(rows):
        if int(row['outcome'])==0:
            continue
        end = int(row['steps'])
        starts = {0, max(0,end-20),max(0,end-10),max(0,end-3)}
        if int(row['outcome'])==3:
            starts.add(max(0,int(row['min_tick'])-10))
        for t in sorted(starts):
            yield i,t,0,0
            for h in (3,10):
                if h==10 and end-t<10:
                    continue
                for j in range(1,5):
                    yield i,t,h,j


@torch.inference_mode()
def run(group):
    base=OUT/group
    rows=read(base/'cases.csv')
    with np.load(base/'trace.npz') as data:
        seq=data['tape'][:,:,:2].copy()
    directory,cases=scenarios('dev')
    assert all(r['scenario_id']==s['scenario_id'] for r,s in zip(rows,cases))
    agent,_=load_model(ROOT/f'runs/s1/{group[0]}/checkpoints/step-{int(group[1:])*1000:08d}.pt')
    todo=list(jobs(rows))
    records=[]
    for b in range(0,len(todo),96):
        batch=todo[b:b+96]
        ix,t0,h,kind=np.array(batch).T
        ids=[int(rows[i]['map_id']) for i in ix]
        n=len(batch)
        env=VehicleEnv(directory,n,EVAL_SEED,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
        y=np.full(n,-1)
        tick=np.zeros(n,int)
        delta=np.zeros(n)
        try:
            for t in range(90):
                live=y<0
                if not live.any():
                    break
                a=np.zeros((n,env.cap,2),np.float32)
                past=live & (t<t0)
                a[past,0]=seq[ix[past],t]
                now=live & ~past
                if now.any():
                    x=torch.as_tensor(env.actor_observations()[now,0],device=agent.device)
                    z=agent.model.encode(x,None)
                    a[now,0]=agent.model._pi(z)[:,:2].tanh().cpu().numpy()
                    change=now & (t<t0+h)
                    u=a[change,0]
                    a[change,0]=np.clip(u+OFFSETS[kind[change]],-1,1)
                    delta[change]+=np.abs(a[change,0]-u).sum(1)
                out=env.step_all_agents(a,live)
                hit=out['events'][:,0]
                done=live & ((hit>0)|out['terminated'][:,0]|out['truncated'][:,0])
                if np.any(done & past):
                    raise RuntimeError('Native prefix did not reproduce')
                y[done]=np.where(hit[done]>0,hit[done],np.where(out['reached'][done,0],0,3))
                tick[done]=t+1
        finally:
            env.close()
        assert (y>=0).all()
        for j,(i,t,horizon,axis) in enumerate(batch):
            r=rows[i]
            records.append(dict(map_id=r["map_id"],scenario_id=r["scenario_id"],track_id=r["track_id"],
                original=r['outcome'],original_steps=r['steps'],start=t,horizon=horizon,
                offset=('control','decelerate','accelerate','steer_neg','steer_pos')[axis],
                abs_change=delta[j],result=y[j],steps=tick[j]))
        if b%960==0:
            print(group,b+len(batch),'/',len(todo))
    write(base/'branches.csv',records)
    mismatches=[r for r in records if r['offset']=='control' and
                (int(r['original'])!=r['result'] or int(r['original_steps'])!=r['steps'])]
    print(group,'unperturbed controls mismatching outcome or step',len(mismatches))


if __name__=='__main__':
    for group in sys.argv[1:]:
        run(group)
