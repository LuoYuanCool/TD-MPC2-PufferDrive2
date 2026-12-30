"""Frozen 350K EMA. Study actions at identical pre-event states with WOMD log traffic."""
import csv, sys, time
from itertools import product
from pathlib import Path
import numpy as np
import torch
import eval06

ROOT = Path(__file__).resolve().parent
eval06.ROOT=ROOT
old=eval06.runtime()

def load(mode):
    from policy05 import path_for
    return eval06.load(path_for(350000,mode),'R0-LR',mode,350000)

def cases():
    with (ROOT/'cases.csv').open() as f:
        wanted={int(r['map_id']):r for r in csv.DictReader(f)}
    data={}
    for c in old.SETS:
        src=old.ROOT/'eval/ego/350000'/c/'ema'
        with (src/'vehicles.csv').open() as f:
            rows=list(csv.DictReader(f))
        with np.load(src/'samples.npz') as t:
            idx,acts=t['vehicle_idx'],t['action']
        for i,r in enumerate(rows):
            m=int(r['map_id'])
            if m not in wanted: continue
            b=wanted[m]
            target=int(r['first_event']) or 3
            assert (r['scenario_id'],r['track_id'],target)==(b['scenario_id'],b['track_id'],int(b['350K_ema']))
            stop=int(r['first_incident_tick'])+1 if target!=3 else 90
            data[m]=(target,acts[idx==i][:stop],(float(r['goal_x']),float(r['goal_y'])))
    assert len(data)==len(wanted)==35
    return data

# Open-loop prefixes are defined before testing each branch. Follow with the unchanged EMA.
grid=np.array(list(product([-1.,-.5,0.,.5,1.],repeat=2)),np.float32)
delta=np.array([(x,0) for x in (-.6,-.2,.2,.6)]+[(0,x) for x in (-.25,-.05,.05,.25)]+list(product([-.4,.4],[-.15,.15])),np.float32)
def candidates(tape,h):
    seq=tape[:h]
    pool=np.concatenate((seq[None],np.clip(seq[None]+delta[:,None],-1,1),
                         np.broadcast_to(grid[:,None],(len(grid),h,2))))
    # Only count distinct action sequences. A saturated action may stay exactly on the boundary.
    keep=np.unique(pool.round(5).reshape(len(pool),-1),axis=0,return_index=True)[1]
    return [(j,pool[j]) for j in sorted(keep)]

def jobs(data):
    for m,(y,tape,goal) in data.items():
        n=len(tape)
        ticks=sorted({0,5,*range(10,n,10),n-3,n-10})
        for t in ticks:
            for h in (1,3,10):
                if 0<=t<=n-h:
                    yield (m,t,h,candidates(tape[t:],h))

@torch.inference_mode()
def roll(ag,cfg,group,data):
    rows=[(m,t,h,j,x) for m,t,h,pool in group for j,x in pool]
    n=len(rows)
    mids,t0,horizon,kind=np.array([r[:4] for r in rows]).T
    env=old.env05.VehicleEnv(cfg.drive_validation_dir,n,old.EVAL_SEED,2,
             map_ids=mids.tolist(),evaluation=True,condition_mode='default',route='Global')
    live=np.ones(n,bool)
    stop=np.zeros(n,int)
    event=np.zeros(n,int)
    tape=np.zeros((90,n,2),np.float32)
    for i,(m,t,h,j,x) in enumerate(rows):
        tape[:t,i]=data[m][1][:t]
        tape[t:t+h,i]=x
    actions=np.zeros((n,10,2),np.float32)
    # Keep true observations through the forecast horizon for a paired real-state substitution.
    obs=np.zeros((n,11,1126),np.float32)
    err=np.zeros(n)
    goal=np.array([data[m][2] for m in mids])
    closest=np.full(n,np.inf)
    try:
        for t in range(90):
            if not live.any():break
            rel=t-t0
            a=np.zeros((n,env.cap,2),np.float32)
            a[live,0]=tape[t,live]
            if np.any(live & (rel>=0)):
                o=env.actor_observations()[:,0]
                take=live & (rel>=0) & (rel<=np.clip(horizon,3,10))
                obs[take,rel[take]]=o[take]
                free=live & (rel>=horizon)
                start=live & (rel==0) & (kind==0)
                if (free|start).any():
                    z=ag.model.encode(torch.as_tensor(o[free|start],device=ag.device),None)
                    pi=ag.model._pi(z).chunk(2,-1)[0].tanh().cpu().numpy()
                    a[free,0]=pi[free[free|start]]
                    err[start]=np.abs(pi[start[free|start]]-a[start,0]).max(axis=1)
                now=take & (rel<np.clip(horizon,3,10))
                actions[now,rel[now]]=a[now,0]
            out=env.step_all_agents(a,live)
            hit=out['events'][:,0]
            done=live&((hit>0)|out['terminated'][:,0].astype(bool)|out['truncated'][:,0].astype(bool))
            if np.any(done & (rel<0)): raise ValueError('prefix terminated before branch')
            if (rel>=0).any():
                d=np.linalg.norm(out['motion'][:,:2]-goal,axis=1)
                closest=np.where(live&(rel>=0),np.minimum(closest,d),closest)
            stop[done]=t+1
            event[done]=np.where(hit[done]>0,hit[done],np.where(out['reached'][done,0],0,3))
            live&=~done
        assert not live.any()
    finally:
        env.close()
    out=dict(mid=mids,t=t0,h=horizon,j=kind,end=stop,y=event,err=err,obs=obs,act=actions,closest=closest)
    off=0
    for _,_,_,pool in group:
        assert np.array_equal(obs[off:off+len(pool),0],np.broadcast_to(obs[off,0],(len(pool),1126)))
        off+=len(pool)
    return out

def main(smoke,shard=0,parts=1):
    ag,cfg,_=load('ema')
    data=cases()
    jobs_all=list(jobs(data))
    if smoke:
        jobs_all=[r for r in jobs_all if r[1]==0 and r[2]==3][:2]
    print('groups',len(jobs_all),'branches',sum(len(x[3]) for x in jobs_all),'device',ag.device)
    begin=time.time()
    for k in range(3*shard,len(jobs_all),3*parts):
        name=ROOT/'batches'/('smoke.npz' if smoke else f'{k:04d}.npz')
        if name.exists() and not smoke: continue
        group=jobs_all[k:k+3]
        x=roll(ag,cfg,group,data)
        ctr=x['j']==0
        check=[(int(m),int(y),data[m][0],int(e),len(data[m][1])) for m,y,e in zip(x['mid'][ctr],x['y'][ctr],x['end'][ctr])]
        np.savez_compressed(name,**x)
        print(k,len(x['y']),round(time.time()-begin,2),'s','control',check,'safe',int((x['y']==0).sum()),'error',x['err'].max())
if __name__=='__main__':
    if len(sys.argv)==3:
        main(False,int(sys.argv[1]),int(sys.argv[2]))
    else:
        main('--smoke' in sys.argv)
