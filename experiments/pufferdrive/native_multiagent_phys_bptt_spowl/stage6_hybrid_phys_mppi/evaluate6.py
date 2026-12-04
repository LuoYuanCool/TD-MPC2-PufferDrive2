"""Fixed native scene evaluation. Only target actions and frozen predictions are consumed."""
import argparse
import fcntl
import os
from time import monotonic
import numpy as np
import torch
from study import *
from base import load_models
from hybrid import setup,Transition,RolloutMeter
from replay4 import history_np
from spowl_agent import DenseBatch
from trips import Trips

@torch.no_grad()
def evaluate(agent,net,phase,configs,kind,mode,h,offset,dest):
    cfg=agent.cfg
    env=DenseBatch(cfg.drive_validation_dir,len(configs),cfg.drive_eval_seed,cfg.drive_workers,map_ids=[q['map_id'] for q in configs],evaluation=True)
    try:
        n=env.size; tr=Trips(env); active=np.ones(n,bool)
        for i,meta in enumerate(configs):
            ident=env.identity(i)
            for k in ('scenario_id','target_track_id','map_id'):assert ident[k]==meta[k],(ident,meta)
            assert abs(tr.origins[i]['start_goal_distance']-meta['start_goal_distance'])<1e-4
        old=env.obs.copy();prev=np.zeros((n,2),np.float32);warm=torch.zeros(h,n,2,device=agent.device)
        sums=np.zeros((n,10));rows=[]
        if kind!='actor':
            agent.meter=RolloutMeter(h,agent.device,kind!='implicit')
        for t in range(env.max_steps):
            torch.manual_seed(cfg.drive_eval_seed+offset*1000+t)
            x=torch.as_tensor(env.obs,device=agent.device);first=torch.as_tensor(tr.length==0,device=x.device)
            if kind=='actor':
                act=agent.model.pi(agent.model.encode(x,None),None)[1]['mean']
                actor=act;tele=None
            else:
                agent.meter.enabled=torch.tensor(active,device=x.device)
                if kind!='implicit':
                    hist=has=None
                    if kind=='P1':
                        hist,has=history_np(old,env.obs,prev,active&(tr.length>0))
                        hist,has=[torch.as_tensor(v,device=x.device) for v in (hist,has)]
                    agent.context=Transition(agent,net,kind,x,hist,has,torch.as_tensor(prev,device=x.device),~first)
                act,warm,tele,failed,actor,_=agent._plan_spowl(x,first,warm,True)
                if failed.cpu().numpy()[active].any():raise RuntimeError(f'nonfinite native planning {phase} {offset} tick {t}')
            old=env.obs.copy();prev=act.cpu().numpy().copy()
            if not np.isfinite(prev[active]).all():raise FloatingPointError('target action')
            _,reward,term,trunc=env.step(prev,active);tr.observe(env,active)
            event=np.isin(env.stats['event'],[1,2]);speed=env.stats['speed']
            st=tele.cpu().numpy() if tele is not None else np.zeros((n,13))
            sums[active]+=np.stack((event,event*.997**t,reward,speed<2,speed<.2,(act-actor).norm(dim=-1).cpu().numpy(),st[:,1]/cfg.num_samples,st[:,8],st[:,10],1-st[:,0]),axis=1)[active]
            for i in np.flatnonzero(active&(term|trunc)):
                r=tr.result(env,i,term[i],trunc[i])
                for j,k in enumerate(('episode_cost','initial_discounted_cost','ddr_episode_return','slow_frac','stopped_frac','actor_l2','ap_eligible','adm_accept','fallback','ap_any')):
                    r[k]=float(sums[i,j]/(tr.length[i] if j>=3 else 1)) if j<6 or tele is not None else None
                r['safe_success']=bool(r['success'] and not (r['collision_rate'] or r['offroad_rate']))
                rows.append(r)
            active &= ~(term|trunc)
            if not active.any():break
        assert not active.any() and len(rows)==len(configs)
        if kind!='actor':
            meter=agent.meter
            tmp=dest.with_suffix(f'.{os.getpid()}.npz')
            np.savez_compressed(tmp,steps=meter.steps.cpu().numpy(),totals=meter.totals.cpu().numpy(),hist=meter.hist.cpu().numpy())
            tmp.replace(dest.with_suffix('.npz'))
        write(dest,rows)
    finally:env.close()

def main(ph,worker,workers):
    assert (OUT/'confirm_512_manifest.json').exists()
    if ph!='dev':assert (OUT/'configs/frozen_best.json').exists()
    jobs=[(v,o) for v in tasks(ph) for o in range(0,len(group_list(ph)),16)]
    # Interleave workers without concurrent writes to a scene block.
    jobs=jobs[worker::workers]
    a,net=load_models(False);torch.set_float32_matmul_precision('high')
    assert not any(p.requires_grad for p in (*a.model.parameters(),*net.parameters()))
    old=None;pool=group_list(ph)
    for (kind,mode,h),offset in jobs:
        d=OUT/'blocks'/ph/tag(kind,mode,h);d.mkdir(exist_ok=True,parents=True);p=d/f'{offset:03d}.json'
        with p.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if p.exists():continue
            if kind!='actor' and old!=(kind,mode,h):setup(a,kind,mode,h)
            old=(kind,mode,h)
            t=monotonic()
            evaluate(a,net,ph,pool[offset:offset+16],kind,mode,h,offset,p)
            print(ph,kind,mode,h,offset,round(monotonic()-t,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase');p.add_argument('worker',type=int);p.add_argument('workers',type=int)
    args=p.parse_args();main(args.phase,args.worker,args.workers)

