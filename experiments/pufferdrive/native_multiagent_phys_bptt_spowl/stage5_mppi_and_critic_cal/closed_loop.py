import argparse
import fcntl
import time
import torch
import numpy as np
from base import OUT,PHYS,CFG,load_models,read,save
from planner import install,Transition
from replay4 import history_np
from spowl_agent import DenseBatch,BASE,TELEMETRY
from trips import Trips

@torch.no_grad()
def group(agent,net,mode,kind,h,offset,ids):
    cfg=agent.cfg
    safe=mode in ('pre','post') and kind!='actor'
    env=DenseBatch(cfg.drive_validation_dir,len(ids),cfg.drive_eval_seed,cfg.drive_workers,map_ids=ids,evaluation=True)
    rows=[]
    try:
        n=env.size
        on=np.ones(n,bool)
        trips=Trips(env)
        prev=np.zeros((n,2),np.float32)
        old=env.obs.copy()
        mean=torch.zeros(h,n,2,device=agent.device)
        traces=[[] for _ in ids]
        for tick in range(env.max_steps):
            torch.manual_seed(cfg.drive_eval_seed+offset*1000+tick)
            x=torch.as_tensor(env.obs,device=agent.device)
            first=torch.as_tensor(trips.length==0,device=x.device)
            if kind=='actor':
                z=agent.model.encode(x,None)
                a=agent.model.pi(z,None)[1]['mean']
                actor=a
                stats=None
            else:
                if kind!='implicit':
                    if kind=='P1':
                        hist,mask=history_np(old,env.obs,prev,on & (trips.length>0))
                        hist=torch.as_tensor(hist,device=x.device);mask=torch.as_tensor(mask,device=x.device)
                    else: hist=mask=None
                    agent.context=Transition(agent,net,kind,x,hist,mask,torch.as_tensor(prev,device=x.device),~first)
                a,mean,stats,failed,actor,proposal=agent._plan_spowl(x,first,mean,True)
                if failed.cpu().numpy()[on].any(): raise FloatingPointError(f'planner failed: {ids} tick {tick}')
            z=agent.model.encode(x,None)
            pred=agent.cost_values(z,a).flatten().cpu().numpy()
            aa=a.cpu().numpy().copy()
            if not np.isfinite(aa[on]).all(): raise FloatingPointError('nonfinite executed action')
            diff=(a-actor).norm(dim=-1).cpu().numpy()
            old=env.obs.copy()
            _,reward,term,trunc=env.step(aa,on)
            trips.observe(env,on)
            values=stats.cpu().numpy() if safe else None
            for i in np.flatnonzero(on):
                ev=int(env.stats['event'][i])
                st=dict(speed=float(env.stats['speed'][i]),accel=float(4*aa[i,0]),actor_l2=float(diff[i]),cost=int(ev in (1,2)),ddr=float(reward[i]),pred_cost=float(pred[i]))
                if safe:
                    st.update(ap=float(1-values[i,0]),n_improved=float(values[i,1]),adm=float(values[i,8]),fallback=float(values[i,10]))
                traces[i].append(st)
                if term[i] or trunc[i]:
                    r=trips.result(env,i,term[i],trunc[i])
                    tr=traces[i]
                    r.update(safe_success=bool(r['success'] and not(r['collision_rate'] or r['offroad_rate'])),episode_cost=sum(p['cost'] for p in tr),initial_discounted_cost=sum(.997**j*p['cost'] for j,p in enumerate(tr)),ddr_episode_return=sum(p['ddr'] for p in tr),steps=tr)
                    rows.append(r)
            prev=aa
            on &= ~(term|trunc)
            if not on.any(): break
        if on.any(): raise RuntimeError('missing native terminal')
    finally: env.close()
    return rows

def main(args):
    a,n=load_models(args.mode=='post')
    torch.set_float32_matmul_precision('high')
    if args.kind!='actor':install(a,args.kind,args.mode in ('pre','post'),args.h)
    maps=read(BASE/'configs/validation-map-ids.json')
    dest=OUT/'data'/f'{args.mode}_{args.kind}_h{args.h}'
    dest.mkdir(exist_ok=True)
    for offset in range(args.start, args.end,16):
        path=dest/f'{offset:03d}.json'
        if path.exists(): continue
        with path.with_suffix('.lock').open('a') as lock:
            try:fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:continue
            if path.exists():continue
            t=time.monotonic()
            rows=group(a,n,args.mode,args.kind,args.h,offset,maps[offset:offset+16])
            save(path,rows)
            print(f'{dest.name} {offset}: {len(rows)} scenes, {time.monotonic()-t:.1f}s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['a1','pre','post'])
    p.add_argument('kind',choices=['actor','implicit','P0','P1'])
    p.add_argument('h',type=int)
    p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=256)
    main(p.parse_args())

