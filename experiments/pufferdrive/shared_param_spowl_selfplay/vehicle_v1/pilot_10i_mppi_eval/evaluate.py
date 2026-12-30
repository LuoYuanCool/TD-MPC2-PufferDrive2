"""Frozen Pilot10-I WOMD comparison. A=Actor, M=TD-MPC2, S=Pilot02 risk-aware."""
import os,sys,hashlib,csv,json
from pathlib import Path
from time import perf_counter
from dataclasses import replace
import numpy as np
import torch
os.environ['P11_WOMD']='1'
import model11
from policy05 import path_for, load_policy
from planner02 import Planner
from C_v11.readout import load_for_eval
from common_sp import EVAL_SEED,enforce_strict_fp32
from tdmpc2 import TDMPC2
here=Path(__file__).resolve().parent
v=here.parent
env=model11.env
env._private_bridge.__globals__['BUILD']=here/'cache'
env.cv6_env._compile=lambda: model11.bridge
env.install()
name,split,mode=sys.argv[1:4]
limit=int(sys.argv[4]) if len(sys.argv)>4 else 0
assert mode in ('A','M','S') and split in ('test','replication')
batch=64
src=v/'pilot_10_retention'
folder=src/name
tag=f"{name}_{split}_{mode}"+(f"_check{limit}" if limit else "")
out=here/'out'/tag
enforce_strict_fp32(EVAL_SEED,label=tag)
parent=path_for(350000,'ema')
ag,cfg,_=load_policy(parent)
saved=torch.load(parent,map_location='cpu',weights_only=True,mmap=True)
actor=folder/'actor.pt'
head=torch.load(actor,map_location='cpu',weights_only=True)
digest=hashlib.sha256(actor.read_bytes()).hexdigest()
assert digest==json.loads((folder/'done.json').read_text())['actor']
assert head['step']==2560 and head['parent_id']==hashlib.sha256(parent.read_bytes()).hexdigest()
ag.model._pi.load_state_dict({k[4:]:val for k,val in head['head'].items()})
ag.model.eval()
ag.cfg=cfg=replace(cfg,work_dir=str(here),drive_output=str(here))
params={k:getattr(cfg,k) for k in ['horizon','iterations','num_samples','num_elites','num_pi_trajs','temperature','min_std','max_std','episodic','action_dim']}
print(name,mode,params,'discount',ag.discount,'batch',batch)
if mode=='M':
    # Use the repo's unmodified batched MPPI loop with the original TD-MPC2 return.
    # The initial [K,1] termination mask broadcasts over [B,K,1] values.
    assert (cfg.horizon,cfg.iterations,cfg.num_samples,cfg.num_elites,cfg.num_pi_trajs,cfg.temperature,cfg.min_std,cfg.max_std)==(3,6,512,64,24,.5,.05,2)
    ag._estimate_value=TDMPC2._estimate_value.__get__(ag)
    print('MPPI',ag._plan_batch.__qualname__,ag._estimate_value.__qualname__)
if mode=='S':
    planner=Planner(ag,load_for_eval(saved['readout'],ag.device))
csv_path=folder/'test.csv' if split=='test' else src/'replication'/(name+'.csv')
with csv_path.open() as f:cases=list(csv.DictReader(f))
assert len(cases)==(736 if split=='test' else 3072)
if limit:cases=cases[:limit]
directory=json.loads((v/'manifests/fixed.json').read_text())['map_dir']
@torch.no_grad()
def evaluate(rows):
    n=len(rows)
    ids=[int(q['map_id']) for q in rows]
    e=env.VehicleEnv(directory,n,EVAL_SEED,1,map_ids=ids,evaluation=True,condition_mode='default',route='Global')
    try:
        assert e.max_steps==90 and e.cfg['goal_radius']==2 and (e.active_counts==1).all()
        for j,q in enumerate(rows):
            who=e.identity(j)
            assert who['target_is_sdc'] and (who['map_id'],who['scenario_id'],who['target_track_id'])==(ids[j],q['scenario_id'],int(q['track_id']))
        dist=e.init_distances[:,0].copy()
        assert (dist>=2).all()
        goal=e.obs_all[:,0,:2].astype(float)
        angles=np.degrees(np.arctan2(goal[:,1],goal[:,0]))
        amp=(1.5*np.clip((dist-2)/8.,0.,1.)).astype(np.float32)
        y=np.full(n,-1); length=np.zeros(n,int)
        dt=0.;changes=np.zeros(n,int); diff=np.zeros((n,2))
        mean=torch.zeros((cfg.horizon,n,2),device=ag.device)
        for t in range(e.max_steps):
            live=y<0
            ix=np.flatnonzero(live)
            if not len(ix):break
            obs=e.actor_observations()[live,0]
            t0=perf_counter()
            x=torch.as_tensor(obs,device=ag.device)
            base=ag.model._pi(ag.model.encode(x,None))[:,:2].tanh()
            if mode=='M':
                idx=torch.as_tensor(ix,device=ag.device)
                first=torch.full((len(ix),),t==0,device=ag.device,dtype=torch.bool)
                cmd,updated=ag._plan_batch(x,first,mean.index_select(1,idx),True)
                mean.index_copy_(1,idx,updated)
                raw=cmd.cpu().numpy()
                actor_a=base.cpu().numpy()
            else:
                actor_a=base.cpu().numpy()
                raw=actor_a
                if mode=='S':
                    keys=[(rows[i]['cohort'],rows[i]['scenario_id'],int(rows[i]['track_id']),1,t) for i in ix]
                    raw,stats=planner.plan(obs,actor_a,amp[live],keys,'S')
                    assert stats['valid'].all()
            dt+=perf_counter()-t0
            assert raw.shape==(len(ix),2) and np.isfinite(raw).all() and np.max(abs(raw))<=1
            delta=np.abs(raw-actor_a)
            changes[live]+=delta.max(1)>1e-5
            diff[live]+=delta
            a=np.zeros((n,e.cap,2),np.float32)
            a[live,0]=raw
            step=e.step_all_agents(a,live)
            length[live]+=1
            hit=step['events'][:,0]
            done=live&((hit>0)|step['terminated'][:,0].astype(bool)|step['truncated'][:,0].astype(bool))
            y[done]=np.where(hit>0,hit,np.where(step['reached'][:,0],0,3))[done]
        assert np.isin(y,[0,1,2,3]).all()
        records=[dict(map_id=ids[i],scenario_id=q['scenario_id'],track_id=q['track_id'],cohort=q['cohort'],
            initial_distance=dist[i],bearing_deg=angles[i],outcome=y[i],steps=length[i],changed=changes[i],
            sum_delta_acc=diff[i,0],sum_delta_steer=diff[i,1],historical_actor=q['outcome'],historical_steps=q['steps']) for i,q in enumerate(rows)]
        return records,dt
    finally:e.close()

torch.manual_seed(EVAL_SEED)
start=perf_counter()
results=[];latency=0.
with out.with_suffix('.csv').open('x',newline='') as f:
    for i in range(0,len(cases),batch):
        rows,dt=evaluate(cases[i:i+batch])
        results.extend(rows)
        if not i:
            writer=csv.DictWriter(f,list(rows[0]))
            writer.writeheader()
        writer.writerows(rows);f.flush()
        latency+=dt
        counts=np.bincount([r['outcome'] for r in results],minlength=4).tolist()
        print(tag,len(results),counts,'batch decision s',round(dt,2),'elapsed',round(perf_counter()-start,1),flush=True)
summary=dict(name=name,split=split,mode=mode,batch=batch,n=len(results),actor=digest,seed=EVAL_SEED,counts=counts,
    decision_s=latency,wall_s=perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
    changed=sum(int(r['changed']) for r in results),steps=sum(int(r['steps']) for r in results),
    actor_matches=sum(int(r['outcome']==int(r['historical_actor'])) for r in results),
    actor_step_matches=sum(int(r['steps']==int(r['historical_steps'])) for r in results),
    mppi=params if mode=='M' else None)
print(summary)
with out.with_suffix('.json').open('x') as f:json.dump(summary,f,indent=2)
