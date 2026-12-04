"""Prespecified paired H=5 design, fixed historical lane/initial conditions."""
import argparse
import json
import numpy as np
import torch
from replay_h5 import six,OUT,load_models
from crn61 import Draws,attach,Transition
from replay4 import history_np
from spowl_agent import DenseBatch
from trips import Trips
from archive61 import read,write
POOL=six.group_list('history')
def design():
    path=OUT/'configs/crn_64.json'
    if path.exists():return read(path)
    blocks=sorted(range(0,256,16),key=lambda i:np.median([r['start_goal_distance'] for r in POOL[i:i+16]]))
    rng=np.random.default_rng(20261204)
    chosen=[int(rng.choice(g)) for g in np.array_split(blocks,4)]
    cfg=dict(seed=20261204,method='Draw one full 16-scene historical block per quartile of block median initial distance, preserving original lanes and native reset seeds.',offsets=chosen,scenes=[r for i in chosen for r in POOL[i:i+16]],planning_seeds=[202612040+i for i in range(5)],streams=['initial policy Gaussian (discarded for evaluation)','prior[h,candidate,action]','MPPI noise[iteration,h,candidate,action]','terminal policy Gaussian[iteration,candidate,action]','elite Gumbel[rank]','two Q-head indices per iteration and final action (per scene, native within-lane law preserved)','Q bootstrap[draw,head]','C bootstrap[draw,head]'],key='Philox((scene_id low/high, planning seed, native tick, call index=0, stream id)); candidate/iteration/horizon/action indexed within pregenerated tensors; no exploration noise after action selection.',bootstrap='20000 pairs of scenario clusters, average five seed results in each scene')
    write(path,cfg);return cfg

@torch.no_grad()
def block(agent,net,kind,offset,seed,repeat):
    rows=POOL[offset:offset+16]; ids=[r['scenario_id'] for r in rows]
    path=OUT/'stage6_1'/f'crn_{kind}_{seed}_{repeat}';path.mkdir(exist_ok=True)
    f=path/f'{offset:03d}.json';traces=f.with_suffix('.npz')
    if f.exists() and traces.exists():return
    cfg=agent.cfg;env=DenseBatch(cfg.drive_validation_dir,len(ids),cfg.drive_eval_seed,cfg.drive_workers,map_ids=[r['map_id'] for r in rows],evaluation=True)
    try:
        tr=Trips(env);n=len(ids);active=np.ones(n,bool);prev=np.zeros((n,2),np.float32);old=env.obs.copy();warm=torch.zeros(5,n,2,device=agent.device);out=[]
        states=[];moves=[];events=[];rewards=[];dones=[]
        for i,r in enumerate(rows):
            assert r['scenario_id']==env.identity(i)['scenario_id'] and r['target_track_id']==env.identity(i)['target_track_id'] and abs(tr.origins[i]['start_goal_distance']-r['start_goal_distance'])<1e-4
        for t in range(env.max_steps):
            x=torch.as_tensor(env.obs,device=agent.device);first=torch.as_tensor(tr.length==0,device=x.device)
            hist=has=None
            if kind=='P1':
                hist,has=[torch.as_tensor(v,device=x.device) for v in history_np(old,env.obs,prev,active&(tr.length>0))]
            agent.context=Transition(agent,net,kind,x,hist,has,torch.as_tensor(prev,device=x.device),~first)
            agent.draws=Draws(agent,ids,seed,t)
            a,warm,_,bad,*_=agent._plan_spowl(x,first,warm,True)
            if bad.cpu().numpy()[active].any():raise FloatingPointError('planner')
            old=env.obs.copy();prev=a.cpu().numpy().copy()
            states.append(old);moves.append(prev);on=active.copy()
            _,r,term,trunc=env.step(prev,active);tr.observe(env,active)
            rewards.append(r.copy());events.append(env.stats['event'].copy());dones.append(np.stack((on,term,trunc),1))
            for i in np.flatnonzero(active&(term|trunc)):
                row=tr.result(env,i,term[i],trunc[i]);row['safe_success']=bool(row['success'] and not(row['collision_rate'] or row['offroad_rate']));out.append(row)
            active &= ~(term|trunc)
            if not active.any():break
        assert len(out)==16
        tmp=traces.with_suffix('.tmp')
        with tmp.open('wb') as stream:np.savez_compressed(stream,obs=states,actions=moves,rewards=rewards,events=events,flags=dones)
        tmp.replace(traces);write(f,out)
        print(kind,seed,offset,repeat,flush=True)
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('--repeat',action='store_true');p.add_argument('--one',action='store_true')
    args=p.parse_args();spec=design();agent,net=load_models(False)
    torch.set_float32_matmul_precision('high');agent.cfg.horizon=5;attach(agent)
    for seed in spec['planning_seeds']:
        for off in spec['offsets']:
            block(agent,net,args.kind,off,seed,int(args.repeat))
            if args.one:return
if __name__=='__main__':main()
