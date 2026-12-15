"""M5. Reuse C_v9 native first-action forks. Frozen policies only. No fitting."""
from pathlib import Path
import argparse, json, sys
from time import perf_counter as clock
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'C_v9'),str(ROOT.parent)]
from interventions import (load_agent as historical, read, restore, rng_copy, policy_actions,
                           atomic_torch_save, enforce_strict_fp32, cache, SPEC as PREVIOUS)
from C_v9.intervention_probes import Forks, candidates
from C_v9.cv9_model import task_scores, safety_members
from C_v10.evaluate import load_agent
from common_sp import atomic_write_json
import cv6_env
cv6_env.ROOT=ROOT
cv6_env.BUILD=ROOT/'build/risk'
SOURCE=ROOT.parent/'C_v9/artifacts/interventions/snapshots.pt'
STORE=ROOT/'artifacts/risk'
OUT=ROOT/'analysis/risk'
SPEC=json.loads((ROOT/'configs/risk.json').read_text())
B=SPEC['batch']
for key in ('seed','batch','radius','min_gradient_norm','cost_gamma','random_repeats'):
    assert SPEC[key]==PREVIOUS[key]


def records():
    data=read(SOURCE)
    with np.load(cache('R',300000)/'first_life.npz') as f:
        clean={(s,int(j),int(t)) for s,j,t,ok in zip(f['scenario_id'],f['track_id'],f['tick'],f['clean_before']) if ok}
    keys=[(r['scenario_id'],r['track_id'],r['tick']) for r,_,_ in data]
    assert len(set(keys))==len(keys) and set(keys)<=clean
    assert sum(r['natural'] for r,_,_ in data)==1802
    assert sum(r['natural'] and r['start_goal_distance']>=100 for r,_,_ in data)==272
    assert all(j==r['snapshot'] and r['tick']<90 for j,(r,_,_) in enumerate(data))
    return data


def gradients(ag,z,base):
    assert not z.requires_grad and not any(p.requires_grad for p in ag.model.parameters())
    a=torch.as_tensor(base,device=ag.device).requires_grad_(True)
    p,_,q=safety_members(ag,z,a,detach=True)
    # 90 classes for safe arrivals, then collision, offroad, and clean timeout.
    t=task_scores(ag,z,a)[2]
    assert t.shape[-1]==93
    values=dict(P=p.mean(0),Q=q.mean(0),T93=t[:,90:92].sum(-1,keepdim=True))
    grad={k:torch.autograd.grad(v.sum(),a,retain_graph=k=='P')[0].detach().cpu().numpy() for k,v in values.items()}
    values={k:v.detach().flatten().cpu().numpy() for k,v in values.items()}
    assert all(np.isfinite(v).all() for v in (*grad.values(),*values.values()))
    return grad,values


@torch.no_grad()
def native(br,agent,controls,first,enabled):
    """Forks.roll with final distance and count instrumentation, same restore/response path."""
    env,ii=br.env,br.targets
    restore(env,br.batch)
    rng_copy(br.libc)
    torch.manual_seed(br.seed)
    live=enabled.copy()
    actions=controls.copy()
    actions[ii]=first
    col,off,reached=np.zeros((3,len(first)),bool)
    frames,steps=np.zeros((2,len(first)),int)
    cost,speed,remain=np.zeros((3,len(first)),float)
    for k in range(env.max_steps):
        if not live.any():
            break
        if k:
            actions[br.active]=policy_actions(agent,env.actor_observations()[br.active],deterministic=True)
        out=env.step_all_agents(actions,live)
        event=out['events'][ii]
        hit=live & (event!=0)
        col|=live&(event==1)
        off|=live&(event==2)
        frames+=hit
        cost+=hit*(SPEC['cost_gamma']**k)
        steps+=live
        speed[live]+=out['kinematics']['speed_mps'][ii][live]
        remain[live]=out['kinematics']['goal_distance_m'][ii][live]
        reached|=live&out['reached'][ii]
        end=out['terminated'][ii]|out['truncated'][ii]
        if not np.array_equal(live&end,live&(out['reached'][ii]|out['time_limit'][ii])):
            raise ValueError('Unexpected first-life boundary')
        live&=~end
    assert not live.any() and np.array_equal(steps>0,enabled)
    n=np.maximum(1,steps)
    advance=np.array([r['distance'] for r in br.rows])-remain
    return dict(cost=cost,frames=frames,incident=col|off,collision=col,offroad=off,
                reached=reached,safe=reached&~col&~off,nohit_timeout=~(col|off|reached),
                speed=speed/n,progress_m=advance,progress_mps=advance/(env.cfg['dt']*n),
                remain=remain,steps=steps)


def run(br,model,ref):
    z=model.model.encode(torch.as_tensor(br.obs,device=model.device),None).detach()
    assert np.array_equal((90*z[:,-1]).round().cpu().numpy(),[90-r['tick'] for r in br.rows])
    controls={'common':np.stack([snap[3] for _,snap in br.batch]),'own':br.joint_controls(model)}
    data={}
    for path,joint in controls.items():
        anchor=joint[br.targets]
        t=clock()
        grad,values=gradients(model,z,anchor)
        duration=clock()-t
        acts=candidates(br.rows,anchor,grad)
        arms=dict(base=anchor,rand0=acts['rand0'],rand1=acts['rand1'])
        arms.update({key:acts[key+'_decrease'] for key in grad})
        stack=np.stack(list(arms.values()),1)
        results,performed={},{}
        for i,(key,act) in enumerate(arms.items()):
            same=(stack[:,:i]==act[:,None]).all(-1)
            performed[key]=~same.any(1)
            outcome=native(br,ref if path=='common' else model,joint,act,performed[key])
            for j,previous in enumerate(results.values()):
                idx=same[:,j]
                for field in outcome:
                    outcome[field][idx]=previous[field][idx]
            assert np.all(outcome['steps']>0) and all(np.isfinite(x).all() for x in outcome.values())
            results[key]=outcome
        data[path]=dict(actions=arms,grad=grad,values=values,outcomes=results,executed=performed)
        data[path+'_timing']=duration
    return data


def process(name):
    start=clock()
    enforce_strict_fp32(SPEC['seed'],label='C_v10/M5/'+name)
    model=load_agent(*SPEC['models'][name])[0]
    ref=historical('R',300000)[0]
    for agent in (model,ref):
        agent.model.eval().requires_grad_(False)
    snaps=records()
    t0=clock()
    initial=t0-start
    for k in range(0,len(snaps),B):
        path=STORE/f'{name}_{k:04d}.pt'
        if path.exists():
            continue
        t=clock()
        group=snaps[k:k+B]
        br=Forks(model.cfg,group)
        try:
            data=run(br,model,ref)
            ids=np.array([r['snapshot'] for r in br.rows])
            active=br.active.sum(1)
            assert np.array_equal(active,[r['controlled_agents'] for r in br.rows])
        finally:
            br.env.close()
        atomic_torch_save(dict(ids=ids,name=name,seconds=clock()-t,active=active,**data),path)
        if k%(5*B)==0 or k+B>=len(snaps):
            print(name,k+len(group),'/',len(snaps),'seconds',round(clock()-t0,2),flush=True)
    atomic_write_json(OUT/f'{name}_timing.json',dict(name=name,setup_seconds=initial,last_invocation_seconds=clock()-start,
        peak_torch_MiB=torch.cuda.max_memory_allocated()/2**20))
    print(name,'frozen forks done',round(clock()-start,2),'s')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model',choices=SPEC['models'])
    options=cli.parse_args()
    STORE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    process(options.model)
