"""C_v10 M5. Freeze V9-D and fork clean first-life decisions on train maps only."""
import heapq
import json
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'C_v9'),str(ROOT.parent)]
from interventions import (load_agent, capture, restore, rng_copy, policy_actions, EVAL_SEED,
                           atomic_torch_save, enforce_strict_fp32, VAL_MAP_IDS_PATH, read)
from C_v9.evaluate import MANIFESTS
from cv9_model import errors, mc_targets, decode_safety, task_scores
from common_sp import atomic_write_json
import cv6_env
from C_v4.environment import training_pool
cv6_env.ROOT=ROOT
cv6_env.BUILD=ROOT/'build/m5'
STORE=ROOT/'artifacts/m5'
OUT=ROOT/'analysis/m5'
CFG=json.loads((ROOT/'configs/m5.json').read_text())
BATCH=CFG['batch']
SEED=CFG['seed']
assert CFG['world_seed']==EVAL_SEED and CFG['gamma']==.997


def split_maps(cfg):
    maps,info=training_pool(cfg.drive_map_dir,cfg.drive_validation_dir,10000)
    assert len(maps)==10000
    excluded={r['scenario_id'] for path in MANIFESTS.values() for r in json.loads(path.read_text())['scenes']}
    def header(m):
        with (Path(cfg.drive_map_dir)/f'map_{m:03d}.bin').open('rb') as f:
            return f.read(16).strip(b'\0').decode('ascii')
    ids={int(m):header(m) for m in maps}
    pool=[i for i,s in ids.items() if s not in excluded]
    order=np.random.default_rng(SEED).permutation(pool)
    n=CFG['maps_per_split']
    if len(order)<2*n:
        raise ValueError('Not enough training scenarios')
    parts={split:{int(i):ids[i] for i in chunk} for split,chunk in zip(('train','holdout'),(order[:n],order[n:2*n]))}
    assert set(parts['train'].values()).isdisjoint(parts['holdout'].values())
    atomic_write_json(OUT/'scenes.json',dict(**parts,pool=info,extra_excluded=len(maps)-len(pool)))
    return parts


def fleet(cfg,maps):
    return cv6_env.CV6Env(cfg.drive_map_dir,len(maps),EVAL_SEED,min(cfg.drive_workers,4),
            map_ids=maps,evaluation=True,condition_mode='default',route='Global')


def conflicts(obs):
    # Native local x/y, heading basis and signed speed, in metres and seconds.
    x,y,w,l,dx,dy,v=obs[:,8:225].reshape(-1,31,7).transpose(2,0,1)
    x,y=50*x,50*y
    vx,vy=100*(v*dx-obs[:,2:3]),100*v*dy
    t=-(vx*x+vy*y)/np.maximum(vx**2+vy**2,1.e-8)
    miss2=(x+t*vx)**2+(y+t*vy)**2
    return ((l>0)&(t>0)&(t<=CFG['seconds'])&(miss2<CFG['meters']**2)).any(1)


@torch.no_grad()
def collect(ag,split,maps):
    path=STORE/f'{split}_snapshots.pt'
    if path.exists(): return read(path)
    start=perf_counter()
    n,k=CFG['natural_per_split'],CFG['conflict_per_split']
    rng=np.random.default_rng([SEED,0 if split=='train' else 1])
    natural,conflict=[],[]
    seen=threat=vehicles=0
    order=list(maps)
    for chunk in range(0,len(order),BATCH):
        env=fleet(ag.cfg,order[chunk:chunk+BATCH])
        try:
            active=env.active_mask.astype(bool)
            clean=active.copy()
            vehicles+=int(active.sum())
            for tick in range(env.max_steps):
                live=clean.any(1)
                if not live.any(): break
                obs=env.actor_observations()
                actions=np.zeros((*active.shape,2),np.float32)
                acts=active & live[:,None]
                actions[acts]=policy_actions(ag,obs[acts],deterministic=True)
                i_all,s_all=np.nonzero(clean)
                flags=conflicts(obs[clean])
                count=len(flags)
                threat+=int(flags.sum())
                a,b=rng.random((2,count))
                keep1=a<(-natural[0][0] if len(natural)==n else 1.)
                keep2=flags & (b<(-conflict[0][0] if len(conflict)==n+k else 1.))
                snaps={}
                for j in np.flatnonzero(keep1|keep2):
                    i,s=int(i_all[j]),int(s_all[j])
                    if i not in snaps: snaps[i]=capture(env,i,actions)
                    row=env.slot_identity(i,s)
                    if row['scenario_id']!=maps[row['map_id']]:
                        raise ValueError('Map header mismatch')
                    row.update(tick=tick,closing=bool(flags[j]),split=split,source=seen+int(j))
                    record=(row,snaps[i],obs[i,s].copy())
                    for test,score,heap,limit in ((keep1[j],a[j],natural,n),(keep2[j],b[j],conflict,n+k)):
                        if test:
                            item=(-float(score),row['source'],record)
                            if len(heap)<limit: heapq.heappush(heap,item)
                            else: heapq.heappushpop(heap,item)
                seen+=count
                o=env.step_all_agents(actions,live)
                clean &= ~(o['terminated']|o['truncated']|(o['events']!=0))
            print(split,'scenes',chunk+env.size,'clean decisions',seen,'conflict',threat,flush=True)
        finally:
            env.close()
    selected={j for _,j,_ in natural}
    extra=[v for v in sorted(conflict,reverse=True) if v[1] not in selected][:k]
    result=[]
    for cohort,heap in [('natural',natural),('conflict',extra)]:
        for _,_,(row,lane,obs) in heap:
            row['cohort']=cohort
            result.append((row,lane,obs))
    result.sort(key=lambda r:(r[0]['tick']//10,r[0]['start_goal_distance']//20,r[0]['controlled_agents']))
    for j,(row,_,_) in enumerate(result): row['snapshot']=j
    assert len({(r['scenario_id'],r['track_id'],r['tick']) for r,_,_ in result})==len(result)
    payload=dict(records=result,sampling=dict(vehicles=vehicles,actions=seen,conflict_eligible=threat,
            natural=len(natural),conflict=len(extra),seconds=perf_counter()-start))
    print(split,payload['sampling'],flush=True)
    atomic_torch_save(payload,path)
    return payload


def candidates(rows,anchor):
    n=len(rows)
    # Keep a fixed maximum width. Deduplicate and drop all unused positions before learning.
    x=anchor.astype(np.float64)
    axial=CFG['radius']*np.array([[1,0],[-1,0],[0,1],[0,-1]])
    choices=np.repeat(anchor[:,None],9,axis=1)
    choices[:,1:5]=np.clip(x[:,None]+axial,-1.,1.)
    lengths=np.linalg.norm(choices[:,:5].astype(np.float64)-x[:,None],axis=-1)
    for i,row in enumerate(rows):
        rng=np.random.default_rng([SEED,row['map_id'],row['agent_slot'],row['tick']])
        radii=[CFG['radius']]*2
        for length in lengths[i,1:]:
            if length>0 and not any(abs(length-r)<1e-7 for r in radii):
                radii.append(length)
        assert len(radii)<=4
        for j,r in enumerate(radii):
            theta=rng.uniform(-np.pi,np.pi,128)
            rays=x[i]+r*np.stack((np.cos(theta),np.sin(theta)),-1)
            ok=(abs(rays)<=1).all(-1)
            if not ok.any(): raise RuntimeError('No feasible random perturbation')
            choices[i,5+j]=rays[ok.argmax()]
    equal=(choices[:,:,None]==choices[:,None]).all(-1)
    valid=equal.argmax(-1)==np.arange(choices.shape[1])
    # The random comparator uses all feasible directions at the chosen length.
    distance=np.linalg.norm(choices.astype(np.float64)-x[:,None],axis=-1)
    if not np.isfinite(choices).all() or (abs(choices)>1).any(): raise ValueError('Invalid control')
    for i in range(n):
        for j in np.flatnonzero(valid[i,1:5])+1:
            assert (abs(distance[i,5:]-distance[i,j])<2e-7).any()
    return choices,valid,distance


@torch.no_grad()
def fork(ag,batch,part,chunk):
    # Each column changes only the target's first action. Other slots follow the same live policy.
    rows=[r for r,_,_ in batch]
    lanes=[(r,s) for r,s,_ in batch]
    obs=np.stack([o for _,_,o in batch])
    ids=(np.arange(len(rows)),np.array([r['agent_slot'] for r in rows]))
    env=fleet(ag.cfg,[r['map_id'] for r in rows])
    init=np.stack([s[3] for _,s in lanes])
    act,valid,distance=candidates(rows,init[ids])
    data={k:np.zeros(valid.shape,float) for k in ('cost','route','steps','frames','incident',
                                                        'collision','offroad','safe','clean_timeout','success')}
    tic=perf_counter()
    try:
        active=env.active_mask.astype(bool)
        rand=rng_copy()
        for j in range(act.shape[1]):
            live=valid[:,j].copy()
            if not live.any(): continue
            restore(env,lanes)
            rng_copy(rand)
            torch.manual_seed(SEED+chunk)
            if not np.array_equal(env.actor_observations()[ids],obs): raise ValueError('Snapshot restore mismatch')
            action=init.copy()
            action[ids]=act[:,j]
            endpoint=np.zeros(env.size)
            start=np.array([r['start_goal_distance'] for r in rows])
            for k in range(env.max_steps):
                if not live.any(): break
                if k:
                    action[active]=policy_actions(ag,env.actor_observations()[active],deterministic=True)
                out=env.step_all_agents(action,live)
                event=out['events'][ids]
                hit=live & (event!=0)
                data['collision'][:,j]=np.maximum(data['collision'][:,j],live&(event==1))
                data['offroad'][:,j]=np.maximum(data['offroad'][:,j],live&(event==2))
                data['frames'][:,j]+=hit
                data['cost'][:,j]+=hit*CFG['gamma']**k
                data['steps'][:,j]+=live
                data['success'][:,j]+=live&out['reached'][ids]
                endpoint[live]=out['kinematics']['goal_distance_m'][ids][live]
                end=out['terminated'][ids]|out['truncated'][ids]
                if not np.array_equal(live&end,live&(out['reached'][ids]|out['time_limit'][ids])):
                    raise ValueError('Invalid first-life boundary')
                live &= ~end
            if live.any(): raise ValueError('Unclosed first-life candidate')
            data['route'][:,j]=np.where(data['success'][:,j],1.,np.clip(1-endpoint/np.maximum(1e-6,start),0,1))
    finally:
        env.close()
    data['incident']=(data['frames']>0).astype(float)
    data['safe']=data['success']*(1-data['incident'])
    data['clean_timeout']=(1-data['success'])*(1-data['incident'])
    return dict(rows=rows,obs=obs,action=act,valid=valid,radius=distance,**data,seconds=perf_counter()-tic)


def simulate(ag):
    parts=split_maps(ag.cfg)
    for part,maps in parts.items():
        state=collect(ag,part,maps)
        records=state['records']
        for start in range(0,len(records),BATCH):
            path=STORE/f'{part}_fork_{start:04d}.pt'
            if path.exists(): continue
            res=fork(ag,records[start:start+BATCH],part,start)
            atomic_torch_save(res,path)
            if start%(BATCH*4)==0 or start+BATCH>=len(records):
                print(part,'forks',min(len(records),start+BATCH),len(records),f"{res['seconds']:.2f}s/batch",flush=True)
        del state,records


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['simulate','fit'])
    args=p.parse_args()
    STORE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    enforce_strict_fp32(SEED,label='C_v10/M5')
    agent,cfg=load_agent('D',250000)
    agent.model.eval().requires_grad_(False)
    assert agent.factor and agent.constrain_p and agent.mode=='fixed_length'
    if args.stage=='simulate':
        simulate(agent)
    else:
        sys.modules["m5"]=sys.modules[__name__]
        from m5_fit import fit
        fit(agent)
