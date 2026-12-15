"""M3. Matched native train-scenario evaluations with logged conditions and CUDA samples."""
import base64
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch

from evaluate import ROOT, setup, load_agent, EVAL_SEED, atomic_write_json
from cv6_model import math
import cv6_env
from C_v4.environment import LOW,HIGH
from C_v7.ranking import capture,restore
from all_agents_env import rng_copy

OUT=ROOT/'analysis/m3'
STEPS=(250000,275000,300000)
MODES=('det_default','det_mixed','sample_default','sample_mixed')
TICKS=90
LANES=16
WINDOW=2048
WARM=10000
EPS=1e-6


def logs(name,group='R'):
    with (ROOT/group/'logs'/f'{name}.jsonl').open() as f:
        for line in f:
            yield json.loads(line)


def instances():
    """Collect the rolling-window vehicles and every complete R visit, including short lives."""
    history=list(logs('episodes','shared'))
    con=list(logs('episodes'))
    out={}
    for row in history[-WINDOW:]+con:
        lane=row['env_id']
        m=row['map_id']
        start=row['world_steps']-WARM-LANES*row['episode_length']+1
        if m not in out:
            out[m]=dict(map=m,lane=lane,start=start,tracks={},pref={},obs={})
        item=out[m]
        assert item['lane']==lane and item['start']==start
        s=row['agent_slot']
        assert s not in item['tracks']
        item['tracks'][s]=row['track_id']
        item['pref'][s,1]=row['condition']
    # Include other first-life cars on the same scene, even when they ended before
    # the 250K controller window. This avoids conditioning policy comparisons on length.
    for row in history[:-WINDOW]:
        m,s=row['map_id'],row['agent_slot']
        if m in out:
            item=out[m]
            assert item['start']==row['world_steps']-WARM-LANES*row['episode_length']+1
            assert s not in item['tracks']
            item['tracks'][s]=row['track_id']
            item['pref'][s,1]=row['condition']
    n=0
    for row in logs('collection'):
        assert row['step']==250001+n*LANES
        assert row['sims']==list(range(1,17))
        rng=torch.from_numpy(np.frombuffer(base64.b64decode(row['cuda']),np.uint8).copy())
        torch.cuda.set_rng_state(rng)
        # Original model.pi uses randn_like on a (cars,2) view, contiguous on output.
        all_eps=torch.randn_like(torch.empty((sum(row['n']),4),device='cuda')[:,:2]).cpu().numpy()
        pos=0
        for lane,(m,t,cnt) in enumerate(zip(row['maps'],row['ticks'],row['n'])):
            start=row['step']-t*LANES
            if m not in out:
                out[m]=dict(map=m,lane=lane,start=start,tracks={},pref={},obs={})
            item=out[m]
            assert item['lane']==lane and item['start']==start
            assert t not in item['obs']
            item['obs'][t]=all_eps[pos:pos+cnt].copy()
            for s,j in enumerate(range(pos,pos+cnt)):
                assert item['tracks'].setdefault(s,row['tracks'][j])==row['tracks'][j]
                key=s,row['ordinal'][j]
                assert item['pref'].setdefault(key,row['pref'][j])==row['pref'][j]
            pos+=cnt
        n+=1
    assert n*LANES==50000
    lanes=[sorted((v for v in out.values() if v['lane']==i),key=lambda v:v['start']) for i in range(LANES)]
    return lanes


class FrozenTrainEnv(cv6_env.CV6Env):
    def open(self,i,map_id=None):
        # Keep the original training termination mode. Once all first lives are
        # over, retire this lane and reopen its map so the paired trial can reset.
        super().open(i,int(self.maps[i]) if map_id is None else map_id)


def saveframe(d,path):
    tmp=path.with_suffix('.partial')
    d.to_csv(tmp,index=False)
    tmp.replace(path)


def inputs(env,items):
    sim=env.active_mask.astype(bool)
    for i,it in enumerate(items):
        if it is None:
            sim[i]=False
    I,S=np.nonzero(sim)
    n=len(I)
    ids=[env.slot_identity(i,s) for i,s in zip(I,S)]
    frame=pd.DataFrame(ids)
    frame['start']=[items[i]['start'] for i in I]
    frame['lane']=I
    frame['historical_steps']=[len(items[i]['obs']) for i in I]
    frame['logged_from_start']=[0 in items[i]['obs'] for i in I]
    eps=np.empty((TICKS,n,2),np.float32)
    seen=np.zeros((TICKS,n),bool)
    pref=np.empty((TICKS+1,n,3),np.float32)
    pref[0]=np.nan
    have=np.zeros((TICKS+1,n),bool)
    for i,it in enumerate(items):
        if it is None: continue
        start=int(np.flatnonzero(I==i)[0])
        sel=np.flatnonzero(I==i)
        count=len(sel)
        assert (sel==np.arange(start,start+count)).all()
        assert [it['tracks'][s] for s in range(count)]==env.track_ids[i,:count].tolist()
        m=it['map']
        rng=np.random.default_rng([EVAL_SEED,300,m])
        eps[:,sel]=rng.standard_normal((TICKS,count,2),dtype=np.float32)
        for tick,noise in it['obs'].items():
            assert noise.shape==(count,2)
            eps[tick,sel]=noise
            seen[tick,sel]=True
        rng=np.random.default_rng([EVAL_SEED,301,m])
        other=rng.uniform(LOW,HIGH,(TICKS,count,3))
        other[rng.random((TICKS,count))<.1]=1.
        pref[1:,sel]=other
        for (slot,ord_),p in it['pref'].items():
            pref[ord_,start+slot]=p
            have[ord_,start+slot]=True
    assert have[1].all() and np.all(sim[I,S])
    for j,k in enumerate(('w_progress','w_comfort','w_risk')):
        frame[k]=pref[1,:,j]
    return I,S,frame,torch.as_tensor(eps,device='cuda'),seen,pref,have


def act(a,obs,eps,check=False):
    m=a.model
    z=m.encode(torch.as_tensor(obs,device=a.device),None)
    mean,raw=m._pi(z).chunk(2,-1)
    if check:
        # Verify exact Gaussian replay and equality to native inference.
        state=torch.cuda.get_rng_state()
        ref,info=m.pi(z,None)
        torch.cuda.set_rng_state(state)
        sample=torch.randn_like(mean)
        actual=torch.tanh(mean+sample*math.log_std(raw,m.log_std_min,m.log_std_dif).exp())
        torch.testing.assert_close(torch.tanh(mean),info['mean'],rtol=0,atol=0)
        torch.testing.assert_close(actual,ref,rtol=0,atol=0)
    if eps is not None:
        mean=mean+eps*math.log_std(raw,m.log_std_min,m.log_std_dif).exp()
    return torch.tanh(mean).cpu().numpy()


def roll(ag,env,args,mode,step,check):
    t=monotonic()
    I,S,frame,eps,seen,pref,have=args
    live=np.ones(len(I),bool)
    sample=mode.startswith('sample')
    mix=mode.endswith('mixed')
    idx=np.arange(len(I))
    n=np.zeros(len(I),np.int32)
    speed=np.zeros(len(I))
    incident,reach,col,off=np.zeros((4,len(I)),bool)
    actions=np.zeros((env.size,env.cap,2),np.float32)
    nsteps=nlanes=logged_noise=known_pref=logged_first=first=0
    for k in range(TICKS):
        lane=np.zeros(env.size,bool)
        lane[I[live]]=True
        if not lane.any(): break
        use=lane[I]
        order=env.life_ordinal[I,S]
        assert (order[live]==1).all()
        # Preference follows (visit, slot, ordinal), not the historical clock
        # after a different action changes the instant of respawn.
        env.conditions[I,S]=pref[order,idx] if mix else 1.
        obs=env.actor_observations()[I,S]
        actions[I,S]=act(ag,obs,eps[k] if sample else None,check=check and k==0)
        if not np.isfinite(actions).all(): raise FloatingPointError(mode)
        o=env.step_all_agents(actions,lane)
        assert not (live&~o['step_mask'][I,S]).any()
        nlanes+=int(lane.sum())
        nsteps+=int(use.sum())
        logged_noise+=int((seen[k]&use).sum())
        known_pref+=int((have[order,idx]&use).sum())
        first+=int(live.sum())
        logged_first+=int((seen[k]&live).sum())
        n[live]+=1
        speed[live]+=o['kinematics']['speed_mps'][I,S][live]
        ev=o['events'][I,S]
        incident|=live&(ev>0)
        col|=live&(ev==1)
        off|=live&(ev==2)
        reach|=live&o['reached'][I,S]
        live &= ~(o['terminated'][I,S]|o['truncated'][I,S])
    assert (n>0).all() and ((n==TICKS)|reach).all() and not live.any()
    assert (incident==(col|off)).all() and n.sum()==first
    data=frame.copy()
    data['step']=step
    data['mode']=mode
    data['episode_length']=n
    data['average_speed']=speed/n
    data['incident']=incident
    data['collision']=col
    data['offroad']=off
    data['success']=reach
    data['safe_success']=reach&~incident
    data['timeout']=~reach
    data['dnf']=~reach&~incident
    if not mix:
        data[['w_progress','w_comfort','w_risk']]=1.
    meta=dict(step=step,mode=mode,seconds=monotonic()-t,world_steps=nlanes,
              transitions=nsteps,first=first,logged_first=logged_first,logged_noise=logged_noise,
              known_pref=known_pref)
    return data,meta


def first_call(ag):
    """Check the first R draw on saved native inputs against actual Replay actions."""
    sim=torch.load(ROOT/'shared/checkpoints/resume_250k.pt',weights_only=False,map_location='cpu',mmap=True)['simulator']
    f=torch.load(ROOT/'R/checkpoints/resume.pt',weights_only=False,map_location='cpu',mmap=True)['replay']['fields']
    row=next(logs('collection'))
    at=np.flatnonzero(f['collection_world_step'].numpy()==WARM+250000+LANES)
    eps_state=torch.from_numpy(np.frombuffer(base64.b64decode(row['cuda']),np.uint8).copy())
    torch.cuda.set_rng_state(eps_state)
    mask=np.arange(sim['obs_all'].shape[1])[None,:]<np.array(row['n'])[:,None]
    clock=np.broadcast_to((TICKS-np.asarray(row['ticks'],np.float32))[:,None]/TICKS,mask.shape)
    obs=np.concatenate((sim['obs_all'][mask],sim['cv4']['conditions'][mask],
                        clock[mask,None],sim['cv6']['v_base'][mask,None]/30.),axis=-1)
    assert obs.dtype==np.float32
    eps=torch.randn_like(torch.empty((len(obs),4),device='cuda')[:,:2])
    action=act(ag,obs,eps)
    tracks={r['replay_episode']:r for r in logs('episodes')}
    offs=np.r_[0,np.cumsum(row['n'])]
    slot=[]
    for ix in at:
        r=tracks[int(f['episode'][ix])]
        j=offs[r['env_id']]+r['agent_slot']
        assert row['tracks'][j]==r['track_id'] and row['ordinal'][j]==1
        slot.append(j)
    assert len(at)==len(set(slot))==row['ordinal'].count(1)
    err=float(np.abs(action[slot]-f['action'].numpy()[at]).max())
    if err>1.e-5:raise ValueError(f'First CUDA sample mismatch {err}')
    atomic_write_json(OUT/'first_call.json',dict(cars=len(at),actions=len(action),max_abs=err))
    print('M3 first-sample actions',len(at),'max error',err)


@torch.no_grad()
def run():
    t=monotonic()
    assert (ROOT/'R/logs/complete.json').exists()
    setup('C_v10/M3')
    cv6_env.BUILD=ROOT/'build/m3'
    cv6_env.cv6_bridge()
    # Private destination for the base class's auxiliary train-map manifest.
    cv6_env.ROOT=cv6_env.BUILD
    (cv6_env.ROOT/'configs').mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    agents={}
    for k in STEPS:
        a,cfg=load_agent('shared' if k==250000 else 'R',k)
        agents[k]=a
        a.model.eval().requires_grad_(False)
    first_call(agents[250000])
    lanes=instances()
    nb=max(map(len,lanes))
    print('M3 per-lane scene count',list(map(len,lanes)))
    parts=OUT/'batches'
    parts.mkdir(exist_ok=True)
    for b in range(nb):
        path=parts/f'{b:04}.csv'
        meta=path.with_suffix('.json')
        if path.exists() and meta.exists():continue
        t1=monotonic()
        items=[lane[b] if b<len(lane) else None for lane in lanes]
        default=next(it['map'] for it in items if it)
        maps=[it['map'] if it else default for it in items]
        env=FrozenTrainEnv(cfg.drive_map_dir,LANES,1,min(4,cfg.drive_workers),map_ids=maps,
                           evaluation=False,route='Global')
        records=[]
        runstats=[]
        try:
            args=inputs(env,items)
            anchors=[(dict(agent_slot=0,track_id=int(env.track_ids[i,0]),tick=0),
                      capture(env,i,np.zeros((env.size,env.cap,2),np.float32))) for i in range(env.size)]
            rng=rng_copy()
            for step,ag in agents.items():
                for mode in MODES:
                    restore(env,anchors)
                    rng_copy(rng)
                    d,m=roll(ag,env,args,mode,step,b==0)
                    records.append(d)
                    runstats.append(m)
        finally:
            env.close()
        saveframe(pd.concat(records),path)
        atomic_write_json(meta,dict(runs=runstats,wall_seconds=monotonic()-t1))
        if b%5==0: print('M3',b+1,'/',nb,round(monotonic()-t,2),'s')
    panel=pd.concat(pd.read_csv(parts/f'{b:04}.csv',dtype={'scenario_id':str}) for b in range(nb))
    assert not panel.duplicated(['scenario_id','track_id','mode','step']).any()
    saveframe(panel,OUT/'frozen.csv')
    meta=[json.loads((parts/f'{b:04}.json').read_text()) for b in range(nb)]
    totals=pd.DataFrame([r for batch in meta for r in batch['runs']]).groupby(['step','mode']).sum()
    totals.to_csv(OUT/'resources.csv')
    summary=dict(wall_seconds=sum(row['wall_seconds'] for row in meta),last_process_seconds=monotonic()-t,
                 batches=nb,maps=panel.scenario_id.nunique(),vehicles=len(panel)//12,
                 gpu_bytes=torch.cuda.max_memory_allocated(),total_transitions=int(totals.transitions.sum()),
                 first_life_transitions=int(totals['first'].sum()),world_steps=int(totals.world_steps.sum()))
    atomic_write_json(OUT/'runtime.json',summary)
    print(summary)


if __name__=='__main__':
    run()
