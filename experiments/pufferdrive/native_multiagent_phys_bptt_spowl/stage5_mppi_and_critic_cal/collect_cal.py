"""Collect full training-map episodes with independent deterministic/stochastic labels."""
import numpy as np
import torch
from base import OUT,PHYS,CFG,read,save,load_models,modules
modules()
from mixed_env import active_count
from spowl_agent import DenseBatch
from pathlib import Path

def split(cfg):
    fixed={r['scenario_id'] for r in read(PHYS/'SPOWL_10M/evaluations/actor_only/step-10000000.json')['scenarios']}
    dev={r['scenario_id'] for r in read(PHYS/'stage4_terminal_bootstrap/data/holdout/plan.json')['anchors']}
    assert len(fixed)==256 and len(dev)==144
    files=sorted(Path(cfg.drive_map_dir).glob('map_*.bin'))
    rng=np.random.default_rng(CFG['seed'])
    wanted=CFG['split']['cal_train']+CFG['split']['cal_val']
    seen=fixed|dev
    rows=[]
    for j in rng.permutation(len(files)):
        f=files[j]; mid=int(f.stem.split('_')[1])
        with f.open('rb') as fp: sid=fp.read(16).rstrip(b'\0').decode('ascii')
        if sid in seen or not active_count(str(f.parent),mid):continue
        seen.add(sid)
        rows.append({'map_id':mid,'scenario_id':sid})
        if len(rows)==wanted:break
    assert len(rows)==wanted
    plan=dict(train=rows[:CFG['split']['cal_train']],val=rows[CFG['split']['cal_train']:],overlap_validation=0,overlap_development=0)
    save(OUT/'configs/cal_split.json',plan)
    return plan

@torch.no_grad()
def collect(agent,group,stochastic,seed,dest):
    cfg=agent.cfg
    torch.manual_seed(seed)
    env=DenseBatch(cfg.drive_map_dir,len(group),seed,cfg.drive_workers,map_ids=[r['map_id'] for r in group],evaluation=True)
    try:
        n=env.size; h=env.max_steps; w=env.width
        obs=np.zeros((n,h+1,w),np.float32)
        acts=np.zeros((n,h,2),np.float32)
        rewards=np.zeros((n,h),np.float32)
        ev=np.zeros((n,h),np.uint8)
        terminated=np.zeros((n,h),bool);truncated=np.zeros_like(terminated)
        lengths=np.zeros(n,np.int32);on=np.ones(n,bool)
        ident=[env.identity(i) for i in range(n)]
        assert [r['scenario_id'] for r in ident]==[r['scenario_id'] for r in group]
        obs[:,0]=env.obs
        for t in range(h):
            x=torch.as_tensor(env.obs,device=agent.device)
            sample,info=agent.model.pi(agent.model.encode(x,None),None)
            action=(sample if stochastic else info['mean']).cpu().numpy()
            post,r,term,trunc=env.step(action,on)
            # next_obs comes from the native observer before c_reset, not live env.obs.
            timeouts=on & trunc & ~term
            if np.any(timeouts & (env.stats['captured']!=1)):
                raise RuntimeError('Missing outgoing timeout observation')
            obs[on,t+1]=post[on]
            acts[on,t]=action[on];rewards[on,t]=r[on]
            ev[on,t]=env.stats['event'][on]
            terminated[on,t]=term[on];truncated[on,t]=trunc[on]
            lengths+=on
            on &= ~(term|trunc)
            if not on.any():break
        if on.any():raise RuntimeError('truncated collection')
        tmp=dest.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f,obs=obs,action=acts,reward=rewards,event=ev,terminated=terminated,truncated=truncated,length=lengths,scenario_id=[r['scenario_id'] for r in ident],target_track_id=[r['target_track_id'] for r in ident],map_id=[r['map_id'] for r in ident],stochastic=stochastic,seed=seed)
        tmp.replace(dest)
    finally: env.close()

def main():
    a,net=load_models()
    torch.set_float32_matmul_precision('high')
    plan=split(a.cfg)
    summary={}
    for part in ('train','val'):
        for st in (False,True):
            rows=plan[part][::4] if st else plan[part]
            label=f'{part}_{"random" if st else "det"}'
            folder=OUT/'data'/'onpolicy'/label;folder.mkdir(exist_ok=True,parents=True)
            total_steps=0
            for offset in range(0,len(rows),16):
                dest=folder/f'{offset:04d}.npz'
                if not dest.exists():collect(a,rows[offset:offset+16],st,CFG['seed']+int(part=='val')*4096+offset,dest)
                with np.load(dest) as d:total_steps+=int(d['length'].sum())
            summary[label]=dict(scenes=len(rows),steps=total_steps)
            print(label,summary[label],flush=True)
    save(OUT/'results/collection.json',summary)

if __name__=='__main__':main()

