"""Training-only log-traffic SDC branches. The reference actor stays fixed at 350K EMA."""
from pathlib import Path
import csv, json, sys, time
import numpy as np
import torch
import eval06

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
eval06.ROOT=ROOT
old=eval06.runtime()
manifest=ROOT.parent/'manifests'
train=json.loads((manifest/'train.json').read_text())
with (manifest/'train.csv').open() as f:
    ids={int(r['map_id']):r for r in csv.DictReader(f)
        if r['is_sdc']=='True' and r['starts_inside_goal_radius']=='False'}
# Map numbers are reused in train and validation. Compare globally unique scene identifiers.
evaluation={x['scenario_id'] for c in old.SETS for x in json.loads((manifest/f'{c}.json').read_text())['scenes']}
assert not evaluation.intersection(r['scenario_id'] for r in ids.values())
maps=np.random.default_rng(808).permutation(sorted(ids))
ag,_,_=eval06.load(eval06.P05/'R0-LR/checkpoints/inference-ema-00350000.pt','R0-LR','ema',350000)

@torch.inference_mode()
def run(mid,forced=None):
    n=len(mid)
    env=old.env05.VehicleEnv(train['map_dir'],n,old.EVAL_SEED,2,
                map_ids=list(map(int,mid)),evaluation=True,condition_mode='default',route='Global')
    live=np.ones(n,bool)
    obs=np.zeros((n,90,1126),np.float32)
    actions=np.zeros((n,90,2),np.float32)
    y=np.full(n,-1,np.int8)
    end=np.zeros(n,np.int16)
    try:
        if forced is None:
            for i,m in enumerate(mid):
                who=env.slot_identity(i,0)
                assert (who['scenario_id'],int(who['track_id']))==(ids[m]['scenario_id'],int(ids[m]['track_id']))
        for t in range(90):
            if not live.any():break
            o=env.actor_observations()[:,0]
            obs[live,t]=o[live]
            a=np.zeros((n,env.cap,2),np.float32)
            if forced is not None:
                prefix,length=forced
                a[live,0]=prefix[live,t]
                free=live&(t>=length)
            else:
                free=live
            if free.any():
                z=ag.model.encode(torch.as_tensor(o[free],device=ag.device),None)
                a[free,0]=ag.model._pi(z).chunk(2,-1)[0].tanh().cpu().numpy()
            actions[live,t]=a[live,0]
            result=env.step_all_agents(a,live)
            hit=result['events'][:,0]
            done=live&((hit>0)|result['terminated'][:,0].astype(bool)|result['truncated'][:,0].astype(bool))
            end[done]=t+1
            y[done]=np.where(hit[done]>0,hit[done],np.where(result['reached'][done,0],0,3))
            live&=~done
        assert not live.any()
    finally:
        env.close()
    return obs,actions,y,end

def baseline(shard,parts):
    start=time.time()
    for b in range(shard,(len(maps)+95)//96,parts):
        path=DATA/f'base{b:03d}.npz'
        if path.exists():continue
        mid=maps[b*96:b*96+96]
        x,a,y,e=run(mid)
        # Uniform snapshots of successful reference trajectories anchor the actor.
        at=(e[:,None]*np.arange(8)/8).astype(int)
        np.savez_compressed(path,mid=mid,act=a,y=y,end=e,
            anchors=x[np.arange(len(x))[:,None],at],anchor_a=a[np.arange(len(x))[:,None],at])
        print(b,len(mid),np.bincount(y,minlength=4).tolist(),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='test':
        x,a,y,e=run(maps[:8]);print(maps[:8],y,e,a[:,0])
        _,_,yy,ee=run(maps[:8],(a,e))
        np.testing.assert_array_equal(y,yy)
        np.testing.assert_array_equal(e,ee)
        print('PASS first events, replay and split isolation')
    else:baseline(int(sys.argv[1]),int(sys.argv[2]))
